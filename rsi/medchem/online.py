"""Nonblocking public rollout services, one adapter owner per inference replica."""

from __future__ import annotations

import fcntl
import json
import os
import time
import traceback
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Lock

from rsi.continuous import atomic
from rsi.continuous.serving import export_ready, selection_folder, unseen
from rsi.serve.client import RequestRejected

from . import champion, live, rollout_history, teacher
from .adapter_pool import AdapterPool
from .common import config, digest, dumps, read, write
from .data import load
from .inference import Fleet, validate_key, wait_for_servers
from .model_registry import (
    confirmed_teachers,
    historical_assignment,
    read_registry,
    resolve_specialist,
    specialist_assignment,
)
from .stream import _train_only
from .trace_candidates import potential, shortage

ROLES = ("planner", "teacher", "student", "student", "selection")
NATIVE_ROLES = ("student", "student", "teacher", "planner", "selection")
WORK_LIMIT = 64


def _append_attempt(path, event, *, durable):
    """Append only on a committed line boundary, under the reader's lock.

    A process can die halfway through a write. Drop that uncommitted suffix
    only. No position the observation ledger has consumed is renumbered.
    """
    with path.open("a+", encoding="utf-8") as dest:
        fcntl.flock(dest, fcntl.LOCK_EX)
        fd = dest.fileno()
        end = size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b"\n":
            while end:
                start = max(0, end - 8192)
                chunk = os.pread(fd, end - start, start)
                last = chunk.rfind(b"\n")
                if last >= 0:
                    end = start + last + 1
                    break
                end = start
            os.ftruncate(fd, end)
        event["time"] = time.time()
        dest.write(dumps(event) + "\n")
        dest.flush()
        if durable:
            os.fsync(fd)
            # A prior append can leave a complete line visible even though
            # the directory sync failed. Re-establish durability on retries.
            atomic.sync_directory(path.parent)


class Claims:
    """Short atomic changes under the host cleaner's lock, not during inference."""

    def __init__(self, directory, replica, root, lock_path=Path("/retention.lock")):
        self.file = directory / f"{replica}.pins.json"
        self.root, self.path = root, lock_path
        self.guard = Lock()
        self.refs = Counter()
        self.change(set(), 1)  # clear this owner's stale claims after restart

    def change(self, keys, delta):
        with self.guard, self.path.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            if delta > 0:
                for key in keys:
                    validate_key(key)
                    if not (
                        selection_folder(self.root, key) / "binding.json"
                    ).is_file():
                        raise FileNotFoundError(key)
            refs = self.refs.copy()
            for key in keys:
                refs[key] += delta
                if not refs[key]:
                    del refs[key]
            write(self.file, {"pins": sorted(refs)})
            self.refs = refs

    @contextmanager
    def __call__(self, keys):
        keys = set(keys) - {"M0"}
        self.change(keys, 1)
        try:
            yield
        finally:
            self.change(keys, -1)


class Work:
    """Files are locked until completion. A dead worker releases its jobs."""

    def __init__(self, root):
        self.root = root
        for name in ("plan", "question", "rescue", "review", "historical", "blind"):
            (root / name).mkdir(exist_ok=True, parents=True)
        # Publish the directory tree before any worker acknowledges a job.
        atomic.sync_directory(root)
        atomic.sync_directory(root.parent)

    def size(self, kind):
        return sum(1 for _ in (self.root / kind).glob("*.json"))

    @contextmanager
    def _pair_names(self):
        """Serialize only legacy rescue/blind name changes, never inference."""
        fd = os.open(self.root, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    @staticmethod
    def _owns(handle):
        try:
            return os.path.samestat(os.fstat(handle.fileno()), os.stat(handle.name))
        except FileNotFoundError:
            return False

    def retire(self, handle, *, invalid=False):
        """A stale descriptor cannot acknowledge or quarantine a new job."""
        path = Path(handle.name)
        pair = path.parent.name in ("rescue", "blind")
        with self._pair_names() if pair else nullcontext():
            if not self._owns(handle):
                return
            if invalid:
                path.rename(path.with_suffix(".invalid"))
            else:
                path.unlink(missing_ok=True)
            atomic.sync_directory(path.parent)

    def put(self, kind, payload):
        # Paired draws already in flight must publish their second half. Stop
        # *admitting* paired questions at the high-water mark in take() instead.
        # Overshoot is bounded by the active student requests (at most 48).
        path = self.root / kind / (digest(payload) + ".json")
        pair = kind in ("rescue", "blind") and "blind_first" in payload
        with self._pair_names() if pair else nullcontext():
            if pair:
                other = "blind" if kind == "rescue" else "rescue"
                peer = self.root / other / path.name
                if peer.exists():
                    path = peer
            try:
                checksum = digest(read(path))
            except FileNotFoundError:
                pass
            except ValueError as exc:
                raise OSError("invalid pending work") from exc
            else:
                # A filename alone is not proof of delivery. Work.take
                # quarantines bad entries, so leave the producer retryable.
                if checksum != path.stem:
                    raise OSError("work checksum mismatch")
                atomic.sync_directory(path.parent)
                return True
            if kind != "blind" and self.size(kind) >= WORK_LIMIT:
                return False
            atomic.write(path, payload, replace=False)
        return True

    def migrate_pairs(self):
        """Move only unclaimed old-format pairs. Atomic across a restart."""
        moved = 0
        while claim := self.take("rescue", pairs_only=True):
            handle, _ = claim
            with handle, self._pair_names():
                if not self._owns(handle):
                    continue
                path = Path(handle.name)
                target = self.root / "blind" / path.name
                if target.exists():
                    try:
                        valid = digest(read(target)) == target.stem
                    except ValueError:
                        valid = False
                    if not valid:
                        target.rename(target.with_suffix(".invalid"))
                if target.exists():
                    # A pre-upgrade duplicate can already be in flight.
                    # Preserve that claim and remove only our locked copy.
                    atomic.sync_directory(target.parent)
                    path.unlink()
                else:
                    path.rename(target)
                    atomic.sync_directory(target.parent)
                atomic.sync_directory(path.parent)
                moved += 1
        return moved

    def take(self, kind, *, pairs_only=False):
        defer_pairs = kind == "question" and self.size("blind") >= WORK_LIMIT
        files = []
        for p in (self.root / kind).glob("*.json"):
            try:
                files.append((p.stat().st_mtime_ns, p))
            except FileNotFoundError:
                continue
        for _, p in sorted(files):
            try:
                f = p.open("rb")
            except FileNotFoundError:
                continue
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not self._owns(f):
                    f.close()
                    continue
                job = json.load(f)
                if digest(job) != p.stem:
                    raise ValueError("work checksum mismatch")
                if (pairs_only and "blind_first" not in job) or (
                    defer_pairs and "blind_policy" in job
                ):
                    f.close()
                    continue
                if (
                    not pairs_only
                    and kind in ("blind", "rescue")
                    and "blind_first" in job
                ):
                    # Other workers can start before the dedicated migrator.
                    # Do not let both old and new paths grant a claim.
                    other = "blind" if kind == "rescue" else "rescue"
                    peer = self.root / other / p.name
                    if kind == "blind" and peer.exists():
                        self.migrate_pairs()
                    if peer.exists():
                        f.close()
                        continue
                return f, job
            except (FileNotFoundError, BlockingIOError):
                f.close()
            except (ValueError, TypeError):
                with f:
                    self.retire(f, invalid=True)
                traceback.print_exc()
        return None


class Worker:
    def __init__(self, replica, cfg, pool, claims, records, dev):
        _train_only(records)
        self.replica, self.cfg, self.pool, self.claims = replica, cfg, pool, claims
        current = live.optional(live.STATE / "current.json", {})
        self.native_schedule = bool(current.get("recipe", {}).get("native_learning"))
        self.data = {case["group"]: case for case in records}
        self.records, self.dev = records, dev
        self.directory = live.QUEUE / str(replica)
        self.registry = live.QUEUE / "champions"
        self.teacher_selection = live.optional(live.STATE / "branch.json", {}).get(
            "teacher_selection", True
        )
        self.ready = self.directory / "ready"
        self.ready.mkdir(exist_ok=True, parents=True)
        self.work = Work(live.QUEUE / "work")
        self.limit = live.settings()["queue_per_replica"]
        self.tracking = live.optional(self.directory / "counter.json", {})
        self.tracking.setdefault("sequence", 0)
        self.totals = Counter(self.tracking.get("counts", {}))
        if replica == (2 if self.native_schedule else 1):
            self.totals["dedicated_blind_migrated"] += self.work.migrate_pairs()
        self.window = Counter()
        self.topics = {}
        self.pending_topics = live.optional(self.directory / "pending-summary.json")
        self.plans = deque()
        self.done = 0
        self.last_time = time.monotonic()
        self.next_probe = 0
        self.clock = 0
        self.last_error = None

    @staticmethod
    def latest():
        return live.optional(live.SERVE / "latest.json", {"key": "M0", "step": 0})

    def who(self, role, skill, family=None, topic=None):
        if role == "student":
            return self.latest()["key"]
        if not getattr(self, "teacher_selection", True):
            return "M0"
        reg = read_registry(self.registry)
        if role == "historical":
            return historical_assignment(reg, skill, family, topic)[1]
        if role in ("specialist", "review"):
            return resolve_specialist(reg, skill, family, topic)
        return reg[role]

    def solve(self, op, job, handle=None):
        stats = Counter()

        calls, published = [], []
        started = time.monotonic()
        actual_topic = None
        journal = None
        initial_hash = None

        def on_first(first):
            nonlocal initial_hash
            initial_hash = first["completion_hash"]

        def enqueue(kind, payload):
            if journal is not None:
                return journal.dispatch(kind, payload, self.work.put)
            return self.work.put(kind, payload)

        def route(topic):
            # Routing stays outside the blinded question. Recompute on the
            # completed task, also when the worker must finish a full queue inline.
            nonlocal actual_topic
            actual_topic = topic

        def ask(role, skill, query):
            topic = (
                actual_topic
                or query[0].verifier_spec.get("topic")
                or job["slot"]["topic"]
            )
            requested = {}

            def select():
                family = job["slot"]["family"]
                if self.teacher_selection and role in ("specialist", "review"):
                    basis, selected = specialist_assignment(
                        read_registry(self.registry), skill, family, topic
                    )
                elif self.teacher_selection and role == "historical":
                    basis, selected = historical_assignment(
                        read_registry(self.registry), skill, family, topic
                    )
                else:
                    basis = role
                    selected = self.who(role, skill, family, topic)
                requested.update(basis=basis, requested=selected)
                return selected

            def produce():
                key, reply = self.pool.ask_one(
                    select,
                    query,
                    follow_latest=role == "student",
                )
                # read_registry also supplies a general fallback when a skill has no
                # specialist yet. It can answer questions but must not supply KD.
                reply = {k: v for k, v in reply.items() if k != "confirmed_specialist"}
                if (
                    job.get("native_learning")
                    and role == "specialist"
                    and self.teacher_selection
                    and key != "M0"
                    and key == requested["requested"]
                ):
                    raw = live.optional(self.registry / "registry.json", {})
                    basis = requested["basis"]
                    if confirmed_teachers(raw).get(basis) == key or (
                        basis == skill and raw.get("specialists", {}).get(skill) == key
                    ):
                        reply["confirmed_specialist"] = key
                return key, reply, requested

            key, reply, routing = (
                journal.draw(role, query, topic, produce)
                if journal is not None
                else produce()
            )
            calls.append(
                {
                    "role": role,
                    "key": key,
                    **routing,
                    "topic": topic,
                    "family": job["slot"]["family"],
                    "seed": query[1],
                    "calls": reply.get("calls", 1),
                    "task_id": query[0].task_id,
                    "difficulty": query[0].est_difficulty,
                    "rows": len(query[0].image_refs),
                    "tokens": reply["tokens"],
                    "truncated": bool(reply.get("truncated")),
                    **reply.get("_timing", {}),
                }
            )
            stats["tokens"] += reply["tokens"]
            stats["calls"] += reply.get("calls", 1)
            stats["role_" + role] += 1
            return key, reply

        def publish(row):
            write(self.ready / (row["id"] + ".json"), row)
            published.append(row["id"])
            stats["published"] += 1
            stats["verified_count"] += int(
                row["origin"] not in ("proposal", "reference")
            )
            stats["reasoning_published"] += int(
                any(potential(row, lineage, issued_at.get("latest")))
                if lineage.get("native_learning")
                else "turn" in row["recipe"]
            )

        try:
            # A queued response may have been generated with a different prompt.
            # Quarantine the entire job, including any pending blind pair.
            issued_at = live.optional(live.STATE / "current.json", {})
            lineage = issued_at.get("recipe", {})
            if (
                job.get("native_learning", False)
                != lineage.get("native_learning", False)
                or "evidence_format" in job
                or "revision_context" in job
                or op == "review"
                or job.get("retain_revision_context")
                or job.get("partial_evidence")
            ):
                raise ValueError("retired training prompt")
            case = self.data[job["source"]]
            if job.get("native_learning"):
                if handle:
                    # A consumer can witness publication before a producer
                    # syncs it. Its receipt must not get ahead of durability.
                    atomic.sync_directory(Path(handle.name).parent)
                journal = rollout_history.Journal(
                    live.QUEUE, op, job, self.cfg, queued_case=case if handle else None
                )
                job = dict(job, dispatch_id=journal.ticket)
                if "initial" in job:
                    on_first(job["initial"])
            if op == "plan":
                question = teacher.prepare(job, case, ask, cfg=self.cfg)
                family = question["slot"]["family"]
                bank = (
                    read_registry(self.registry).get("review_bank", {})
                    if self.teacher_selection
                    else {}
                )
                if bank:
                    route(teacher.build(question, case, "M0").verifier_spec["topic"])
                revisit = teacher.review_due(question, bank, topic=actual_topic)
                if (
                    revisit
                    and (
                        job.get("native_learning")
                        or (
                            family in ("prediction", "ranking")
                            and "blind_policy" in question
                        )
                    )
                    # Preserve fresh specialist comparisons even during a
                    # severe regression, when review_due may be true every time.
                    and (not job.get("learning_v3") or job["seed"] % 2 == 0)
                ):
                    question["blind_specialist"] = "historical"
                queued = (
                    journal.handoff(question, self.work.put)
                    if journal
                    else self.work.put("question", question)
                )
                if queued:
                    stats["planned"] += 1
                    stats["proposals"] += int("plan" in question)
                    # Dispatch before the student's draw. The replay teacher
                    # sees only a new training prompt, never a dev trajectory.
                    if (
                        revisit
                        and not job.get("native_learning")
                        and family not in ("prediction", "ranking")
                        and self.work.size("historical") < 16
                    ):
                        stats["historical_requested"] += int(
                            self.work.put("historical", question)
                        )
            elif op == "historical":
                stats.update(
                    teacher.historical(job, case, self.cfg, ask, publish, route=route)
                )
            elif op == "question":
                result = teacher.student(
                    job,
                    case,
                    self.cfg,
                    ask,
                    publish,
                    enqueue,
                    route=route,
                    on_first=on_first,
                )
                stats["topic"] = result.pop("topic")
                stats.update(result)
            else:
                state = read(live.STATE / "current.json")
                strategy = live.Recipe(**state["recipe"])
                configured = state.get("strategy_configured")
                if (
                    op == "rescue"
                    and configured
                    and configured["field"] == "teacher"
                    and not state.get("strategy_applied")
                ):
                    # Bind to the policy actually read by this worker, not the
                    # one current when the result eventually reaches the queue.
                    job = dict(job, retry_policy=configured, retry_step=state["step"])
                stats.update(
                    teacher.assist(
                        op, job, case, self.cfg, ask, publish, strategy, route=route
                    )
                )
            elapsed = time.monotonic() - started
            try:
                # Audit logs contain routing and timing metadata only. The
                # original replies stay in the private training journal.
                identity = [
                    job["gen"],
                    job["source"],
                    job["seed"],
                    op,
                    job.get("dispatch_id"),
                ]
                if journal and journal.legacy_attempt_id:
                    identity.append(journal.legacy_attempt_id)
                event = {
                    "attempt_id": digest(identity),
                    **(
                        {"dispatch_id": journal.ticket, "first_hash": initial_hash}
                        if journal
                        else {}
                    ),
                    "learning_v3": job.get("learning_v3", False),
                    "op": op,
                    "difficulty": job["level"],
                    "endpoint": case["endpoint"],
                    "unit_id": digest(case["unit"]),
                    "planned_mode": job["mode"],
                    "issued": job.get("issued_step"),
                    "completed": self.latest().get("step"),
                    "source": job["source"],
                    "seed": job["seed"],
                    "family": job["slot"]["family"],
                    "planned": job["slot"]["topic"],
                    "actual": stats.get(
                        "topic", actual_topic or job.get("actual_topic")
                    ),
                    "calls": calls,
                    "published": published,
                    "student": job.get("student")
                    or next((c["key"] for c in calls if c["role"] == "student"), None),
                    "stats": dict(stats),
                    "seconds": elapsed,
                    "time": time.time(),
                }
                if journal and journal.legacy_attempt_id:
                    event["legacy_attempt_id"] = journal.legacy_attempt_id
                _append_attempt(
                    self.directory / f"attempts-{job['gen']:09}.jsonl",
                    event,
                    durable=journal is not None,
                )
            except (OSError, ValueError, KeyError, TypeError):
                if journal:
                    # Do not acknowledge a draw whose metadata has not landed.
                    raise
                stats["audit_errors"] += 1
                traceback.print_exc()
            if "topic" in stats:
                stats["_source"] = job["source"]
            if journal:
                if op == "question" and (
                    stats["blind_requested"] or stats["teacher_requested"]
                ):
                    stats["_pending"] = (job["gen"], journal.ticket)
                journal.report(stats)
            if handle:
                self.work.retire(handle)
            if journal:
                journal.finish()
            return stats
        except RequestRejected as exc:
            if handle and exc.status_code in {400, 413, 422}:
                self.work.retire(handle, invalid=True)
            raise
        except rollout_history.SupersededQuestion:
            if handle is None:
                raise
            # This worker already held a legacy duplicate when another
            # route won the election. It owes neither a draw nor an audit.
            self.work.retire(handle)
            return Counter(superseded_questions=1)
        except (ValueError, KeyError, IndexError):
            if handle:
                self.work.retire(handle, invalid=True)
            raise
        finally:
            if handle:
                handle.close()

    def select(self):
        stats = Counter()
        if not self.teacher_selection:
            return False, stats

        def ask(key, queries):
            replies = self.pool.ask(key, queries)
            stats["selection_calls"] += sum(x.get("calls", 1) for x in replies)
            stats["selection_tokens"] += sum(x["tokens"] for x in replies)
            return replies

        def stream(key, queries, save):
            def publish(index, reply):
                stats["selection_calls"] += reply.get("calls", 1)
                stats["selection_tokens"] += reply["tokens"]
                save(index, reply)

            self.pool.ask(key, queries, on_reply=publish)

        ask.stream = stream
        latest = self.latest()
        state = read_registry(self.registry)
        boundaries = []
        current = live.optional(live.STATE / "current.json", {})
        inherited = current.get("inherited_generations", 0)
        for path in sorted((live.STATE / "generations").glob("*.json")):
            generation = int(path.stem)
            if generation <= inherited or not unseen(state, generation):
                continue
            row = read(path)
            if row["generation"] != generation:
                raise ValueError("inconsistent generation boundary")
            validate_key(row["key"])
            if row["step"] > latest["step"]:
                break
            if export_ready(selection_folder(live.CKPT, row["key"])):
                boundaries.append({k: row[k] for k in ("key", "step", "generation")})
            elif (live.STATE / "jobs" / f"{row['step']:012}.json").exists():
                break  # This endpoint has not yet finished exporting.
            else:
                stats["selection_missing_boundary"] += 1
        draining = (live.META / "drain.json").exists()
        latest.update(
            learning_v3=current.get("recipe", {}).get("learning_v3", False),
            assist=self.replica == 2 and not draining,
            parallel=not draining,
            boundaries=boundaries,
            inherited_generations=inherited,
        )
        ran = champion.run_once(
            self.registry,
            latest,
            self.dev,
            self.cfg,
            ask,
            self.claims,
            enhanced=True,
        )
        return ran, stats

    def plan(self):
        if not self.plans:
            state = read(live.STATE / "current.json")
            block = self.tracking.get("plan_block", self.tracking["sequence"])
            # The relief planner owns disjoint seeds while the primary is in META.
            assignment = (
                2 * block + int(self.replica == 1) if self.native_schedule else block
            )
            self.plans.extend(
                teacher.assignments(
                    self.records,
                    self.cfg,
                    state,
                    live.Recipe(**state["recipe"]),
                    live.latest_weak(),
                    assignment,
                )
            )
            self.tracking["plan_block"] = block + 1
            write(self.directory / "counter.json", self.tracking)
        return self.plans.popleft()

    def dispatch_role(self):
        if not getattr(self, "native_schedule", False):
            return ROLES[self.replica]
        if self.replica == 1 and (live.META / "drain.json").exists():
            return "planner"
        return NATIVE_ROLES[self.replica]

    def teacher_jobs(self, active):
        """Protect short independent draws from long, multi-call rescues."""
        cap = min(24, self.cfg["concurrency"])
        if self.dispatch_role() == "planner":
            cap = (
                min(16, self.cfg["concurrency"])
                if self.native_schedule
                else min(8, cap // 2)
            )
        if cap < 3:
            # With fewer lanes than classes, multiplex without starvation.
            kinds = ("blind", "historical", "rescue", "review")
            i = self.clock % len(kinds)
            return kinds[i:] + kinds[:i]

        # The teacher reserves forecast and review capacity. The planner can help.
        floors = {"blind": cap // 6, "historical": cap // 12}
        targets = {"blind": cap // 3, "historical": max(1, cap // 6)}
        free = cap - sum(active.values())
        reserved = tuple(k for k, n in floors.items() if active[k] < n)
        if self.dispatch_role() == "teacher" and free <= sum(
            floors[k] - active[k] for k in reserved
        ):
            return reserved
        primary = tuple(k for k, n in targets.items() if active[k] < n)
        regular = ("review", "rescue") if self.clock % 3 == 0 else ("rescue", "review")
        return tuple(
            dict.fromkeys((*reserved, *primary, *regular, "blind", "historical"))
        )

    def next_job(self, active_plans, active_others=0, active=None):
        role = self.dispatch_role()
        question_target = 24 if self.native_schedule else 48
        if (
            role == "planner"
            and self.work.size("question") + active_plans < question_target
        ):
            if not self.native_schedule:
                return "plan", self.plan(), None
            # A planner timeout must not lose the job when its in-memory
            # assignment block has advanced. Other planners may also resume.
            claim = self.work.take("plan")
            if claim is None and self.work.put("plan", self.plan()):
                claim = self.work.take("plan")
            if claim:
                handle, job = claim
                return "plan", job, handle
            return None
        planner_limit = (
            min(16, self.cfg["concurrency"])
            if self.native_schedule
            else min(8, self.cfg["concurrency"] // 2)
        )
        if role == "planner" and active_others >= planner_limit:
            # Long rescue chains must not occupy every planner slot.
            return None
        if sum(1 for _ in self.ready.glob("*.json")) >= self.limit:
            return None
        self.clock += 1
        active_counts = active or Counter()
        if role in ("planner", "teacher"):
            kinds = self.teacher_jobs(active_counts)
        elif (
            role == "selection"
            and self.native_schedule
            and not active_counts.get("select")
            and (self.work.size("blind") >= 32 or self.work.size("rescue") >= 32)
        ):
            # When teacher continuations pile up and selection is idle, help
            # clear blind/rescue before falling back to student questions.
            kinds = (*self.teacher_jobs(active_counts), "question")
        else:
            kinds = ("question",)
        for kind in kinds:
            claim = self.work.take(kind)
            if claim:
                handle, job = claim
                return kind, job, handle
        return None

    def _write_topics(self, row, topics):
        by_topic = {}
        pending = False
        for topic, rows in topics.items():
            extra = [rollout_history.recovery(live.QUEUE, *r[4]) for r in rows if r[4]]
            missing = extra.count(None)
            pending |= bool(missing)
            by_topic[topic] = {
                "n": len(rows),
                "sources": sorted({r[3] for r in rows if r[3]}),
                "first_primary": sum(r[0] for r in rows) / len(rows),
                "recovered": sum(r[1] for r in rows) + sum(r[0] for r in extra if r),
                "teacher_recovered": sum(r[5] for r in rows)
                + sum(r[1] for r in extra if r),
                "recovery_pending": missing,
                "tokens": sum(r[2] for r in rows),
            }
        write(
            self.directory / "last.json", dict(row, role="student", by_topic=by_topic)
        )
        summary = self.directory / "pending-summary.json"
        if pending:
            if not self.pending_topics or self.pending_topics[0] != row:
                write(summary, [row, topics])
            self.pending_topics = (row, topics)
        else:
            summary.unlink(missing_ok=True)
            self.pending_topics = None

    def flush(self, active):
        now = time.monotonic()
        if active:
            self.tracking["gpu_seconds"] = (
                self.tracking.get("gpu_seconds", 0) + now - self.last_time
            )
        self.last_time = now
        snapshot = self.pool.snapshot()
        s = read(live.STATE / "current.json")
        # "block" here is an observation window, never a model-switch barrier.
        row = dict(
            self.window,
            role=self.dispatch_role(),
            selecting=self.selecting(),
            pool=snapshot,
            key=snapshot["last_key"] or "M0",
            block=self.tracking["sequence"] * 5 + self.replica,
            generation=s["completed"] + 1,
            tasks=16,
            completed=self.done,
            time=time.time(),
        )
        write(self.directory / "progress.json", row)
        if getattr(self, "pending_topics", None):
            self._write_topics(*self.pending_topics)
        if self.done >= 16:
            if self.topics:
                self._write_topics(row, self.topics.copy())
            self.tracking["sequence"] += 1
            self.window.clear()
            self.topics.clear()
            self.done = 0
        self.tracking["counts"] = dict(self.totals)
        if self.last_error:
            self.tracking["failure"] = self.last_error
        else:
            self.tracking.pop("failure", None)
        write(self.directory / "counter.json", self.tracking)

    def report(self, op, result):
        if op == "select":
            ran, stats = result
            self.next_probe = time.monotonic() + (2 if ran else 12)
            self.last_selection = time.monotonic()
        else:
            stats = result
            if not stats.get("superseded_questions"):
                self.done += 1
        tokens = stats.pop("tokens", 0)
        calls = stats.pop("calls", 0)
        if op == "question" and "blind_requested" in stats:
            for field in ("blind_requested", "blind_skipped"):
                stats["dedicated_" + field] = stats[field]
        if op == "blind":
            stats["dedicated_blind_attempted"] = stats["blind_attempted"]
        if op == "rescue":
            # A teacher and the student can independently solve the same task.
            for field in (
                "unresolved",
                "recovered",
                "retries",
                "revisions",
                "corrected",
            ):
                stats["teacher_" + field] = stats.pop(field, 0)
        topic = stats.pop("topic", None)
        if topic:
            self.topics.setdefault(topic, []).append(
                (
                    stats.pop("credit"),
                    stats.get("independent_recovered", stats["recovered"]),
                    tokens,
                    stats.pop("_source", None),
                    stats.pop("_pending", None),
                    int(
                        bool(stats["independent_recovered"])
                        and not stats["independent_student_recovered"]
                    ),
                )
            )
        self.tracking["tokens"] = (
            self.tracking.get("tokens", 0) + tokens + stats["selection_tokens"]
        )
        self.tracking["calls"] = (
            self.tracking.get("calls", 0) + calls + stats["selection_calls"]
        )
        self.window.update(stats)
        self.totals.update(stats)
        self.last_error = None

    def selecting(self):
        if not getattr(self, "teacher_selection", True):
            return False
        draining = (live.META / "drain.json").exists()
        if self.replica in (2, 4) and hasattr(self, "work"):
            now = time.monotonic()
            if now >= getattr(self, "_pressure_check", 0):
                current = live.optional(live.STATE / "current.json", {})
                native = current.get("recipe", {}).get("native_learning")
                self._pressure_check = now + 2
                self._undersupplied = bool(
                    current.get("recipe", {}).get("learning_v3")
                    and self.work.size("question")
                    and (
                        shortage(live.QUEUE, current, read, state_dir=live.STATE)
                        if native
                        else sum(1 for _ in live.QUEUE.glob("*/ready/*.json")) < 8
                    )
                )
            if self._undersupplied and now - getattr(self, "last_selection", -60) < 30:
                # Temporarily give the student the inference slots. Keep a
                # bounded cadence for selection even if the queue stays thin.
                return False
        if not draining and self.replica == 2 and hasattr(self, "registry"):
            # GPU 4 owns the 64-case contest. GPU 2 can independently probe
            # a newer candidate without holding the registry writer lease.
            now = time.monotonic()
            if now >= getattr(self, "_check_probe", 0):
                s = read_registry(self.registry)
                latest = self.latest()
                self._assist_probe = bool(
                    s.get("candidate")
                    and (
                        s.get("boundaries")
                        or latest.get("ended")
                        or latest["step"] >= s.get("last_step", 0) + champion.INTERVAL
                    )
                )
                self._check_probe = now + 2
            return self._assist_probe
        return self.replica == (2 if draining else 4)

    def run(self):
        active = {}
        cap = min(24, self.cfg["concurrency"])
        if self.replica == 4:
            cap = min(12, cap)
        last = 0
        pause = 0
        ack = self.directory / "drained.json"
        ack.unlink(missing_ok=True)
        with ThreadPoolExecutor(max_workers=cap + 1) as workers:
            while True:
                for f in list(active):
                    if f.done():
                        op = active.pop(f)
                        try:
                            self.report(op, f.result())
                        except Exception as exc:  # noqa: BLE001 - a failed request must not stop the worker
                            traceback.print_exc()
                            self.last_error = type(exc).__name__
                            self.totals["failures"] += 1
                            pause = time.monotonic() + 3
                            if op == "select":
                                self.next_probe = time.monotonic() + 20
                        if self.done >= 16:
                            self.flush(True)
                now = time.monotonic()
                if now - last >= 3:
                    self.flush(bool(active))
                    last = now
                drain = (
                    live.optional(live.META / "drain.json")
                    if self.replica in (3, 4)
                    else None
                )
                if drain:
                    if not active and live.optional(ack) != drain:
                        # The host may stop this worker as soon as it sees the ack.
                        self.flush(False)
                        write(ack, drain)
                    time.sleep(0.5)
                    continue
                if ack.exists():
                    ack.unlink()
                if now >= pause:
                    if (
                        self.selecting()
                        and now >= self.next_probe
                        and "select" not in active.values()
                    ):
                        active[workers.submit(self.select)] = "select"
                    capacity = min(cap, 12) if "select" in active.values() else cap
                    for _ in range(capacity - len(active)):
                        counts = Counter(active.values())
                        planning = counts["plan"]
                        item = self.next_job(planning, len(active) - planning, counts)
                        if not item:
                            break
                        active[workers.submit(self.solve, *item)] = item[0]
                time.sleep(0.2 if active else 0.6)


def serve(replica):
    cfg = config()
    records = live.rollout_training(load(live.INPUT, "train", cfg))
    dev = load(live.INPUT, "train_dev", cfg) if replica in (2, 4) else None
    claims = Claims(live.QUEUE / "champions", replica, live.CKPT)
    url = f"http://vllm{replica}:8000/v1"
    # Never take ownership of jobs before this replica can accept them.
    fleet = Fleet(cfg, live.CKPT, Path("/tmp/rollout"))
    fleet.urls = [url]
    wait_for_servers(fleet)
    pool = AdapterPool(cfg, live.CKPT, url, claims)
    Worker(replica, cfg, pool, claims, records, dev).run()
