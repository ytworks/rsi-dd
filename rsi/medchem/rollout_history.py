"""Private, durable receipts for independent training draws, including failures.

Queue files are disposable. A dispatched question, its retries and its queued
continuation share a ticket across replicas. The first saved draw for each role
and seed owns the original bytes, even when the student has since advanced.
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import uuid
import zlib
from contextlib import closing, contextmanager, nullcontext

from rsi.continuous import atomic
from rsi.continuous.attempts import read_attempt

from . import native_io
from .common import digest, dumps
from .inference import validate_key, validate_unassisted


def _path(root, generation):
    return root / "rollouts" / f"{generation:09d}.sqlite"


def _decode(ticket, entry):
    checksum, data = entry
    record = json.loads(zlib.decompress(data))
    if record["ticket"] != ticket or digest(record) != checksum:
        raise ValueError("training draw checksum mismatch")
    return record


def training_draws(root, generation, ticket):
    """Offline inspection only. Do not expose raw completions in progress logs."""
    path = _path(root, generation)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return [
            _decode(ticket, entry)
            for entry in db.execute(
                "SELECT checksum,body FROM draws WHERE ticket=? ORDER BY rowid",
                (ticket,),
            )
        ]


def recovery(root, generation, ticket):
    """A pending continuation is not a failed continuation."""
    path = _path(root, generation)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(
            "SELECT recovered,teacher FROM outcomes WHERE ticket=?", (ticket,)
        ).fetchone()


class SupersededQuestion(ValueError):
    """A legacy retry for the same plan lost the routing election."""


# questions.queued was 0 (reserved) or 1 (published). A migrated, already
# audited question owns its ticket even if an old producer republished the
# *same* route. This state also remains truthy to an older planner.
_CONSUMED = 2
_ROUTES = (None, "historical", "specialist")


def _routed(question, specialist):
    job = dict(question)
    job.pop("blind_specialist", None)
    if specialist is not None:
        job["blind_specialist"] = specialist
    return job


class Journal:
    def __init__(self, root, op, job, cfg, *, queued_case=None):
        self.path = _path(root, job["gen"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.queued_case = queued_case
        self._queued_question = (
            op == "question" and queued_case is not None and "dispatch_id" in job
        )
        self.job = digest([op, job])
        self.ticket = job.get("dispatch_id")
        # An old queued continuation inherits an unticketed student. Its new
        # ticket owns the original replies, not a second student experiment.
        self.legacy_attempt_id = (
            digest([job["gen"], job["source"], job["seed"], op])
            if queued_case is not None
            and op in ("blind", "rescue")
            and "dispatch_id" not in job
            and "initial" in job
            else None
        )
        self.replaying = self.ticket is not None
        with closing(self._connect()) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS active(job TEXT PRIMARY KEY, ticket TEXT);
                CREATE TABLE IF NOT EXISTS draws(
                    ticket TEXT, role TEXT, seed INTEGER, checksum TEXT, body BLOB,
                    PRIMARY KEY(ticket,role,seed));
                CREATE TABLE IF NOT EXISTS delivery(
                    ticket TEXT PRIMARY KEY, request TEXT, first_hash TEXT, queued INTEGER);
                CREATE TABLE IF NOT EXISTS questions(
                    ticket TEXT PRIMARY KEY, request TEXT, specialist TEXT, queued INTEGER);
                CREATE TABLE IF NOT EXISTS outcomes(
                    ticket TEXT PRIMARY KEY, recovered INTEGER, teacher INTEGER);
                """
            )
            if self.ticket is None:
                # Root jobs (including direct worker calls) keep their ticket
                # until the corresponding audit event is safely published.
                inserted = db.execute(
                    "INSERT OR IGNORE INTO active VALUES (?,?)",
                    (self.job, uuid.uuid4().hex),
                ).rowcount
                self.replaying = not inserted
                (self.ticket,) = db.execute(
                    "SELECT ticket FROM active WHERE job=?", (self.job,)
                ).fetchone()
                if self.legacy_attempt_id:
                    # Reserve provenance before the first draw, atomically
                    # with active. A restart must see the same binding.
                    receipt = (
                        self.legacy_attempt_id,
                        job["initial"]["completion_hash"],
                        1,
                    )
                    db.execute(
                        "INSERT OR IGNORE INTO delivery VALUES (?,?,?,?)",
                        (self.ticket, *receipt),
                    )
                    if (
                        db.execute(
                            "SELECT request,first_hash,queued FROM delivery WHERE ticket=?",
                            (self.ticket,),
                        ).fetchone()
                        != receipt
                    ):
                        raise ValueError("changed legacy continuation")
        if op == "question" and "dispatch_id" in job:
            with self._exclusive("question"), closing(self._connect()) as db, db:
                # A consumer may resume before its planner. Both must settle
                # the same queue order even when a later file is claimed first.
                saved = self._question_receipt(db, job)
                if saved is None:
                    db.execute(
                        "INSERT INTO questions VALUES (?,?,?,1)",
                        (self.ticket, digest(job), job.get("blind_specialist")),
                    )
                else:
                    checksum, specialist, state = saved
                    if state == _CONSUMED or digest(job) != checksum:
                        if (
                            job.get("blind_specialist") in _ROUTES
                            and digest(_routed(job, specialist)) == checksum
                        ):
                            if self._queued_question and state != _CONSUMED:
                                # The stale queue entry may be the only surviving
                                # copy of the plan. Restore the proven route before
                                # allowing the worker to retire this duplicate.
                                self._publish_question(db, _routed(job, specialist))
                            raise SupersededQuestion("conflicting dispatched question")
                        raise ValueError("conflicting dispatched question")
                    # A producer can die between the durable rename and its
                    # receipt. The consumer is then the witness of delivery.
                    db.execute(
                        "UPDATE questions SET queued=1 WHERE ticket=? AND queued=0",
                        (self.ticket,),
                    )
        elif op in ("blind", "rescue") and "dispatch_id" in job:
            with self._exclusive("delivery"), closing(self._connect()) as db, db:
                # A consumed continuation establishes delivery even if its
                # producer died just after publishing the queue file.
                result = db.execute(
                    "UPDATE delivery SET queued=1 WHERE ticket=? AND first_hash=? "
                    "AND (queued IS NULL OR queued=1)",
                    (self.ticket, job["initial"]["completion_hash"]),
                )
                if not result.rowcount:
                    raise ValueError(
                        "independent continuation has a different first draw"
                    )

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    @contextmanager
    def _exclusive(self, *position):
        """Process-safe single owner per operation, without serializing inference.

        The lock spans lookup, a possible model call and the durable commit.
        A dead owner releases the lock. A waiter on a retired inode must
        reopen the current path before it can enter the critical section.
        """
        path = self.path.parent / (
            digest([self.path.name, self.ticket, *position]) + ".lock"
        )
        while True:
            with path.open("ab") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    current = path.stat()
                except FileNotFoundError:
                    continue
                if not os.path.samestat(current, os.fstat(handle.fileno())):
                    continue
                try:
                    yield
                finally:
                    path.unlink(missing_ok=True)
                return

    def _question_receipt(self, db, question):
        saved = db.execute(
            "SELECT request,specialist,queued FROM questions WHERE ticket=?",
            (self.ticket,),
        ).fetchone()
        # A direct API caller can request a replay of the original draws.
        # Only a worker holding queue work may settle stale queue ownership.
        if (
            not self.replaying
            or self.queued_case is None
            or (saved and saved[2] == _CONSUMED)
        ):
            return saved
        # The pre-questions writer committed a delivery before publishing
        # the question audit. Its continuation can even have finished while
        # the original student still owes that audit. Only a completed
        # inline budget, or the student's own audit, settles that obligation.
        # An earlier upgrade may already have elected a stale route. Check
        # indexed evidence first, even for an existing question receipt.
        delivery = db.execute(
            "SELECT request,first_hash,queued FROM delivery WHERE ticket=?",
            (self.ticket,),
        ).fetchone()
        outcome = db.execute(
            "SELECT 1 FROM outcomes WHERE ticket=?", (self.ticket,)
        ).fetchone()
        if not delivery and not outcome:
            return saved or self._adopt_legacy_question(db, question)
        if saved and digest(_routed(question, saved[1])) != saved[0]:
            raise ValueError("conflicting dispatched question")
        if delivery:
            checksum, route = self._original_route(db, question, delivery)
            consumed = (
                self._question_audited(question, delivery[1])
                if delivery[2] == 1
                else delivery[2] == 0 and outcome
            )
            # The teacher delivery proves the original route, not that the
            # corresponding student queue entry survived an earlier upgrade.
            receipt = checksum, route, _CONSUMED if consumed else 0
        else:
            # A single draw carries no specialist identity. Bind the plan
            # independent of that obsolete choice, and retire ALL its routes.
            receipt = digest(_routed(question, None)), None, _CONSUMED
        # Commit before a preclaimed duplicate can signal SupersededQuestion
        # and roll back the surrounding consumer transaction.
        with db:
            db.execute(
                "INSERT OR REPLACE INTO questions VALUES (?,?,?,?)",
                (self.ticket, *receipt),
            )
        return receipt

    def _question_audited(self, question, first_hash):
        """One-time legacy check. A teacher's completion is not a student audit."""
        root = self.path.parent.parent
        gen = question["gen"]
        attempt = digest(
            [gen, question["source"], question["seed"], "question", self.ticket]
        )
        marker = attempt.encode()
        for path in root.glob(f"[0-4]/attempts-{gen:09d}.jsonl"):
            with path.open("rb") as src:
                fcntl.flock(src, fcntl.LOCK_SH)
                for line in src:
                    if marker not in line or not line.endswith(b"\n"):
                        continue
                    try:
                        event, _ = read_attempt(line, root, gen)
                        if (
                            event["op"] == "question"
                            and event["dispatch_id"] == self.ticket
                            and event["attempt_id"] == attempt
                            and event["first_hash"] == first_hash
                            and (
                                event["stats"].get("blind_requested")
                                or event["stats"].get("teacher_requested")
                            )
                        ):
                            # A prior writer may have stopped after flush
                            # but before the durable audit acknowledgement.
                            os.fsync(src.fileno())
                            atomic.sync_directory(path.parent)
                            return True
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                        OverflowError,
                        AttributeError,
                    ):
                        continue
        return False

    def _original_route(self, db, question, delivery):
        """Prove a pre-audit route from the original student draw, never a new call."""
        from . import blind, teacher

        seed = blind.draw_seed(question["seed"], 0)
        saved = db.execute(
            "SELECT checksum,body FROM draws WHERE ticket=? AND role='student' AND seed=?",
            (self.ticket, seed),
        ).fetchone()
        if not saved:
            raise ValueError("missing student draw for legacy continuation")
        draw = _decode(self.ticket, saved)
        task = teacher.build(question, self.queued_case, "M0")
        key = draw["checkpoint"]
        first = blind.sample(task, key, "student", seed, draw["reply"], self.cfg)
        if first["completion_hash"] != delivery[1]:
            raise ValueError("legacy continuation has a different first draw")
        pending = dict(
            question,
            student=key,
            role="student",
            actual_topic=task.verifier_spec["topic"],
            initial=first,
        )
        for route in _ROUTES:
            payload = _routed(pending, route)
            if any(
                digest([kind, payload]) == delivery[0] for kind in ("blind", "rescue")
            ):
                return digest(_routed(question, route)), route
        raise ValueError("changed legacy continuation")

    def _adopt_legacy_question(self, db, question):
        """Commit the first pending pre-receipt route, under the ticket lock.

        A registry change between two interrupted planner attempts could
        leave multiple files. Probe only content-addressed paths for this
        exact dispatch and plan. Use the original Work.take order, including
        its filename tie-break on filesystems with coarse timestamps.
        """
        directory = self.path.parent.parent / "work/question"
        entries = []
        for route in _ROUTES:
            checksum = digest(_routed(question, route))
            path = directory / (checksum + ".json")
            try:
                with path.open("rb") as source:
                    value = json.load(source)
                    modified = os.fstat(source.fileno()).st_mtime_ns
            except FileNotFoundError:
                continue
            if digest(value) != checksum:
                raise ValueError("legacy question checksum mismatch")
            entries.append((modified, path, route))
        if not entries:
            return None
        entries.sort()
        _, original, specialist = entries[0]
        # Never discard a competing route until the original file and
        # election both survive a restart. A worker which already holds an
        # open descriptor still has to check this receipt before any draw.
        atomic.sync_directory(directory)
        with db:
            db.execute(
                "INSERT INTO questions VALUES (?,?,?,1)",
                (self.ticket, original.stem, specialist),
            )
        if len(entries) > 1:
            for _, duplicate, _ in entries[1:]:
                duplicate.unlink(missing_ok=True)
            atomic.sync_directory(directory)
        return original.stem, specialist, 1

    def _publish_question(self, db, question, put=None):
        """Reconcile the actual queue with a reserved route under its ticket lock."""
        path = self.path.parent.parent / "work/question" / (digest(question) + ".json")
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            if put is None:
                # A student replacing its own locked stale entry already owns
                # a queue slot. Do not deadlock on a full queue of duplicates.
                atomic.write(path, question, replace=False)
            elif not put("question", question):
                raise BlockingIOError("question queue full")
        else:
            # A retry can see the rename even when the prior directory sync
            # failed. Preserve any worker's locked inode and repeat the barrier.
            try:
                valid = digest(json.loads(raw)) == path.stem
            except ValueError:
                valid = False
            if not valid:
                # Work.take quarantines corrupt entries. Keep the plan alive.
                raise OSError("invalid pending question")
            atomic.sync_directory(path.parent)
        with db:
            db.execute("UPDATE questions SET queued=1 WHERE ticket=?", (self.ticket,))
        return True

    def handoff(self, question, put):
        """Commit the original routing choice before publishing queue work.

        The plan reply is already stored in draws. Only the historical
        teacher switch depends on mutable registry data between attempts.
        """
        with self._exclusive("question"), closing(self._connect()) as db, db:
            saved = self._question_receipt(db, question)
            if saved is None:
                with db:
                    db.execute(
                        "INSERT INTO questions VALUES (?,?,?,0)",
                        (
                            self.ticket,
                            digest(question),
                            question.get("blind_specialist"),
                        ),
                    )
            else:
                checksum, specialist, queued = saved
                question = _routed(question, specialist)
                if digest(question) != checksum:
                    raise ValueError("question changed on redelivery")
                if queued == _CONSUMED:
                    return True
            return self._publish_question(db, question, put)

    def finish(self):
        with closing(self._connect()) as db, db:
            db.execute(
                "DELETE FROM active WHERE job=? AND ticket=?", (self.job, self.ticket)
            )

    def report(self, stats):
        if not self._queued_question and "independent_draws" not in stats:
            return
        # The student audit is durable. Serialize completion with the planner
        # before unlinking the queue entry so a concurrent replay cannot see
        # both a missing question and an uncommitted acknowledgment.
        guard = self._exclusive("question") if self._queued_question else nullcontext()
        with guard, closing(self._connect()) as db, db:
            if "independent_draws" in stats:
                recovered = bool(stats.get("independent_recovered"))
                teacher = recovered and not stats["independent_student_recovered"]
                db.execute(
                    "INSERT OR IGNORE INTO outcomes VALUES (?,?,?)",
                    (self.ticket, recovered, teacher),
                )
            if self._queued_question:
                db.execute(
                    "UPDATE questions SET queued=? WHERE ticket=?",
                    (_CONSUMED, self.ticket),
                )

    def dispatch(self, kind, payload, put):
        """Keep inline/queued ownership fixed across a mid-question restart."""
        request = digest([kind, payload])
        with self._exclusive("delivery"), closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT request,queued FROM delivery WHERE ticket=?", (self.ticket,)
            ).fetchone()
            if row is not None:
                if row[0] != request:
                    raise ValueError("changed independent continuation")
                if row[1] is not None:
                    return bool(row[1])
            else:
                with db:
                    db.execute(
                        "INSERT INTO delivery VALUES (?,?,?,NULL)",
                        (self.ticket, request, payload["initial"]["completion_hash"]),
                    )
            queued = put(kind, payload)
            db.execute(
                "UPDATE delivery SET queued=? WHERE ticket=? AND queued IS NULL",
                (queued, self.ticket),
            )
            return bool(
                db.execute(
                    "SELECT queued FROM delivery WHERE ticket=?", (self.ticket,)
                ).fetchone()[0]
            )

    def draw(self, role, query, topic, produce):
        task, seed, extra = query
        validate_unassisted(task, extra, training=True)
        if set(task.verifier_spec) != {"draw", "style"}:
            raise ValueError("training inference requires a blinded question")
        question = native_io.question(task, native_io.policy_hash(self.cfg, task.kind))
        identity = (self.ticket, role, seed)
        prompt = {
            "question_id": question.question_id,
            "config": question.inference_config_hash,
            "prompt": task.prompt,
            "images": list(task.image_refs),
            "topic": topic,
            "role": role,
            "seed": seed,
        }
        with self._exclusive("draw", role, seed), closing(self._connect()) as db:
            row = db.execute(
                "SELECT checksum,body FROM draws WHERE ticket=? AND role=? AND seed=?",
                identity,
            ).fetchone()
            if row is None:
                # No write transaction is open while the model is serving.
                key, reply, routing = produce()
                record = {
                    "ticket": self.ticket,
                    "request": prompt,
                    "checkpoint": key,
                    "reply": reply,
                    "routing": routing,
                }
                with db:
                    db.execute(
                        "INSERT INTO draws VALUES (?,?,?,?,?)",
                        (
                            *identity,
                            digest(record),
                            zlib.compress(dumps(record).encode()),
                        ),
                    )
            else:
                record = _decode(self.ticket, row)
                if record["request"] != prompt:
                    raise ValueError("training question changed on replay")
                key, reply, routing = (
                    record["checkpoint"],
                    record["reply"],
                    record["routing"],
                )
        validate_key(key)
        if "question_id" in reply:
            native_io.verify(question, key, seed, reply)
        return key, reply, routing
