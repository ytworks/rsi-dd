"""Join the actual roles and costs of completed train draws for online scheduling.

One question contributes one first-draw score even when several workers solve
it, or a crash replays the same request. The immutable training ledger holds
worker offsets and per-draw event receipts. No side effects in this module.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import math
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from statistics import mean

from rsi.continuous.attempts import legacy_proof, observation_ticket, read_attempt

from .common import digest, read

_VERSION = "paired-training-observations-v2"
_BOUNDARY_VERSION = 3
_WAITING = "legacy-scan-waiting"


def estimate_recovery_gain(question, assistance=()):
    """Return one training observation from disjoint worker events."""
    assistance = tuple(assistance)
    halves = [question, *(e for e in assistance if e["op"] in ("blind", "rescue"))]
    # A single well-formed suffix is not evidence of a completed draw.
    # Require one unique continuation agreeing on the original issuance,
    # student, task, draw sequence and first outcome before any credit.
    if any(e.get("conflict") for e in halves):
        return None
    if any(e.get("fused_legacy") or e.get("legacy_handoff") for e in halves) and (
        len(halves) != 2
        or any(not e.get("proof") for e in halves)
        or halves[0]["proof"][0] != halves[1]["proof"][0]
    ):
        return None
    first = question["stats"]
    topic = question["actual"]
    # The same seed may be issued again from a different student. Never
    # attribute a stale completion to that second independent experiment.
    assist = {
        r["op"]: r
        for r in assistance
        if r.get("dispatch_id") == question.get("dispatch_id")
        and (
            r["op"] in ("plan", "historical")
            or r.get("first_hash") == question.get("first_hash")
            and (
                not r.get("student")
                or not question.get("student")
                or r["student"] == question["student"]
            )
        )
    }
    required = (
        "blind"
        if first.get("blind_requested")
        else "rescue"
        if first.get("teacher_requested")
        else "review"
        if first.get("review_requested")
        else None
    )
    if required and required not in assist:
        return None
    paired = assist.get("blind", {}).get("stats", {})
    rescue = assist.get("rescue", {}).get("stats", {})
    helped = bool(paired.get("blind_recovered") or rescue.get("recovered"))
    independently_solved = bool(first.get("recovered") or first.get("first_correct"))
    recovered = helped or bool(first.get("recovered"))
    teacher_only = helped and not independently_solved
    # When the assist queue is full, all draws are in the question event.
    full = paired or rescue or first
    if "independent_recovered" in full:
        recovered = bool(full["independent_recovered"])
        teacher_only = recovered and not full.get("independent_student_recovered")
        if full.get("blind_attempted"):
            paired = full
        elif full.get("teacher_attempted"):
            rescue = full
    events = [question, *assist.values()]
    return {
        "source": question["source"],
        "topic": topic,
        "first_primary": first["credit"],
        "recovered": int(recovered),
        "teacher_attempted": int(bool(paired or rescue)),
        "teacher_recovered": int(teacher_only),
        "blind_attempted": int(bool(paired)),
        "blind_recovered": int(bool(paired.get("blind_recovered"))),
        "paired_gain": paired.get("blind_primary_gain"),
        **_cost(events),
    }


def _cost(events):
    routes = Counter()
    for event in events:
        for call in event["calls"]:
            routes[(call["role"], call["key"])] += call.get("calls", 1)
    return {
        "tokens": sum(r["stats"].get("tokens", 0) for r in events),
        "calls": sum(r["stats"].get("calls", 0) for r in events),
        "routing": routes,
        "time": max(r["time"] for r in events),
    }


def _aggregate(rows):
    scored = [r for r in rows if "first_primary" in r]
    gain = [r["paired_gain"] for r in scored if r["paired_gain"] is not None]
    routes = Counter()
    for row in rows:
        routes.update(row["routing"])
    return {
        "n": len(scored),
        "late_tokens": sum(r["tokens"] for r in rows if "first_primary" not in r),
        "sources": sorted({r["source"] for r in scored}),
        "first_primary": mean(r["first_primary"] for r in scored) if scored else None,
        "paired_gain": mean(gain) if gain else None,
        "routing": [
            {"role": role, "key": key, "requests": count}
            for (role, key), count in sorted(routes.items())
        ],
        **{
            k: sum(r.get(k, 0) for r in rows)
            for k in (
                "recovered",
                "teacher_attempted",
                "teacher_recovered",
                "blind_attempted",
                "blind_recovered",
                "tokens",
                "calls",
            )
        },
    }


_OPS = {"question", "plan", "review", "rescue", "blind", "historical"}


def _remember(events, event, *, committed=False):
    """Keep one operation, without erasing evidence of conflicting retries."""
    op = event["op"]
    previous = events.get(op)
    if previous is None:
        events[op] = event
        return
    # A v2 pending receipt had no proof fields. A retry on a different
    # worker can have an earlier clock. Keep the committed timestamp and
    # compare all other original fields, preserving any observed conflict.
    if "proof" not in previous and "proof" in event:
        enriched = dict(event, time=previous["time"])
        original = {
            k: v
            for k, v in enriched.items()
            if k not in ("proof", "fused_legacy", "legacy_handoff", "conflict")
        }
        if previous == original:
            events[op] = enriched
            return
    selected = event if not committed and event["time"] < previous["time"] else previous
    if "proof" in previous or "proof" in event:
        selected = dict(selected)
        left, right = previous.get("proof"), event.get("proof")
        same = left == right or (
            left
            and right
            and left[0] == right[0]
            and (left[1] == right[1] or left[-1] == right[-1])
        )
        if not same or previous.get("conflict") or event.get("conflict"):
            selected["conflict"] = True
        elif left and right:
            # If the replacement worker's log sorts before the old one,
            # keep the original evidence for a v3 pending receipt. It
            # includes the original clock timings in its fingerprint.
            if previous.get("legacy_handoff") and not event.get("legacy_handoff"):
                if not committed:
                    selected = dict(event)
                selected["proof"] = right
            else:
                selected["proof"] = max((left, right), key=len)
        if previous.get("fused_legacy") or event.get("fused_legacy"):
            selected["fused_legacy"] = True
        if previous.get("legacy_handoff") or event.get("legacy_handoff"):
            selected["legacy_handoff"] = True
    events[op] = selected


def _stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _verified_prefix(src, cursor, offset, stat):
    """Keep a changed log's offset only when all consumed bytes still match.

    An in-place restore can look like an append even at a newline. Stream the
    prefix under the same lock as the new records, reusing the hash state to
    extend the receipt without parsing the old JSON again.
    """
    if (
        not cursor
        or cursor[:3] != [offset, stat.st_dev, stat.st_ino]
        or offset > stat.st_size
    ):
        return None
    checksum = hashlib.sha256()
    remaining = offset
    while remaining:
        chunk = src.read(min(remaining, 1 << 20))
        if not chunk:
            return None
        checksum.update(chunk)
        remaining -= len(chunk)
    return checksum if checksum.hexdigest() == cursor[-1] else None


def _read_events(root, generation, lookup, delta, *, migrating):
    """Read complete lines only, including files appended after a generation ended."""
    draws = defaultdict(dict)
    snapshots = defaultdict(dict)
    waiting = lookup(_WAITING) or {}
    for path in sorted(root.glob("[0-4]/attempts-*.jsonl")):
        number = path.stem.removeprefix("attempts-")
        if not number.isdecimal() or not 1 <= int(number) <= generation:
            continue
        gen = int(number)
        name = str(path.relative_to(root))
        file_key = "file:" + name
        offset = lookup(file_key) or 0
        # v1 offsets had no prefix witness. Replay them once under the
        # existing per-dispatch deduplication rules.
        cursor_key = "cursor-v2:" + file_key
        cursor = lookup(cursor_key) if offset else None
        # Once an excluded peer becomes readable, reconcile it in full. An
        # in-place restore during contention can look just like an append.
        uncertain = offset and name in waiting.get(str(gen), {}).get("files", ())
        checked_key = "boundary-v1:" + file_key
        # v2 discarded valid fused halves whose counterpart had not landed.
        # Recover their proofs once, even behind a committed v2 cursor.
        unindexed = lookup(checked_key) != _BOUNDARY_VERSION
        revisit = offset and unindexed
        stat = path.stat()
        unchanged = cursor and cursor[:-1] == [offset, *_stamp(stat)]
        if not revisit and not uncertain and (unchanged or stat.st_size == offset == 0):
            # Nothing to parse. This is *not* evidence of an idle writer:
            # legacy joins check all peers together before accepting the scan.
            snapshots[gen][name] = _stamp(stat)
            continue
        with path.open("rb") as src:
            try:
                fcntl.flock(src, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                if migrating:
                    # Do not commit a partial v1 index. Only observation import
                    # is deferred, never the optimizer update.
                    raise
                snapshots[gen][name] = None
                continue
            stat = os.fstat(src.fileno())
            snapshots[gen][name] = _stamp(stat)
            prefix = None if uncertain else _verified_prefix(src, cursor, offset, stat)
            if offset and prefix is None:
                offset = 0
                delta[file_key] = 0
            if unindexed:
                # Old observers advanced past malformed lines. A one-time
                # scan stages suffixes and pre-journal proofs, under the same
                # transaction as their per-dispatch receipts and file offsets.
                delta[checked_key] = _BOUNDARY_VERSION
            if prefix is None or revisit:
                src.seek(0)
                prefix = hashlib.sha256()
            while (line := src.readline()).endswith(b"\n"):
                prefix.update(line)
                delta[file_key] = src.tell()
                try:
                    e, fused = read_attempt(
                        line,
                        root,
                        gen,
                        previously_read=src.tell() <= offset,
                        stage_legacy=True,
                    )
                    if e is None:
                        continue
                    op = e["op"]
                    if op not in _OPS or not math.isfinite(e["time"]):
                        continue
                    if not isinstance(e["stats"], dict) or not isinstance(
                        e["calls"], list
                    ):
                        continue
                    identity = [gen, e["source"], e["seed"]]
                    ticket = observation_ticket(e, gen)
                    if ticket:
                        identity.append(ticket)
                    mark = digest(identity)
                    # Retain only sufficient statistics while awaiting a pair.
                    event = {
                        "gen": gen,
                        "op": op,
                        "source": e["source"],
                        "actual": e.get("actual"),
                        "dispatch_id": ticket,
                        "first_hash": e.get("first_hash") if ticket else None,
                        "student": e.get("student"),
                        "time": e["time"],
                        "stats": e["stats"],
                        "calls": [
                            {
                                "role": c["role"],
                                "key": c["key"],
                                "calls": c.get("calls", 1),
                            }
                            for c in e["calls"]
                        ],
                    }
                    if op == "question" and (
                        not event["actual"] or "credit" not in event["stats"]
                    ):
                        continue
                    if ticket is None and op in ("question", "blind", "rescue"):
                        event["proof"] = legacy_proof(e, gen)
                        if "legacy_attempt_id" in e:
                            event["legacy_handoff"] = True
                        if fused:
                            event["fused_legacy"] = True
                    _remember(draws[mark], event)
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
            if file_key in delta or offset:
                # Bind the offset to the locked descriptor in the very same
                # ledger transaction, even before a legacy pair arrives.
                # Busy files retain both parts of their previous cursor.
                delta[cursor_key] = [
                    delta.get(file_key, offset),
                    *snapshots[gen][name],
                    prefix.hexdigest(),
                ]
    return draws, snapshots


def _outstanding_draws(root):
    """Old workers remove the queued job only *after* flushing the attempt.

    A crash between those steps leaves a retry that can still be claimed,
    even before the next worker opens a log. Follow the handoff order
    (including migration from rescue to blind). Retain only draw identities.
    """
    outstanding = set()
    for kind in ("question", "rescue", "blind"):
        for path in (root / "work" / kind).glob("*.json"):
            try:
                job = read(path)
                if (
                    isinstance(job, dict)
                    and not job.get("dispatch_id")
                    and digest(job) == path.stem
                ):
                    outstanding.add(digest([job["gen"], job["source"], job["seed"]]))
            except (FileNotFoundError, KeyError, ValueError):
                # Already acknowledged/moved, or invalid under Work.take().
                continue
    return outstanding


def _unverified_logs(root, gen, scanned, previous):
    """Validate one generation at a common instant, including peers at EOF.

    A writer opens the log, takes LOCK_EX and only then serializes the row.
    Neither zero length nor a matching cursor proves the writer has finished.
    Keep the shared locks together just for validation, outside log parsing
    and training. A later append belongs to the next snapshot.
    """
    names = {f"{replica}/attempts-{gen:09d}.jsonl" for replica in range(5)}
    names.update(scanned)
    # Losing an unread file does not resolve the outstanding observation.
    missing = set(previous) - scanned.keys()
    with ExitStack() as locks:
        locked = {}
        for name in sorted(names):
            try:
                src = locks.enter_context((root / name).open("rb"))
            except FileNotFoundError:
                if name in scanned:
                    missing.add(name)
                continue
            try:
                fcntl.flock(src, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                missing.add(name)
                continue
            locked[name] = _stamp(os.fstat(src.fileno()))
            if locked[name] != scanned.get(name):
                missing.add(name)
        # A lock protects an inode, not its directory entry. Check the names
        # again for replacements and files created while locking later peers.
        for name in names:
            try:
                current = _stamp((root / name).stat())
            except FileNotFoundError:
                current = None
            if current != locked.get(name):
                missing.add(name)
    return missing


def _defer_incomplete_scans(
    root, incoming, snapshots, lookup, delta, *, migrating, legacy_writers_stopped
):
    """A pre-journal draw has no ticket. Any peer can hold a conflicting retry.

    Keep partial observations with their file cursors, and wake them even if
    the last file to unlock contains no matching event. Never wait on writers
    or postpone unrelated ticketed work. No raw answers are indexed here.
    """
    prior = lookup(_WAITING) or {}
    groups = defaultdict(set)
    for mark, events in incoming.items():
        event = next(iter(events.values()))
        if event["dispatch_id"] is None:
            groups[event["gen"]].add(mark)
    for gen, pending in prior.items():
        groups[int(gen)].update(pending["marks"])
    # An old producer could replace a *claimed* job. The first consumer
    # then unlinked the second one's path before its log was even open.
    # No sequence of stable file scans proves those consumers have exited.
    # Only the host can fence a live queue. Bare log archives have no queue.
    if groups and legacy_writers_stopped is None:
        legacy_writers_stopped = not (root / "work").exists()
    # Current jobs cannot replace one another. Check work before logs so
    # an acknowledgement racing the scan must be followed by a log check.
    outstanding = _outstanding_draws(root) if groups else set()
    waiting = {}
    deferred = set()
    for gen, marks in groups.items():
        scanned = snapshots.get(gen, {})
        missing = _unverified_logs(
            root, gen, scanned, prior.get(str(gen), {}).get("files", ())
        )
        held = marks if missing or not legacy_writers_stopped else marks & outstanding
        if held:
            if migrating:
                raise BlockingIOError("legacy observation scan changed")
            waiting[str(gen)] = {"files": sorted(missing), "marks": sorted(held)}
            deferred.update(held)
        for mark in sorted(marks - held):
            incoming.setdefault(mark, {})
    if waiting != prior:
        delta[_WAITING] = waiting
    return deferred


def _legacy_receipts(blocks, incoming):
    """A v1 timestamp bounds the search but cannot prove a draw was scored.

    Match the original ordered ID digest, including its two-generation filter.
    Unmatched windows are replaced by a replay of the available logs instead
    of treating every earlier event as consumed.
    """
    verified = {}
    matched = []
    for block in blocks:
        through = block["through"]
        candidates = []
        for mark, events in incoming.items():
            student = events.get("question")
            if not student or student["time"] > through:
                continue
            assistance = [
                e
                for op, e in events.items()
                if op not in ("question", "historical") and e["time"] <= through
            ]
            row = estimate_recovery_gain(student, assistance)
            if row and block["from"] <= row["time"]:
                candidates.append(
                    (
                        row["time"],
                        mark,
                        student["gen"],
                        {"question", *(e["op"] for e in assistance)},
                    )
                )
        candidates.sort()
        # A matching window must contain the last timestamp of the block.
        latest = {
            g for t, _, gen, _ in candidates if t == through for g in (gen, gen + 1)
        }
        for generation in sorted(latest):
            active = [
                (m, ops)
                for _, m, g, ops in candidates
                if g in (generation - 1, generation)
            ]
            if digest([m for m, _ in active]) == block["draws_hash"]:
                # A late plan could already have produced a second legacy
                # block for the same student. Rebuild that whole block from
                # the still-unaccounted operations instead of keeping both.
                if any(mark in verified for mark, _ in active):
                    break
                matched.append(digest(block))
                for mark, ops in active:
                    verified.setdefault(mark, set()).update(ops)
                break
    return verified, matched


def migrated_history(history, delta):
    """Replace unproven v1 aggregates only, retaining committed exposure counts."""
    if "indexed" not in delta:
        return history
    return [
        dict(h, collection=dict(h["collection"], by_topic={}))
        if isinstance(h.get("block"), dict)
        and h["block"].get("version") == "paired-training-observations-v1"
        and digest(h["block"]) not in delta["indexed"]["matched"]
        else h
        for h in history
    ]


def observations_since(
    root, history, generation, *, ledger=None, updates=None, legacy_writers_stopped=None
):
    """Stage one receipt per dispatch and operation, with legacy seed fallback.

    The online path stores changes atomically with the optimizer step. Offline
    callers can replay the returned blocks without a mutable database. For
    a queue tree, confirm legacy writer shutdown explicitly before importing
    unticketed draws. Current ticketed work is independent of that boundary.
    """
    offline = {}
    if ledger is None:
        for h in history:
            block = h.get("block")
            if isinstance(block, dict):
                offline.update(block.get("receipts", {}))
    lookup = ledger.observation if ledger is not None else offline.get
    delta = {}
    legacy = (
        [
            h["block"]
            for h in history
            if isinstance(h.get("block"), dict)
            and h["block"].get("version") == "paired-training-observations-v1"
        ]
        if not lookup("indexed")
        else []
    )
    try:
        incoming, snapshots = _read_events(
            root, generation, lookup, delta, migrating=bool(legacy)
        )
        deferred = _defer_incomplete_scans(
            root,
            incoming,
            snapshots,
            lookup,
            delta,
            migrating=bool(legacy),
            legacy_writers_stopped=legacy_writers_stopped,
        )
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "train observations unavailable: %s", type(exc).__name__
        )
        return []
    verified, matched = _legacy_receipts(legacy, incoming)
    if legacy:
        delta["indexed"] = {"matched": matched}
    draws = []
    for mark, new in incoming.items():
        prior = lookup(mark) or {}
        events = dict(prior.get("pending", {}))
        for op, event in new.items():
            if op not in prior.get("done", ()):
                _remember(events, event, committed=True)
        if mark in deferred:
            if events and events != prior.get("pending"):
                delta[mark] = dict(prior, pending=events)
            continue
        if "done" in prior:
            # A late pre-journal suffix cannot substantiate a new cost on
            # its own. A completed pair has already accounted for both halves.
            extra = sorted(op for op, e in events.items() if not e.get("fused_legacy"))
            if not extra:
                if "pending" in prior:
                    delta[mark] = {"done": prior["done"], "topic": prior["topic"]}
                continue
            topic = prior["topic"]
            row = dict(_cost([events[op] for op in extra]), topic=topic)
            ops = sorted(set(prior["done"]) | set(extra))
        else:
            student = events.get("question")
            row = student and estimate_recovery_gain(
                student, [e for op, e in events.items() if op != "question"]
            )
            if not row:
                delta[mark] = {"pending": events}
                continue
            topic = row["topic"]
            ops = sorted(events)
            if mark in verified:
                extra = [e for op, e in events.items() if op not in verified[mark]]
                row = dict(_cost(extra), topic=topic) if extra else None
        delta[mark] = {"done": ops, "topic": topic}
        if row:
            draws.append((row["time"], mark, row))
    if updates is not None:
        updates.update(delta)
    if not draws:
        return []
    draws.sort()
    topics = defaultdict(list)
    for _, _, row in draws:
        topics[row["topic"]].append(row)
    block = {
        "version": _VERSION,
        "from": draws[0][0],
        "through": draws[-1][0],
        "draws_hash": digest([[mark, delta[mark]["done"]] for _, mark, _ in draws]),
    }
    if ledger is None:
        block["receipts"] = {**offline, **delta}
    return [{"block": block, "by_topic": {k: _aggregate(v) for k, v in topics.items()}}]
