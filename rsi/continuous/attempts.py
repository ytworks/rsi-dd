"""Recover complete worker events after a torn JSONL prefix without editing logs.

Bind native events to the dispatch journal. For the older unticketed writer,
require a unique matching student/continuation pair in the same generation.
Only the original audit event (never the underlying draw) reaches the caller.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import zlib
from contextlib import closing

from .experiments import fingerprint


def observation_ticket(event, generation):
    """Map only explicitly adopted pre-journal continuations to the old draw."""
    if "legacy_attempt_id" not in event:
        return event.get("dispatch_id")
    identity = [generation, event["source"], event["seed"], event["op"]]
    if (
        event["op"] not in ("blind", "rescue")
        or not event.get("dispatch_id")
        or not event.get("first_hash")
        or fingerprint(identity) != event["legacy_attempt_id"]
        or not _consistent(event, generation)
    ):
        raise ValueError("invalid legacy continuation identity")
    return None


def _consistent(event, generation):
    op, stats, calls = event["op"], event["stats"], event["calls"]
    identity = [generation, event["source"], event["seed"], op]
    if "dispatch_id" in event:
        identity.append(event["dispatch_id"])
    if "legacy_attempt_id" in event:
        identity.append(event["legacy_attempt_id"])
    return (
        op in ("question", "blind", "rescue", "plan")
        and event["attempt_id"] == fingerprint(identity)
        and isinstance(stats, dict)
        and isinstance(calls, list)
        and bool(calls)
        and len({(c["role"], c["seed"]) for c in calls}) == len(calls)
        and all(
            type(c[k]) is int and c[k] >= 0 for c in calls for k in ("tokens", "calls")
        )
        and all(sum(c[k] for c in calls) == stats[k] for k in ("tokens", "calls"))
        and math.isfinite(event["time"])
        and (op == "plan" or bool(event["actual"]))
    )


def _original_draw(db, event):
    """One-call plans and one-draw budgets have no delivery to cross-check."""
    ticket = event["dispatch_id"]
    call = event["calls"][0]
    checksum, packed = db.execute(
        "SELECT checksum,body FROM draws WHERE ticket=? AND role=? AND seed=?",
        (ticket, call["role"], call["seed"]),
    ).fetchone()
    try:
        record = json.loads(zlib.decompress(packed))
    except zlib.error:
        return False
    if record["ticket"] != ticket or fingerprint(record) != checksum:
        return False
    request, reply = record["request"], record["reply"]
    if (
        request["role"] != call["role"]
        or request["seed"] != call["seed"]
        or record["checkpoint"] != call["key"]
        or reply["tokens"] != call["tokens"]
        or reply.get("calls", 1) != call["calls"]
    ):
        return False
    if event["op"] == "plan":
        return True
    # Same frozen native-io-v4 receipt as the original writer, including
    # callbacks which returned IDs without a precomputed completion hash.
    response_hash = fingerprint(
        [
            "native-io-v4",
            request["question_id"],
            record["checkpoint"],
            request["seed"],
            reply.get("reasoning", ""),
            reply["answer"],
            reply.get("ids"),
            reply.get("finish_reason", "stop"),
        ]
    )
    return record["checkpoint"] == event["student"] and event[
        "first_hash"
    ] == fingerprint(
        [response_hash, reply.get("tool_calls", []), reply.get("truncated", False)]
    )


def _witnessed(root, generation, event):
    ticket, op, stats = event["dispatch_id"], event["op"], event["stats"]
    path = root / "rollouts" / f"{generation:09d}.sqlite"
    if not isinstance(ticket, str) or not ticket or not path.is_file():
        return False
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        draws = set(db.execute("SELECT role,seed FROM draws WHERE ticket=?", (ticket,)))
        calls = [(c["role"], c["seed"]) for c in event["calls"]]
        if not draws.issuperset(calls):
            return False
        if op == "plan":
            # This precedes the first student answer and may have no actual
            # solver topic yet. It contributes curriculum cost only.
            return (
                calls == [("curriculum", event["seed"])]
                and event["first_hash"] is None
                and stats["planned"] == 1
                and _original_draw(db, event)
            )
        delivery = db.execute(
            "SELECT first_hash,queued,request FROM delivery WHERE ticket=?", (ticket,)
        ).fetchone()
        if delivery and (not delivery[0] or delivery[0] != event["first_hash"]):
            return False
        if "legacy_attempt_id" in event and (
            not delivery or delivery[2] != event["legacy_attempt_id"]
        ):
            return False
        if op == "question":
            if calls[0][0] != "student" or not 0 <= stats["credit"] <= 1:
                return False
            requested = bool(
                stats.get("blind_requested") or stats.get("teacher_requested")
            )
            if delivery is None:
                if (
                    requested
                    or len(calls) != 1
                    or stats["independent_draws"] != 1
                    or stats["first_correct"] != 1 - stats["all_failed"]
                    or stats.get("independent_recovered")
                    or not _original_draw(db, event)
                ):
                    return False
            elif requested != delivery[1]:
                return False
            elif requested:
                return True  # Paired later by first_hash and dispatch_id.
        elif not delivery or not delivery[1]:
            return False
        outcome = db.execute(
            "SELECT recovered,teacher FROM outcomes WHERE ticket=?", (ticket,)
        ).fetchone()
        recovered = (
            stats.get("independent_recovered", 0)
            if delivery is None
            else stats["independent_recovered"]
        )
        return outcome == (
            recovered,
            recovered and not stats["independent_student_recovered"],
        )


def _legacy_signature(event, generation):
    """Verify the pre-journal writer's two disjoint halves of one draw budget."""
    op, calls, stats = event["op"], event["calls"], event["stats"]
    if (
        observation_ticket(event, generation) is not None
        or (
            "legacy_attempt_id" not in event
            and ("dispatch_id" in event or "first_hash" in event)
        )
        or op not in ("question", "blind", "rescue")
        or not _consistent(event, generation)
        or not event["student"]
    ):
        return None
    # Historical derive_seed(seed, "draw", 0) and blind.draw_seed prefix.
    parts = (event["seed"], "draw", 0)
    base = int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF
    first = calls[0]
    topic = first["topic"]
    if (
        op == "question"
        and event["family"] == "ranking"
        and stats.get("teacher_requested")
    ):
        topic = "visible_" + topic
    if event["actual"] != topic:
        return None
    if op == "question":
        if (
            len(calls) != 1
            or first["role"] != "student"
            or first["key"] != event["student"]
            or first["seed"] != base
            or not 0 <= stats["credit"] <= 1
            or bool(stats.get("blind_requested"))
            == bool(stats.get("teacher_requested"))
        ):
            return None
        kind = "blind" if stats.get("blind_requested") else "rescue"
        passed = stats["first_correct"]
    else:
        kind = op
        passed = 1 - stats["all_failed"] - stats["independent_recovered"]
        if (
            len(calls) + 1 != stats["independent_draws"]
            or first["role"] not in ("specialist", "historical")
            or passed not in (0, 1)
            or stats["independent_recovered"] not in (0, 1)
            or stats["independent_student_recovered"] not in (0, 1)
            or stats["all_failed"] not in (0, 1)
            or stats["independent_student_recovered"] > stats["independent_recovered"]
            or (op == "blind" and stats["blind_student_passed"] != passed)
            or not stats.get(
                "blind_attempted" if op == "blind" else "teacher_attempted"
            )
        ):
            return None
        later_teacher = (
            "specialist"
            if op == "blind" or first["role"] == "historical"
            else "teaching"
        )
        for i, c in enumerate(calls, 1):
            if (
                c["seed"] != base ^ ((i % 2) << 30) ^ (i // 2)
                or (i > 1 and c["role"] != (later_teacher if i % 2 else "student"))
                or c["task_id"] != first["task_id"]
                or c["topic"] != first["topic"]
            ):
                return None
    return fingerprint(
        [
            kind,
            event["student"],
            event["source"],
            event["seed"],
            first["task_id"],
            first["topic"],
            event["family"],
            event["issued"],
            event["unit_id"],
            event["endpoint"],
            passed,
        ]
    )


def legacy_proof(event, generation):
    """Compact evidence for a pre-journal half, safe to retain across commits."""
    try:
        signature = _legacy_signature(event, generation)
        if signature:
            # Keep the original fingerprint for previous pending receipts.
            # Wall timing varies on a retry and the pre-journal worker used
            # a different eligibility test for reasoning_published. Neither
            # changes the calls, token costs or actual draw outcomes.
            stats = dict(event["stats"])
            stats.pop("reasoning_published", None)
            calls = [
                {
                    k: v
                    for k, v in call.items()
                    if k not in ("accepted", "wait", "inference")
                }
                for call in event["calls"]
            ]
            return [
                signature,
                fingerprint([event["stats"], event["calls"]]),
                fingerprint([stats, calls]),
            ]
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        pass
    return None


def _suffix(line):
    start = line.rfind(_MARKER, 1)
    if start < 0 or not line.endswith(b"\n"):
        raise ValueError("missing complete suffix")
    suffix = line[start:]
    event = json.loads(suffix)
    canonical = (
        json.dumps(
            event, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
        + b"\n"
    )
    if suffix != canonical:
        raise ValueError("invalid attempt suffix")
    return event


_MARKER = b'{"actual":'


def _legacy_pairs(root, generation):
    """Index only affected pre-journal generations, once per scan.

    Old workers had no ticket. Never choose between conflicting retries of
    the same source and seed. Both halves must agree on the actual task,
    student, issuance, draw order and first outcome.
    """
    pairs = {}
    adopted = set()
    for path in root.glob(f"[0-4]/attempts-{generation:09d}.jsonl"):
        with path.open("rb") as src:
            for line in src:
                if not line.endswith(b"\n"):
                    continue
                try:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        event = _suffix(line)
                    if observation_ticket(event, generation) is not None or event[
                        "op"
                    ] not in (
                        "question",
                        "blind",
                        "rescue",
                    ):
                        continue
                    key = (event["source"], event["seed"])
                    if "legacy_attempt_id" in event:
                        adopted.add(key)
                    signatures = pairs.setdefault(key, {})
                    # Matching task identities alone cannot disambiguate a
                    # retry that produced a different recovery or cost.
                    proof = legacy_proof(event, generation)
                    signatures.setdefault(event["op"], set()).add(
                        (proof[0], proof[-1]) if proof else (None, None)
                    )
                except (KeyError, TypeError, IndexError, ValueError, OverflowError):
                    continue
    matched = {
        key: next(iter(parts["question"]))[0]
        for key, parts in pairs.items()
        if len(parts) == 2
        and "question" in parts
        and all(len(rows) == 1 for rows in parts.values())
        and len({sig for rows in parts.values() for sig, _ in rows}) == 1
    }
    return matched, adopted


def _pair_index(root, generation, cache):
    if generation not in cache:
        cache[generation] = _legacy_pairs(root, generation)
    return cache[generation]


def unconfirmed_handoff(event, root, generation, cache):
    """Do not let replica order choose a winner for the generation report."""
    if "attempt_id" not in event or event["op"] not in ("question", "blind", "rescue"):
        return False
    matched, adopted = _pair_index(root, generation, cache)
    key = (event["source"], event["seed"])
    return key in adopted and key not in matched


def read_attempt(
    line, root, generation, *, previously_read=False, legacy=None, stage_legacy=False
):
    """Return (event, fused). Only the transactional pair join may stage halves.

    One migration pass also needs complete pre-journal counterparts behind
    old offsets. Older pending receipts lacked the proof to bind those rows.
    """
    reindex = (
        previously_read
        and stage_legacy
        and b'"attempt_id":' in line
        and b'"dispatch_id":' not in line
    )
    if previously_read and not reindex and line.find(_MARKER, 1) == -1:
        return None, False
    try:
        event = json.loads(line)
    except ValueError:
        event = _suffix(line)
        if not _consistent(event, generation):
            raise ValueError("invalid attempt suffix") from None
        if "dispatch_id" not in event:
            proof = legacy_proof(event, generation)
            if not proof:
                raise ValueError("invalid legacy attempt suffix") from None
            if stage_legacy:
                # This is not permission to score. Its peer may arrive in a
                # later transaction or even after this log has been archived.
                return event, True
            if legacy is None:
                legacy = {}
            matched, _ = _pair_index(root, generation, legacy)
            if matched.get((event["source"], event["seed"])) != proof[0]:
                raise ValueError("unpaired legacy attempt suffix") from None
            return event, True
        try:
            if not _witnessed(root, generation, event):
                raise ValueError("unverified attempt suffix") from None
        except sqlite3.Error as exc:
            if getattr(exc, "sqlite_errorcode", None) in (
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            ):
                raise OSError("attempt journal unavailable") from exc
            raise ValueError("missing attempt evidence") from exc
        return event, True
    if reindex and legacy_proof(event, generation):
        return event, False
    return (None if previously_read else event), False
