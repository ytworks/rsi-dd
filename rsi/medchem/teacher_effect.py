"""Join the actual roles and costs of completed train draws for online scheduling.

One question contributes one first-draw score even when several workers solve
it, or a crash replays the same request. The immutable training ledger holds
the consumed watermark. No side effects in this module.
"""

from __future__ import annotations

import fcntl
import json
import logging
import time
from collections import Counter, defaultdict
from statistics import mean

from .common import digest

_VERSION = "paired-training-observations-v1"


def estimate_recovery_gain(question, assistance=()):
    """Return one training observation from disjoint worker events."""
    first = question["stats"]
    topic = question["actual"]
    assist = {r["op"]: r for r in assistance}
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
    events = [question, *assist.values()]
    routes = Counter()
    for event in events:
        for call in event["calls"]:
            routes[(call["role"], call["key"])] += call.get("calls", 1)
    return {
        "source": question["source"],
        "topic": topic,
        "first_primary": first["credit"],
        "recovered": int(helped or bool(first.get("recovered"))),
        "teacher_attempted": int(bool(paired or rescue)),
        "teacher_recovered": int(helped and not independently_solved),
        "blind_attempted": int(bool(paired)),
        "blind_recovered": int(bool(paired.get("blind_recovered"))),
        "paired_gain": paired.get("blind_primary_gain"),
        "tokens": sum(r["stats"].get("tokens", 0) for r in events),
        "calls": sum(r["stats"].get("calls", 0) for r in events),
        "routing": routes,
        "time": max(r["time"] for r in events),
    }


def _aggregate(rows):
    gain = [r["paired_gain"] for r in rows if r["paired_gain"] is not None]
    routes = Counter()
    for row in rows:
        routes.update(row["routing"])
    return {
        "n": len(rows),
        "sources": sorted({r["source"] for r in rows}),
        "first_primary": mean(r["first_primary"] for r in rows),
        "paired_gain": mean(gain) if gain else None,
        "routing": [
            {"role": role, "key": key, "requests": count}
            for (role, key), count in sorted(routes.items())
        ],
        **{
            k: sum(r[k] for r in rows)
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


def observations_since(root, history, generation):
    """Replay recent complete pairs once. Keep the previous generation for late jobs.

    Unlike last.json, the attempt logs retain all workers' observations. Only
    completed pairs move the watermark. A single bounded history row per update
    prevents busy replicas from pushing the other topics out of the window.
    """
    markers = [
        r["block"]
        for r in history
        if isinstance(r.get("block"), dict) and r["block"].get("version") == _VERSION
    ]
    watermark = max((row["through"] for row in markers), default=-1)
    # The producer stamps an event under its append lock. Exclude events
    # written after the start of this pass, so later workers cannot leapfrog
    # an earlier replica whose log has already been read.
    cutoff = time.time()
    recent = defaultdict(dict)
    for gen in range(max(1, generation - 1), generation + 1):
        for path in sorted(root.glob(f"[0-4]/attempts-{gen:09}.jsonl")):
            try:
                with path.open(encoding="utf8") as src:
                    # Read a complete file prefix. If another process is
                    # committing, leave the marker unchanged until next update.
                    fcntl.flock(src, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    lines = src.readlines()
                for line in lines:
                    try:
                        event = json.loads(line)
                        op = event["op"]
                        if op not in (
                            "question",
                            "blind",
                            "rescue",
                            "review",
                            "plan",
                        ):
                            continue
                        key = (gen, event["source"], event["seed"])
                        if not isinstance(event["stats"], dict) or not isinstance(
                            event["calls"], list
                        ):
                            raise TypeError("invalid draw")
                        if event["time"] > cutoff:
                            continue
                        if (
                            op not in recent[key]
                            or event["time"] < recent[key][op]["time"]
                        ):
                            recent[key][op] = event
                    except (KeyError, TypeError, ValueError):
                        continue  # The tail can still be in flight.
            except OSError as exc:
                if isinstance(exc, BlockingIOError):
                    return []
                logging.getLogger(__name__).warning(
                    "train observations unavailable: %s", type(exc).__name__
                )
                return []
    draws = []
    for key, events in recent.items():
        student = events.pop("question", None)
        if not student:
            continue
        try:
            mark = digest(key)
            row = estimate_recovery_gain(student, events.values())
            if row and row["time"] > watermark:
                draws.append((row["time"], mark, row))
        except (KeyError, TypeError, ValueError):
            continue
    if not draws:
        return []
    draws.sort()
    topics = defaultdict(list)
    for _, _, row in draws:
        topics[row["topic"]].append(row)
    return [
        {
            "block": {
                "version": _VERSION,
                "from": draws[0][0],
                "through": draws[-1][0],
                "draws_hash": digest([mark for _, mark, _ in draws]),
            },
            "by_topic": {k: _aggregate(v) for k, v in topics.items()},
        }
    ]
