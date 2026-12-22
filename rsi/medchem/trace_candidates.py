"""Shared native reasoning eligibility, usable on a dependency-free host.

The queue estimate uses original draw metadata. Only the trainer has the
processor and model, so token equality and distinct weights remain admission
and loss checks. Never rewrite a response to make it eligible.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    winner: dict | None = None
    loser: dict | None = None
    teacher: dict | None = None
    rollout: dict | None = None


def select(trials, teacher_key):
    """Use the largest genuine outcome gap, breaking ties in draw order."""
    if (
        not trials
        or len({(t["question_id"], t["inference_config_hash"]) for t in trials}) != 1
    ):
        return Plan()
    teacher = next(
        (
            t
            for t in trials
            if t["checkpoint"] == teacher_key
            and t["exact"]
            and t["confirmed"]
            and t["role"] == "specialist"
            and t["checkpoint"] != "M0"
        ),
        None,
    )
    rollout = next((t for t in trials if t["role"] == "student"), teacher)
    pairs = (
        (a, b)
        for a in trials
        for b in trials
        if a["credit"] > b["credit"] and a["reasoning"] != b["reasoning"]
    )
    winner, loser = max(
        pairs, key=lambda ab: ab[0]["credit"] - ab[1]["credit"], default=(None, None)
    )
    return Plan(winner, loser, teacher, rollout if teacher else None)


def channels(plan, pair_learning, kd_learning, current_key):
    return (
        bool(pair_learning and plan.winner),
        bool(
            kd_learning and plan.teacher and plan.teacher["checkpoint"] != current_key
        ),
    )


def _two_messages(ids):
    """Necessary framing independent of vocabulary and optional final stop ID."""
    if not isinstance(ids, (tuple, list)) or len(ids) < 8:
        return False
    if any(type(i) is not int or i < 0 for i in ids):
        return False
    # Each native message starts with the same model marker, followed by
    # a different content marker, a nonempty body and the same end marker.
    if ids.count(ids[0]) != 2:
        return False
    start = ids.index(ids[0], 1)
    return (
        4 <= start <= len(ids) - 4
        and ids[1] != ids[start + 1]
        and (
            ids[start - 1] == ids[-1]
            or (start <= len(ids) - 5 and ids[start - 1] == ids[-2])
        )
    )


def potential(row, policy, current_key=None):
    """Return possible pair/KD signals for one queued solver example."""
    empty = False, False
    if (
        row.get("split") != "train"
        or row.get("origin") not in ("self", "reference")
        or policy.get("direct_only")
    ):
        return empty
    try:
        native = row["recipe"]["native"]
        draws, seen = [], set()
        for trial in native["trials"]:
            text = trial["reasoning"]
            ids = trial["sampled_ids"]
            if (
                trial["valid"] is not True
                or not isinstance(text, str)
                or not text.strip()
                or not _two_messages(ids)
                or trial["finish_reason"] != "stop"
                or trial["truncated"]
                or trial["tool_calls"]
                or trial["seed"] in seen
            ):
                continue
            seen.add(trial["seed"])
            draws.append(trial)
        return channels(
            select(draws, native["teacher"]),
            policy.get("pair_learning", True),
            policy.get("kd_learning", True),
            current_key,
        )
    except (TypeError, KeyError):
        # Partial or malformed queue entries cannot justify draining workers.
        return empty


def queued_sources(directory, current, read):
    """One entry per ready item, None for items without reasoning supply."""
    for path in directory.glob("[0-4]/ready/*.json"):
        try:
            row = read(path)
        except (ValueError, FileNotFoundError):
            continue
        if not row or not isinstance(row, dict):
            continue
        source = row.get("source_id")
        if (
            row.get("id") == path.stem
            and isinstance(source, str)
            and source
            and any(potential(row, current["recipe"], current.get("latest")))
        ):
            yield source
        else:
            yield None


def shortage(directory, current, read):
    """Re-check at allocation boundaries even if telemetry was sampled recently."""
    goal = current["recipe"].get("thought_slots", 8)
    if not goal:
        return False
    seen = set()
    for source in queued_sources(directory, current, read):
        if source:
            seen.add(source)
            if len(seen) >= goal:
                return False
    return True
