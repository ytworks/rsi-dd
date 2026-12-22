"""Shared native reasoning eligibility, usable on a dependency-free host.

Metadata estimates describe production, never GPU availability.
Only the trainer verifies actual token IDs and consumption. The receipt
contains no answers, training targets or evaluation results.
"""

from __future__ import annotations

from dataclasses import dataclass

from rsi.continuous.experiments import fingerprint

RECEIPT = "trace-supply.json"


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


def inventory(state, batch, waiting, verified_weight):
    """Only verified, unreserved rows can release generation workers.

    A row remains available across the commit of this exact batch, until
    consumed or superseded by the next reservation. No optimistic fallback
    to the generation worker's estimate, including on upgrade or restart.
    """
    rows = {}
    for rid, (row, pair, teacher) in waiting.items():
        weights = verified_weight(teacher) if teacher else None
        if pair or weights:
            rows[rid] = {
                "digest": fingerprint(row),
                "pair": pair,
                "teacher": teacher if weights else None,
                "weights": weights,
            }
    return {
        "epoch": state.get("epoch"),
        "code": batch["code"],
        "identity": state["identity"],
        "positions": [[state["step"], state["latest"]], [batch["step"], batch["key"]]],
        "rows": rows,
    }


def _is_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and not value.strip("0123456789abcdef")
    )


def _valid_receipt(item):
    """Only accept shapes emitted by inventory, including pair-only records."""
    if (
        not isinstance(item, dict)
        or set(item) != {"digest", "pair", "teacher", "weights"}
        or not _is_digest(item["digest"])
        or type(item["pair"]) is not bool
    ):
        return False
    if item["teacher"] is None:
        return item["pair"] and item["weights"] is None
    return _is_digest(item["teacher"]) and _is_digest(item["weights"])


def checked(state_dir, current, read):
    """Accept a snapshot only for its originating run and exact training tip."""
    try:
        snapshot = read(state_dir / RECEIPT)
        if (
            isinstance(snapshot, dict)
            and all(
                snapshot[k] == current.get(k) for k in ("epoch", "code", "identity")
            )
            and [current["step"], current["latest"]] in snapshot["positions"]
            and isinstance(snapshot["rows"], dict)
        ):
            # Ignore individual corrupt records *before* freezing the trial.
            # Even a nonfinite JSON value must not poison other sources.
            return {
                rid: item
                for rid, item in snapshot["rows"].items()
                if _valid_receipt(item)
            }
    except (KeyError, ValueError, TypeError, OSError):
        pass
    return {}


def confirmed(row, rows, policy, current_key, peft=None):
    """A verified row ID alone cannot authorize changed queue contents."""
    if policy.get("direct_only") or not isinstance(rows, dict):
        return False, False
    item = rows.get(row.get("id"))
    if not _valid_receipt(item):
        return False, False
    pair = item["pair"] and policy.get("pair_learning", True)
    kd = (
        policy.get("kd_learning", True)
        and item["teacher"] is not None
        and item["teacher"] != current_key
        and item["weights"] != peft
    )
    if (pair or kd) and item["digest"] == fingerprint(row):
        return bool(pair), bool(kd)
    return False, False


def queued_sources(directory, current, read, *, state_dir=None):
    """Yield one entry per file, with a source only for verified backlog."""
    rows = checked(state_dir or directory.parent / "state", current, read)
    seen = set()
    for path in directory.glob("[0-4]/ready/*.json"):
        rid = path.stem
        if rid not in rows or rid in seen:
            yield None
            continue
        try:
            row = read(path)
            if (
                isinstance(row, dict)
                and row.get("id") == rid
                and any(
                    confirmed(
                        row,
                        rows,
                        current["recipe"],
                        current["latest"],
                        (current.get("metrics") or {}).get("peft"),
                    )
                )
            ):
                seen.add(rid)
                yield row["source_id"]
                continue
        except (ValueError, KeyError, OSError, TypeError):
            pass
        yield None


def shortage(directory, current, read, *, state_dir=None):
    """Re-check at allocation boundaries even if telemetry was sampled recently."""
    goal = current["recipe"].get("thought_slots", 8)
    if not goal:
        return False
    seen = set()
    for source in queued_sources(directory, current, read, state_dir=state_dir):
        if source:
            seen.add(source)
            if len(seen) >= goal:
                return False
    return True
