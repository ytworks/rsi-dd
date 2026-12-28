"""Persistent, transaction-bound opportunity accounting for native reasoning."""

from __future__ import annotations

from collections import Counter


def deficits(cursor, available):
    debt = Counter(cursor.get("native_exposure", {}).get("debt", {}))
    return {skill: debt[skill] + 1 for skill in available}


def commit(cursor, metrics):
    """Track an opportunity only on the update that consumed the reservation.

    Failed, skipped or OOM-disabled reasoning keeps its debt. Replaying the
    published optimizer checkpoint cannot spend the same opportunity again.
    """
    if "native_available" not in cursor.get("last", {}):
        return cursor
    old = cursor.get("native_exposure", {})
    if old.get("step") == cursor["applied_steps"]:
        return cursor
    latest = cursor["last"]
    learned = set(metrics.get("native_learned", ()))
    count = Counter(old.get("trained", {}))
    cost = dict(old.get("cost", {}))
    debt = Counter(old.get("debt", {}))
    debt.update(latest["native_available"])
    urgency = Counter(old.get("foundations", {}))
    # The order of examples is shuffled after allocation. Accumulate all
    # failures before consuming independent exercises, capping per-topic debt.
    for row in latest["admissions"]:
        failed = row.get("training_failed")
        if failed is None:
            failed = row.get("all_failed")
        if failed:
            topic = row["topic"]
            urgency[topic] = min(2, urgency[topic] + 1)
    sources = list(old.get("sources", []))
    scaffolds = list(old.get("scaffolds", []))
    for row in latest["admissions"]:
        source = row["source_id"]
        sources.append(source)
        if row.get("scaffold_id") is not None:
            scaffolds.append(row["scaffold_id"])
        if row.get("foundation_for"):
            parent = row["foundation_for"]
            urgency[parent] = max(0, urgency[parent] - 1)
        if row.get("native_cost") is not None:
            topic = row["topic"]
            cost[topic] = 0.9 * cost.get(topic, 0) + 0.1 * row["native_cost"]
        skill = row.get("native_skill")
        if not skill or source not in learned:
            continue
        count[skill] += 1
        debt[skill] = 0
    history = dict(
        old,
        step=cursor["applied_steps"],
        debt=dict(debt),
        trained=dict(count),
        cost=cost,
        sources=sources[-128:],
        scaffolds=scaffolds[-128:],
        foundations=dict(urgency),
    )
    return dict(cursor, native_exposure=history)
