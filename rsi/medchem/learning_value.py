"""Train-side utility and matched effects. Never ingest assessment results."""

from __future__ import annotations

import math
from statistics import mean

from .common import digest
from .development_split import CONFIRMATION


def effect(control, treatment):
    """Mean paired change on independent skill-development sources.

    The caller supplies per-example scores from frozen-parent trials. A
    group is the tuple (skill, difficulty, material, endpoint). Comparing
    individual training examples would require one optimizer run per row.
    """
    if any(r["split"] != CONFIRMATION for r in (control, treatment)):
        raise ValueError("only META confirmation can estimate curriculum effects")
    for field in ("parent", "train_seed", "eval_seed", "updates", "group"):
        if control[field] != treatment[field]:
            raise ValueError("unmatched curriculum arms")
    a, b = control["scores"], treatment["scores"]
    if (
        not a
        or a.keys() != b.keys()
        or not all(
            type(v) in (float, int) and 0 <= v <= 1 for v in (*a.values(), *b.values())
        )
    ):
        raise ValueError("unpaired or invalid development scores")
    return digest(control["group"]), mean(b[k] - a[k] for k in a)


def utility(mastery, forgetting, novelty, gain, cost, weights=(1, 1, 1, 1, 1)):
    """Costs are in equivalent training examples. No reasoning style features."""
    values = (1 - mastery, max(0, forgetting), novelty, gain, -cost / (1 + cost))
    if cost < 0 or not all(math.isfinite(x) for x in (*values, *weights)):
        raise ValueError("invalid learning utility")
    return sum(v * w for v, w in zip(values, weights, strict=True))
