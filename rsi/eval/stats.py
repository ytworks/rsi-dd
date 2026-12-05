"""Paired statistics for the promotion gate (docs/PLAN.md §4.9).

Candidate and parent are scored on the same items with the same seeds. The
quantity of interest is the per-domain mean of (candidate - parent),
macro-averaged over domains, with a one-sided lower confidence bound from a
hierarchical bootstrap that resamples generator templates within each domain
and then seeds within each item.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class PairedItem:
    domain: str
    cluster: str  # generator template; items from one template are correlated
    cand: tuple[float, ...]  # one score per inference seed
    parent: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.cand or len(self.cand) != len(self.parent):
            raise ValueError("cand and parent need the same non-zero number of seeds")


@dataclass(frozen=True)
class Bound:
    estimate: float
    lower: float  # one-sided lower bound at level alpha


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _by_domain(items: list[PairedItem]) -> dict[str, dict[str, list[PairedItem]]]:
    out: dict[str, dict[str, list[PairedItem]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        out[it.domain][it.cluster].append(it)
    return out


def _point(items: list[PairedItem]) -> dict[str, float]:
    per: dict[str, list[float]] = defaultdict(list)
    for it in items:
        per[it.domain].append(_mean(list(it.cand)) - _mean(list(it.parent)))
    return {d: _mean(v) for d, v in per.items()}


def paired_bounds(
    items: list[PairedItem], alpha: float, n_boot: int = 2000, seed: int = 0
) -> tuple[Bound, dict[str, Bound]]:
    """Return (macro-average bound, per-domain bounds)."""
    if not items:
        raise ValueError("no items")
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    rng = random.Random(seed)
    grouped = _by_domain(items)
    domains = sorted(grouped)
    draws: dict[str, list[float]] = {d: [] for d in domains}
    macro: list[float] = []
    for _ in range(n_boot):
        means = []
        for d in domains:
            clusters = list(grouped[d].values())
            diffs: list[float] = []
            for _c in range(len(clusters)):
                for it in rng.choice(clusters):
                    k = len(it.cand)
                    idx = [rng.randrange(k) for _ in range(k)]
                    diffs.append(_mean([it.cand[i] - it.parent[i] for i in idx]))
            m = _mean(diffs)
            draws[d].append(m)
            means.append(m)
        macro.append(_mean(means))

    def lower(xs: list[float]) -> float:
        return sorted(xs)[int(alpha * len(xs))]

    pt = _point(items)
    per = {d: Bound(pt[d], lower(draws[d])) for d in domains}
    return Bound(_mean([pt[d] for d in domains]), lower(macro)), per
