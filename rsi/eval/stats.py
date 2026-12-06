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
from statistics import NormalDist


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


def paired_draws(
    items: list[PairedItem], n_boot: int = 2000, seed: int = 0
) -> tuple[list[float], dict[str, list[float]]]:
    """Bootstrap draws of (macro-average difference, per-domain difference).

    Exposed so that callers needing several quantiles do not rerun the bootstrap.
    """
    if not items:
        raise ValueError("no items")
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
    return macro, draws


def lower_quantile(xs: list[float], alpha: float) -> float:
    """One-sided lower bound: the alpha-quantile of bootstrap draws."""
    return sorted(xs)[int(alpha * len(xs))]


def paired_bounds(
    items: list[PairedItem], alpha: float, n_boot: int = 2000, seed: int = 0
) -> tuple[Bound, dict[str, Bound]]:
    """Return (macro-average bound, per-domain bounds)."""
    if not items:
        raise ValueError("no items")
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    macro, draws = paired_draws(items, n_boot, seed)
    pt = _point(items)
    domains = sorted(pt)
    per = {d: Bound(pt[d], lower_quantile(draws[d], alpha)) for d in domains}
    return Bound(_mean([pt[d] for d in domains]), lower_quantile(macro, alpha)), per


@dataclass(frozen=True)
class TokenPair:
    """Output tokens of both models on one item, summed over the seeds both solved."""

    domain: str
    cluster: str
    cand_tokens: float
    parent_tokens: float


def _reduction(sums: dict[str, tuple[float, float]]) -> float | None:
    per = [1.0 - c / p for c, p in sums.values() if p > 0]
    return _mean(per) if per else None


def token_reduction_bound(
    pairs: list[TokenPair], alpha: float, n_boot: int = 2000, seed: int = 0
) -> Bound:
    """Relative token saving of the candidate on jointly solved items.

    Per domain the saving is 1 - sum(cand tokens) / sum(parent tokens); domains
    are macro-averaged. The lower bound resamples templates within each domain
    (seeds are already pooled into each pair, so there is no seed level).
    """
    if not pairs:
        raise ValueError("no jointly solved items")
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for tp in pairs:
        acc = by[tp.domain][tp.cluster]
        acc[0] += tp.cand_tokens
        acc[1] += tp.parent_tokens
    domains = sorted(by)
    cl = {d: [tuple(v) for v in by[d].values()] for d in domains}
    point = _reduction({d: (sum(c for c, _ in cl[d]), sum(p for _, p in cl[d])) for d in domains})
    if point is None:
        raise ValueError("parent used no tokens on jointly solved items")
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        sums = {}
        for d in domains:
            pick = [rng.choice(cl[d]) for _c in range(len(cl[d]))]
            sums[d] = (sum(c for c, _ in pick), sum(p for _, p in pick))
        r = _reduction(sums)
        draws.append(point if r is None else r)
    return Bound(point, lower_quantile(draws, alpha))


def min_detectable_diff(
    items: list[PairedItem], n_per_domain: int, alpha: float, power: float = 0.8
) -> float:
    """Smallest true macro-average difference detected with probability `power`.

    Planning aid for choosing the gate size from a pilot results set. Assumptions:

    - the one-sided test "lower bound > 0" behaves like a z-test, so the answer
      is (z_{1-alpha} + z_{power}) * SE of the macro-average difference;
    - each domain keeps the templates and the seeds per item of the pilot and
      only the number of items changes to `n_per_domain`, spread evenly over
      the templates;
    - within a domain the per-item difference is template effect + item noise:
      Var(domain mean) = var_between / K + var_within / n, with K templates. The
      template component is the one-way ANOVA estimate (floored at 0) and does
      not shrink as n grows, which is why adding items to few templates stalls;
    - the variance of the differences under the alternative equals the pilot's
      (in particular the pilot's discordance rate carries over);
    - domains are independent and weighted equally.
    """
    if not items:
        raise ValueError("no items")
    if n_per_domain < 1:
        raise ValueError("n_per_domain must be >= 1")
    if not 0 < alpha < 0.5 or not 0.5 <= power < 1:
        raise ValueError("need alpha in (0, 0.5) and power in [0.5, 1)")
    grouped = _by_domain(items)
    var_macro = 0.0
    for clusters in grouped.values():
        groups = [[_mean(list(it.cand)) - _mean(list(it.parent)) for it in c] for c in clusters.values()]
        k = len(groups)
        n = sum(len(g) for g in groups)
        grand = sum(sum(g) for g in groups) / n
        ss_within = sum(sum((x - _mean(g)) ** 2 for x in g) for g in groups)
        if n > k:
            var_within = ss_within / (n - k)
        else:  # one item per template: the two components cannot be separated
            var_within = sum((x - grand) ** 2 for g in groups for x in g) / max(n - 1, 1)
        var_between = 0.0
        if k > 1 and n > k:
            ms_between = sum(len(g) * (_mean(g) - grand) ** 2 for g in groups) / (k - 1)
            n0 = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
            var_between = max(0.0, (ms_between - var_within) / n0)
        var_macro += var_between / k + var_within / n_per_domain
    se = var_macro**0.5 / len(grouped)
    z = NormalDist().inv_cdf
    return (z(1 - alpha) + z(power)) * se
