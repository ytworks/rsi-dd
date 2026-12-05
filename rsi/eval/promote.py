"""Promotion decision (docs/PLAN.md §4.9, conditions 1-6) as a pure function of results.

A candidate is promoted iff

    (main condition OR efficiency branch) AND every guard passes.

Guards: per-domain non-inferiority, best-ancestor anchor, public-benchmark
veto, wall-time and output-quality non-inferiority. Condition 7 (pick one
candidate on dev, pass the gate once) is a procedure of the caller, not a
property of one results set, and is not checked here.

Every threshold lives in `PromotionConfig`. `decide` takes no other knobs, so
the only way to judge by different thresholds is to pass a different config
object, which is recorded in the returned `Decision`.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from rsi.eval.harness import ItemResult, pair, token_pairs
from rsi.eval.stats import lower_quantile, paired_draws, token_reduction_bound


@dataclass(frozen=True)
class PromotionConfig:
    alpha_family: float = 0.05  # split evenly over the generations of one run
    n_generations: int = 6
    main_margin: float = 0.0  # 1: macro lower bound must exceed this
    efficiency_acc_margin: float = -0.01  # 2: accuracy non-inferiority
    efficiency_token_reduction: float = 0.10  # 2: lower bound of the token saving on jointly solved items
    domain_margin: float = -0.02  # 3
    ancestor_margin: float = -0.01  # 4
    wall_ratio_max: float = 1.05  # 6: median time-to-solution, candidate / parent
    quality_margin: float = -0.01  # 6: lower bound of (parent rate - candidate rate) per failure kind
    n_boot: int = 2000
    boot_seed: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.alpha_family < 0.5 or self.n_generations < 1 or self.n_boot < 1:
            raise ValueError("invalid promotion config")

    @property
    def alpha(self) -> float:
        """Per-gate one-sided level, used for every bootstrap bound of a decision."""
        return self.alpha_family / self.n_generations


DEFAULT_CONFIG = PromotionConfig()
QUALITY_METRICS: tuple[str, ...] = ("truncated", "format_violation", "failed")


@dataclass(frozen=True)
class PublicBenchBound:
    """Precomputed macro difference vs the best ancestor on public benchmarks.

    `upper` is a one-sided upper confidence bound; the veto fires when it is
    below zero, i.e. the candidate is significantly worse.
    """

    estimate: float
    upper: float


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    estimate: float | None  # point estimate of the compared quantity
    bound: float | None  # the value compared with the threshold (a confidence bound where one exists)
    threshold: float
    rule: str  # how `bound` is compared with `threshold`
    note: str = ""


@dataclass(frozen=True)
class Decision:
    promote: bool
    branch: str  # "main", "efficiency" or "none"
    checks: tuple[Check, ...]
    reasons: tuple[str, ...]
    alpha: float
    config: PromotionConfig

    def check(self, name: str) -> Check:
        return next(c for c in self.checks if c.name == name)


def _gt(name: str, estimate: float, bound: float, threshold: float, note: str = "") -> Check:
    return Check(name, bound > threshold, estimate, bound, threshold, "bound > threshold", note)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _accuracy(cand: list[ItemResult], ref: list[ItemResult], cfg: PromotionConfig):
    items = pair(cand, ref)
    macro, per = paired_draws(items, cfg.n_boot, cfg.boot_seed)
    point: dict[str, list[float]] = {}
    for it in items:
        point.setdefault(it.domain, []).append(_mean(list(it.cand)) - _mean(list(it.parent)))
    est = {d: _mean(v) for d, v in point.items()}
    return (
        _mean(list(est.values())),
        lower_quantile(macro, cfg.alpha),
        {d: (est[d], lower_quantile(per[d], cfg.alpha)) for d in sorted(est)},
    )


def _rate(results: list[ItemResult], metric: str) -> float:
    return _mean([float(getattr(r, metric)) for r in results])


def decide(
    cand: list[ItemResult],
    parent: list[ItemResult],
    *,
    best_ancestor: list[ItemResult] | None = None,
    public_bench: PublicBenchBound | None = None,
    config: PromotionConfig = DEFAULT_CONFIG,
) -> Decision:
    """Decide promotion of `cand` over `parent`.

    All three results sets must cover the same gate tasks and inference seeds.
    `best_ancestor=None` means the parent is the best ancestor. `public_bench`
    is only a veto; None means no public benchmark was run.
    """
    cfg = config
    checks: list[Check] = []

    est, low, per_domain = _accuracy(cand, parent, cfg)
    main = _gt("main", est, low, cfg.main_margin)
    checks.append(main)

    acc_ni = _gt("efficiency.accuracy", est, low, cfg.efficiency_acc_margin)
    tp = token_pairs(cand, parent)
    if tp:
        tb = token_reduction_bound(tp, cfg.alpha, cfg.n_boot, cfg.boot_seed)
        tokens = Check("efficiency.tokens", tb.lower >= cfg.efficiency_token_reduction, tb.estimate, tb.lower,
                       cfg.efficiency_token_reduction, "bound >= threshold", f"{len(tp)} jointly solved items")
    else:
        tokens = Check("efficiency.tokens", False, None, None, cfg.efficiency_token_reduction,
                       "bound >= threshold", "no jointly solved items")
    checks += [acc_ni, tokens]
    efficiency = acc_ni.passed and tokens.passed

    for d, (e, lo) in per_domain.items():
        checks.append(_gt(f"domain.{d}", e, lo, cfg.domain_margin))

    if best_ancestor is None:
        checks.append(_gt("ancestor", est, low, cfg.ancestor_margin, "parent is the best ancestor"))
    else:
        a_est, a_low, _ = _accuracy(cand, best_ancestor, cfg)
        checks.append(_gt("ancestor", a_est, a_low, cfg.ancestor_margin))

    if public_bench is None:
        checks.append(Check("public_veto", True, None, None, 0.0, "bound >= threshold", "not provided"))
    else:
        checks.append(Check("public_veto", public_bench.upper >= 0.0, public_bench.estimate, public_bench.upper,
                            0.0, "bound >= threshold", "bound is the upper confidence bound"))

    wc = [r.wall_s for r in cand if r.correct]
    wp = [r.wall_s for r in parent if r.correct]
    if not wp or not wc:
        checks.append(Check("wall_time", bool(wc) or not wp, None, None, cfg.wall_ratio_max, "bound <= threshold",
                            "a model solved nothing; passes unless only the candidate solved nothing"))
    else:
        mc, mp = median(wc), median(wp)
        ratio = mc / mp if mp > 0 else (1.0 if mc == 0 else float("inf"))
        checks.append(Check("wall_time", ratio <= cfg.wall_ratio_max, ratio, ratio, cfg.wall_ratio_max,
                            "bound <= threshold", "ratio of median time to solution; point estimate"))

    for metric in QUALITY_METRICS:
        rc, rp = _rate(cand, metric), _rate(parent, metric)
        if rc == 0.0 and rp == 0.0:
            checks.append(_gt(f"quality.{metric}", 0.0, 0.0, cfg.quality_margin, "no events in either model"))
            continue
        macro, _ = paired_draws(pair(parent, cand, metric), cfg.n_boot, cfg.boot_seed)
        checks.append(_gt(f"quality.{metric}", rp - rc, lower_quantile(macro, cfg.alpha), cfg.quality_margin,
                          f"rates: candidate {rc:.4f}, parent {rp:.4f}; bound is on the macro-averaged difference"))

    guards = [c for c in checks if c.name not in ("main", "efficiency.accuracy", "efficiency.tokens")]
    branch = "main" if main.passed else "efficiency" if efficiency else "none"
    failed_guards = [c for c in guards if not c.passed]
    promote = branch != "none" and not failed_guards

    def fmt(c: Check) -> str:
        b = "n/a" if c.bound is None else f"{c.bound:+.4f}"
        e = "n/a" if c.estimate is None else f"{c.estimate:+.4f}"
        return f"{c.name}: estimate {e}, bound {b}, need {c.rule.replace('threshold', f'{c.threshold:+.4f}')}"

    reasons: list[str] = []
    if branch == "main":
        reasons.append("main condition met: " + fmt(main))
    elif branch == "efficiency":
        reasons.append("main condition not met (" + fmt(main) + "); efficiency branch met: " + fmt(tokens))
    else:
        reasons.append("neither branch met: " + fmt(main) + "; " + fmt(acc_ni) + "; " + fmt(tokens))
    reasons += ["guard failed: " + fmt(c) + (f" ({c.note})" if c.note else "") for c in failed_guards]
    reasons.append("PROMOTE" if promote else "REJECT")
    return Decision(promote, branch, tuple(checks), tuple(reasons), cfg.alpha, cfg)
