"""Promotion decision (docs/PLAN.md §4.9, conditions 1-6) as a pure function of results.

A candidate is promoted iff

    (main condition OR efficiency branch) AND every guard passes.

Guards: per-domain non-inferiority, best-ancestor anchor, public-benchmark
veto, wall-time and output-quality non-inferiority. Condition 7 (pick one
candidate on dev, pass the gate once) is a procedure of the caller, not a
property of one results set, and is not checked here.

A SPECIALISED decision (the operator designated a target: results with a domain
`target:...`, i.e. the `use: main` evidence of the owner's benchmarks, or a
`TargetSpec` naming required suites) judges the branches on the designated target
ONLY, independently of the general (procedural gate) results:

    main         lower bound of (candidate - parent) on the target > main_margin
    efficiency   target accuracy non-inferior (> efficiency_acc_margin) AND the
                 target's solve cost (output tokens on jointly solved (item, seed)
                 cells) lower by at least efficiency_token_reduction
    guards       the ones above (per-domain over general and target domains, veto,
                 wall time, output quality), plus `general` (general macro against the
                 parent > general_margin), `ancestor` on the target and
                 `ancestor.general` on the general results (> ancestor_margin), and one
                 `skill.<suite>:<skill>` per required skill (> skill_margin)

so a candidate that only improves general capability is never promoted. Before any
of this the pre-registered evidence rule runs: every required suite, and every
required skill of it, needs at least max(its minimum, the config's floor) items in
as many clusters, and the plan must not have found the minimum unreachable
(`TargetSpec.insufficient`). Otherwise the decision is `insufficient_evidence`
(branch "insufficient_evidence", not promoted: the current checkpoint stays).

Every threshold lives in `PromotionConfig`. `decide` takes no other knobs, so
the only way to judge by different thresholds is to pass a different config
object, which is recorded in the returned `Decision`. The minimum counts of a
required suite come from the operator's configuration (or domain profile) and are
fixed before the evaluation; the config's floors apply whatever they say.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from rsi.eval.harness import ItemResult, pair, token_pairs
from rsi.eval.stats import (
    lower_quantile,
    paired_bounds,
    paired_draws,
    token_reduction_bound,
)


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
    # specialised decisions (a designated target; see the module docstring)
    general_margin: float = -0.01  # general retention: macro lower bound of the general results vs the parent
    skill_margin: float = -0.05  # lower bound per required skill of a required suite
    min_target_items: int = 2  # evidence floors of every required suite and skill: below them no paired
    min_target_clusters: int = 2  # CI over clusters exists, and the decision is insufficient_evidence

    def __post_init__(self) -> None:
        if not 0 < self.alpha_family < 0.5 or self.n_generations < 1 or self.n_boot < 1:
            raise ValueError("invalid promotion config")
        if self.min_target_items < 1 or self.min_target_clusters < 1:
            raise ValueError("invalid promotion config: the evidence floors must be >= 1")

    @property
    def alpha(self) -> float:
        """Per-gate one-sided level, used for every bootstrap bound of a decision."""
        return self.alpha_family / self.n_generations


DEFAULT_CONFIG = PromotionConfig()
QUALITY_METRICS: tuple[str, ...] = ("truncated", "format_violation", "failed")
TARGET_PREFIX = "target:"  # domain of the designated target's results (rsi.eval.benchmarks.target.as_main_results)
INSUFFICIENT = "insufficient_evidence"  # the branch (and status) of a decision without the required evidence


def is_target(result: ItemResult) -> bool:
    return result.domain.startswith(TARGET_PREFIX)


def benchmark_of(task_id: str) -> str:
    """The benchmark of a target result: its item id is "<benchmark>/<native id>"."""
    return task_id.split("/", 1)[0]


@dataclass(frozen=True)
class SkillRequirement:
    """A skill of a required suite that must not regress and must be covered by enough items."""

    name: str
    min_items: int = 1
    min_clusters: int = 1

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "min_items": self.min_items, "min_clusters": self.min_clusters}


@dataclass(frozen=True)
class SuiteRequirement:
    """A required suite: (part of) the designated target that promotion must rest on.

    `benchmarks` are the gate-role benchmarks it is made of (`use: main`); `skill_key` is the item
    label that names a skill (an item's meta[skill_key], else its category). A domain profile plugs
    in by naming its suites with these fields. `implicit`: a `use: main` benchmark that no
    configured suite names; it gets the config's floors and no skills."""

    name: str
    benchmarks: tuple[str, ...]
    min_items: int = 1
    min_clusters: int = 1
    skills: tuple[SkillRequirement, ...] = ()
    skill_key: str = "skill"
    implicit: bool = False

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "benchmarks": list(self.benchmarks), "min_items": self.min_items,
                "min_clusters": self.min_clusters, "skills": [s.to_json() for s in self.skills],
                "skill_key": self.skill_key, "implicit": self.implicit}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> SuiteRequirement:
        return cls(name=str(d["name"]), benchmarks=tuple(d["benchmarks"]), min_items=int(d["min_items"]),
                   min_clusters=int(d["min_clusters"]),
                   skills=tuple(SkillRequirement(str(s["name"]), int(s["min_items"]), int(s["min_clusters"]))
                                for s in d.get("skills", ())),
                   skill_key=str(d.get("skill_key", "skill")), implicit=bool(d.get("implicit", False)))


@dataclass(frozen=True)
class TargetSpec:
    """What a specialised decision needs besides the results: the required suites, the skill of every
    item of a suite with required skills (item id -> skill), and what the evaluation plan found
    unreachable before anything was evaluated (`insufficient`: the data has too few items or
    clusters, or the request budget cannot cover the minimum). Fixed before the evaluation."""

    suites: tuple[SuiteRequirement, ...]
    skill_of: Mapping[str, str] = field(default_factory=dict)
    insufficient: tuple[str, ...] = ()
    retain: Mapping[str, float] = field(default_factory=dict)  # suite to allowed drop in pp

    def to_json(self) -> dict[str, Any]:
        return {"suites": [s.to_json() for s in self.suites], "skill_of": dict(sorted(self.skill_of.items())),
                "insufficient": list(self.insufficient), "retain": dict(self.retain)}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> TargetSpec:
        return cls(tuple(SuiteRequirement.from_json(s) for s in d["suites"]), dict(d.get("skill_of", {})),
                   tuple(d.get("insufficient", ())), dict(d.get("retain", {})))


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
    branch: str  # "main", "efficiency", "none" or "insufficient_evidence"
    checks: tuple[Check, ...]
    reasons: tuple[str, ...]
    alpha: float
    config: PromotionConfig

    def check(self, name: str) -> Check:
        return next(c for c in self.checks if c.name == name)

    @property
    def status(self) -> str:
        """"promoted", "rejected" or "insufficient_evidence" (not promoted: the current checkpoint stays)."""
        return "promoted" if self.promote else INSUFFICIENT if self.branch == INSUFFICIENT else "rejected"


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


def _fmt(c: Check) -> str:
    b = "n/a" if c.bound is None else f"{c.bound:+.4f}"
    e = "n/a" if c.estimate is None else f"{c.estimate:+.4f}"
    return f"{c.name}: estimate {e}, bound {b}, need {c.rule.replace('threshold', f'{c.threshold:+.4f}')}"


def _token_check(cand: list[ItemResult], parent: list[ItemResult], cfg: PromotionConfig, where: str = "") -> Check:
    tp = token_pairs(cand, parent)
    if tp:
        tb = token_reduction_bound(tp, cfg.alpha, cfg.n_boot, cfg.boot_seed)
        n_cells = sum(1 for _c, _p in _joint_cells(cand, parent))
        return Check("efficiency.tokens", tb.lower >= cfg.efficiency_token_reduction, tb.estimate, tb.lower,
                     cfg.efficiency_token_reduction, "bound >= threshold",
                     f"{len(tp)} jointly solved items" + (f" ({n_cells} cells) {where}" if where else ""))
    return Check("efficiency.tokens", False, None, None, cfg.efficiency_token_reduction,
                 "bound >= threshold", "no jointly solved items" + (f" {where}" if where else ""))


def _joint_cells(cand: list[ItemResult], parent: list[ItemResult]):
    by = {(r.task_id, r.seed): r for r in parent}
    for r in cand:
        p = by.get((r.task_id, r.seed))
        if p is not None and r.correct and p.correct:
            yield r, p


def _guard_checks(cand: list[ItemResult], parent: list[ItemResult], public_bench: PublicBenchBound | None,
                  cfg: PromotionConfig) -> list[Check]:
    """Public veto, wall time and output quality, on everything both models answered."""
    checks: list[Check] = []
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
    return checks


def _finish(checks: list[Check], main: Check, acc_ni: Check, tokens: Check, cfg: PromotionConfig,
            where: str = "") -> Decision:
    guards = [c for c in checks if c.name not in ("main", "efficiency.accuracy", "efficiency.tokens")]
    efficiency = acc_ni.passed and tokens.passed
    branch = "main" if main.passed else "efficiency" if efficiency else "none"
    failed_guards = [c for c in guards if not c.passed]
    promote = branch != "none" and not failed_guards

    reasons: list[str] = []
    if branch == "main":
        reasons.append(f"main condition met{where}: " + _fmt(main))
    elif branch == "efficiency":
        reasons.append(f"main condition not met{where} (" + _fmt(main) + "); efficiency branch met: " + _fmt(tokens))
    else:
        reasons.append(f"neither branch met{where}: " + _fmt(main) + "; " + _fmt(acc_ni) + "; " + _fmt(tokens))
    reasons += ["guard failed: " + _fmt(c) + (f" ({c.note})" if c.note else "") for c in failed_guards]
    reasons.append("PROMOTE" if promote else "REJECT")
    return Decision(promote, branch, tuple(checks), tuple(reasons), cfg.alpha, cfg)


def decide(
    cand: list[ItemResult],
    parent: list[ItemResult],
    *,
    best_ancestor: list[ItemResult] | None = None,
    public_bench: PublicBenchBound | None = None,
    config: PromotionConfig = DEFAULT_CONFIG,
    target: TargetSpec | None = None,
) -> Decision:
    """Decide promotion of `cand` over `parent`.

    All three results sets must cover the same gate tasks and inference seeds.
    `best_ancestor=None` means the parent is the best ancestor. `public_bench`
    is only a veto; None means no public benchmark was run.

    With `target`, or when the results hold target results (domain `target:...`), the decision is
    specialised (module docstring): the branches are judged on the target alone, after the
    evidence rule. Without `target` every benchmark of the target results is a required suite
    with the config's floors.
    """
    cfg = config
    if target is not None or any(is_target(r) for r in cand) or any(is_target(r) for r in parent):
        return _decide_specialised(cand, parent, best_ancestor, public_bench, cfg, target)
    checks: list[Check] = []

    est, low, per_domain = _accuracy(cand, parent, cfg)
    main = _gt("main", est, low, cfg.main_margin)
    checks.append(main)

    acc_ni = _gt("efficiency.accuracy", est, low, cfg.efficiency_acc_margin)
    tokens = _token_check(cand, parent, cfg)
    checks += [acc_ni, tokens]

    for d, (e, lo) in per_domain.items():
        checks.append(_gt(f"domain.{d}", e, lo, cfg.domain_margin))

    if best_ancestor is None:
        checks.append(_gt("ancestor", est, low, cfg.ancestor_margin, "parent is the best ancestor"))
    else:
        a_est, a_low, _ = _accuracy(cand, best_ancestor, cfg)
        checks.append(_gt("ancestor", a_est, a_low, cfg.ancestor_margin))

    checks += _guard_checks(cand, parent, public_bench, cfg)
    return _finish(checks, main, acc_ni, tokens, cfg)


# ------------------------------------------------------------------ specialised decisions

def _split(results: Sequence[ItemResult] | None) -> tuple[list[ItemResult], list[ItemResult]]:
    """(target results, general results)."""
    rs = list(results or ())
    return [r for r in rs if is_target(r)], [r for r in rs if not is_target(r)]


def implicit_spec(results: Sequence[ItemResult]) -> TargetSpec:
    """Every benchmark of the target results as a required suite of its own, with the config's floors."""
    names = sorted({benchmark_of(r.task_id) for r in results if is_target(r)})
    return TargetSpec(tuple(SuiteRequirement(n, (n,), implicit=True) for n in names))


def _counts(results: Sequence[ItemResult]) -> tuple[int, int]:
    """(items, clusters) of one model's results."""
    return len({r.task_id for r in results}), len({(r.domain, r.cluster) for r in results})


def evidence_checks(cand: Sequence[ItemResult], parent: Sequence[ItemResult], spec: TargetSpec,
                    cfg: PromotionConfig = DEFAULT_CONFIG) -> list[Check]:
    """The pre-registered evidence rule: one check per required suite and per required skill (items
    answered by both models, and their clusters, against max(minimum, floor)), and one for what the
    evaluation plan found unreachable. Any failure makes the decision insufficient_evidence."""
    both = {r.task_id for r in cand} & {r.task_id for r in parent}
    rows = [r for r in cand if is_target(r) and r.task_id in both]
    out: list[Check] = []

    def check(name: str, sub: list[ItemResult], min_items: int, min_clusters: int) -> Check:
        n_items, n_clusters = _counts(sub)
        need_i, need_c = max(min_items, cfg.min_target_items), max(min_clusters, cfg.min_target_clusters)
        ok = n_items >= need_i and n_clusters >= need_c
        return Check(name, ok, float(n_items), float(n_clusters), float(need_c),
                     f"estimate (items) >= {need_i} and bound (clusters) >= threshold",
                     f"{n_items} item(s) in {n_clusters} cluster(s) answered by both models; at least {need_i} "
                     f"item(s) in {need_c} cluster(s) are required")

    for suite in spec.suites:
        mine = [r for r in rows if benchmark_of(r.task_id) in suite.benchmarks]
        out.append(check(f"evidence.{suite.name}", mine, suite.min_items, suite.min_clusters))
        for skill in suite.skills:
            sub = [r for r in mine if spec.skill_of.get(r.task_id) == skill.name]
            out.append(check(f"evidence.{suite.name}:{skill.name}", sub, skill.min_items, skill.min_clusters))
    if not spec.suites:
        out.append(Check("evidence.target", False, 0.0, 0.0, 1.0, "suites >= threshold",
                         "a specialised decision without any required suite"))
    if spec.insufficient:
        out.append(Check("evidence.plan", False, None, None, 0.0, "no unmet minimum before the evaluation",
                         "; ".join(spec.insufficient)))
    return out


def _retained(rows: Sequence[ItemResult], suite: str) -> list[ItemResult]:
    if suite in ("procedural_gate", "multiturn:standard"):
        return [r for r in rows if not is_target(r) and not r.domain.startswith("retain:")]
    if suite.startswith("procedural_gate:"):
        return [r for r in rows if r.domain == suite.split(":", 1)[1]]
    return [r for r in rows if r.domain == f"retain:{suite}"]


def _decide_specialised(cand: list[ItemResult], parent: list[ItemResult], best_ancestor: list[ItemResult] | None,
                        public_bench: PublicBenchBound | None, cfg: PromotionConfig,
                        spec: TargetSpec | None) -> Decision:
    tc, gc = _split(cand)
    tp, gp = _split(parent)
    spec = spec if spec is not None else implicit_spec(tc + tp)
    evidence = evidence_checks(tc, tp, spec, cfg)
    retention: list[Check] = []
    for name, margin in sorted(spec.retain.items()):
        c, p = _retained(cand, name), _retained(parent, name)
        cells = {(r.task_id, r.seed, r.cluster, r.domain) for r in c}
        enough = (len(cells) == len(c) == len(p) and _counts(c)[1] >= 2
                  and not any(r.failed for r in c + p)
                  and cells == {(r.task_id, r.seed, r.cluster, r.domain) for r in p})
        if name in ("procedural_gate", "multiturn:standard"):
            from rsi.eval.holdout_gen import templates_for

            enough = enough and {t.domain for t in templates_for("gate")} <= {r.domain for r in c}
        evidence.append(Check(f"evidence.retain.{name}", enough, float(len(cells)), float(_counts(c)[1]),
                              2.0, "matching completed cells in at least two clusters", f"{name}: {len(cells)} cells"))
        if enough:
            est, lo, _ = _accuracy(c, p, cfg)
            retention.append(Check(f"retain.{name}", lo >= -margin / 100, est, lo, -margin / 100,
                                   "bound >= threshold", "profile retention versus parent"))
    missing = [c for c in evidence if not c.passed]
    if missing:
        reasons = ["insufficient evidence on the designated target, by the pre-registered rule: "
                   + "; ".join(f"{c.name}: {c.note}" for c in missing),
                   "the candidate is not promoted and the current checkpoint stays", INSUFFICIENT.upper()]
        return Decision(False, INSUFFICIENT, tuple(evidence), tuple(reasons), cfg.alpha, cfg)

    n_items, n_clusters = _counts(tc)
    where = f"on the designated target ({n_items} items in {n_clusters} clusters)"
    checks: list[Check] = [*evidence, *retention]
    # Additional retention suites have their own thresholds, and never add
    # votes to the procedural gate or the main score.
    gc = [r for r in gc if not r.domain.startswith("retain:")]
    gp = [r for r in gp if not r.domain.startswith("retain:")]
    t_est, t_low, t_per = _accuracy(tc, tp, cfg)
    main = _gt("main", t_est, t_low, cfg.main_margin, where)
    acc_ni = _gt("efficiency.accuracy", t_est, t_low, cfg.efficiency_acc_margin, where)
    tokens = _token_check(tc, tp, cfg, where)
    checks += [main, acc_ni, tokens]

    g_per: dict[str, tuple[float, float]] = {}
    if gc or gp:
        g_est, g_low, g_per = _accuracy(gc, gp, cfg)
        checks.append(_gt("general", g_est, g_low, cfg.general_margin,
                          "general capability (the results outside the target) against the parent"))
    for d, (e, lo) in sorted({**g_per, **t_per}.items()):
        checks.append(_gt(f"domain.{d}", e, lo, cfg.domain_margin))

    ta, ga = _split(best_ancestor) if best_ancestor is not None else (None, None)
    if ga:
        ga = [r for r in ga if not r.domain.startswith("retain:")]
    if ta is None:
        checks.append(_gt("ancestor", t_est, t_low, cfg.ancestor_margin, "parent is the best ancestor; " + where))
    else:
        a_est, a_low, _ = _accuracy(tc, ta, cfg)
        checks.append(_gt("ancestor", a_est, a_low, cfg.ancestor_margin, where))
        if ga and gc:
            a_est, a_low, _ = _accuracy(gc, ga, cfg)
            checks.append(_gt("ancestor.general", a_est, a_low, cfg.ancestor_margin,
                              "general capability against the best ancestor"))

    for suite in spec.suites:
        for skill in suite.skills:
            ids = {r.task_id for r in tc if benchmark_of(r.task_id) in suite.benchmarks
                   and spec.skill_of.get(r.task_id) == skill.name}
            items = [dataclasses.replace(p, domain=skill.name) for p in
                     pair([r for r in tc if r.task_id in ids], [r for r in tp if r.task_id in ids])]
            b, _ = paired_bounds(items, cfg.alpha, cfg.n_boot, cfg.boot_seed)
            checks.append(_gt(f"skill.{suite.name}:{skill.name}", b.estimate, b.lower, cfg.skill_margin,
                              f"required skill of {suite.name}: {len(ids)} items, candidate - parent"))

    checks += _guard_checks(cand, parent, public_bench, cfg)
    return _finish(checks, main, acc_ni, tokens, cfg, " " + where)
