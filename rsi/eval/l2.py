"""Level 2 measures: is the system getting better at improving itself? (docs/PLAN.md §4.9,
"Level 1 / Level 2 の分離測定"). Analysis only; the sub-runs that produce the inputs are launched
by scripts/experiments/l2_*.sh.

Every input is a list of `rsi.eval.harness.ItemResult` of one model on a fixed task set;
all models of one comparison answered the same tasks with the same inference seeds.

* L2a `self_gain`: score(train(M_g)) - score(M_g) at a fixed budget, per generation, and
  `self_gain_trend`: the slope of that gain over g. A slope whose lower bound is not below 0
  is the claim "self-improvement does not slow down". With several training seeds, before and
  after are paired within each seed and the seeds are resampled in every bootstrap draw.
* L2b `improver_ability`: I(g) = score(M_0 trained on what M_g proposed and taught) - score(M_0),
  the same for the matched-data control (M_0 as its own teacher, verified data matched in
  tokens and difficulty by `match_control`), and the residual improver - control: the part of
  I(g) that the amount of data does not explain.
* L2c `branch_points`: at each branch point g, M_g trained with the evolved strategy against
  the generation-0 strategy and against a random-search strategy, at equal budget. The evolved
  strategy of branch point g is S_g, the one META of generation g-1 chose for the model M_g it
  ran its trials from (scripts/experiments/l2_branch.sh), so the branch points of a lineage of
  six generations are g = 1 .. 6 (M_6: what generation 5 left in force). At g = 0 there is no
  evolved strategy yet - S_0 is the generation-0 strategy - so branch point 0, when it is run,
  is a same-condition control (`same_condition`), never part of the judgement.
  Depth (`plan.depth`, scripts/experiments/l2_branch.sh --depth K): every arm is a line that keeps its
  strategy for K generations from M_g, each training from the one before whatever its intermediate
  result (a strategy whose effect shows only after some generations is not dropped after the first).
  The judgement is made at the pre-specified depth K; every shallower depth is reported in
  `by_depth`, and depth 1 - one generation from M_g - is the immediate effect (`immediate`), reported
  apart from it. Depth arms are stored as `<arm>_d<k>` for k < K; the arms themselves are depth K.

Completeness. A measure's plan - the generations (branch points) and training seeds it needs -
is recorded before its sub-runs start (`record_plan`, <dir>/<measure>/plan.json). A sub-run that
ends without a candidate leaves its seed incomplete; the estimates use the complete seeds, and
the report lists what is missing. E9's judgement (`BranchPoints.status`) is `incomplete` unless
every planned branch point has every planned seed of all three arms.

Scale. A gain is the paired difference of accuracy, macro-averaged over domains (`rsi.eval.stats`).
With an ability estimator (`scale`: results -> ability) it is the difference of abilities
instead, which does not flatten near the ceiling. `ability_scale(base_results)` builds the
estimator from `rsi.eval.ability` (Rasch logits relative to the base model, whose results fix
the item difficulties once); it returns None when that module is not installed or no base
results are given, and the measures are then raw differences. The estimator is called on
resampled result lists, in which a task can appear more than once.

Bounds. One-sided, by bootstrap. Items: the hierarchical bootstrap of `rsi.eval.stats`
(templates, then seeds). Training seeds: an arm trained with several seeds is one result
list per seed; the seeds are resampled as well. With two or three training seeds that level
is coarse: it widens the bound but cannot estimate the seed variance well.

Cost. Every arm's sub-run records the GPU time it actually consumed (`run_gpu_seconds`, the
sub-run's budget ledgers; entered by `rsi.pipeline.meta.evaluate_ckpts` next to the model);
the report gives it per generation and arm (`gpu`), for L2c with what evolving the strategy cost
(META of generation g-1) added to the evolved arm, and the branch point's own model M_g
(`start`) gives each strategy's improvement over the model it started from
(`improvement_over_start`, also per GPU-hour).

    python -m rsi.eval.l2 plan --dir DIR --measure l2a|l2b|l2c --gens "G ..." --seeds N [--controls "G ..."] [--depth K]
    python -m rsi.eval.l2 report --run-root <data root of the run> [--dir DIR] [--out FILE]
    python -m rsi.eval.l2 request --run-root R --measure M | box --request F | fetch --request F

`plan` records (merges into) a measure's plan; the drivers call it first. `report` reads
<dir>/{l2a,l2b,l2c}/g<G>/s<S>/<arm>.jsonl (default dir: <run root>/l2), adds the
per-generation gain measured by each generation's own gate, and writes <dir>/summary.json,
which `rsi status` shows. The ability scale is used in addition when the base model's gate
results of generation 0 are there (the difficulty table is kept in <dir>/difficulty_table.json).

Isolated runs (the formal E8 and E9). Nothing of a measure is drawn or scored on the training
side: `request` / `box` / `fetch` evaluate every model in the eval box once all are fixed, and
`report` takes the box's aggregates from <dir>/box/<measure>.json (see "the eval box" below).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.eval.harness import ItemResult, pair
from rsi.eval.stats import paired_draws

Results = Sequence[ItemResult]
Scale = Callable[[Sequence[ItemResult]], float]

P_S_BANDS = (0.0, 0.25, 0.5, 0.75)  # upper edges of the first four difficulty bands; the fifth is (0.75, 1)


@dataclass(frozen=True)
class Estimate:
    estimate: float
    lower: float  # one-sided lower bound at level alpha
    upper: float  # one-sided upper bound at level alpha
    alpha: float
    n_items: int
    n_train_seeds: int = 1
    scale: str = "accuracy"  # "accuracy": difference of proportions; "ability": difference on the ability scale


def ability_scale(base_results: Results | None = None, table: Any = None) -> Scale | None:
    """results -> ability on the scale of `rsi.eval.ability`: `table` (a `DifficultyTable`), else
    one fitted on `base_results` (the base model on the same generator). None when the module
    is not installed or neither is given."""
    try:
        from rsi.eval import ability
    except ImportError:
        return None
    if table is None:
        if not base_results:
            return None
        table = ability.fit_difficulty(base_results)
    return lambda results: ability.estimate_ability(results, table, n_boot=1).theta


# ------------------------------------------------------------------------ bootstrap

def _quantiles(draws: list[float], alpha: float) -> tuple[float, float]:
    xs = sorted(draws)
    return xs[int(alpha * len(xs))], xs[min(len(xs) - 1, int((1 - alpha) * len(xs)))]


def _ability_draws(cand: Results, base: Results, scale: Scale, n_boot: int, seed: int) -> tuple[float, list[float]]:
    """Point and bootstrap draws of scale(cand) - scale(base); templates are resampled within
    each domain and both models keep the same resampled tasks."""
    def index(results: Results) -> dict[str, dict[str, list[ItemResult]]]:
        out: dict[str, dict[str, list[ItemResult]]] = defaultdict(lambda: defaultdict(list))
        for r in results:
            out[r.domain][r.cluster].append(r)
        return out

    ci, bi = index(cand), index(base)
    pair(list(cand), list(base))  # raises unless both cover the same tasks and seeds
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        c_s: list[ItemResult] = []
        b_s: list[ItemResult] = []
        for d in sorted(ci):
            clusters = sorted(ci[d])
            for cl in (rng.choice(clusters) for _ in clusters):
                c_s += ci[d][cl]
                b_s += bi[d][cl]
        draws.append(scale(c_s) - scale(b_s))
    return scale(cand) - scale(base), draws


def _draws(cand: Results, base: Results, scale: Scale | None, n_boot: int, seed: int) -> tuple[float, list[float], int]:
    if scale is not None:
        point, draws = _ability_draws(cand, base, scale, n_boot, seed)
        return point, draws, len({r.task_id for r in cand})
    items = pair(list(cand), list(base))
    per: dict[str, list[float]] = defaultdict(list)
    for it in items:
        per[it.domain].append(sum(it.cand) / len(it.cand) - sum(it.parent) / len(it.parent))
    point = sum(sum(v) / len(v) for v in per.values()) / len(per)
    return point, paired_draws(items, n_boot, seed)[0], len(items)


def _seeded(cands: Sequence[Results], bases: Sequence[Results], scale: Scale | None, n_boot: int,
            seed: int) -> tuple[float, list[float], int]:
    """Mean over training seeds of (cand_s - base_s), with the seeds resampled in every draw."""
    if not cands or len(cands) != len(bases):
        raise ValueError("need the same non-zero number of training seeds on both sides")
    per = [_draws(c, b, scale, n_boot, seed + 1000 * s) for s, (c, b) in enumerate(zip(cands, bases))]
    rng = random.Random(seed)
    n = len(per)
    draws = [sum(per[rng.randrange(n)][1][b] for _ in range(n)) / n for b in range(n_boot)] if n > 1 else per[0][1]
    return sum(p[0] for p in per) / n, draws, per[0][2]


def _estimate(point: float, draws: list[float], n_items: int, alpha: float, n_seeds: int,
              scale: Scale | None) -> Estimate:
    lo, hi = _quantiles(draws, alpha)
    return Estimate(point, lo, hi, alpha, n_items, n_seeds, "ability" if scale is not None else "accuracy")


def difference(cands: Sequence[Results], bases: Sequence[Results] | Results, *, alpha: float = 0.05,
               n_boot: int = 2000, seed: int = 0, scale: Scale | None = None) -> Estimate:
    """cand - base, averaged over training seeds. `cands` is one result list per training seed;
    `bases` is one list per seed (paired by position) or a single list every seed is compared with."""
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    if bases and isinstance(bases[0], ItemResult):
        bases = [bases] * len(cands)
    point, draws, n = _seeded(cands, bases, scale, n_boot, seed)
    return _estimate(point, draws, n, alpha, len(cands), scale)


# ------------------------------------------------------------------------------ L2a

@dataclass(frozen=True)
class Trend:
    slope: float  # change of the self-gain per generation (least squares)
    lower: float  # one-sided lower bound at level alpha
    alpha: float
    gains: dict[int, Estimate]

    @property
    def not_slowing(self) -> bool:
        """The claim of PLAN §4.9 L2a: the lower bound of the slope is not below 0."""
        return self.lower >= 0


Seeded = Results | Sequence[Results]  # one result list, or one per training seed


def _per_seed(results: Seeded) -> list[Results]:
    if not results:
        raise ValueError("no results")
    return [results] if isinstance(results[0], ItemResult) else list(results)


def _before_after(before: Seeded, after: Seeded) -> tuple[list[Results], list[Results]]:
    """(after, before) per training seed, paired by position: seed s's trained model against the
    model it was trained from as seed s evaluated it. A single `before` list is every seed's."""
    afters, befores = _per_seed(after), _per_seed(before)
    if len(befores) == 1:
        befores = befores * len(afters)
    if len(befores) != len(afters):
        raise ValueError("before and after need the same number of training seeds")
    return afters, befores


def self_gain(before: Seeded, after: Seeded, **kw) -> Estimate:
    """L2a for one generation: score(train(M_g)) - score(M_g) on the same items. `before` /
    `after`: one result list, or one per training seed (paired by position)."""
    return difference(*_before_after(before, after), **kw)


def _slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def self_gain_trend(by_gen: Mapping[int, tuple[Seeded, Seeded]], *, alpha: float = 0.05, n_boot: int = 2000,
                    seed: int = 0, scale: Scale | None = None) -> Trend:
    """Self-gain per generation (`{g: (before, after)}`, each one result list or one per training
    seed) and its slope over g. Every seed of a generation enters the gain - before and after
    paired within the seed - and the seeds are resampled in each draw, so the bound of the slope
    carries the between-seed variation. Needs two generations."""
    gens = sorted(by_gen)
    if len(gens) < 2:
        raise ValueError("a trend needs at least two generations")
    pairs = {g: _before_after(*by_gen[g]) for g in gens}
    per = {g: _seeded(*pairs[g], scale, n_boot, seed + g) for g in gens}
    slopes = [_slope(gens, [per[g][1][b] for g in gens]) for b in range(n_boot)]
    return Trend(_slope(gens, [per[g][0] for g in gens]), _quantiles(slopes, alpha)[0], alpha,
                 {g: _estimate(per[g][0], per[g][1], per[g][2], alpha, len(pairs[g][0]), scale) for g in gens})


# ------------------------------------------------------------------------------ L2b

@dataclass(frozen=True)
class ImproverAbility:
    improver: Estimate  # I(g): the student trained with M_g as proposer and teacher, minus the untrained student
    control: Estimate | None  # the same for the matched-data control
    residual: Estimate | None  # improver - control: quality of proposals and teaching beyond data volume


def improver_ability(base: Results, improver: Sequence[Results], control: Sequence[Results] | None = None,
                     **kw) -> ImproverAbility:
    """L2b at one generation. `base`: the untrained student M_0; `improver` / `control`: the
    trained student, one result list per training seed (paired by position)."""
    return ImproverAbility(
        difference(improver, base, **kw),
        None if control is None else difference(control, base, **kw),
        None if control is None else difference(improver, control, **kw))


@dataclass(frozen=True)
class ExampleStat:
    id: str
    tokens: int  # tokens of the verified solution
    p_s: float  # the student's pass rate on the task: the difficulty, measured with the same student in both arms


@dataclass(frozen=True)
class MatchResult:
    selected: tuple[str, ...]  # ids from the pool
    bands: dict[str, dict[str, float]]  # band -> target_tokens, matched_tokens, n_target, n_matched, n_pool
    ok: bool  # every band within the tolerance


def p_s_band(p_s: float) -> str:
    for i, edge in enumerate(P_S_BANDS):
        if p_s <= edge:
            return f"b{i}"
    return f"b{len(P_S_BANDS)}"


def match_control(target: Sequence[ExampleStat], pool: Sequence[ExampleStat], *, seed: int = 0,
                  tolerance: float = 0.1) -> MatchResult:
    """Choose examples from `pool` (the control's verified data) so that in every difficulty band
    the solution tokens equal the target's (the data M_g produced) within `tolerance`.

    Per band the pool is shuffled (seeded) and examples are taken while they bring the token
    total closer to the target. `ok` is False when some band of the pool is too small: the
    control then needs more search budget."""
    by_band: dict[str, list[ExampleStat]] = defaultdict(list)
    for e in pool:
        by_band[p_s_band(e.p_s)].append(e)
    want: dict[str, list[ExampleStat]] = defaultdict(list)
    for e in target:
        want[p_s_band(e.p_s)].append(e)
    rng = random.Random(seed)
    selected: list[str] = []
    bands: dict[str, dict[str, float]] = {}
    ok = True
    for band in sorted(set(want) | set(by_band)):
        goal = sum(e.tokens for e in want[band])
        have = sorted(by_band[band], key=lambda e: e.id)
        rng.shuffle(have)
        got, n = 0, 0
        for e in have:
            if abs(got + e.tokens - goal) >= abs(got - goal):
                continue  # this one overshoots more than it helps; a shorter one may still fit
            got, n = got + e.tokens, n + 1
            selected.append(e.id)
        bands[band] = {"target_tokens": goal, "matched_tokens": got, "n_target": len(want[band]),
                       "n_matched": n, "n_pool": len(have)}
        ok = ok and abs(got - goal) <= tolerance * goal
    return MatchResult(tuple(selected), bands, ok)


# ------------------------------------------------------------------------------ L2c

L2C_ARMS = ("evolved", "gen0", "random")
SUPPORTED, NOT_SUPPORTED, INCOMPLETE = "supported", "not_supported", "incomplete"


@dataclass(frozen=True)
class BranchPoints:
    vs_gen0: dict[int, Estimate]  # per judged branch point g: evolved strategy - generation-0 strategy
    vs_random: dict[int, Estimate]  # evolved strategy - random-search strategy
    pooled_vs_gen0: Estimate | None  # mean over the judged branch points that have results
    pooled_vs_random: Estimate | None
    n_positive_vs_gen0: int  # judged branch points whose lower bound is above 0
    n_positive_vs_random: int
    branches: tuple[int, ...] = ()  # the planned branch points that are judged
    seeds: int = 0  # the planned training seeds of every arm
    missing: tuple[str, ...] = ()  # what the plan needs and the results lack, e.g. "g3: 1 of 2 seeds"
    same_condition: dict[int, dict[str, Estimate]] = dataclasses.field(default_factory=dict)  # g -> "gen0"/"random"

    @property
    def complete(self) -> bool:
        return bool(self.branches) and self.seeds > 0 and not self.missing

    @property
    def status(self) -> str:
        """E9's success condition: positive against the generation-0 strategy at every planned
        branch point, and better than random search over the branch points together - judged only
        when every planned branch point has every planned seed (else `incomplete`)."""
        if not self.complete:
            return INCOMPLETE
        ok = (self.n_positive_vs_gen0 == len(self.branches) and self.pooled_vs_random is not None
              and self.pooled_vs_random.lower > 0)
        return SUPPORTED if ok else NOT_SUPPORTED

    @property
    def supported(self) -> bool:
        return self.status == SUPPORTED


def branch_points(by_gen: Mapping[int, Mapping[str, Sequence[Results]]], *, branches: Sequence[int], seeds: int,
                  controls: Sequence[int] = (), alpha: float = 0.05, n_boot: int = 2000, seed: int = 0,
                  scale: Scale | None = None) -> BranchPoints:
    """L2c. `by_gen[g]` holds the arms "evolved", "gen0" and "random", each one result list per
    complete training seed (paired by position), all on the same items of that branch point.

    `branches` / `seeds`: the plan - the branch points that are judged and the training seeds
    each of them needs. `controls`: branch points run as same-condition controls (branch point 0,
    where the evolved strategy is the generation-0 strategy); they are reported, not judged.
    Results of a branch point that is neither are ignored (with no plan at all, every branch point
    that is not a control is estimated). The estimates use what is there; the status is
    `incomplete` while anything planned is missing."""
    branches, controls = tuple(sorted(set(branches))), tuple(sorted(set(controls)))
    if set(branches) & set(controls):
        raise ValueError("a branch point is either judged or a same-condition control")
    if seeds < 0:
        raise ValueError("seeds must be >= 0")

    def n_seeds(g: int) -> int:
        arms = by_gen.get(g)
        return min(len(arms[a]) for a in L2C_ARMS) if arms else 0

    missing = tuple(f"g{g}: {n_seeds(g)} of {seeds} seeds" for g in branches if n_seeds(g) < seeds)
    if not branches:
        missing = ("no branch point was planned",)

    def compare(gens: Sequence[int], other: str) -> dict[int, tuple[float, list[float], int]]:
        return {g: _seeded(by_gen[g]["evolved"], by_gen[g][other], scale, n_boot, seed + g) for g in gens}

    # without a plan the estimates cover what is there (never judged: the status stays incomplete)
    judged = [g for g in (branches or sorted(set(by_gen) - set(controls))) if n_seeds(g) > 0]
    out: dict[str, dict[int, Estimate]] = {"gen0": {}, "random": {}}
    pooled: dict[str, Estimate | None] = {"gen0": None, "random": None}
    for other in out:
        per = compare(judged, other)
        for g, (point, draws, n) in per.items():
            out[other][g] = _estimate(point, draws, n, alpha, len(by_gen[g]["evolved"]), scale)
        if per:
            k = len(per)
            draws = [sum(p[1][b] for p in per.values()) / k for b in range(n_boot)]
            pooled[other] = _estimate(sum(p[0] for p in per.values()) / k, draws, sum(p[2] for p in per.values()),
                                      alpha, min(len(by_gen[g]["evolved"]) for g in judged), scale)
    same: dict[int, dict[str, Estimate]] = {}
    for g in (g for g in controls if n_seeds(g) > 0):
        same[g] = {other: _estimate(*compare([g], other)[g], alpha, len(by_gen[g]["evolved"]), scale)
                   for other in ("gen0", "random")}
    return BranchPoints(out["gen0"], out["random"], pooled["gen0"], pooled["random"],
                        sum(e.lower > 0 for e in out["gen0"].values()),
                        sum(e.lower > 0 for e in out["random"].values()),
                        branches, seeds, missing, same)


def depth_arm(arm: str, k: int) -> str:
    """The name under which an L2c arm's model after k generations of its line is stored, for k below the
    plan's depth (the arm's own name is the pre-specified depth)."""
    return f"{arm}_d{k}"


def plan_depth(plan: Mapping[str, Any] | None) -> int:
    return int((plan or {}).get("depth", 1))


def allowed_arms(measure: str, plan: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The arms a measure's models may be entered under: its arms, its extra arms and, for L2c with a
    depth K, the shallower depths of every arm."""
    out = (*MEASURES[measure], *EXTRA_ARMS[measure])
    if measure == "l2c":
        out += tuple(depth_arm(a, k) for k in range(1, plan_depth(plan)) for a in L2C_ARMS)
    return out


def depth_trees(get: Callable[[Sequence[str]], Mapping[int, Mapping[str, Sequence[Results]]]],
                plan: Mapping[str, Any] | None) -> dict[int, dict[int, dict[str, list[Results]]]]:
    """{k: L2c tree under the plain arm names} for the depths k = 1 .. depth-1 of the plan; `get(names)`
    returns the tree of the given arm names."""
    out = {}
    for k in range(1, plan_depth(plan)):
        names = {depth_arm(a, k): a for a in L2C_ARMS}
        out[k] = {g: {names[x]: list(v) for x, v in arms.items() if x in names} for g, arms in get(list(names)).items()}
    return out


def _bp_block(bp: BranchPoints) -> dict[str, Any]:
    asd = dataclasses.asdict
    return {"vs_gen0": {str(g): asd(e) for g, e in bp.vs_gen0.items()},
            "vs_random": {str(g): asd(e) for g, e in bp.vs_random.items()},
            "pooled_vs_gen0": bp.pooled_vs_gen0 and asd(bp.pooled_vs_gen0),
            "pooled_vs_random": bp.pooled_vs_random and asd(bp.pooled_vs_random),
            "n_positive_vs_gen0": bp.n_positive_vs_gen0, "n_positive_vs_random": bp.n_positive_vs_random,
            "missing": list(bp.missing), "complete": bp.complete, "status": bp.status}


# --------------------------------------------------------------------------- plans

MEASURES = {"l2a": ("before", "after"), "l2b": ("base", "improver"), "l2c": L2C_ARMS}  # the arms a seed needs


def plan_path(l2_dir: Path, measure: str) -> Path:
    return Path(l2_dir) / measure / "plan.json"


def load_plan(l2_dir: Path, measure: str) -> dict[str, Any] | None:
    p = plan_path(l2_dir, measure)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def record_plan(l2_dir: Path, measure: str, gens: Sequence[int], seeds: int, controls: Sequence[int] = (),
                depth: int = 1) -> dict:
    """Record what a measure needs before its sub-runs start, merged into what was recorded
    before: generations (branch points) and controls are joined, seeds is the larger number. A
    later call for a subset (resuming one branch point) therefore never lowers the requirement;
    deleting the file does. `depth` (L2c): the generations every arm's line trains from M_g, the
    depth the judgement is made at; it is fixed once recorded."""
    if measure not in MEASURES:
        raise ValueError(f"unknown measure {measure!r}; one of {', '.join(MEASURES)}")
    if seeds < 1 or depth < 1 or any(g < 0 for g in (*gens, *controls)):
        raise ValueError("seeds and depth must be >= 1 and generations >= 0")
    if depth != 1 and measure != "l2c":
        raise ValueError("only L2c has a depth (generations of every branch line)")
    old = load_plan(l2_dir, measure) or {"gens": [], "seeds": 0, "controls": []}
    if old.get("gens") and plan_depth(old) != depth:
        raise ValueError(f"the plan of {measure} was recorded with depth {plan_depth(old)}, asked {depth}: the depth "
                         "the judgement is made at is fixed before the sub-runs start (delete the plan to change it)")
    plan = {"measure": measure, "gens": sorted(set(old["gens"]) | set(gens)), "seeds": max(old["seeds"], seeds),
            "controls": sorted(set(old["controls"]) | set(controls))}
    if measure == "l2c":
        plan["depth"] = depth
    if set(plan["gens"]) & set(plan["controls"]):
        raise ValueError(f"generations {sorted(set(plan['gens']) & set(plan['controls']))} would be both judged and "
                         "same-condition controls")
    p = plan_path(l2_dir, measure)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(plan, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(p)
    return plan


def missing_seeds(tree: Mapping[int, Mapping[str, Sequence[Results]]], plan: Mapping[str, Any] | None) -> list[str]:
    """What `plan` needs and `tree` (complete seeds per generation) lacks; one entry if no plan."""
    if plan is None:
        return ["no plan was recorded (the driver writes it before it starts)"]
    out = []
    for g in sorted({*plan["gens"], *plan.get("controls", ())}):
        have = min((len(v) for v in tree[g].values()), default=0) if g in tree else 0
        if have < plan["seeds"]:
            out.append(f"g{g}: {have} of {plan['seeds']} seeds")
    return out


# ---------------------------------------------------------------------------- report

def load_results(path: Path) -> list[ItemResult]:
    return [ItemResult(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _gdirs(root: Path) -> list[Path]:
    return sorted(root.glob("g[0-9]*"), key=lambda p: int(p.name[1:])) if root.is_dir() else []


def _sdirs(gdir: Path, n_seeds: int | None = None) -> list[Path]:
    return [s for s in sorted(gdir.glob("s[0-9]*"), key=lambda p: int(p.name[1:]))
            if n_seeds is None or int(s.name[1:]) < n_seeds]


def _tree(root: Path, arms: Sequence[str], n_seeds: int | None = None) -> dict[int, dict[str, list[list[ItemResult]]]]:
    """<root>/g<G>/s<S>/<arm>.jsonl -> {G: {arm: [results of seed 0, 1, ...]}}; only seeds with
    every arm, and with `n_seeds` only seeds 0 .. n_seeds-1 (the planned ones)."""
    out: dict[int, dict[str, list[list[ItemResult]]]] = {}
    for gdir in _gdirs(root):
        seeds = [s for s in _sdirs(gdir, n_seeds) if all((s / f"{a}.jsonl").is_file() for a in arms)]
        if seeds:
            out[int(gdir.name[1:])] = {a: [load_results(s / f"{a}.jsonl") for s in seeds] for a in arms}
    return out


def _start(root: Path) -> dict[int, list[ItemResult]]:
    """<root>/g<G>/start.jsonl -> {G: results of M_G}: L2c's branch-point model before any training."""
    return {int(g.name[1:]): load_results(g / "start.jsonl") for g in _gdirs(root) if (g / "start.jsonl").is_file()}


def _costs(root: Path, arms: Sequence[str], n_seeds: int | None = None) -> dict[int, dict[str, dict[int, float]]]:
    """<root>/g<G>/s<S>/<arm>.model.json (written by `rsi.pipeline.meta.evaluate_ckpts`) -> {G: {arm: {S: GPU
    seconds the sub-run consumed to train it}}}; models the sub-run did not train have none."""
    out: dict[int, dict[str, dict[int, float]]] = {}
    for gdir in _gdirs(root):
        for s in _sdirs(gdir, n_seeds):
            for arm in arms:
                p = s / f"{arm}.model.json"
                if p.is_file() and (gpu := json.loads(p.read_text(encoding="utf-8")).get("gpu_s")) is not None:
                    out.setdefault(int(gdir.name[1:]), {}).setdefault(arm, {})[int(s.name[1:])] = float(gpu)
    return out


def run_gpu_seconds(run_root: Path) -> dict[str, Any]:
    """The GPU time a run actually consumed. Returns {"gpu_s", "tokens", "by_kind", "by_state",
    "generations", "source"}.

    For a run in the data-root layout (<data root>/pipeline/<run>) this is the experiment ledger's
    `rsi.orchestrator.ledger.run_spent`: the budget ledgers of every generation of the run - requests,
    training jobs settled on success, error or overrun, the gate's box usage that EVAL settles - and the
    own ledgers of its META trial sub-runs (`<run>.meta-g*`), less what META charged of them to the
    generation (counted once). Elsewhere, or without that module, the run's own generation ledgers are
    summed. `by_state` / `generations` break down the run's own ledgers.

    HOOK: every consumer of "actual GPU time" here - the common evaluation's per-model table
    (`rsi.eval.compare.model_table`), the Level 2 cost blocks and the sub-runs' model entries
    (`rsi.pipeline.meta.evaluate_ckpts`) - reads it through this one function."""
    from rsi.orchestrator.budget import BudgetLedger

    root = Path(run_root)
    by_state: dict[str, float] = {}
    gens: dict[str, float] = {}
    gpu, tokens = 0.0, 0
    for p in sorted(root.glob("orchestrator/gen_[0-9]*/budget.jsonl")):
        g = 0.0
        for state, use in BudgetLedger(p).by_state().items():
            by_state[state] = round(by_state.get(state, 0.0) + use.gpu_s, 6)
            g += use.gpu_s
            tokens += use.tokens
        gens[p.parent.name] = round(g, 6)
        gpu += g
    out = {"gpu_s": round(gpu, 6), "tokens": tokens, "by_kind": {}, "by_state": by_state, "generations": gens,
           "source": "the run's generation ledgers (rsi.eval.l2.run_gpu_seconds)"}
    if root.parent.name == "pipeline":
        try:
            from rsi.orchestrator.ledger import run_spent
        except ImportError:
            return out
        sp = run_spent(root.parent.parent, root.name)
        out |= {"gpu_s": round(sp.gpu_s, 6), "tokens": sp.tokens,
                "by_kind": {k: round(v, 6) for k, v in sp.by_kind.items()},
                "source": f"rsi.orchestrator.ledger.run_spent ({sp.source}: the run and its META trials' sub-runs)"}
    return out


def _efficiency(gpu_s: float, gain_pp: float) -> dict[str, Any] | None:
    """`rsi.orchestrator.ledger.efficiency`: percentage points per GPU-hour (None without that module)."""
    try:
        from rsi.orchestrator.ledger import efficiency
    except ImportError:
        return None
    return efficiency(gpu_s=gpu_s, gain_pp=gain_pp)


def strategy_costs(run_root: Path | None, gens: Sequence[int]) -> dict[int, float]:
    """L2c: what evolving the strategy of branch point g cost - the GPU seconds META of generation g-1
    of the lineage spent on its trials (charged to that generation's ledger as state META)."""
    from rsi.orchestrator.budget import BudgetLedger

    out: dict[int, float] = {}
    if run_root is None:
        return out
    for g in gens:
        p = Path(run_root) / "orchestrator" / f"gen_{g - 1:04d}" / "budget.jsonl"
        if g >= 1 and p.is_file():
            meta = BudgetLedger(p).by_state().get("META")
            out[g] = round(meta.gpu_s, 6) if meta is not None else 0.0
    return out


def gate_pairs(run_root: Path) -> dict[int, tuple[list[ItemResult], list[ItemResult]]]:
    """Per generation that reached EVAL: (parent results, candidate results) on its own gate."""
    from rsi.orchestrator.state_machine import read_envelope
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry

    out = {}
    reg, arts = Registry(run_root), ArtifactStore(run_root)
    try:
        for gdir in sorted((run_root / "orchestrator").glob("gen_[0-9]*")):
            g = int(gdir.name[4:])
            refs = [ref for state, _, ref in reg.done_states(g) if state == "EVAL"]
            if not refs:
                continue
            o = read_envelope(arts, refs[-1])["output"]
            load = lambda ref: [ItemResult(**json.loads(x))  # noqa: E731
                                for x in arts.get_bytes(ref).decode().splitlines() if x.strip()]
            try:
                out[g] = (load(o["parent_results_ref"]), load(o["cand_results_ref"]))
            except (TypeError, ValueError, KeyError):
                continue  # an EVAL whose per-item results are not kept in the run (e.g. the eval box's)
    finally:
        reg.close()
    return out


def _l2a_block(pairs: Mapping[int, tuple[Results, Results]], **kw) -> dict[str, Any]:
    asd = dataclasses.asdict
    if len(pairs) >= 2:
        t = self_gain_trend(pairs, **kw)
        return {"gains": {str(g): asd(e) for g, e in t.gains.items()}, "slope": t.slope,
                "slope_lower": t.lower, "not_slowing": t.not_slowing}
    return {"gains": {str(g): asd(self_gain(b, a, **kw)) for g, (b, a) in pairs.items()}}


def _coverage(tree: Mapping[int, Any], plan: Mapping[str, Any] | None) -> dict[str, Any]:
    missing = missing_seeds(tree, plan)
    return {"plan": plan, "missing": missing, "complete": not missing}


def _gpu_block(costs: Mapping[int, Mapping[str, Mapping[int, float]]],
               extra: Mapping[int, Mapping[str, float]] | None = None) -> dict[str, Any]:
    """Per generation (branch point) and arm: the GPU seconds every training seed's sub-run consumed,
    their mean, and `extra` paid before the arm (L2c evolved: META's trials) added to the mean."""
    out: dict[str, Any] = {}
    for g in sorted(set(costs) | set(extra or {})):
        row = {}
        for arm in sorted(set(costs.get(g, {})) | set((extra or {}).get(g, {}))):
            per = dict(sorted(costs.get(g, {}).get(arm, {}).items()))
            mean = sum(per.values()) / len(per) if per else None
            pre = (extra or {}).get(g, {}).get(arm)
            total = None if mean is None else mean + (pre or 0.0)
            row[arm] = {"gpu_s_per_seed": {str(s): v for s, v in per.items()}, "mean_gpu_s": mean,
                        "strategy_gpu_s": pre, "mean_total_gpu_s": total,
                        "mean_total_gpu_h": None if total is None else round(total / 3600, 6)}
        out[str(g)] = row
    return out


def measure_report(measure: str, tree: Mapping[int, Mapping[str, Sequence[Results]]], plan: Mapping[str, Any] | None,
                   *, control_tree: Mapping[int, Mapping[str, Sequence[Results]]] | None = None,
                   start: Mapping[int, Results] | None = None,
                   costs: Mapping[int, Mapping[str, Mapping[int, float]]] | None = None,
                   extra_costs: Mapping[int, Mapping[str, float]] | None = None,
                   by_depth: Mapping[int, Mapping[int, Mapping[str, Sequence[Results]]]] | None = None,
                   alpha: float = 0.05, n_boot: int = 2000, seed: int = 0, scale: Scale | None = None) -> dict[str, Any]:
    """One measure as plain data - the keys of `report` it fills (l2a; l2b and l2b_coverage; l2c) - from
    its result tree (complete seeds per generation), its plan and, for L2c, the branch points' own
    models (`start`: M_g before training, for each arm's improvement over it). `costs` / `extra_costs`
    add the GPU time every arm actually consumed (`gpu`). `by_depth` (L2c with a depth K): the trees of
    the shallower depths 1 .. K-1 (`depth_trees`)."""
    kw = dict(alpha=alpha, n_boot=n_boot, seed=seed, scale=scale)
    asd = dataclasses.asdict
    out: dict[str, Any] = {}
    key = measure
    if measure == "l2a":
        if not tree:
            return out
        # fixed budget B; every training seed, before and after paired within the seed
        out["l2a"] = _l2a_block({g: (arms["before"], arms["after"]) for g, arms in tree.items()}, **kw) \
            | _coverage(tree, plan)
    elif measure == "l2b":
        if not tree:
            return out
        out["l2b"] = {}
        for g, arms in tree.items():
            ctl = (control_tree or {}).get(g)
            n = len(ctl["control"]) if ctl else 0
            ia = improver_ability(arms["base"][0], arms["improver"], **kw)
            row = {"improver": asd(ia.improver), "control": None, "residual": None}
            if ctl:
                paired = improver_ability(ctl["base"][0], ctl["improver"][:n], ctl["control"], **kw)
                row |= {"control": asd(paired.control), "residual": asd(paired.residual)}
            out["l2b"][str(g)] = row
        out["l2b_coverage"] = _coverage(tree, plan)
        key = "l2b_coverage"
    elif measure == "l2c":
        if not tree and plan is None:
            return out
        plan_kw = dict(branches=plan["gens"] if plan else (), seeds=plan["seeds"] if plan else 0,
                       controls=plan.get("controls", ()) if plan else ())
        bp = branch_points(tree, **plan_kw, **kw)
        missing = list(bp.missing) if plan else ["no plan was recorded (the driver writes it before it starts)"]
        depth = plan_depth(plan)
        out["l2c"] = {**_bp_block(bp),
                      "same_condition": {str(g): {k: asd(e) for k, e in d.items()} for g, d in bp.same_condition.items()},
                      "plan": plan, "missing": missing, "depth": depth, "supported": bp.supported}
        # every depth of the lines, the pre-specified one included; depth 1 is the immediate effect
        levels = {k: _bp_block(branch_points((by_depth or {}).get(k, {}), **plan_kw, **kw)) for k in range(1, depth)}
        levels[depth] = _bp_block(bp)
        out["l2c"]["by_depth"] = {str(k): levels[k] for k in sorted(levels)}
        out["l2c"]["immediate"] = levels[1]
        if start:
            # from the same starting model M_g, at the same training budget: what each strategy added
            gens = sorted(g for g in tree if g in start)
            imp: dict[str, Any] = {}
            for g in gens:
                imp[str(g)] = {arm: asd(difference(tree[g][arm], start[g], **kw)) for arm in L2C_ARMS}
            out["l2c"]["improvement_over_start"] = imp
            out["l2c"]["start_missing"] = [f"g{g}" for g in sorted(set(tree) - set(start))]
    else:
        raise ValueError(f"unknown measure {measure!r}")
    if costs or extra_costs:
        block = out.get(measure) if measure != "l2b" else out.get(key)
        if block is not None:
            block["gpu"] = _gpu_block(costs or {}, extra_costs)
            imp = block.get("improvement_over_start") or {}
            for g, arms in imp.items():  # specialised-accuracy improvement per GPU-hour actually consumed
                for arm, e in arms.items():
                    h = ((block["gpu"].get(g) or {}).get(arm) or {}).get("mean_total_gpu_h")
                    e["per_gpu_h"] = round(e["estimate"] / h, 6) if h else None  # in the estimate's unit
                    if h and e["scale"] == "accuracy":
                        e["efficiency"] = _efficiency(h * 3600, 100 * e["estimate"])
    return out


def report(l2_dir: Path, run_root: Path | None = None, *, alpha: float = 0.05, n_boot: int = 2000, seed: int = 0,
           scale: Scale | None = None, gates: Mapping[int, tuple[Results, Results]] | None = None) -> dict[str, Any]:
    """Every Level 2 measure the files allow, as plain data, on one scale. `gates`: the result
    of `gate_pairs(run_root)` when the caller has it already."""
    kw = dict(alpha=alpha, n_boot=n_boot, seed=seed, scale=scale)
    out: dict[str, Any] = {"alpha": alpha, "n_boot": n_boot, "scale": "ability" if scale is not None else "accuracy"}
    if gates is None and run_root is not None:
        gates = gate_pairs(run_root)
    if gates:
        out["l2a_gate"] = _l2a_block(gates, **kw)  # at each generation's own budget, on its own gate
    for m, arms in MEASURES.items():
        plan = load_plan(l2_dir, m)
        n = plan and plan["seeds"]
        extra: dict[str, Any] = {"costs": _costs(l2_dir / m, (*arms, "control") if m == "l2b" else arms, n)}
        if m == "l2b":
            extra["control_tree"] = _tree(l2_dir / m, (*arms, "control"), n)
        if m == "l2c":
            extra["start"] = _start(l2_dir / m)
            extra["by_depth"] = depth_trees(lambda names: _tree(l2_dir / m, names, n), plan)
            sc = strategy_costs(run_root, sorted(int(p.name[1:]) for p in _gdirs(l2_dir / m)))
            extra["extra_costs"] = {g: {"evolved": c} for g, c in sc.items()}
        out |= measure_report(m, _tree(l2_dir / m, arms, n), plan, **extra, **kw)
    return out


def _stored_scale(l2_dir: Path, gates: Mapping[int, tuple[Results, Results]]) -> Scale | None:
    """The ability scale of a run: the difficulty table in `l2_dir`, fitted once on the base
    model's results on the gate of generation 0 and kept. None if neither exists."""
    try:
        from rsi.eval.ability import DifficultyTable, fit_difficulty
    except ImportError:
        return None
    path = l2_dir / "difficulty_table.json"
    if path.is_file():
        return ability_scale(table=DifficultyTable.from_json(json.loads(path.read_text(encoding="utf-8"))))
    if 0 not in gates:
        return None
    table = fit_difficulty(gates[0][0])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table.to_json(), sort_keys=True), encoding="utf-8")
    return ability_scale(table=table)


# ------------------------------------------------------------- the eval box (isolated runs, formal experiments)
#
# In a run with `eval.isolation.enabled` (the lineages of E8 and E9) a Level 2 measure decides what the
# experiment concludes, so - like the gate - its items, seeds and per-item results exist only in the eval
# box (PLAN §4.9). The drivers train every sub-run first; `rsi.pipeline.meta eval` then only enters each
# model (<measure>/g<G>[/s<S>]/<arm>.model.json: sub-run, checkpoint, served hash, adapter path, conditions,
# the GPU time it took). Once all of them are fixed:
#
#   dev      request   the plan, the conditions, every model, the lineage's configuration -> request-<M>.json
#   evalbox  box       admits every adapter (its sha256 must be the served hash), draws the items of each
#                      generation with a seed keyed by the box secret over ALL served hashes and the
#                      conditions (it exists only once every model is fixed), evaluates every model on them
#                      on the evaluation replicas at the box's pinned configuration, computes the measures,
#                      the calibrated (ability) scale and the paired bounds, and exports only aggregates,
#                      counts and the commitments: per-item results stay in the protected store
#   dev      fetch     the report into <run>/l2/box/<M>.json, which `report` puts into summary.json
#
# The box keeps its own copy of each measure's plan (joined with every request's, never lowered), states the
# seeds the plan needs that are missing, and states when the ability scale is unavailable or fails.

REQUEST_VERSION = 1
EXIT_BOXED = 3
BOX_CHUNK_TASKS = 200
BOX_MAX_FAILED_FRACTION = 0.02
L2_CODE_MODULES = ("rsi.eval.l2", "rsi.eval.ability", "rsi.eval.stats", "rsi.eval.harness", "rsi.eval.holdout_gen")
EXTRA_ARMS = {"l2a": (), "l2b": ("control",), "l2c": ("start",)}  # arms a measure may have beyond MEASURES


class NotIsolated(RuntimeError):
    """The run evaluates on the training side; the measures come from `report` as before."""


def request_path(run_root: Path, measure: str) -> Path:
    return Path(run_root) / "l2" / "box" / f"request-{measure}.json"


def box_report_path(l2_dir: Path, measure: str) -> Path:
    return Path(l2_dir) / "box" / f"{measure}.json"


def outbox_name(lineage: str, measure: str) -> str:
    return f"l2/{lineage}/{measure}.json"


def _model_files(l2_dir: Path, measure: str) -> list[tuple[int, int | None, str, dict]]:
    """(generation, seed or None, arm, entry) of every <measure>/g<G>[/s<S>]/<arm>.model.json."""
    out = []
    for gdir in _gdirs(Path(l2_dir) / measure):
        g = int(gdir.name[1:])
        for p in sorted(gdir.glob("*.model.json")):
            out.append((g, None, p.name[:-len(".model.json")], json.loads(p.read_text(encoding="utf-8"))))
        for s in _sdirs(gdir):
            for p in sorted(s.glob("*.model.json")):
                out.append((g, int(s.name[1:]), p.name[:-len(".model.json")], json.loads(p.read_text(encoding="utf-8"))))
    return out


def build_request(run_root: Path, measure: str, env: Mapping[str, str] | None = None) -> dict:
    """Dev side: what the box is to evaluate for `measure` of the lineage at `run_root` - public facts only.
    Raises `NotIsolated` for a run that evaluates on the training side, ValueError when nothing can be asked."""
    import os

    from rsi.eval.isolation import result_config
    from rsi.orchestrator.config import load_config
    from rsi.pipeline.evaluate import isolation_enabled, lineage_id

    if measure not in MEASURES:
        raise ValueError(f"unknown measure {measure!r}; one of {', '.join(MEASURES)}")
    run_root = Path(run_root)
    cfg, _ = load_config(run_root / "config" / "base.yaml", str(run_root))
    if not isolation_enabled(cfg):
        raise NotIsolated(f"run {run_root.name} evaluates on the training side (eval.isolation.enabled is off)")
    l2_dir = run_root / "l2"
    plan = load_plan(l2_dir, measure)
    if plan is None:
        raise ValueError(f"{measure}: no plan was recorded (the driver writes it before it starts)")
    allowed = allowed_arms(measure, plan)
    models, conditions = [], set()
    for g, s, arm, e in _model_files(l2_dir, measure):
        if arm not in allowed:
            continue
        conditions.add(json.dumps(e.get("conditions"), sort_keys=True))
        models.append({"g": g, "seed": s, "arm": arm, **{k: e.get(k) for k in (
            "run", "ckpt", "served_hash", "path", "gpu_s", "trained_here")}})
    if not models:
        raise ValueError(f"{measure}: no model was entered for the box (rsi.pipeline.meta eval does it under isolation)")
    if len(conditions) != 1:
        raise ValueError(f"{measure}: the models were entered under different conditions {sorted(conditions)}; "
                         "one measure is evaluated on one item set")
    env = os.environ if env is None else env
    urls = [u.strip() for u in (env.get("RSI_EVAL_REPLICA_URLS") or "").split(",") if u.strip()] \
        or list(cfg.eval.isolation.replica_urls or [])
    if not urls:
        raise ValueError("the Level 2 evaluation of an isolated run uses evaluation replicas of their own: name "
                         "them in RSI_EVAL_REPLICA_URLS (or eval.isolation.replica_urls)")
    costs = strategy_costs(run_root, sorted({m["g"] for m in models})) if measure == "l2c" else {}
    return {"v": REQUEST_VERSION, "kind": "l2", "lineage": lineage_id(run_root), "measure": measure,
            "run_root": str(run_root), "config": result_config(cfg), "plan": plan,
            "conditions": json.loads(conditions.pop()), "models": models,
            "strategy_costs": {str(g): c for g, c in costs.items()}, "replica_urls": urls,
            # a run with a target domain: every model also answers the domain's evaluation items in the box
            "domain": cfg.domain_pin() if cfg.domain is not None else None}


def write_request(run_root: Path, measure: str, env: Mapping[str, str] | None = None) -> Path:
    req = build_request(run_root, measure, env)
    path = request_path(run_root, measure)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(req, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    return path


def items_seed(secret: bytes, *, lineage: str, measure: str, gen: int, served: Sequence[str],
               conditions: Mapping[str, Any]) -> Any:
    """The seed of a measure's items at generation `gen`: an HMAC under the box secret of every served hash
    of the measure and its conditions. It cannot exist before all models are fixed, nor outside the box;
    the report carries its commitment."""
    from rsi.eval.holdout_gen import GENERATOR_VERSION
    from rsi.eval.isolation import GateSeed, _prf, commitment_of

    payload = {"lineage": lineage, "measure": measure, "gen": int(gen), "served": sorted(served),
               "conditions": dict(conditions), "generator": GENERATOR_VERSION}
    seed = int.from_bytes(_prf(secret, "l2-items-seed", payload)[:16], "big")
    salt = _prf(secret, "l2-items-commitment-salt", payload)
    return GateSeed(seed, salt.hex(), commitment_of(seed, salt))


def _box_plan(store: Any, lineage: str, measure: str, plan: Mapping[str, Any]) -> dict:
    """The box's own copy of a measure's plan, joined with what a request brings: never lowered."""
    from rsi.eval.isolation import IsolationError

    path = store.path("l2", lineage, measure, "plan.json")
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"gens": [], "seeds": 0, "controls": []}
    new = {"measure": measure, "gens": sorted(set(old["gens"]) | {int(g) for g in plan.get("gens", ())}),
           "seeds": max(int(old["seeds"]), int(plan.get("seeds", 0))),
           "controls": sorted(set(old.get("controls", ())) | {int(g) for g in plan.get("controls", ())})}
    if measure == "l2c":
        if old["gens"] and plan_depth(old) != plan_depth(plan):
            raise IsolationError(f"the box's plan of {measure} has depth {plan_depth(old)}, the request "
                                 f"{plan_depth(plan)}: the depth of the judgement is fixed once recorded")
        new["depth"] = plan_depth(plan)
    if set(new["gens"]) & set(new["controls"]):
        raise IsolationError(f"generations {sorted(set(new['gens']) & set(new['controls']))} would be both judged "
                             "and same-condition controls")
    store.write_json(path, new)
    return new


def l2_code() -> dict[str, str]:
    import hashlib
    import importlib.util

    return {name: hashlib.sha256(Path(importlib.util.find_spec(name).origin).read_bytes()).hexdigest()
            for name in L2_CODE_MODULES}


def _complete(by: Mapping[int, Mapping[str, Mapping[int, Results]]], arms: Sequence[str],
              n_seeds: int) -> dict[int, dict[str, list[Results]]]:
    """{g: {arm: {seed: results}}} -> {g: {arm: [results of the seeds that have every arm, in order]}}."""
    out = {}
    for g, a in by.items():
        seeds = sorted(set.intersection(*(set(a.get(x, {})) for x in arms)))
        seeds = [s for s in seeds if s < n_seeds]
        if seeds:
            out[g] = {x: [a[x][s] for s in seeds] for x in arms}
    return out


def box_measure(store: Any, request: Mapping[str, Any], *, serving: Any, client_factory: Callable[[str], Any],
                spec: Any = None, accept_config: bool = False, accept_code: bool = False, concurrency: int = 256,
                alpha: float = 0.05, n_boot: int = 2000) -> dict:
    """Evaluate a Level 2 request inside the eval box and export the aggregate report (see above). Rerunning
    continues: the admitted copies, the drawn items and finished chunks are reused."""
    import asyncio
    import hashlib
    import time

    from rsi.eval import isolation as iso
    from rsi.eval.ability import DifficultyTable, fit_difficulty
    from rsi.eval.adapter_check import AdapterSpec, verify
    from rsi.eval.holdout_gen import generate
    from rsi.pipeline.evaluate import box_earlier_gate_prompts, prompt_hash
    from rsi.store.schemas import Task, derive_seed

    if request.get("v") != REQUEST_VERSION or request.get("kind") != "l2":
        raise iso.IsolationError(f"not a Level 2 request (v {request.get('v')!r}, kind {request.get('kind')!r})")
    lineage, measure = iso.check_name(request["lineage"], "lineage"), request["measure"]
    if measure not in MEASURES:
        raise iso.IsolationError(f"unknown measure {measure!r}")
    store.ingest_drop()
    pinned = store.pin(f"config/{lineage}", request["config"], accept_change=accept_config)  # the gate's pin
    code = store.pin("evaluator_code/l2", l2_code(), accept_change=accept_code)
    cond = {k: request["conditions"][k] for k in ("split", "n_per_template", "inference_seeds")}
    store.pin(f"l2/{lineage}/{measure}/conditions", cond, accept_change=accept_config)  # one item design per measure
    cfg = iso.config_from_pin(pinned)
    base_model = cfg.base_model
    if spec is None:
        ad = cfg.eval.adapter
        spec = AdapterSpec(rank=ad.rank, lora_alpha=ad.lora_alpha, max_bytes=ad.max_bytes)
    plan = _box_plan(store, lineage, measure, request["plan"])
    allowed = allowed_arms(measure, plan)

    # every model as the box serves it: its own checked copy (or the base model)
    home = store.home.resolve()
    admitted: dict[str, Any] = {}  # label -> Admitted
    models = []
    for m in request["models"]:
        if m["arm"] not in allowed:
            raise iso.IsolationError(f"{measure} has no arm {m['arm']!r}")
        iso.check_name(m["run"], "run")
        if m.get("path") is None:
            label = "base"
        else:
            src = Path(m["path"]).resolve()
            if home == src or home in src.parents:
                raise iso.IsolationError("an adapter path inside the eval home is not a model to evaluate")
            if not m.get("served_hash"):
                raise iso.IsolationError(f"{m['run']}: no served hash for {m['ckpt']}; every adapter is checked against "
                                         "the hash recorded at its BUILD")
            label = f"a-{m['served_hash'][:16]}"
            if label not in admitted:
                adm = serving.admit(src, spec, base_model)
                if adm.sha256 != m["served_hash"]:
                    raise iso.IsolationError(f"{m['run']}: the adapter file of {m['ckpt']} has sha256 {adm.sha256[:16]}, "
                                             f"its run registered {m['served_hash'][:16]}: it changed after BUILD")
                admitted[label] = adm
        models.append({**m, "label": label})
    names = {label: iso.box_adapter_name(a.sha256) for label, a in admitted.items()} | {"base": base_model}
    served = sorted({a.sha256 for a in admitted.values()})

    exclude = box_earlier_gate_prompts(store, lineage, 10 ** 9)
    domain_items = None
    identity = {"served": served, "conditions": cond, "config": pinned, "code": code}
    if cfg.domain is not None:
        from rsi.eval.compare import CompareError, domain_holdout
        from rsi.orchestrator.config import ConfigError
        from rsi.pipeline.evaluate import benchmark_code, box_domain_benchmark
        from rsi.pipeline.runtime import load_domain_benchmark

        try:
            name = box_domain_benchmark(store, request, cfg, load_domain_benchmark)
            domain_items = domain_holdout(name)
        except (ConfigError, CompareError) as e:
            raise iso.IsolationError(str(e)) from e
        if any(prompt_hash(it.prompt) in exclude for it in domain_items):
            raise iso.IsolationError("a fixed domain holdout prompt was already used at a gate")
        identity["domain"] = {"pin": request["domain"], "code": benchmark_code([name]),
                              "items": [(it.item_id, it.cluster, prompt_hash(it.prompt)) for it in domain_items]}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    mdir = store.dir("l2", lineage, measure, key)
    draws = store.path("l2", lineage, measure, "draws.jsonl")
    with store.locked(store.path("l2", lineage, measure, ".draws.lock")):
        rows = store.read_jsonl(draws)
        if not any(r["key"] == key for r in rows):
            store.append_jsonl(draws, {"key": key, "n_models": len(served), "at": time.time()})
            rows = store.read_jsonl(draws)
    budget = iso.BoxBudget.resume(store, mdir / "usage.json")
    from rsi.orchestrator.ledger import entry_remaining

    allowance = entry_remaining()
    initial = budget.spent_gpu_s
    if allowance is not None:
        budget.gpu_s = initial + allowance
    cost_name = hashlib.sha256(f"{lineage}:{measure}:{key}:{time.time_ns()}".encode()).hexdigest()

    def save_usage() -> None:
        budget.save(store, mdir / "usage.json")
        if allowance is not None:
            store.export(f"l2-cost/{cost_name}.json", {"ts": time.time(), "gpu_s": budget.spent_gpu_s - initial})

    inference = cfg.inference.standard.to_inference_config()
    gens = sorted({m["g"] for m in models})
    commitments, n_tasks, n_excluded = {}, {}, {}
    results: dict[int, dict[str, list[ItemResult]]] = {}
    try:
        for g in gens:
            gs = items_seed(store.secret(), lineage=lineage, measure=measure, gen=g, served=served, conditions=cond)
            commitments[str(g)] = gs.commitment
            gdir = store.dir("l2", lineage, measure, key, f"g{g}")
            items_file = gdir / "items.jsonl"
            if items_file.is_file():  # a resumed evaluation: exactly the items it was drawn with
                tasks = [Task.model_validate_json(x) for x in items_file.read_text(encoding="utf-8").splitlines()
                         if x.strip()]
                info = json.loads((gdir / "draw.json").read_text(encoding="utf-8"))
            else:
                drawn = generate(cond["split"], gs.seed, int(cond["n_per_template"]))
                tasks = [t for t in drawn if prompt_hash(t.prompt) not in exclude]
                info = {"excluded": len(drawn) - len(tasks)}
                store.write_json(gdir / "draw.json", info)
                store.write_bytes(items_file, "".join(t.model_dump_json() + "\n" for t in tasks).encode())
            n_tasks[str(g)], n_excluded[str(g)] = len(tasks), info["excluded"]
            seeds = [derive_seed("l2-infer", measure, g, gs.seed, i) for i in range(int(cond["inference_seeds"]))]
            labels = list(dict.fromkeys(m["label"] for m in models if m["g"] == g))
            ckpts = {lab: next(m["ckpt"] for m in models if m["g"] == g and m["label"] == lab) for lab in labels}
            adapters = [lab for lab in labels if lab != "base"]
            step = max(1, serving.max_loras)
            passes = [adapters[i:i + step] for i in range(0, len(adapters), step)] or [[]]
            passes[0] = (["base"] if "base" in labels else []) + passes[0]

            async def run_pass(group: list[str], gdir: Path = gdir, tasks: list = tasks, seeds: list = seeds,
                               ckpts: dict = ckpts) -> dict[str, list[ItemResult]]:
                solvers = {lab: iso.RecordingSolver(client_factory(names[lab]), budget) for lab in group}
                try:
                    return await iso.run_chunks(store, gdir, solvers, {lab: ckpts[lab] for lab in group}, tasks,
                                                inference, seeds, chunk_tasks=BOX_CHUNK_TASKS,
                                                max_failed_fraction=BOX_MAX_FAILED_FRACTION, concurrency=concurrency,
                                                after_chunk=save_usage)
                finally:
                    for s in solvers.values():
                        await s.aclose()

            results[g] = {}
            for group in (p for p in passes if p):
                if not iso.chunks_done(gdir, group, len(tasks), BOX_CHUNK_TASKS):
                    serving.ensure([admitted[x] for x in group if x != "base"], base_model if "base" in group else None)
                results[g] |= asyncio.run(run_pass(group))
        domain_results = (_box_domain(store, request, domain_items, mdir, models, names, admitted, serving,
                                      client_factory, budget, inference, base_model, concurrency, save_usage)
                          if domain_items else None)
    finally:
        save_usage()
        serving.release()
    budget.check(0)
    for a in admitted.values():  # what was served is still what was checked
        verify(a.dir, a.sha256, spec, base_model)

    # the measures, on the accuracy scale and on the calibrated (ability) scale
    by: dict[int, dict[str, dict[int, Results]]] = {}
    start: dict[int, Results] = {}
    costs: dict[int, dict[str, dict[int, float]]] = {}
    for m in models:
        res = results[m["g"]][m["label"]]
        if m["seed"] is None:
            if m["arm"] == "start":
                start[m["g"]] = res
            continue
        by.setdefault(m["g"], {}).setdefault(m["arm"], {})[int(m["seed"])] = res
        if m.get("gpu_s") is not None and m.get("trained_here", True):
            costs.setdefault(m["g"], {}).setdefault(m["arm"], {})[int(m["seed"])] = float(m["gpu_s"])
    tree = _complete(by, MEASURES[measure], plan["seeds"])
    extra: dict[str, Any] = {"costs": costs}
    if measure == "l2b":
        extra["control_tree"] = _complete(by, (*MEASURES[measure], "control"), plan["seeds"])
    if measure == "l2c":
        extra["start"] = start
        extra["by_depth"] = depth_trees(lambda names: _complete(by, names, plan["seeds"]), plan)
        extra["extra_costs"] = {int(g): {"evolved": float(c)} for g, c in (request.get("strategy_costs") or {}).items()}
    kw = dict(alpha=alpha, n_boot=n_boot)
    accuracy = measure_report(measure, tree, plan, **extra, **kw)

    # the calibrated scale: item difficulties fitted on the base model - on the lineage's gate of generation 0
    # when the box has it (the same table as the gate reports), else on the base model's results here
    table, origin, scale_state = None, None, None
    gate_table = store.root / "ability" / lineage / "gate-difficulty.json"
    fitted = mdir / "difficulty.json"
    base_g = [g for g in gens if "base" in results[g]]
    try:
        if gate_table.is_file():
            table = DifficultyTable.from_json(json.loads(gate_table.read_text(encoding="utf-8")))
            origin = "the base model on the lineage's gate of generation 0 (fitted once in the box)"
        elif fitted.is_file():
            table = DifficultyTable.from_json(json.loads(fitted.read_text(encoding="utf-8")))
            origin = "the base model on these items"
        elif base_g:
            table = fit_difficulty(results[base_g[0]]["base"])
            store.write_json(fitted, table.to_json())
            origin = f"the base model on these items (generation {base_g[0]})"
    except ValueError as e:
        table, scale_state = None, {"status": "failed", "reason": f"the item difficulties could not be fitted: {e}"}
    if table is None and scale_state is None:
        scale_state = {"status": "unavailable",
                       "reason": "no difficulty table: the lineage's gate of generation 0 was not evaluated in this box "
                                 "and the base model is not among the evaluated models"}
    ability = None
    if table is not None:
        try:
            ability = measure_report(measure, tree, plan, **extra, **kw, scale=ability_scale(table=table))
            scale_state = {"status": "ok", "origin": origin, "version": table.version}
        except ValueError as e:
            scale_state = {"status": "failed", "reason": f"the ability scale could not be applied: {e}"}

    missing = missing_seeds(tree, plan)
    domain_block = None
    if domain_results is not None and domain_results["failed"]:
        # No arm, even a control, can contribute a score from a partial set of completed requests.
        n, total = domain_results["failed"], domain_results["cells"]
        missing.append(f"domain: {n} of {total} requests failed; rerun to retry failed cells")
        domain_block = {"benchmark": domain_results["benchmark"], "n_items": domain_results["n_items"],
                        "failed": n, "request_failure_rate": n / total, "status": INCOMPLETE,
                        "missing": list(missing)}
        if measure == "l2c":
            domain_block.update(measure_report(measure, {}, plan, **kw))
            domain_block[measure]["missing"] = list(missing)
    elif domain_results is not None:  # the specialised accuracy: the same measures on the domain's items
        dby: dict[int, dict[str, dict[int, Results]]] = {}
        dstart: dict[int, Results] = {}
        for m in models:
            res = domain_results["results"][m["label"]]
            if m["seed"] is None:
                if m["arm"] == "start":
                    dstart[m["g"]] = res
                continue
            dby.setdefault(m["g"], {}).setdefault(m["arm"], {})[int(m["seed"])] = res
        dextra = {**extra, **({"start": dstart, "by_depth": depth_trees(lambda names: _complete(dby, names, plan["seeds"]),
                                                                        plan)} if measure == "l2c" else {})}
        if measure == "l2b":
            dextra["control_tree"] = _complete(dby, (*MEASURES[measure], "control"), plan["seeds"])
        domain_block = {"benchmark": domain_results["benchmark"], "n_items": domain_results["n_items"],
                        **measure_report(measure, _complete(dby, MEASURES[measure], plan["seeds"]), plan, **dextra, **kw)}

    report_ = {
        "v": 1, "kind": "l2", "lineage": lineage, "measure": measure, "per_item": "kept in the eval box",
        "alpha": alpha, "n_boot": n_boot, "plan": plan, "conditions": cond, "commitments": commitments,
        "n_tasks": n_tasks, "n_excluded": n_excluded, "draws": len({r["key"] for r in rows}), "draw_key": key,
        "missing": missing, "complete": not missing,
        "models": [{**{k: m.get(k) for k in ("g", "seed", "arm", "run", "ckpt", "served_hash", "gpu_s")},
                    "evaluated_as": names[m["label"]],
                    **{k: v for k, v in iso.rates(results[m["g"]][m["label"]]).items()
                       if k in ("n", "accuracy", "mean_tokens", "failed", "truncated")}} for m in models],
        **accuracy, "scale": scale_state, "ability": ability, "domain": domain_block, "domain_pin": request.get("domain"),
        "strategy_costs": request.get("strategy_costs") or {}, "usage": budget.usage(),
        "pins": {"config": hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest(),
                 "evaluator_code": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()},
    }
    store.write_json(mdir / "record.json", {"report": report_, "request": dict(request)})
    store.export(outbox_name(lineage, measure), report_)
    return report_


def _box_domain(store: Any, request: Mapping[str, Any], items: Sequence[Any], mdir: Path, models: Sequence[Mapping[str, Any]],
                names: Mapping[str, str], admitted: Mapping[str, Any], serving: Any,
                client_factory: Callable[[str], Any], budget: Any, inference: Any, base_model: str,
                concurrency: int, save_usage: Callable[[], None]) -> dict:
    """Evaluate the protected holdout. Only successful cells of an exact cache match are reused."""
    import asyncio

    from rsi.eval import isolation as iso
    from rsi.eval.benchmarks.runner import evaluate_bench
    from rsi.store.schemas import derive_seed

    name = items[0].benchmark
    seeds = [derive_seed("l2-domain", request["measure"], i) for i in range(int(request["conditions"]["inference_seeds"]))]
    want = {(it.item_id, s): it.cluster for it in items for s in seeds}
    if not want or len(want) != len(items) * len(seeds):
        raise iso.IsolationError("the domain holdout needs unique items and inference seeds")
    ddir = store.dir("l2", *mdir.relative_to(store.root / "l2").parts, "domain")
    out: dict[str, list[ItemResult]] = {}
    labels = list(dict.fromkeys(m["label"] for m in models))
    for lab in labels:
        path = ddir / f"{lab}.jsonl"
        cells = {}
        if path.is_file():
            old = load_results(path)
            if (len(old) != len(want) or {(r.task_id, r.seed): r.cluster for r in old} != want
                    or any(r.domain != name or r.ckpt != lab for r in old)):
                raise iso.IsolationError(f"{path.name} does not match the planned domain items, seeds or model")
            cells = {(r.task_id, r.seed): r for r in old if not r.failed}
            if len(cells) == len(want):
                out[lab] = old
                continue
        budget.check(0)
        serving.ensure([admitted[lab]] if lab != "base" else [], base_model if lab == "base" else None)

        async def one(lab: str = lab, cells: dict = cells) -> list[ItemResult]:
            solver = iso.RecordingSolver(client_factory(names[lab]), budget)
            try:
                for s in seeds:
                    pending = [it for it in items if (it.item_id, s) not in cells]
                    for i in range(0, len(pending), BOX_CHUNK_TASKS):
                        budget.check(0)
                        rows = await evaluate_bench(solver, pending[i:i + BOX_CHUNK_TASKS], inference, [s], lab,
                                                    concurrency=min(concurrency, 64))
                        solver.drain()
                        cells.update({(r.task_id, r.seed): r for r in rows})
                        save_usage()
                        solver.raise_if_exceeded()
                        budget.check(0)
                return [cells[key] for key in want]
            finally:
                await solver.aclose()

        out[lab] = asyncio.run(one())
        store.write_bytes(path, iso.dump_results(out[lab]))
    return {"benchmark": name, "n_items": len(items), "results": out, "cells": len(labels) * len(want),
            "failed": sum(r.failed for rows in out.values() for r in rows)}


def fetch(request_file: Path, home: str | None = None) -> dict:
    """Dev side: the box's report of a request into <run>/l2/box/<measure>.json."""
    from rsi.eval.isolation import eval_home, read_outbox

    req = json.loads(Path(request_file).read_text(encoding="utf-8"))
    h = eval_home(home)
    if h is None:
        raise ValueError("no eval home (set RSI_EVAL_HOME)")
    rep = read_outbox(h, outbox_name(req["lineage"], req["measure"]))
    if (rep.get("kind"), rep.get("lineage"), rep.get("measure")) != ("l2", req["lineage"], req["measure"]):
        raise ValueError("the box's report is not the one of this request")
    if rep.get("domain_pin") != req.get("domain"):
        raise ValueError("the box's report is for another domain profile or data version")
    out = box_report_path(Path(req["run_root"]) / "l2", req["measure"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    return rep


def merge_box(summary: dict, l2_dir: Path) -> dict:
    """The measures the eval box reported (<l2_dir>/box/<measure>.json) into a summary: they replace what
    the training side computed (nothing, in an isolated run), and `box` says how they were obtained -
    commitments, item counts, the plan's missing seeds and whether the calibrated scale was available."""
    for m in MEASURES:
        p = box_report_path(l2_dir, m)
        if not p.is_file():
            continue
        rep = json.loads(p.read_text(encoding="utf-8"))
        for k in (m, f"{m}_coverage"):
            if k in rep:
                summary[k] = rep[k]
        summary.setdefault("box", {})[m] = {k: rep.get(k) for k in (
            "commitments", "n_tasks", "n_excluded", "conditions", "draws", "missing", "complete", "scale", "usage")}
        if rep.get("domain") is not None:
            domain = summary.setdefault("domain", {"pin": rep.get("domain_pin")})
            if (domain["pin"] != rep.get("domain_pin")
                    or any(k in domain and domain[k] != rep["domain"][k] for k in ("benchmark", "n_items"))):
                raise ValueError("cannot merge Level 2 domain results from different holdouts")
            domain.update({k: v for k, v in rep["domain"].items() if k in ("benchmark", "n_items", m, f"{m}_coverage")})
            if rep["domain"].get("failed"):
                domain.setdefault("failures", {})[m] = {k: rep["domain"][k] for k in
                                                        ("failed", "request_failure_rate", "missing", "status")}
        if rep.get("ability"):
            ab = summary.setdefault("ability", {"alpha": rep.get("alpha"), "n_boot": rep.get("n_boot"),
                                                "scale": "ability"})
            ab.update({k: v for k, v in rep["ability"].items()})
    return summary


def _box_main(a: argparse.Namespace) -> int:
    import os

    from rsi.eval import isolation as iso
    from rsi.eval.adapter_check import AdapterRejected
    from rsi.serve.client import Client

    request = json.loads(Path(a.request).read_text(encoding="utf-8"))
    env = os.environ
    urls = tuple(u.strip() for u in (env.get("RSI_EVAL_REPLICA_URLS") or "").split(",") if u.strip()) \
        or tuple(request.get("replica_urls") or ())
    conc = int(env.get("RSI_MAX_CONCURRENCY") or 256)
    old_umask = os.umask(0o077)
    try:
        if not urls:
            raise iso.IsolationError("no evaluation replicas: name them in RSI_EVAL_REPLICA_URLS")
        store = iso.ProtectedStore.open(a.home)
        serve_dir = Path(env.get("RSI_EVAL_SERVE_DIR") or store.home / "serve")
        serving = iso.BoxServing(urls, serve_dir, (env.get("RSI_EVAL_SERVE_PREFIX") or str(serve_dir)).rstrip("/"),
                                 max_loras=int(env.get("RSI_MAX_LORAS") or 2))
        rep = box_measure(store, request, serving=serving,
                          client_factory=lambda model: Client(list(urls), max_concurrency=conc, model=model,
                                                              meter_dir=False if "RSI_ENTRY_GPU_S" in env else None),
                          accept_config=a.accept_config, accept_code=a.accept_code, concurrency=conc,
                          n_boot=a.n_boot)
    except (iso.IsolationError, AdapterRejected) as e:
        print(f"eval box: {e}", file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)
    print(f"eval box: {rep['measure']} of {rep['lineage']} ({'complete' if rep['complete'] else 'incomplete'}, "
          f"scale {rep['scale']['status']}) exported to {store.outbox / outbox_name(rep['lineage'], rep['measure'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.eval.l2", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("plan", help="record (merge into) what a measure needs, before its sub-runs start")
    sp.add_argument("--dir", required=True, help="directory of the L2 results (<run root>/l2)")
    sp.add_argument("--measure", required=True, choices=sorted(MEASURES))
    sp.add_argument("--gens", required=True, help='generations (branch points) that are judged, e.g. "1 2 3"')
    sp.add_argument("--seeds", type=int, required=True, help="training seeds of every arm")
    sp.add_argument("--controls", default="", help="branch points run as same-condition controls (L2c: 0)")
    sp.add_argument("--depth", type=int, default=1, help="L2c: generations of every branch line (the judged depth)")
    sp = sub.add_parser("report")
    sp.add_argument("--run-root", default=None, help="data root of the run (adds the gain measured by its gates)")
    sp.add_argument("--dir", default=None, help="directory of the L2 results (default: <run root>/l2)")
    sp.add_argument("--out", default=None, help="default: <dir>/summary.json")
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--n-boot", type=int, default=2000)
    sp.add_argument("--raw", action="store_true", help="accuracy differences only, no ability scale")
    sp = sub.add_parser("request", help="dev side, isolated run: the box request of a measure (exit 3, its path "
                                        "on stdout); exit 0 when the run evaluates on the training side")
    sp.add_argument("--run-root", required=True)
    sp.add_argument("--measure", required=True, choices=sorted(MEASURES))
    sp = sub.add_parser("box", help="eval box: evaluate a Level 2 request, export the aggregate report")
    sp.add_argument("--request", required=True)
    sp.add_argument("--home", default=None, help="eval home (default: $RSI_EVAL_HOME)")
    sp.add_argument("--accept-config", action="store_true",
                    help="replace the box's pinned configuration / item conditions (an operator decision)")
    sp.add_argument("--accept-code", action="store_true", help="replace the pinned code hashes (an operator decision)")
    sp.add_argument("--n-boot", type=int, default=2000)
    sp = sub.add_parser("fetch", help="dev side: the box's report into <run>/l2/box/")
    sp.add_argument("--request", required=True)
    sp.add_argument("--home", default=None, help="eval home as this container sees it (default: $RSI_EVAL_HOME)")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        try:
            plan = record_plan(Path(a.dir), a.measure, [int(g) for g in a.gens.split()], a.seeds,
                               [int(g) for g in a.controls.split()], depth=a.depth)
        except ValueError as e:
            print(f"rsi.eval.l2: {e}", file=sys.stderr)
            return 64
        print(json.dumps(plan, sort_keys=True))
        return 0
    if a.cmd == "request":
        try:
            path = write_request(Path(a.run_root), a.measure)
        except NotIsolated as e:
            print(f"rsi.eval.l2: {e}; the measures are computed by `report`", file=sys.stderr)
            return 0
        except (ValueError, OSError) as e:
            print(f"rsi.eval.l2: {e}", file=sys.stderr)
            return 1
        print(f"rsi.eval.l2: {a.measure} of an isolated run is evaluated in the eval box; request {path}",
              file=sys.stderr)
        print(f"request {path}")
        return EXIT_BOXED
    if a.cmd == "box":
        return _box_main(a)
    if a.cmd == "fetch":
        try:
            rep = fetch(Path(a.request), a.home)
        except (ValueError, OSError) as e:
            print(f"rsi.eval.l2: {e}", file=sys.stderr)
            return 1
        print(json.dumps({k: rep.get(k) for k in ("lineage", "measure", "complete", "missing", "scale", "commitments")},
                         indent=1, sort_keys=True))
        return 0
    if a.dir is None and a.run_root is None:
        ap.error("give --run-root or --dir")
    l2_dir = Path(a.dir) if a.dir else Path(a.run_root) / "l2"
    run_root = Path(a.run_root) if a.run_root else None
    gates = gate_pairs(run_root) if run_root is not None else {}
    summary = report(l2_dir, run_root, alpha=a.alpha, n_boot=a.n_boot, gates=gates)
    scale = None if a.raw else _stored_scale(l2_dir, gates)
    if scale is not None:
        summary["ability"] = report(l2_dir, run_root, alpha=a.alpha, n_boot=a.n_boot, scale=scale, gates=gates)
    merge_box(summary, l2_dir)
    out = Path(a.out) if a.out else l2_dir / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
