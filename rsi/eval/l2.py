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

    python -m rsi.eval.l2 plan --dir DIR --measure l2a|l2b|l2c --gens "G ..." --seeds N [--controls "G ..."]
    python -m rsi.eval.l2 report --run-root <data root of the run> [--dir DIR] [--out FILE]

`plan` records (merges into) a measure's plan; the drivers call it first. `report` reads
<dir>/{l2a,l2b,l2c}/g<G>/s<S>/<arm>.jsonl (default dir: <run root>/l2), adds the
per-generation gain measured by each generation's own gate, and writes <dir>/summary.json,
which `rsi status` shows. The ability scale is used in addition when the base model's gate
results of generation 0 are there (the difficulty table is kept in <dir>/difficulty_table.json).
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


# --------------------------------------------------------------------------- plans

MEASURES = {"l2a": ("before", "after"), "l2b": ("base", "improver"), "l2c": L2C_ARMS}  # the arms a seed needs


def plan_path(l2_dir: Path, measure: str) -> Path:
    return Path(l2_dir) / measure / "plan.json"


def load_plan(l2_dir: Path, measure: str) -> dict[str, Any] | None:
    p = plan_path(l2_dir, measure)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def record_plan(l2_dir: Path, measure: str, gens: Sequence[int], seeds: int, controls: Sequence[int] = ()) -> dict:
    """Record what a measure needs before its sub-runs start, merged into what was recorded
    before: generations (branch points) and controls are joined, seeds is the larger number. A
    later call for a subset (resuming one branch point) therefore never lowers the requirement;
    deleting the file does."""
    if measure not in MEASURES:
        raise ValueError(f"unknown measure {measure!r}; one of {', '.join(MEASURES)}")
    if seeds < 1 or any(g < 0 for g in (*gens, *controls)):
        raise ValueError("seeds must be >= 1 and generations >= 0")
    old = load_plan(l2_dir, measure) or {"gens": [], "seeds": 0, "controls": []}
    plan = {"measure": measure, "gens": sorted(set(old["gens"]) | set(gens)), "seeds": max(old["seeds"], seeds),
            "controls": sorted(set(old["controls"]) | set(controls))}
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


def _tree(root: Path, arms: Sequence[str], n_seeds: int | None = None) -> dict[int, dict[str, list[list[ItemResult]]]]:
    """<root>/g<G>/s<S>/<arm>.jsonl -> {G: {arm: [results of seed 0, 1, ...]}}; only seeds with
    every arm, and with `n_seeds` only seeds 0 .. n_seeds-1 (the planned ones)."""
    out: dict[int, dict[str, list[list[ItemResult]]]] = {}
    for gdir in sorted(root.glob("g[0-9]*"), key=lambda p: int(p.name[1:])):
        seeds = [s for s in sorted(gdir.glob("s[0-9]*"), key=lambda p: int(p.name[1:]))
                 if all((s / f"{a}.jsonl").is_file() for a in arms)
                 and (n_seeds is None or int(s.name[1:]) < n_seeds)]
        if seeds:
            out[int(gdir.name[1:])] = {a: [load_results(s / f"{a}.jsonl") for s in seeds] for a in arms}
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


def report(l2_dir: Path, run_root: Path | None = None, *, alpha: float = 0.05, n_boot: int = 2000, seed: int = 0,
           scale: Scale | None = None, gates: Mapping[int, tuple[Results, Results]] | None = None) -> dict[str, Any]:
    """Every Level 2 measure the files allow, as plain data, on one scale. `gates`: the result
    of `gate_pairs(run_root)` when the caller has it already."""
    kw = dict(alpha=alpha, n_boot=n_boot, seed=seed, scale=scale)
    asd = dataclasses.asdict
    out: dict[str, Any] = {"alpha": alpha, "n_boot": n_boot, "scale": "ability" if scale is not None else "accuracy"}
    if gates is None and run_root is not None:
        gates = gate_pairs(run_root)

    def l2a(pairs: Mapping[int, tuple[Results, Results]]) -> dict[str, Any]:
        if len(pairs) >= 2:
            t = self_gain_trend(pairs, **kw)
            return {"gains": {str(g): asd(e) for g, e in t.gains.items()}, "slope": t.slope,
                    "slope_lower": t.lower, "not_slowing": t.not_slowing}
        return {"gains": {str(g): asd(self_gain(b, a, **kw)) for g, (b, a) in pairs.items()}}

    def coverage(measure: str, tree: Mapping[int, Any]) -> dict[str, Any]:
        plan = load_plan(l2_dir, measure)
        missing = missing_seeds(tree, plan)
        return {"plan": plan, "missing": missing, "complete": not missing}

    if gates:
        out["l2a_gate"] = l2a(gates)  # at each generation's own budget, on its own gate
    plans = {m: load_plan(l2_dir, m) for m in MEASURES}
    if a := _tree(l2_dir / "l2a", MEASURES["l2a"], plans["l2a"] and plans["l2a"]["seeds"]):
        # fixed budget B; every training seed, before and after paired within the seed
        out["l2a"] = l2a({g: (arms["before"], arms["after"]) for g, arms in a.items()}) | coverage("l2a", a)
    b = _tree(l2_dir / "l2b", MEASURES["l2b"], plans["l2b"] and plans["l2b"]["seeds"])
    if b:
        out["l2b"] = {}
        with_control = _tree(l2_dir / "l2b", ("base", "improver", "control"), plans["l2b"] and plans["l2b"]["seeds"])
        for g, arms in b.items():
            ctl = with_control.get(g)
            n = len(ctl["control"]) if ctl else 0
            ia = improver_ability(arms["base"][0], arms["improver"], **kw)
            row = {"improver": asd(ia.improver), "control": None, "residual": None}
            if ctl:
                paired = improver_ability(ctl["base"][0], ctl["improver"][:n], ctl["control"], **kw)
                row |= {"control": asd(paired.control), "residual": asd(paired.residual)}
            out["l2b"][str(g)] = row
        out["l2b_coverage"] = coverage("l2b", b)
    pc = plans["l2c"]
    c = _tree(l2_dir / "l2c", L2C_ARMS, pc and pc["seeds"])
    if c or pc is not None:
        bp = branch_points(c, branches=pc["gens"] if pc else (), seeds=pc["seeds"] if pc else 0,
                           controls=pc.get("controls", ()) if pc else (), **kw)
        missing = list(bp.missing) if pc else ["no plan was recorded (the driver writes it before it starts)"]
        out["l2c"] = {"vs_gen0": {str(g): asd(e) for g, e in bp.vs_gen0.items()},
                      "vs_random": {str(g): asd(e) for g, e in bp.vs_random.items()},
                      "pooled_vs_gen0": bp.pooled_vs_gen0 and asd(bp.pooled_vs_gen0),
                      "pooled_vs_random": bp.pooled_vs_random and asd(bp.pooled_vs_random),
                      "n_positive_vs_gen0": bp.n_positive_vs_gen0, "n_positive_vs_random": bp.n_positive_vs_random,
                      "same_condition": {str(g): {k: asd(e) for k, e in d.items()} for g, d in bp.same_condition.items()},
                      "plan": pc, "missing": missing, "complete": bp.complete,
                      "status": bp.status, "supported": bp.supported}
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
    sp = sub.add_parser("report")
    sp.add_argument("--run-root", default=None, help="data root of the run (adds the gain measured by its gates)")
    sp.add_argument("--dir", default=None, help="directory of the L2 results (default: <run root>/l2)")
    sp.add_argument("--out", default=None, help="default: <dir>/summary.json")
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--n-boot", type=int, default=2000)
    sp.add_argument("--raw", action="store_true", help="accuracy differences only, no ability scale")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        try:
            plan = record_plan(Path(a.dir), a.measure, [int(g) for g in a.gens.split()], a.seeds,
                               [int(g) for g in a.controls.split()])
        except ValueError as e:
            print(f"rsi.eval.l2: {e}", file=sys.stderr)
            return 64
        print(json.dumps(plan, sort_keys=True))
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
    out = Path(a.out) if a.out else l2_dir / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
