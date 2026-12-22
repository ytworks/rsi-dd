"""Meta-Improvement Controller (docs/PLAN.md §4.8): the current model proposes changes to the
training strategy, the changes are tried on a small budget, and one is inherited only if it
measurably beats the current strategy.

One generation, in order:

1. `build_prompt` - the whitelist of fields with the current values, an aggregate capability
   profile and the measured gains of earlier strategy changes. Nothing per-item goes in.
2. `MetaController.propose` - the model answers with K changes as JSON. `parse_candidates`
   treats the answer as untrusted data: it is only ever read by a JSON decoder (no eval, no
   code execution), it has a size limit, duplicate and unknown keys are errors, and every
   value must pass `StrategySpace`. A malformed candidate is dropped with its reason; nothing
   is repaired.
3. `plan_trials` - the incumbent, the accepted candidates and one random-search strategy
   (uniform over the schema, seeded) get the same budget: `budget_fraction` (10%) of the
   generation budget in total, split evenly. The random strategy is the baseline that
   separates "the model's proposals help" from "any exploration helps".
4. `MetaController.run` - every trial goes through the `MetaDevGuard`. The trial runner is
   injected; its per-item results stay inside the guard and this module sees rounded
   aggregates only.
5. `decide` - the challenger with the best meta_dev score is adopted iff the bootstrap lower
   bound of its paired improvement over the incumbent is above 0. The bound is taken at
   `alpha / number of challengers` (picking the best of several needs the correction) and on
   the guard's 0.5 pp grid, so the exact bound has to reach 0.25 pp: stricter than "> 0",
   never looser. Every trial starts from the same model with the same nominal budget; with the
   GPU time each trial actually used (`costs`), the gain counts only at a comparable measured
   budget, and a challenger at most as accurate (paired lower bound above -1 pp) for at least 20 %
   less GPU time is adopted through the efficiency route (dev instruction 2/2 item 6). Otherwise
   the incumbent stays.
6. Proposals with their rejection reasons, the plan, the trial results and the decision
   (including whether the adopted strategy came from the model or from random search) are
   written to the registry as immutable, content-addressed records.

Reruns: ids of runs and trials depend on (generation, incumbent, strategy, seed) and not on
the budget, so a rerun of an interrupted stage asks the guard the same questions and gets the
stored answers.
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from rsi.eval.harness import ItemResult
from rsi.meta.bandit import ChoiceBandit
from rsi.meta.guard import DEFAULT_MAX_QUERIES, AggregateComparison, AggregateScore, MetaDevGuard, QueryLimitExceeded
from rsi.meta.strategy_schema import SPACE, SchemaError, Strategy, StrategySpace, _show
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, InferenceConfig, Record, Role, content_hash, derive_seed

MAX_OUTPUT_CHARS = 20_000
MAX_INT_DIGITS = 18
MAX_NESTING = 6  # the expected answer nests 4 deep
RAW_EXCERPT_CHARS = 200
MIN_GROUP_TASKS = 5  # profile groups with fewer tasks are left out of the prompt
MAX_GROUPS = 32

INCUMBENT, MODEL, RANDOM = "incumbent", "model", "random"


# ------------------------------------------------------------------- records

class MetaProposal(Record):
    gen: int
    run_id: str
    index: int  # position in the model's answer; -1: about the answer as a whole
    source: str  # "model" or "random"
    accepted: bool
    reason: str = ""  # why it was rejected
    strategy_id: str | None = None
    changes: dict[str, int | float | str] | None = None  # canonical difference from the incumbent
    raw: str = ""  # first characters of the untrusted text it was read from
    raw_hash: str = ""


class PlannedTrial(Record):
    trial_id: str
    strategy_id: str
    source: str  # "incumbent", "model" or "random"


class MetaTrialPlan(Record):
    gen: int
    run_id: str
    incumbent_id: str
    fraction: float
    generation_gpu_s: float | None
    generation_tokens: int | None
    total_gpu_s: float | None
    total_tokens: int | None
    trial_gpu_s: float | None  # the budget of each trial
    trial_tokens: int | None
    random_sampler: str  # "uniform" or "bandit"
    trials: tuple[PlannedTrial, ...]


class MetaTrialResult(Record):
    gen: int
    run_id: str
    trial_id: str
    strategy_id: str
    source: str
    ok: bool
    error: str = ""  # exception type of a failed trial
    n_items: int | None = None
    score_pp: float | None = None  # meta_dev accuracy on the guard's 0.5 pp grid


class MetaDecision(Record):
    gen: int
    run_id: str
    incumbent_id: str
    next_id: str  # the strategy to use from here on; the incumbent unless `adopted`
    adopted: bool
    adopted_source: str | None = None  # "model" or "random"
    best_id: str | None = None  # challenger with the best meta_dev score
    best_source: str | None = None
    incumbent_score_pp: float | None = None
    best_score_pp: float | None = None
    estimate_pp: float | None = None  # paired improvement of the best challenger
    lower_pp: float | None = None  # its one-sided lower bound at `alpha_per_comparison`
    alpha: float
    alpha_per_comparison: float | None = None
    n_challengers: int = 0
    n_trials_ok: int = 0
    n_proposals_rejected: int = 0
    queries_used: int = 0
    reason: str


# ---------------------------------------------------------------- data types

@dataclass(frozen=True)
class Budget:
    """GPU-seconds and tokens; None means unlimited."""

    gpu_s: float | None = None
    tokens: int | None = None


TrialRunner = Callable[[Strategy, Budget], Sequence[ItemResult]]
"""Runs one strategy within a budget and returns per-item results on meta_dev. Every trial of
a generation must cover the same tasks and inference seeds (the comparison is paired). The
runner owns the evaluation settings and seeds; nothing in a strategy can change them."""


class CompletionClient(Protocol):
    async def complete(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                       role: Role = Role.student, level: int = 0, ckpt: str = "",
                       messages: list[dict] | None = None, tools: list[dict] | None = None) -> Attempt: ...


@dataclass(frozen=True)
class Candidate:
    index: int
    source: str
    strategy: Strategy | None = None
    changes: dict[str, Any] | None = None
    reason: str = ""
    raw: str = ""
    raw_hash: str = ""

    @property
    def accepted(self) -> bool:
        return self.strategy is not None


@dataclass(frozen=True)
class Trial:
    trial_id: str
    source: str
    strategy: Strategy
    budget: Budget


@dataclass(frozen=True)
class TrialPlan:
    gen: int
    trials: tuple[Trial, ...]  # the incumbent first
    fraction: float
    generation: Budget
    total: Budget
    per_trial: Budget

    @property
    def incumbent(self) -> Trial:
        return self.trials[0]

    @property
    def challengers(self) -> tuple[Trial, ...]:
        return self.trials[1:]


@dataclass(frozen=True)
class PastTrial:
    """One earlier strategy trial as the prompt shows it."""

    gen: int
    source: str
    changes: dict[str, Any]
    gain_pp: float  # meta_dev score minus the score of the incumbent of that generation
    adopted: bool


@dataclass(frozen=True)
class Verdict:
    adopted: Trial | None
    reason: str
    best: Trial | None = None
    comparison: AggregateComparison | None = None
    alpha_per_comparison: float | None = None


@dataclass(frozen=True)
class MetaConfig:
    k: int = 4  # candidates asked from the model
    budget_fraction: float = 0.10  # of the generation budget, for all trials together
    alpha: float = 0.05  # one-sided level of the adoption test, over all challengers
    n_boot: int = 2000
    max_queries: int = DEFAULT_MAX_QUERIES  # meta_dev queries per generation
    history_limit: int = 12  # earlier trials shown in the prompt
    max_output_chars: int = MAX_OUTPUT_CHARS
    inference: InferenceConfig = InferenceConfig(reasoning_effort=0.7, max_tokens=4096)

    def __post_init__(self) -> None:
        if self.k < 1 or not 0 < self.budget_fraction <= 1 or not 0 < self.alpha < 0.5 or self.n_boot < 1:
            raise ValueError("invalid meta config")
        if self.max_queries < self.k + 3:  # k candidates + random + incumbent, and one comparison
            raise ValueError("max_queries must be at least k + 3")


@dataclass(frozen=True)
class MetaResult:
    next_strategy: Strategy  # the incumbent unless `adopted`
    adopted: bool
    adopted_source: str | None
    decision: MetaDecision
    plan: TrialPlan
    n_challengers_run: int


# -------------------------------------------------------------------- prompt

_LABEL = re.compile(r"[A-Za-z0-9_.\-]{1,32}\Z")
_GROUP_METRICS = ("n_tasks", "n_attempts", "pass_rate", "truncation_rate", "mean_tokens", "mean_p_s",
                  "frac_always_solved", "frac_never_solved")
_GROUPINGS = ("by_domain", "by_kind", "by_difficulty")
_TEACHER_METRICS = ("n_tasks", "n_solved")


def _numbers(obj: Any, names: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, Mapping):
        for name in names:
            v = obj.get(name)
            if type(v) in (int, float) and math.isfinite(v):
                out[name] = v if type(v) is int else float(f"{v:.4g}")
    return out


def aggregate_profile(profile: Any) -> dict[str, Any]:
    """The aggregate part of a capability profile (the shape `rsi.pipeline.analyze` writes).

    Only a fixed set of metric names is copied and only finite numbers; group labels must be
    short identifiers and a group needs at least `MIN_GROUP_TASKS` tasks. Free text (the
    profile's "hint"), lists and any other key are left out, so task ids, prompts or answers
    cannot reach the prompt through the profile."""
    out: dict[str, Any] = {}
    if not isinstance(profile, Mapping):
        return out
    if overall := _numbers(profile.get("overall"), _GROUP_METRICS):
        out["overall"] = overall
    for grouping in _GROUPINGS:
        groups = profile.get(grouping)
        if not isinstance(groups, Mapping):
            continue
        kept = {}
        for label in sorted(k for k in groups if isinstance(k, str) and _LABEL.match(k))[:MAX_GROUPS]:
            row = _numbers(groups[label], _GROUP_METRICS)
            if row.get("n_tasks", 0) >= MIN_GROUP_TASKS:
                kept[label] = row
        if kept:
            out[grouping] = kept
    if teacher := _numbers(profile.get("teacher"), _TEACHER_METRICS):
        out["teacher"] = teacher
    return out


def _history_lines(space: StrategySpace, history: Sequence[PastTrial]) -> list[str]:
    lines = []
    for h in history:
        try:
            changes = {name: space.check_value(name, value) for name, value in h.changes.items()}
        except SchemaError:  # written under an older whitelist
            continue
        if h.source not in (MODEL, RANDOM) or type(h.gain_pp) not in (int, float) or not math.isfinite(h.gain_pp):
            continue
        lines.append(f"{int(h.gen)} | {h.source} | {json.dumps(changes, sort_keys=True)} | {h.gain_pp:+.1f} | "
                     f"{'adopted' if h.adopted else 'not adopted'}")
    return lines


def build_prompt(*, space: StrategySpace, incumbent: Strategy, k: int, profile: Any = None,
                 history: Sequence[PastTrial] = (), status: Mapping[str, Any] | None = None) -> str:
    """The proposal prompt. Everything in it is either fixed text, a validated strategy value
    or a number from `aggregate_profile` / the guard's rounded scores."""
    fields = "\n".join(f"{r['field']} | {r['type']} | {r['allowed']} | {json.dumps(r['current'])} | {r['doc']}"
                       for r in space.table(incumbent))
    past = _history_lines(space, history)
    state = ""
    if status is not None:
        state = (f"\nThe evaluation of the last generation's candidate "
                 f"{'confirmed an improvement' if status.get('promoted') else 'did not confirm an improvement'} (training "
                 f"goes on from that candidate either way); generations since the last confirmed improvement: "
                 f"{int(status.get('consecutive_rejections') or 0)}.\n")
    return f"""You are tuning the training strategy of a self-improvement loop. In each generation a language model \
proposes practice tasks, a higher-compute "teacher" configuration of the same model solves the tasks the student \
fails, a deterministic verifier checks the solutions, the most useful verified solutions are selected and the model \
is fine-tuned on them. Propose changes to the strategy that will make the next round of training improve the model \
more for the same compute.

## Strategy fields
These are the only settings that exist. Evaluation, verification, promotion rules and compute budgets are fixed and \
cannot be changed.
field | type | allowed values | current value | meaning
{fields}

## Capability profile of the current model (aggregate statistics)
{json.dumps(aggregate_profile(profile), sort_keys=True)}
{state}
## Earlier strategy changes and their measured effect
Effect: accuracy change in percentage points on a development set, in a small-budget trial against the strategy that \
was current at the time. "random" rows come from random search, not from a model.
generation | proposed by | changes | effect | outcome
{chr(10).join(past) if past else "(none yet)"}

## Your answer
Propose {k} different candidates. A candidate changes a few fields of the current strategy.
Answer with one JSON object and nothing else, in exactly this form:
{{"candidates": [{{"changes": {{"<field A>": <value>}}}}, {{"changes": {{"<field B>": <value>, "<field C>": <value>}}}}]}}
Rules: only the field names listed above; each value of the listed type and inside the allowed values; no other keys, \
no comments, no explanations. A candidate that breaks a rule is discarded as a whole."""


# -------------------------------------------------------------------- parser

class _Malformed(ValueError):
    pass


def _reject_constant(name: str) -> Any:
    raise _Malformed(f"non-finite number {name}")


def _parse_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise _Malformed("number out of range")
    return value


def _parse_int(text: str) -> int:
    if len(text.lstrip("-")) > MAX_INT_DIGITS:
        raise _Malformed(f"integer with more than {MAX_INT_DIGITS} digits")
    return int(text)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _Malformed(f"duplicate key {_show(key)}")
        out[key] = value
    return out


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_keys, parse_constant=_reject_constant,
                            parse_float=_parse_float, parse_int=_parse_int)


def _load_single_object(text: str) -> dict[str, Any]:
    """The one JSON object in `text`. Text around it (a code fence, a sentence) is ignored as
    long as it holds no bracket; a second JSON value or unbalanced brackets are errors."""
    start = text.find("{")
    if start < 0:
        raise _Malformed("no JSON object")
    depth = 0
    for ch in text:  # counted before decoding, so the decoder never recurses deeply
        depth += (ch in "{[") - (ch in "}]")
        if depth > MAX_NESTING:
            raise _Malformed(f"nested deeper than {MAX_NESTING}")
    try:
        obj, end = _DECODER.raw_decode(text, start)
    except _Malformed:
        raise
    except RecursionError:  # unreachable behind the depth check; kept as a second line
        raise _Malformed("nesting too deep") from None
    except ValueError as e:
        raise _Malformed(f"not valid JSON ({type(e).__name__})") from None
    if any(ch in text[:start] + text[end:] for ch in "{}[]"):
        raise _Malformed("text with brackets outside the JSON object")
    return obj


def _excerpt(text: str) -> str:
    return text[:RAW_EXCERPT_CHARS]


def parse_candidates(text: Any, *, space: StrategySpace, incumbent: Strategy, k: int,
                     max_chars: int = MAX_OUTPUT_CHARS) -> list[Candidate]:
    """Read the model's answer. Returns one `Candidate` per entry it looked at, accepted (with a
    validated strategy) or rejected (with the reason); entries with `index` -1 are about the
    answer as a whole. At most `k` candidates are accepted; a candidate equal to the incumbent
    or to an earlier candidate is rejected."""
    def whole(reason: str) -> Candidate:
        raw = text if isinstance(text, str) else ""
        return Candidate(-1, MODEL, reason=f"output: {reason}", raw=_excerpt(raw), raw_hash=content_hash(raw))

    if not isinstance(text, str):
        return [whole(f"expected text, got {type(text).__name__}")]
    if len(text) > max_chars:
        return [whole(f"{len(text)} characters, the limit is {max_chars}")]
    try:
        obj = _load_single_object(text)
    except _Malformed as e:
        return [whole(str(e))]
    unknown = sorted(set(obj) - {"candidates"})
    if unknown:
        return [whole(f"unknown key {_show(unknown[0])} (allowed: 'candidates')")]
    items = obj.get("candidates")
    if not isinstance(items, list):
        return [whole("'candidates' must be a list")]
    if not items:
        return [whole("no candidates")]

    out: list[Candidate] = []
    seen = {incumbent.strategy_id: "the current strategy"}
    for i, item in enumerate(items[:k]):
        raw = json.dumps(item, sort_keys=True)
        kw = dict(raw=_excerpt(raw), raw_hash=content_hash(raw))
        reason, strategy = "", None
        if not isinstance(item, dict):
            reason = f"expected an object, got {type(item).__name__}"
        elif extra := sorted(set(item) - {"changes"}):
            reason = f"unknown key {_show(extra[0])} (allowed: 'changes')"
        elif "changes" not in item:
            reason = "missing key 'changes'"
        else:
            try:
                strategy = space.apply(incumbent, item["changes"])
            except SchemaError as e:
                reason = str(e)
            else:
                if strategy.strategy_id in seen:
                    reason, strategy = f"same as {seen[strategy.strategy_id]}", None
        if strategy is None:
            out.append(Candidate(i, MODEL, reason=f"candidate {i}: {reason}", **kw))
        else:
            seen[strategy.strategy_id] = f"candidate {i}"
            out.append(Candidate(i, MODEL, strategy=strategy, changes=strategy.diff_from(incumbent), **kw))
    if len(items) > k:
        out.append(whole(f"{len(items) - k} candidates beyond the limit of {k} were ignored"))
    return out


# ------------------------------------------------------------------ planning

def draw_random(space: StrategySpace, rng: random.Random, taken: set[str],
                choose: Callable[[str, tuple, random.Random], Any] | None = None) -> Strategy | None:
    """A random-search strategy that is not one of `taken` (strategy ids)."""
    for _ in range(20):
        s = space.sample(rng, choose)
        if s.strategy_id not in taken:
            return s
    return None


def trial_id_for(gen: int, incumbent: Strategy, strategy: Strategy, seed: int) -> str:
    return content_hash(["meta-trial", gen, incumbent.strategy_id, strategy.strategy_id, seed])


def plan_trials(*, gen: int, seed: int, incumbent: Strategy, challengers: Sequence[tuple[str, Strategy]],
                generation: Budget, fraction: float = 0.10, available: Budget | None = None) -> TrialPlan:
    """Equal budgets for the incumbent and every challenger `(source, strategy)`.

    Total = `fraction` of the generation budget per resource, lowered to `available` when that
    is smaller; each trial gets total / number of trials (tokens rounded down). An unlimited
    generation budget (None) gives unlimited trials unless `available` bounds them."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    entries = [(INCUMBENT, incumbent), *challengers]
    ids = [s.strategy_id for _, s in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("the same strategy is planned twice")

    def cap(part, limit):
        return part if limit is None else limit if part is None else min(part, limit)

    avail = available or Budget()
    total = Budget(
        gpu_s=cap(None if generation.gpu_s is None else fraction * generation.gpu_s, avail.gpu_s),
        tokens=cap(None if generation.tokens is None else int(fraction * generation.tokens), avail.tokens))
    n = len(entries)
    per = Budget(gpu_s=None if total.gpu_s is None else total.gpu_s / n,
                 tokens=None if total.tokens is None else int(total.tokens) // n)
    trials = tuple(Trial(trial_id_for(gen, incumbent, s, seed), source, s, per) for source, s in entries)
    return TrialPlan(gen, trials, fraction, generation, total, per)


# ------------------------------------------------------------------ decision

SAME_BUDGET_TOLERANCE = 0.25  # an accuracy gain counts at the same budget only up to this much more measured GPU time
EFFICIENCY_SAVING = 0.2  # the efficiency route: at least this share less measured GPU time than the incumbent
EFFICIENCY_MARGIN_PP = 1.0  # ... at an accuracy whose paired lower bound is above minus this


def decide(plan: TrialPlan, scores: Mapping[str, AggregateScore], guard: MetaDevGuard, *, alpha: float = 0.05,
           n_boot: int = 2000, seed: int = 0, costs: Mapping[str, float] | None = None) -> Verdict:
    """Adopt a challenger by its measured gain at the same measured budget, or by the same accuracy for
    clearly less GPU time (dev instruction 2/2 item 6; every trial starts from the same model).

    `scores` holds the trials that succeeded, by trial id. Accuracy route: the challenger with the
    highest score (ties: the cheaper by measured GPU seconds `costs`, then the smaller strategy id) is
    compared with the incumbent (one guard query) at `alpha` divided by the number of planned
    challengers, and adopted iff the lower bound of its paired improvement is above 0 - and, with
    `costs`, its trial used at most `SAME_BUDGET_TOLERANCE` more GPU time than the incumbent's (a gain
    bought with more compute is not a better way of improving). Efficiency route, with `costs` only, when
    the first does not adopt: the best-scoring challenger that used at most 1 - `EFFICIENCY_SAVING` of the
    incumbent's GPU time is adopted iff its paired lower bound is above -`EFFICIENCY_MARGIN_PP`."""
    inc = plan.incumbent
    if inc.trial_id not in scores:
        return Verdict(None, "kept: the incumbent's trial failed, nothing to compare with")
    ok = [t for t in plan.challengers if t.trial_id in scores]
    if not ok:
        return Verdict(None, "kept: no challenger trial succeeded")
    cost = (lambda t: float(costs.get(t.trial_id, math.inf))) if costs is not None else (lambda t: 0.0)
    best = min(ok, key=lambda t: (-scores[t.trial_id].score_pp, cost(t), t.strategy.strategy_id))
    b, i = scores[best.trial_id].score_pp, scores[inc.trial_id].score_pp
    a = alpha / len(plan.challengers)
    inc_cost = cost(inc)
    reason = f"kept: the best challenger scored {b:.1f}, the incumbent {i:.1f}"
    verdict = Verdict(None, reason, best)
    if b > i:
        try:
            cmp = guard.compare(best.trial_id, inc.trial_id, alpha=a, n_boot=n_boot, seed=seed)
        except ValueError as e:  # not the same tasks and seeds as the incumbent's trial
            return Verdict(None, f"kept: the best challenger's results are not paired with the incumbent's "
                                 f"({type(e).__name__})", best, None, a)
        same_budget = costs is None or cost(best) <= inc_cost * (1 + SAME_BUDGET_TOLERANCE)
        if cmp.lower_pp > 0 and same_budget:
            return Verdict(best, f"adopted: improvement {cmp.estimate_pp:+.1f} pp, lower bound {cmp.lower_pp:+.1f} "
                                 f"pp at alpha {a:g}" + _cost_note(cost(best), inc_cost, costs), best, cmp, a)
        why = (f"lower bound {cmp.lower_pp:+.1f} pp at alpha {a:g} is not above 0" if cmp.lower_pp <= 0 else
               f"it used {cost(best) / inc_cost:.2f}x the incumbent's GPU time" if inc_cost > 0 else "no cost")
        verdict = Verdict(None, f"kept: improvement {cmp.estimate_pp:+.1f} pp, {why}", best, cmp, a)
    if costs is not None and inc_cost > 0:
        cheap = [t for t in ok if cost(t) <= inc_cost * (1 - EFFICIENCY_SAVING)]
        if cheap:
            e = min(cheap, key=lambda t: (-scores[t.trial_id].score_pp, cost(t), t.strategy.strategy_id))
            try:
                cmp = guard.compare(e.trial_id, inc.trial_id, alpha=a, n_boot=n_boot, seed=seed)
            except ValueError:
                return verdict
            if cmp.lower_pp > -EFFICIENCY_MARGIN_PP:
                return Verdict(e, f"adopted (efficiency): {cost(e) / inc_cost:.2f}x the incumbent's GPU time at "
                                  f"{cmp.estimate_pp:+.1f} pp, lower bound {cmp.lower_pp:+.1f} pp above "
                                  f"-{EFFICIENCY_MARGIN_PP:g} at alpha {a:g}", e, cmp, a)
            verdict = Verdict(None, verdict.reason + f"; the cheapest-route challenger's lower bound "
                                                     f"{cmp.lower_pp:+.1f} pp is not above -{EFFICIENCY_MARGIN_PP:g}",
                              verdict.best or e, verdict.comparison or cmp, a)
    return verdict


def _cost_note(cost: float, inc_cost: float, costs: Mapping[str, float] | None) -> str:
    return "" if costs is None or inc_cost <= 0 else f", at {cost / inc_cost:.2f}x the incumbent's GPU time"


# ------------------------------------------------------------------- history

def load_history(registry: Registry, space: StrategySpace, before_gen: int, limit: int = 12) -> list[PastTrial]:
    """Earlier challenger trials with their gain over the incumbent of their generation, oldest
    first, at most the `limit` most recent. Built from this module's records only."""
    if limit <= 0:
        return []
    decisions = {d.run_id: d for d in registry.iter_records(MetaDecision) if d.gen < before_gen}
    changes: dict[tuple[str, str], dict] = {}
    for p in registry.iter_records(MetaProposal):
        if p.run_id in decisions and p.accepted and p.strategy_id and p.changes is not None:
            changes[(p.run_id, p.strategy_id)] = p.changes
    out: dict[tuple[int, str], PastTrial] = {}
    for r in registry.iter_records(MetaTrialResult):
        d = decisions.get(r.run_id)
        if d is None or not r.ok or r.source == INCUMBENT or r.score_pp is None or d.incumbent_score_pp is None:
            continue
        ch = changes.get((r.run_id, r.strategy_id))
        if ch is None:
            continue
        try:
            ch = {name: space.check_value(name, value) for name, value in ch.items()}
        except SchemaError:
            continue
        out[(r.gen, r.strategy_id)] = PastTrial(r.gen, r.source, ch, r.score_pp - d.incumbent_score_pp,
                                                d.adopted and d.next_id == r.strategy_id)
    return sorted(out.values(), key=lambda h: (h.gen, h.source, json.dumps(h.changes, sort_keys=True)))[-limit:]


# ---------------------------------------------------------------- controller

class MetaController:
    def __init__(self, registry: Registry | None, guard_dir: str | Path, *, space: StrategySpace = SPACE,
                 config: MetaConfig = MetaConfig(), bandit: ChoiceBandit | None = None, read_only: bool = False):
        """`guard_dir` holds the meta_dev query ledgers (one file per generation). `bandit`
        biases the random-search draw (with what it saw in earlier generations) and is updated
        by `run`; saving it is the caller's job.
        `read_only` (replays): nothing is written, the guard only serves stored answers and the
        bandit is left alone. `registry=None` also writes no records."""
        self.registry, self.guard_dir, self.space, self.config = registry, Path(guard_dir), space, config
        self.bandit, self.read_only = bandit, read_only

    def _put(self, record: Record) -> None:
        if self.registry is not None and not self.read_only:
            self.registry.put(record)

    def history(self, gen: int) -> list[PastTrial]:
        if self.registry is None:
            return []
        return load_history(self.registry, self.space, gen, self.config.history_limit)

    async def propose(self, client: CompletionClient, *, gen: int, ckpt: str, seed: int, incumbent: Strategy,
                      profile: Any = None, status: Mapping[str, Any] | None = None) -> list[Candidate]:
        """Ask the current model for `config.k` candidates. A failed request gives one rejected
        entry and no candidates; it never raises (except for cancellation)."""
        prompt = build_prompt(space=self.space, incumbent=incumbent, k=self.config.k, profile=profile,
                              history=self.history(gen), status=status)
        try:
            att = await client.complete(task_id=f"meta-propose-{content_hash([gen, prompt])}", prompt=prompt,
                                        config=self.config.inference, seed=derive_seed(seed, "meta-propose"),
                                        role=Role.student, level=0, ckpt=ckpt)
            text = att.text
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - without proposals the incumbent and random search still run
            return [Candidate(-1, MODEL, reason=f"output: request failed ({type(e).__name__})")]
        return parse_candidates(text, space=self.space, incumbent=incumbent, k=self.config.k,
                                max_chars=self.config.max_output_chars)

    def run(self, *, gen: int, seed: int, incumbent: Strategy, candidates: Sequence[Candidate],
            runner: TrialRunner, generation: Budget, available: Budget | None = None,
            costs: Mapping[str, float] | None = None) -> MetaResult:
        """Plan, run and judge the trials for `candidates` (the output of `propose`), and write
        the records. `available`: what the caller can still spend, if less than the plan's share.
        A failed trial drops its candidate; a failed incumbent trial, an exhausted meta_dev
        query cap or a zero budget keeps the incumbent."""
        cfg, space = self.config, self.space
        incumbent = space.validate(incumbent.values)
        run_id = content_hash(["meta-run", gen, incumbent.strategy_id, seed])
        taken = {incumbent.strategy_id}
        proposals: list[Candidate] = []
        accepted: list[Candidate] = []
        for c in candidates:
            c = self._recheck(c, incumbent, taken, len(accepted))
            if c.accepted:
                taken.add(c.strategy.strategy_id)
                accepted.append(c)
            proposals.append(c)
        rand = draw_random(space, random.Random(derive_seed(seed, "meta-random-search", gen)), taken,
                           self.bandit.chooser(before_gen=gen) if self.bandit is not None else None)
        if rand is not None:
            proposals.append(Candidate(0, RANDOM, strategy=rand, changes=rand.diff_from(incumbent)))
        for c in proposals:
            self._put(MetaProposal(gen=gen, run_id=run_id, index=c.index, source=c.source, accepted=c.accepted,
                                   reason=c.reason, strategy_id=c.strategy.strategy_id if c.accepted else None,
                                   changes=c.changes if c.accepted else None, raw=c.raw, raw_hash=c.raw_hash))

        challengers = [(MODEL, c.strategy) for c in accepted] + ([(RANDOM, rand)] if rand is not None else [])
        plan = plan_trials(gen=gen, seed=seed, incumbent=incumbent, challengers=challengers, generation=generation,
                           fraction=cfg.budget_fraction, available=available)
        self._put(MetaTrialPlan(
            gen=gen, run_id=run_id, incumbent_id=incumbent.strategy_id, fraction=plan.fraction,
            generation_gpu_s=generation.gpu_s, generation_tokens=generation.tokens, total_gpu_s=plan.total.gpu_s,
            total_tokens=plan.total.tokens, trial_gpu_s=plan.per_trial.gpu_s, trial_tokens=plan.per_trial.tokens,
            random_sampler="bandit" if self.bandit is not None else "uniform",
            trials=tuple(PlannedTrial(trial_id=t.trial_id, strategy_id=t.strategy.strategy_id, source=t.source)
                         for t in plan.trials)))

        guard = MetaDevGuard(self.guard_dir, gen, max_queries=cfg.max_queries, read_only=self.read_only)
        scores: dict[str, AggregateScore] = {}
        try:
            by_trial = None if costs is None else {t.trial_id: costs[t.strategy.strategy_id] for t in plan.trials
                                                   if t.strategy.strategy_id in costs}
            verdict = self._trials(plan, runner, guard, scores, run_id) or decide(
                plan, scores, guard, alpha=cfg.alpha, n_boot=cfg.n_boot, seed=derive_seed(seed, "meta-bootstrap"),
                costs=by_trial)
        except QueryLimitExceeded as e:
            verdict = Verdict(None, f"kept: {e}")
        finally:
            guard.forget()

        inc_score = scores.get(plan.incumbent.trial_id)
        best, cmp, adopted = verdict.best, verdict.comparison, verdict.adopted
        decision = MetaDecision(
            gen=gen, run_id=run_id, incumbent_id=incumbent.strategy_id,
            next_id=(adopted.strategy if adopted else incumbent).strategy_id, adopted=adopted is not None,
            adopted_source=adopted.source if adopted else None,
            best_id=best.strategy.strategy_id if best else None, best_source=best.source if best else None,
            incumbent_score_pp=inc_score.score_pp if inc_score else None,
            best_score_pp=scores[best.trial_id].score_pp if best else None,
            estimate_pp=cmp.estimate_pp if cmp else None, lower_pp=cmp.lower_pp if cmp else None,
            alpha=cfg.alpha, alpha_per_comparison=verdict.alpha_per_comparison, n_challengers=len(plan.challengers),
            n_trials_ok=len(scores), n_proposals_rejected=sum(not c.accepted for c in proposals),
            queries_used=guard.n_queries, reason=verdict.reason)
        self._put(decision)

        if self.bandit is not None and not self.read_only and inc_score is not None:
            for t in plan.challengers:
                if t.trial_id in scores:
                    self.bandit.observe(t.trial_id, gen, t.strategy.diff_from(incumbent),
                                        scores[t.trial_id].score_pp > inc_score.score_pp)
        return MetaResult((adopted.strategy if adopted else incumbent), adopted is not None,
                          adopted.source if adopted else None, decision, plan,
                          sum(t.trial_id in scores for t in plan.challengers))

    def _recheck(self, c: Candidate, incumbent: Strategy, taken: set[str], n_accepted: int) -> Candidate:
        """Validate an accepted candidate once more: whatever reaches a trial passed the schema here,
        also when `candidates` did not come from `parse_candidates`."""
        if not c.accepted:
            return c
        reason = ""
        try:
            strategy = self.space.validate(c.strategy.values)
        except (SchemaError, AttributeError, TypeError) as e:
            reason = str(e) if isinstance(e, SchemaError) else f"not a strategy ({type(e).__name__})"
        else:
            if c.source != MODEL:
                reason = f"unexpected source {_show(c.source)}"
            elif strategy.strategy_id in taken:
                reason = "same as the current strategy or an earlier candidate"
            elif n_accepted >= self.config.k:
                reason = f"beyond the limit of {self.config.k} candidates"
        if reason:
            return replace(c, strategy=None, changes=None, reason=f"candidate {c.index}: {reason}")
        return replace(c, strategy=strategy, changes=strategy.diff_from(incumbent))

    def _trials(self, plan: TrialPlan, runner: TrialRunner, guard: MetaDevGuard,
                scores: dict[str, AggregateScore], run_id: str) -> Verdict | None:
        """Run the planned trials, filling `scores`. Returns a verdict when the search cannot go on."""
        if plan.per_trial.gpu_s == 0 or plan.per_trial.tokens == 0:
            return Verdict(None, "kept: no budget for trials")
        new = sum(not guard.has_score(t.trial_id) for t in plan.trials)
        if new and not self.read_only and guard.remaining < new + 1:
            return Verdict(None, f"kept: {new + 1} meta_dev queries needed, {guard.remaining} left in this generation")
        for t in plan.trials:
            kw = dict(gen=plan.gen, run_id=run_id, trial_id=t.trial_id, strategy_id=t.strategy.strategy_id,
                      source=t.source)
            try:
                score = guard.run_trial(t.trial_id, lambda t=t: runner(t.strategy, t.budget))
            except QueryLimitExceeded:
                raise
            except Exception as e:  # noqa: BLE001 - PLAN §5 META: a failed trial drops its candidate
                self._put(MetaTrialResult(ok=False, error=type(e).__name__, **kw))
                if t.source == INCUMBENT:
                    break
                continue
            scores[t.trial_id] = score
            self._put(MetaTrialResult(ok=True, n_items=score.n_items, score_pp=score.score_pp, **kw))
        return None

    def propose_and_run(self, client: CompletionClient, *, gen: int, ckpt: str, seed: int, incumbent: Strategy,
                        runner: TrialRunner, generation: Budget, profile: Any = None,
                        status: Mapping[str, Any] | None = None, available: Budget | None = None) -> MetaResult:
        """`propose` then `run`, for callers that are not inside an event loop."""
        candidates = asyncio.run(self.propose(client, gen=gen, ckpt=ckpt, seed=seed, incumbent=incumbent,
                                              profile=profile, status=status))
        return self.run(gen=gen, seed=seed, incumbent=incumbent, candidates=candidates, runner=runner,
                        generation=generation, available=available)
