"""META stage: `rsi.meta.controller.MetaController` behind the orchestrator's stage interface
(`rsi.orchestrator.stages.MetaController`).

Two strategy representations meet here. The orchestrator stores `StrategySpec`
(`rsi.orchestrator.config`); the controller searches `rsi.meta.strategy_schema.Strategy`.

* `strategy_from_spec` reads a whitelisted field from the spec's typed field where one exists
  (`TYPED_FIELDS`), else from `<section>.params[<name>]`, else it is the whitelist default.
  (`curriculum.params.n_proposals`, which the PROPOSE stage lets override `n_tasks`, is read
  first when set.) The result is validated: a spec outside the whitelist ranges cannot be
  searched from.
* `spec_for_strategy` writes only the fields that differ from the base spec, to the same
  places, and leaves everything else of the base untouched (`params` it does not own, the
  typed fields outside the whitelist). The incumbent therefore maps to its own spec id.

Trials: `trial_runner(ctx, trial)` gets a context of its own - `strategy_id` of the trial's
spec, a work directory per trial, one seed shared by all trials of the generation, and a
`TrialMeter` as budget. The meter refuses spending beyond the trial's share and forwards
accepted charges to the stage budget, so pipeline code that charges `ctx.budget` works
unchanged. The runner is not told which trial is the incumbent or where a candidate came from.

META is never forced: generations the gate did not confirm better neither force it nor stop the
lineage (review of 2026-12-07); the model trains on from every built candidate.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rsi.eval.harness import ItemResult
from rsi.meta.bandit import ChoiceBandit
from rsi.meta.controller import Budget, CompletionClient, MetaConfig, MetaController, trial_id_for
from rsi.meta.strategy_schema import SPACE, SchemaError, Strategy, StrategySpace
from rsi.orchestrator.budget import Allotment, BudgetExceeded, Usage
from rsi.orchestrator.config import StrategySpec, StrategyStore
from rsi.orchestrator.stages import MetaInput, MetaOutput, StageContext
from rsi.store.registry import Registry
from rsi.store.schemas import Record, derive_seed

# whitelist field -> (section, typed field) of StrategySpec that already holds it
TYPED_FIELDS: dict[str, tuple[str, str]] = {
    "curriculum.n_proposals": ("curriculum", "n_tasks"),
    "teacher.max_tokens_per_task": ("teacher", "b_max_tokens"),
    "train.learning_rate": ("train", "learning_rate"),
}
PARAMS_OVERRIDE = frozenset({"curriculum.n_proposals"})  # `params[<name>]`, when set, wins over the typed field
_EPS = 1e-9


def strategy_from_spec(spec: StrategySpec, space: StrategySpace = SPACE) -> Strategy:
    """The point of the strategy space a spec stands for. Raises `SchemaError` if it is outside."""
    d = spec.model_dump(mode="json")
    values = {}
    for name, field in space.fields.items():
        section, key = name.split(".", 1)
        params = d[section]["params"]
        if name in TYPED_FIELDS and not (name in PARAMS_OVERRIDE and key in params):
            typed_section, typed_key = TYPED_FIELDS[name]
            values[name] = d[typed_section][typed_key]
        else:
            values[name] = params.get(key, field.default)
    return space.validate(values)


def spec_for_strategy(base: StrategySpec, strategy: Strategy, space: StrategySpace = SPACE) -> StrategySpec:
    """`base` with the whitelisted fields set to `strategy`; `base` itself when nothing differs."""
    strategy = space.validate(strategy.values)
    changed = set(strategy.diff_from(strategy_from_spec(base, space)))
    if not changed:
        return base
    mix = {n for n in space.fields if n.startswith("curriculum.mix_")}
    if changed & mix:  # the mix is canonical only as a whole
        changed |= mix
    d = base.model_dump(mode="json")
    for name in sorted(changed):
        section, key = name.split(".", 1)
        if name in TYPED_FIELDS:
            typed_section, typed_key = TYPED_FIELDS[name]
            d[typed_section][typed_key] = strategy[name]
        if name not in TYPED_FIELDS or (name in PARAMS_OVERRIDE and key in d[section]["params"]):
            d[section]["params"][key] = strategy[name]
    d["parent_id"] = base.strategy_id
    spec = StrategySpec.model_validate(d)
    if strategy_from_spec(spec, space) != strategy:
        raise RuntimeError("strategy does not survive the round trip through StrategySpec")
    return spec


class TrialMeter:
    """Budget of one trial: its own cap in front of the stage budget (same interface as `StageBudget`)."""

    def __init__(self, parent: Any, limit: Budget, scope: str):
        self._parent, self._limit, self._scope = parent, limit, scope
        self.state, self.input_hash = getattr(parent, "state", ""), getattr(parent, "input_hash", "")
        self.spent = Usage()

    def _own(self):
        yield "gpu_s", self._limit.gpu_s, self.spent.gpu_s
        yield "tokens", self._limit.tokens, self.spent.tokens

    def check(self, *, gpu_s: float = 0.0, tokens: int = 0) -> None:
        if gpu_s < 0 or tokens < 0:
            raise ValueError("charges must be non-negative")
        req = {"gpu_s": gpu_s, "tokens": tokens}
        for resource, limit, spent in self._own():
            if limit is not None and spent + req[resource] > limit + _EPS:
                raise BudgetExceeded(self._scope, resource, limit, spent, req[resource])
        self._parent.check(gpu_s=gpu_s, tokens=tokens)

    def charge(self, *, gpu_s: float = 0.0, tokens: int = 0) -> None:
        self.check(gpu_s=gpu_s, tokens=tokens)
        self._parent.charge(gpu_s=gpu_s, tokens=tokens)
        self.spent = self.spent + Usage(gpu_s, tokens)

    def settled(self, key: str) -> bool:
        """Whether the spending entered under `key` is in the parent's ledger (`StageBudget.settled`).
        A parent without settlement knows no keys: then nothing counts as settled."""
        f = getattr(self._parent, "settled", None)
        return False if f is None else bool(f(key))

    def settle(self, key: str | None = None, *, gpu_s: float = 0.0, tokens: int = 0) -> None:
        """Enter spending that has already happened (`StageBudget.settle`) in the parent and in this
        trial, whatever the limits say; then raise `BudgetExceeded` if the parent or this trial is
        now past a limit. A key the parent has entered already is not counted again here either."""
        if gpu_s < 0 or tokens < 0:
            raise ValueError("charges must be non-negative")
        prior = list(self._own())
        parent_settle = getattr(self._parent, "settle", None)
        error: BudgetExceeded | None = None
        if parent_settle is None:  # an older parent: it can only be charged (and may refuse)
            self._parent.charge(gpu_s=gpu_s, tokens=tokens)
            entered = True
        else:
            before = getattr(self._parent, "spent", None)
            try:
                parent_settle(key, gpu_s=gpu_s, tokens=tokens)
            except BudgetExceeded as e:
                error = e
            after = getattr(self._parent, "spent", None)
            # the parent skips a key it has entered before; then this trial must not count it either
            entered = key is None or before is None or after != before or not (gpu_s or tokens)
        if entered:
            self.spent = self.spent + Usage(gpu_s, tokens)
        if error is not None:
            raise error
        if not entered:
            return
        req = {"gpu_s": gpu_s, "tokens": tokens}
        for resource, limit, spent in prior:
            if limit is not None and spent + req[resource] > limit + _EPS:
                raise BudgetExceeded(self._scope, resource, limit, spent, req[resource])

    def remaining(self) -> Allotment:
        left = self._parent.remaining().model_dump()
        for resource, limit, spent in self._own():
            if limit is not None:
                own = max(limit - spent, 0)
                left[resource] = own if left[resource] is None else min(left[resource], own)
        return Allotment(gpu_s=left["gpu_s"], tokens=None if left["tokens"] is None else int(left["tokens"]))


@dataclass(frozen=True)
class StageTrial:
    trial_id: str
    strategy: Strategy  # validated point of the strategy space
    spec: StrategySpec  # the same strategy as the orchestrator stores it (`ctx.strategy_id`)
    budget: Budget  # also enforced by `ctx.budget`


StageTrialRunner = Callable[[StageContext, StageTrial], Sequence[ItemResult]]
"""Trains with the trial's strategy inside the trial's budget and evaluates on meta_dev. Returns
one `ItemResult` per (task, inference seed), the same tasks and seeds for every trial of a
generation. It may raise; the trial then counts as failed and its candidate is dropped."""


class MetaInheritance(Record):
    """What the META stage handed to the orchestrator, in the orchestrator's strategy ids."""

    gen: int
    input_hash: str
    current_spec_id: str
    next_spec_id: str
    adopted: bool
    adopted_source: str | None = None  # "model" or "random"
    run_id: str | None = None  # of the MetaDecision; None when no search was run
    forced: bool = False
    reason: str


class MetaStage:
    def __init__(self, *, registry: Registry, strategies: StrategyStore, generation_budget: Allotment,
                 client_factory: Callable[[StageContext], CompletionClient], trial_runner: StageTrialRunner,
                 profile_loader: Callable[[StageContext], Any] | None = None, config: MetaConfig = MetaConfig(),
                 space: StrategySpace = SPACE, meta_dir: str | Path | None = None, use_bandit: bool = False):
        """`client_factory(ctx)` returns the client for the current model (`ctx.parent_ckpt`); it
        should account for its own spending against `ctx.budget` and may cache by attempt id
        (`rsi.pipeline.runtime.RecordingClient` does both). `profile_loader(ctx)` returns the
        capability profile; only its aggregate part reaches the prompt. State of this stage
        lives under `meta_dir` (default `<data root>/meta`): the meta_dev query ledgers and,
        with `use_bandit`, the bandit that biases the random-search draw."""
        self.registry, self.strategies, self.generation_budget = registry, strategies, generation_budget
        self.client_factory, self.trial_runner, self.profile_loader = client_factory, trial_runner, profile_loader
        self.config, self.space, self.use_bandit = config, space, use_bandit
        self.meta_dir = Path(meta_dir) if meta_dir is not None else registry.root / "meta"

    def _record(self, ctx: StageContext, inp: MetaInput, next_spec_id: str, reason: str, *, adopted: bool = False,
                source: str | None = None, run_id: str | None = None) -> None:
        if not ctx.replay:
            self.registry.put(MetaInheritance(
                gen=ctx.gen, input_hash=ctx.input_hash, current_spec_id=inp.current_strategy_id,
                next_spec_id=next_spec_id, adopted=adopted, adopted_source=source, run_id=run_id,
                forced=inp.forced, reason=reason))

    def __call__(self, ctx: StageContext, inp: MetaInput) -> MetaOutput:
        base = self.strategies.get(inp.current_strategy_id)
        try:
            incumbent = strategy_from_spec(base, self.space)
        except SchemaError as e:
            self._record(ctx, inp, inp.current_strategy_id, f"kept: the current strategy is outside the "
                                                             f"strategy space ({e}); no search was run")
            return MetaOutput(next_strategy_id=inp.current_strategy_id, n_candidates_tried=0)

        bandit_path = self.meta_dir / "bandit.json"
        bandit = ChoiceBandit.load(bandit_path, self.space.discrete_fields()) if self.use_bandit else None
        controller = MetaController(self.registry, self.meta_dir / "meta_dev_queries", space=self.space,
                                    config=self.config, bandit=bandit, read_only=ctx.replay)
        profile = self.profile_loader(ctx) if self.profile_loader is not None else None
        status = {"promoted": inp.promoted, "consecutive_rejections": inp.consecutive_rejections}

        async def ask():
            client = self.client_factory(ctx)
            try:
                return await controller.propose(client, gen=ctx.gen, ckpt=ctx.parent_ckpt, seed=ctx.seed,
                                                incumbent=incumbent, profile=profile, status=status)
            finally:
                close = getattr(client, "aclose", None)
                if close is not None:
                    await close()

        candidates = asyncio.run(ask())

        def run_trial(strategy: Strategy, budget: Budget) -> Sequence[ItemResult]:
            spec = spec_for_strategy(base, strategy, self.space)
            if not ctx.replay:
                self.strategies.put(spec)
            trial = StageTrial(trial_id_for(ctx.gen, incumbent, strategy, ctx.seed), strategy, spec, budget)
            work_dir = ctx.work_dir / "trials" / trial.trial_id
            work_dir.mkdir(parents=True, exist_ok=True)
            trial_ctx = replace(ctx, strategy_id=spec.strategy_id, work_dir=work_dir,
                                seed=derive_seed(ctx.seed, "meta-trial"),
                                budget=TrialMeter(ctx.budget, budget, f"meta trial {trial.trial_id}"))
            return self.trial_runner(trial_ctx, trial)

        left = ctx.budget.remaining()
        result = controller.run(
            gen=ctx.gen, seed=ctx.seed, incumbent=incumbent, candidates=candidates, runner=run_trial,
            generation=Budget(self.generation_budget.gpu_s, self.generation_budget.tokens),
            available=Budget(left.gpu_s, left.tokens))
        if bandit is not None and not ctx.replay:
            bandit.save(bandit_path)

        next_id = inp.current_strategy_id
        if result.adopted:
            spec = spec_for_strategy(base, result.next_strategy, self.space)
            next_id = spec.strategy_id if ctx.replay else self.strategies.put(spec)
        d = result.decision
        self._record(ctx, inp, next_id, d.reason, adopted=result.adopted, source=result.adopted_source,
                     run_id=d.run_id)
        return MetaOutput(next_strategy_id=next_id, n_candidates_tried=result.n_challengers_run)
