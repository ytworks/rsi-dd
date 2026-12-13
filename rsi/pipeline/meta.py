"""META for real, driven from the host (docs/PLAN.md §4.8), and the sub-run tools that the
Level 2 measurements (§4.9) share with it.

A strategy trial needs training, which cannot run in the container that runs META. META is
therefore a procedure in three steps, and the stage is called twice:

1. plan     `Meta.__call__` asks the proposer checkpoint for candidates (its prompt shows the
            earlier generations' trials: what they changed, their measured effect, whether
            they were adopted; read from the registry, nothing written), lets `rsi.meta` plan the
            trials (incumbent, accepted candidates, one seeded random-search strategy; equal
            budgets, together `strategy.meta.budget_fraction` <= 10% of the generation budget) and
            writes <root>/meta/gen_NNNN/plan.json plus one run configuration per trial. It then
            raises `MetaTrialsPending`: the generation stops at META (`rsi run` exits with 3).
2. trials   scripts/run_meta_trials.sh on the host, per trial: `prepare` (a sub-run whose current
            checkpoint is the model the next generation starts from), the generation driver
            until BUILD under the trial's budget less a reserve for its evaluation (no gate),
            `collect` (the trained adapter on the meta_dev split, paid from what the trial's
            budget has left; per-item results and a status file in the trial's directory).
            What a trial spent - training and evaluation - is charged to the generation.
3. decide   the generation is run again. The stage finds every trial finished and hands the
            results to `rsi.meta.controller.MetaController`: they pass through the meta_dev
            guard (rounded aggregates, capped number of queries) and the strategy to inherit
            comes back. It is stored, and written as a strategy file (`next_strategy.yaml`).

With `strategy.meta.enabled: false` (the default) the stage carries the strategy forward.

Sub-runs. A trial, and every arm of a Level 2 measurement, is a run of its own: a sibling
data root (<data root>/../<name>, checkpoints under <ckpt dir>/../<name>, as
scripts/run_generation.sh lays runs out) that starts from a checkpoint of this run
(`branch`). The driver's `--run` takes no path, so a trial of generation N lives in the run
`<run>.meta-gNNNN-<trial id>`; what META reads of it is under <root>/meta/gen_NNNN/trials/.
A sub-run has no seed of its own: seeds derive from the generation number, so "seed s" of
an arm is generation s of a fresh sub-run.

Strategy representations. `strategy_of` / `spec_with` convert between a strategy file's
`StrategySpec` and the controller's `Strategy` (on top of `rsi.meta.stage`). Every whitelist
field is read by a stage under its own name (typed field or `<section>.params[<name>]`). Two
teacher fields and the task-kind mix also have an older name that the stages prefer when it is
set (`NATIVE`: `k_schedule`, `max_revisions`; `curriculum.params.kinds`): `spec_with` writes
that name too and `strategy_of` reads it when the whitelist name is absent, so META and the
stages never disagree about a strategy. The LoRA rank (`train.params.rank` / `lora_rank`) is
not a whitelist field: it is a setting of the lineage that META carries along unchanged.

    python -m rsi.pipeline.meta state|trials|prepare|collect --gen N ...      META trials
    python -m rsi.pipeline.meta branch|eval|train-fixed|build-fixed|match ...   sub-run tools
    python -m rsi.pipeline.meta adapter [--ckpt current]                        what a checkpoint is served from
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from rsi.eval.harness import ItemResult, evaluate
from rsi.eval.holdout_gen import generate
from rsi.meta.bandit import ChoiceBandit
from rsi.meta.controller import MODEL, Budget, Candidate, MetaConfig, MetaController
from rsi.meta.stage import MetaInheritance, spec_for_strategy, strategy_from_spec
from rsi.meta.strategy_schema import SPACE, TASK_KINDS, SchemaError, Strategy, StrategySpace
from rsi.orchestrator.budget import Allotment, BudgetExceeded, BudgetLedger, GenerationBudget, StageBudget, Usage
from rsi.orchestrator.config import (
    LineageConfig, RunConfig, StrategySpec, StrategyStore, dump_strategy, load_config, load_strategy,
)
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage, LineageError, LineageEventKind
from rsi.orchestrator.promoter import dump_results, load_results
from rsi.orchestrator.stages import (
    MetaInput, MetaOutput, NeedsContainer, StageContext, StageFailure, State, TrainInput,
)
from rsi.orchestrator.state_machine import (
    EXIT_NEEDS_CONTAINER, GenStatus, code_version, gen_dir, read_envelope, read_manifest,
)
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import RecordingClient, Runtime, adapter_rel, write_json_atomic
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Checkpoint, Experience, content_hash, derive_seed

PENDING_MARK = "META trials pending"
MAX_FAILED_FRACTION = 0.02  # of the requests of one evaluated model; above it nothing is kept
FINAL_FAILURES = ("insufficient_experiences", "train_diverged", "budget_exceeded")  # a trial that ends so is dropped
EXIT_POOL_SHORT = 5  # `match`: the control's verified data does not cover the target yet
DEV_STATE = "META_DEV"  # ledger entries of a trial's meta_dev evaluation, in the trial's sub-run


class MetaTrialsPending(StageFailure):
    """The trials are planned and must be run on the host before META can decide."""


# ------------------------------------------------------- strategy file <-> rsi.meta Strategy

_L2_STEPS = (4, 8, 16, 32)
# whitelist field -> (params key the stage prefers, value written there, how the field is read back from it)
NATIVE: dict[str, tuple[str, Callable[[Any], Any], Callable[[Any], Any]]] = {
    "teacher.l2_samples": ("k_schedule", lambda v: [k for k in _L2_STEPS if k <= v], lambda ks: max(ks)),
    "teacher.l3_revisions": ("max_revisions", lambda v: v, lambda v: v),
}
_MIX = tuple(f"mix_{k}" for k in TASK_KINDS)


def _lift(spec: StrategySpec) -> StrategySpec:
    """`spec` with the whitelist names filled in from the names the stages read, where only those are set."""
    d = spec.model_dump(mode="json")
    for name, (key, _, read) in NATIVE.items():
        section, field = name.split(".", 1)
        params = d[section]["params"]
        if field not in params and key in params:
            try:
                params[field] = read(params[key])
            except Exception as e:  # noqa: BLE001 - a value the stage may accept but the space cannot hold
                raise SchemaError(name, f"cannot be read from {section}.params.{key} ({type(e).__name__})") from None
    cur = d["curriculum"]["params"]
    if "kinds" in cur and not any(m in cur for m in _MIX):
        if not isinstance(cur["kinds"], list) or not set(cur["kinds"]) <= set(TASK_KINDS):
            raise SchemaError("curriculum.mix_*", "cannot be read from curriculum.params.kinds")
        cur.update({f"mix_{k}": int(k in cur["kinds"]) for k in TASK_KINDS})
    return spec if d == spec.model_dump(mode="json") else StrategySpec.model_validate(d)


def strategy_of(spec: StrategySpec, space: StrategySpace = SPACE) -> Strategy:
    """The point of the strategy space a strategy file stands for. Raises `SchemaError` if it is outside."""
    return strategy_from_spec(_lift(spec), space)


def spec_with(base: StrategySpec, strategy: Strategy, space: StrategySpace = SPACE) -> StrategySpec:
    """`base` with the whitelisted fields set to `strategy` (and the names the stages read kept
    in step); `base` itself when nothing differs. Everything else of `base` is untouched."""
    lifted = _lift(base)
    spec = spec_for_strategy(lifted, strategy, space)
    if spec is lifted:
        return base
    d = spec.model_dump(mode="json")
    for name, (key, write, _) in NATIVE.items():
        section, field = name.split(".", 1)
        if field in d[section]["params"]:
            d[section]["params"][key] = write(d[section]["params"][field])
    cur = d["curriculum"]["params"]
    if all(m in cur for m in _MIX):
        cur["kinds"] = [k for k in TASK_KINDS if cur[f"mix_{k}"] > 0]
    d["parent_id"] = base.strategy_id
    out = StrategySpec.model_validate(d)
    if strategy_of(out, space) != space.validate(strategy.values):
        raise RuntimeError("strategy does not survive the round trip through a strategy file")
    return out


def strategy_from_file(path: str | os.PathLike[str], space: StrategySpace = SPACE) -> Strategy:
    return strategy_of(load_strategy(path), space)


def strategy_to_file(base: StrategySpec, strategy: Strategy, path: str | os.PathLike[str],
                     space: StrategySpace = SPACE) -> StrategySpec:
    """Write `strategy` as a strategy file on top of `base`; returns the spec that was written."""
    spec = spec_with(base, strategy, space)
    dump_strategy(spec, path)
    return spec


def trial_spec(spec: StrategySpec, scale: float) -> StrategySpec:
    """`spec` at the size of a trial: proposal calls and the minimum of selected experiences
    times `scale` (at least 1), META off."""
    def small(n: int) -> int:
        return max(1, round(n * scale))

    d = spec.model_dump(mode="json")
    d["curriculum"]["n_tasks"] = small(d["curriculum"]["n_tasks"])
    if "n_proposals" in d["curriculum"]["params"]:
        d["curriculum"]["params"]["n_proposals"] = small(d["curriculum"]["params"]["n_proposals"])
    d["select"]["min_experiences"] = small(d["select"]["min_experiences"])
    d["meta"]["enabled"] = False
    d["parent_id"] = spec.strategy_id
    return StrategySpec.model_validate(d)


# ------------------------------------------------------------------------------ files

def meta_dir(root: Path, gen: int) -> Path:
    return Path(root) / "meta" / f"gen_{gen:04d}"


def trial_dir(root: Path, gen: int, trial_id: str) -> Path:
    return meta_dir(root, gen) / "trials" / trial_id


def subrun_name(run: str, gen: int, trial_id: str) -> str:
    return f"{run}.meta-g{gen:04d}-{trial_id[:12]}"


def _read_json(path: Path) -> Any | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_plan(root: Path, gen: int) -> dict | None:
    return _read_json(meta_dir(root, gen) / "plan.json")


def trial_status(root: Path, gen: int, trial_id: str) -> dict | None:
    return _read_json(trial_dir(root, gen, trial_id) / "status.json")


def meta_state(root: Path, gen: int) -> dict:
    """Where META of a generation stands: `none` (not planned), `pending` (trials to run),
    `ready` (every trial finished, the generation can be run again) or `decided`."""
    plan = load_plan(root, gen)
    if plan is None:
        return {"gen": gen, "state": "none", "trials": []}
    trials = []
    for t in plan["trials"]:
        st = trial_status(root, gen, t["trial_id"])
        trials.append({"trial_id": t["trial_id"], "subrun": t["subrun"],
                       "status": "pending" if st is None else "ok" if st["ok"] else "failed"})
    decision = _read_json(meta_dir(root, gen) / "decision.json")
    state = ("decided" if decision is not None else
             "pending" if plan["trials"] and any(t["status"] == "pending" for t in trials) else "ready")
    return {"gen": gen, "state": state, "trials": trials, "decision": decision}


def last_run_end(root: Path, gen: int) -> dict | None:
    """The last `generation_end` line of a generation's run log."""
    p = gen_dir(root, gen) / "run_log.jsonl"
    last = None
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("event") == "generation_end":
                last = rec
    return last


def write_run_config(config: RunConfig, spec: StrategySpec, out: Path, *, budget: Budget | None = None,
                     overrides: Sequence[str] = ()) -> Path:
    """A base config + strategy file pair for a sub-run under `out` (returned: out/base.yaml):
    `config` with this strategy, optionally a generation budget of its own (stage allotments
    dropped) and `KEY=VALUE` overrides as scripts/run_generation.sh --set takes them."""
    d = config.model_dump(mode="json")
    d.update(data_root=None, strategy="strategy.yaml", lineage=LineageConfig().model_dump(mode="json"))
    if budget is not None:
        d["budgets"] = {"generation": {"gpu_s": budget.gpu_s, "tokens": budget.tokens}, "stages": {}}
    src = out / "in"
    src.mkdir(parents=True, exist_ok=True)
    dump_strategy(spec, src / "strategy.yaml")
    text = yaml.safe_dump(d, sort_keys=True)
    if not (src / "base.yaml").is_file() or (src / "base.yaml").read_text(encoding="utf-8") != text:
        (src / "base.yaml").write_text(text, encoding="utf-8")
    return derive(src / "base.yaml", out, list(overrides))


# ------------------------------------------------------------------------------ stage

def _meta_config(rt: Runtime, spec: StrategySpec) -> MetaConfig:
    m = spec.meta
    return MetaConfig(k=m.k, budget_fraction=m.budget_fraction, alpha=m.alpha, max_queries=m.max_queries,
                      inference=rt.standard)


def _never(strategy: Strategy, budget: Budget) -> Sequence[ItemResult]:
    raise RuntimeError("planning pass: no trial is run")


def _profile(rt: Runtime, gen: int) -> Any:
    refs = [ref for state, _, ref in rt.registry.done_states(gen) if state == State.ANALYZE.value]
    return rt.get_json(read_envelope(rt.artifacts, refs[-1])["output"]["profile_ref"]) if refs else None


def _scaled(b: Budget, factor: float) -> Budget:
    return Budget(None if b.gpu_s is None else b.gpu_s * factor,
                  None if b.tokens is None else int(b.tokens * factor))


def _next_rung(plan: dict) -> int | None:
    """The rung of successive halving still to plan (None: the last one is planned, or no halving)."""
    h = plan.get("halving") or {}
    if not plan.get("trials") or h.get("rungs", 1) <= 1:
        return None
    r = max(t.get("rung", 0) for t in plan["trials"]) + 1
    return r if r < h["rungs"] else None


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3:
        return None

    def ranks(v: Sequence[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 6) if den > 0 else None


def halving_report(plan: dict, root: Path, gen: int) -> dict | None:
    """Successive halving of a generation: the cuts, the GPU time of every rung's trials, and how well the short
    trials ranked the strategies they had in common with the last rung (Spearman's rank correlation)."""
    h = plan.get("halving")
    if not h or h.get("rungs", 1) <= 1:
        return None
    last = max(t.get("rung", 0) for t in plan["trials"])
    acc: dict[int, dict[str, float]] = {}
    spent: dict[int, float] = {}
    for t in plan["trials"]:
        st = trial_status(root, gen, t["trial_id"])
        if st is None:
            continue
        spent[t.get("rung", 0)] = spent.get(t.get("rung", 0), 0.0) + float(st["spent"]["gpu_s"])
        if st["ok"]:
            res = load_results((trial_dir(root, gen, t["trial_id"]) / "results.jsonl").read_bytes())
            acc.setdefault(t.get("rung", 0), {})[t["strategy_id"]] = sum(x.correct for x in res) / max(len(res), 1)
    common = sorted(set(acc.get(0, {})) & set(acc.get(last, {})))
    return {"rungs": h["rungs"], "eta": h["eta"], "cuts": h.get("cuts", []),
            "gpu_s_by_rung": {str(k): round(v, 3) for k, v in sorted(spent.items())},
            "rank_correlation_first_vs_last": _spearman([acc[0][s] for s in common], [acc[last][s] for s in common])
            if last > 0 else None}


def _candidates(plan: dict, space: StrategySpace) -> list[Candidate]:
    return [Candidate(c["index"], MODEL, strategy=space.validate(c["values"]) if c["values"] is not None else None,
                      reason=c["reason"], raw=c["raw"], raw_hash=c["raw_hash"]) for c in plan["candidates"]]


class Meta:
    """The META stage (see the module docstring)."""

    def __init__(self, rt: Runtime, space: StrategySpace = SPACE):
        self.rt, self.space = rt, space

    def _record(self, ctx: StageContext, inp: MetaInput, next_id: str, reason: str, *, adopted: bool = False,
                **kw) -> None:
        if not ctx.replay:
            self.rt.registry.put(MetaInheritance(
                gen=ctx.gen, input_hash=ctx.input_hash, current_spec_id=inp.current_strategy_id,
                next_spec_id=next_id, adopted=adopted, forced=inp.forced, reason=reason, **kw))

    def _controller(self, base: StrategySpec, *, dry: bool, replay: bool) -> tuple[MetaController, Any, Path]:
        """`dry`: a planning pass - read-only (writes no record, asks the guard nothing new), but
        with the registry, so that the proposal prompt shows the earlier generations' trials."""
        root = self.rt.root / "meta"
        bandit_path = root / "bandit.json"
        bandit = ChoiceBandit.load(bandit_path, self.space.discrete_fields()) if base.meta.use_bandit else None
        return MetaController(self.rt.registry, root / "meta_dev_queries", space=self.space,
                              config=_meta_config(self.rt, base), bandit=bandit,
                              read_only=dry or replay), bandit, bandit_path

    def __call__(self, ctx: StageContext, inp: MetaInput) -> MetaOutput:
        base = self.rt.strategies.get(inp.current_strategy_id)
        if not base.meta.enabled:
            return MetaOutput(next_strategy_id=inp.current_strategy_id, n_candidates_tried=0)
        try:
            incumbent = strategy_of(base, self.space)
        except SchemaError as e:
            self._record(ctx, inp, inp.current_strategy_id, f"kept: the current strategy is outside the "
                                                             f"strategy space ({e}); no search was run")
            return MetaOutput(next_strategy_id=inp.current_strategy_id, n_candidates_tried=0)
        plan = load_plan(self.rt.root, ctx.gen)
        if plan is None or plan["input_hash"] != ctx.input_hash:
            if ctx.replay:
                raise LookupError(f"generation {ctx.gen}: no META plan for this execution to replay")
            plan = self._plan(ctx, inp, base, incumbent)
        state = meta_state(self.rt.root, ctx.gen)
        if state["state"] == "ready" and _next_rung(plan) is not None and not ctx.replay:
            plan = self._advance(ctx, inp, base, incumbent, plan)  # successive halving: the next rung's trials
            state = meta_state(self.rt.root, ctx.gen)
        if state["state"] == "pending":
            todo = [t["trial_id"] for t in state["trials"] if t["status"] == "pending"]
            raise MetaTrialsPending(
                f"{PENDING_MARK}: {len(todo)} of {len(state['trials'])} strategy trials of generation {ctx.gen} "
                f"have not been run. On the host: scripts/run_meta_trials.sh --run {self.rt.root.name} "
                f"--gen {ctx.gen}, then run the generation again.")
        return self._decide(ctx, inp, base, incumbent, plan)

    # ------------------------------------------------------------------ plan

    def _plan(self, ctx: StageContext, inp: MetaInput, base: StrategySpec, incumbent: Strategy) -> dict:
        rt = self.rt
        controller, _, _ = self._controller(base, dry=True, replay=False)
        proposer = rt.role_ckpt(ctx, "proposer")
        rt.ensure_served([proposer])

        async def ask() -> list[Candidate]:
            client = RecordingClient(rt, ctx, rt.client_factory(rt.model_name(proposer)))
            try:
                return await controller.propose(
                    client, gen=ctx.gen, ckpt=proposer, seed=ctx.seed, incumbent=incumbent,
                    profile=_profile(rt, ctx.gen),
                    status={"promoted": inp.promoted, "consecutive_rejections": inp.consecutive_rejections})
            finally:
                await client.aclose()

        candidates = asyncio.run(ask())
        gen_budget, left = rt.config.budgets.generation, ctx.budget.remaining()
        generation, available = Budget(gen_budget.gpu_s, gen_budget.tokens), Budget(left.gpu_s, left.tokens)
        # A read-only pass of the controller: it plans exactly as the deciding pass will, runs
        # nothing, asks the guard nothing and writes nothing.
        tp = controller.run(gen=ctx.gen, seed=ctx.seed, incumbent=incumbent, candidates=candidates, runner=_never,
                            generation=generation, available=available).plan
        funded = tp.per_trial.gpu_s != 0 and tp.per_trial.tokens != 0
        scale = base.meta.trial_scale or base.meta.budget_fraction / len(tp.trials)
        run = rt.root.name
        dev = {"split": "meta_dev", "seed": derive_seed(ctx.seed, "meta-dev"),
               "n_per_template": base.meta.dev_items_per_template, "n_seeds": base.meta.dev_seeds}
        if rt.domain() is not None:  # strategies are compared on the target domain's meta_dev set
            from rsi.pipeline import domain_dev

            path = meta_dir(rt.root, ctx.gen) / "meta_dev_tasks.jsonl"
            built = domain_dev.build_tasks(rt, ctx, "meta_dev", n_calls=base.meta.domain_dev_calls,
                                           proposer_ckpt=proposer, path=path, seed=derive_seed(ctx.seed, "meta_dev"))
            if not built["n_tasks"]:
                raise StageFailure("the domain's meta_dev set has no task to compare strategies on: give the "
                                   "profile meta_dev material (splits.meta_dev) or raise meta.domain_dev_calls")
            dev |= {"domain": rt.config.domain_profile().id, "tasks": str(path.relative_to(rt.root)),
                    "n_tasks": built["n_tasks"], "built": built}
        # A trial's budget pays for its training and for its meta_dev evaluation (`collect_trial`):
        # the sub-run trains inside the trial budget less a reserve for the evaluation.
        reserve = dev_reserve(rt, ctx.gen, dev, tp.per_trial)
        train_budget = Budget(None if tp.per_trial.gpu_s is None else tp.per_trial.gpu_s - reserve.gpu_s,
                              None if tp.per_trial.tokens is None else tp.per_trial.tokens - (reserve.tokens or 0))
        rungs, eta = base.meta.halving_rungs, base.meta.halving_eta
        shrink = float(eta ** (rungs - 1))  # rung 0 of successive halving trains at 1/shrink of the size
        trials = []
        for t in tp.trials if funded else ():
            spec = trial_spec(spec_with(base, t.strategy, self.space), scale / shrink)
            write_run_config(rt.config, spec, trial_dir(rt.root, ctx.gen, t.trial_id) / "config",
                             budget=_scaled(train_budget, 1 / shrink))
            trials.append({"trial_id": t.trial_id, "source": t.source, "strategy_id": t.strategy.strategy_id,
                           "spec_id": spec.strategy_id, "subrun": subrun_name(run, ctx.gen, t.trial_id), "rung": 0})
        plan = {
            "v": 1, "gen": ctx.gen, "input_hash": ctx.input_hash, "seed": ctx.seed, "forced": inp.forced,
            "base_ckpt": rt.lineage.current(ctx.track), "proposer_ckpt": proposer,
            "incumbent_spec_id": inp.current_strategy_id, "incumbent": incumbent.values,
            "generation": {"gpu_s": generation.gpu_s, "tokens": generation.tokens},
            "available": {"gpu_s": available.gpu_s, "tokens": available.tokens},
            "per_trial": {"gpu_s": tp.per_trial.gpu_s, "tokens": tp.per_trial.tokens},
            "dev_reserve": {"gpu_s": reserve.gpu_s, "tokens": reserve.tokens},
            "fraction": tp.fraction, "scale": scale,
            "dev": dev,
            "halving": {"rungs": rungs, "eta": eta, "scale": scale,
                        "train_budget": {"gpu_s": train_budget.gpu_s, "tokens": train_budget.tokens}, "cuts": []},
            "candidates": [{"index": c.index, "values": c.strategy.values if c.accepted else None,
                            "reason": c.reason, "raw": c.raw, "raw_hash": c.raw_hash} for c in candidates],
            "trials": trials,
        }
        write_json_atomic(meta_dir(rt.root, ctx.gen) / "plan.json", plan)
        return plan

    # ---------------------------------------------------------------- decide

    def _advance(self, ctx: StageContext, inp: MetaInput, base: StrategySpec, incumbent: Strategy,
                 plan: dict) -> dict:
        """Successive halving: after rung r, the best 1/eta of the model's proposals (by their meta_dev accuracy
        at rung r) and the incumbent and random-search strategy (always, for the same-budget comparison) are
        planned again at eta times the size and budget; the cut is recorded in the plan."""
        rt, gen = self.rt, ctx.gen
        h = plan["halving"]
        r = _next_rung(plan) - 1
        cur = [t for t in plan["trials"] if t.get("rung", 0) == r]
        acc = {}
        for t in cur:
            st = trial_status(rt.root, gen, t["trial_id"])
            if st is not None and st["ok"]:
                res = load_results((trial_dir(rt.root, gen, t["trial_id"]) / "results.jsonl").read_bytes())
                acc[t["trial_id"]] = sum(x.correct for x in res) / len(res) if res else 0.0
        proposals = sorted((t for t in cur if t["source"] == MODEL and t["trial_id"] in acc),
                           key=lambda t: (-acc[t["trial_id"]], t["strategy_id"]))
        n_keep = math.ceil(len([t for t in cur if t["source"] == MODEL]) / h["eta"])
        kept = [t for t in cur if t["source"] != MODEL and t["trial_id"] in acc] + proposals[:n_keep]
        kw = dict(gen=gen, seed=plan["seed"], incumbent=incumbent, candidates=_candidates(plan, self.space),
                  generation=Budget(**plan["generation"]), available=Budget(**plan["available"]))
        strategies = {t.strategy.strategy_id: t.strategy
                      for t in self._controller(base, dry=True, replay=False)[0].run(runner=_never, **kw).plan.trials}
        factor = float(h["eta"] ** (r + 1 - (h["rungs"] - 1)))  # size of rung r+1 relative to the full trial
        tb = h["train_budget"]
        budget = _scaled(Budget(tb["gpu_s"], tb["tokens"]), factor)
        run = rt.root.name
        for t in kept:
            first = t["trial_id"].split(".r")[0]
            tid = f"{first}.r{r + 1}"
            spec = trial_spec(spec_with(base, strategies[t["strategy_id"]], self.space), h["scale"] * factor)
            write_run_config(rt.config, spec, trial_dir(rt.root, gen, tid) / "config", budget=budget)
            plan["trials"].append({"trial_id": tid, "source": t["source"], "strategy_id": t["strategy_id"],
                                   "spec_id": spec.strategy_id, "rung": r + 1,
                                   "subrun": f"{subrun_name(run, gen, first)}-r{r + 1}"})
        h["cuts"].append({"rung": r, "accuracy": {t["strategy_id"]: round(acc[t["trial_id"]], 6)
                                                  for t in cur if t["trial_id"] in acc},
                          "kept": [t["strategy_id"] for t in kept],
                          "cut": [t["strategy_id"] for t in cur if t not in kept]})
        write_json_atomic(meta_dir(rt.root, gen) / "plan.json", plan)
        return plan

    def _decide(self, ctx: StageContext, inp: MetaInput, base: StrategySpec, incumbent: Strategy,
                plan: dict) -> MetaOutput:
        rt, gen = self.rt, ctx.gen
        mdir = meta_dir(rt.root, gen)
        last = max((t.get("rung", 0) for t in plan["trials"]), default=0)
        # successive halving: the strategies of the last rung are judged on their last-rung trials; the others
        # were cut and fail as trials here (their candidates are dropped)
        by_strategy = {t["strategy_id"]: t["trial_id"] for t in plan["trials"] if t.get("rung", 0) == last}
        statuses = {t["trial_id"]: trial_status(rt.root, gen, t["trial_id"]) for t in plan["trials"]}

        def runner(strategy: Strategy, budget: Budget) -> Sequence[ItemResult]:
            tid = by_strategy.get(strategy.strategy_id)
            if tid is None:
                raise RuntimeError("cut by successive halving at an earlier rung")
            if not statuses[tid]["ok"]:
                raise RuntimeError(f"trial failed: {statuses[tid].get('error')}")
            return load_results((trial_dir(rt.root, gen, tid) / "results.jsonl").read_bytes())

        if not ctx.replay and plan["trials"] and not (mdir / "charged.json").is_file():
            # What the trials spent in their sub-runs counts against this generation. A trial can
            # pass its cap by the requests that were in flight; the charge stops at what is left.
            spent = [statuses[t]["spent"] for t in statuses]
            gpu_s, tokens = sum(s["gpu_s"] for s in spent), sum(s["tokens"] for s in spent)
            left = ctx.budget.remaining()
            charge = {"gpu_s": gpu_s if left.gpu_s is None else min(gpu_s, left.gpu_s),
                      "tokens": tokens if left.tokens is None else min(tokens, left.tokens)}
            ctx.budget.charge(**charge)
            write_json_atomic(mdir / "charged.json", {"spent": {"gpu_s": gpu_s, "tokens": tokens},
                                                      "charged": charge})

        kw = dict(gen=gen, seed=plan["seed"], incumbent=incumbent, candidates=_candidates(plan, self.space),
                  generation=Budget(**plan["generation"]), available=Budget(**plan["available"]))
        again = self._controller(base, dry=True, replay=False)[0].run(runner=_never, **kw).plan
        rung0 = [t["trial_id"] for t in plan["trials"] if t.get("rung", 0) == 0]
        if plan["trials"] and [t.trial_id for t in again.trials] != rung0:
            raise StageFailure(f"the META plan of generation {gen} no longer matches what the controller plans "
                               f"(nothing was decided); remove {mdir} to plan again")
        controller, bandit, bandit_path = self._controller(base, dry=False, replay=ctx.replay)
        # the GPU time each strategy's judged trial actually used (training and its meta_dev evaluation)
        costs = {sid: float(statuses[tid]["spent"]["gpu_s"]) for sid, tid in by_strategy.items()
                 if statuses.get(tid) and statuses[tid].get("ok")}
        result = controller.run(runner=runner, costs=costs, **kw)
        if bandit is not None and not ctx.replay:
            bandit.save(bandit_path)

        next_id = inp.current_strategy_id
        if result.adopted:
            spec = spec_with(base, result.next_strategy, self.space)
            next_id = spec.strategy_id
            if not ctx.replay:
                rt.strategies.put(spec)
                dump_strategy(spec, mdir / "next_strategy.yaml")
        d = result.decision
        self._record(ctx, inp, next_id, d.reason, adopted=result.adopted, adopted_source=result.adopted_source,
                     run_id=d.run_id)
        if not ctx.replay:
            write_json_atomic(mdir / "decision.json", {
                "gen": gen, "adopted": result.adopted, "adopted_source": result.adopted_source,
                "next_strategy_id": next_id, "reason": d.reason, "forced": inp.forced,
                "incumbent_score_pp": d.incumbent_score_pp, "best_score_pp": d.best_score_pp,
                "best_source": d.best_source, "estimate_pp": d.estimate_pp, "lower_pp": d.lower_pp,
                "n_challengers": d.n_challengers, "n_trials_ok": d.n_trials_ok, "queries_used": d.queries_used,
                "changes": result.next_strategy.diff_from(incumbent) if result.adopted else {},
                "costs_gpu_s": costs, "halving": halving_report(plan, rt.root, gen)})
        return MetaOutput(next_strategy_id=next_id, n_candidates_tried=result.n_challengers_run)


NoOpMeta = Meta  # the stage's name from before META was implemented; kept for code that imports it


# ---------------------------------------------------------------------------- sub-runs

def _copy_tree(src: Path, dst: Path) -> None:
    if dst.is_dir():
        return
    if not src.is_dir():
        raise FileNotFoundError(f"adapter directory {src} is missing")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp-{dst.name}-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    os.replace(tmp, dst)


def sub_paths(rt: Runtime, name: str) -> tuple[Path, Path, str]:
    """(data root, checkpoint directory, serve prefix) of the sibling run `name`."""
    return rt.root.parent / name, rt.ckpt_dir.parent / name, f"{rt.serve_prefix.rsplit('/', 1)[0]}/{name}"


def branch(rt: Runtime, name: str, ckpts: Sequence[tuple[str, bool]]) -> Path:
    """Create (or complete) the sibling run `name` with checkpoints of this run: each
    `(ckpt id, make current)` is copied with its ancestors' records and its own adapter.
    Returns the sub-run's data root. Idempotent."""
    sub_root, sub_ckpt, _ = sub_paths(rt, name)
    reg = Registry(sub_root)
    try:
        lin = Lineage(reg)
        for ckpt_id, current in ckpts:
            lin.import_chain(rt.lineage, ckpt_id, make_current=current, reason=f"branched from run {rt.root.name}")
            h = rt.lineage.checkpoint(ckpt_id).adapter_hash
            if h is not None:
                _copy_tree(rt.adapter_dir(h), sub_ckpt / adapter_rel(h))
    finally:
        reg.close()
    link_domain_data(rt, sub_root)
    return sub_root


def link_domain_data(rt: Runtime, sub_root: Path) -> None:
    """A sub-run of a run with a target domain reads the same imported data: when the parent imported it
    into its own data root (`RunConfig.domain_root`), the sub-run's `domains/<id>` and local evaluation
    package point there (symbolic links); data in the shared root is found by every run anyway."""
    if rt.config.domain is None or rt.config.domain_root() != rt.root:
        return
    from rsi.domain.data import DOMAINS_DIR, LOCAL_EVAL_DIR

    pid = rt.config.domain_profile().id
    for top in (DOMAINS_DIR, LOCAL_EVAL_DIR):
        src, dst = rt.root / top / pid, sub_root / top / pid
        if src.is_dir() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src.resolve(), dst, target_is_directory=True)


def sub_runtime(rt: Runtime, name: str, config_path: Path) -> Runtime:
    """A `Runtime` on the sibling run `name`, talking to the same servers as `rt`. Close its registry."""
    sub_root, sub_ckpt, prefix = sub_paths(rt, name)
    cfg, _ = load_config(config_path, str(sub_root))
    reg = Registry(sub_root)
    sv = Services(cfg, reg, ArtifactStore(sub_root), StrategyStore(sub_root), Lineage(reg))
    return Runtime.from_services(
        sv, urls=rt.urls, ckpt_dir=sub_ckpt, serve_prefix=prefix, max_concurrency=rt.max_concurrency,
        verify_concurrency=rt.verify_concurrency, max_loras=rt.max_loras, client_factory=rt.client_factory,
        list_models=rt.list_models, load_adapter=rt.load_adapter, unload_adapter=rt.unload_adapter,
        verify=rt.verify, train_fn=rt.train_fn)


def built_ckpt(rt: Runtime, gen: int | None = None) -> str | None:
    """The candidate of generation `gen` (else of the last one that has one) that is ready to be
    served: registered by the state machine and through BUILD, or registered by `build_fixed`."""
    found = None
    for e in rt.lineage.events():
        if e.kind != LineageEventKind.registered or (gen is not None and e.gen != gen):
            continue
        if e.reason.startswith("built in generation") or (
                e.reason.startswith("trained in generation")
                and any(state == State.BUILD.value for state, _, _ in rt.registry.done_states(e.gen))):
            found = e.ckpt_id
    return found


# A generation that ended so has no META, and is over all the same (cli.lineage_next agrees).
_OVER_WITHOUT_META = (GenStatus.insufficient_experiences.value, GenStatus.train_diverged.value,
                      GenStatus.stopped.value)


def generation_over(rt: Runtime, gen: int) -> bool:
    """Generation `gen` is over: its META is done, or it ended without a candidate, or the lineage
    stopped there. What the next generation starts from (checkpoint and strategy) is then fixed."""
    if any(state == State.META.value for state, _, _ in rt.registry.done_states(gen)):
        return True
    end = last_run_end(rt.root, gen)
    return end is not None and end["status"] in _OVER_WITHOUT_META


def _unstarted(rt: Runtime, gen: int) -> None:
    """Raise unless generation `gen` was never started and generation gen-1 is over: then `gen`
    is the next generation of the lineage, M_gen exists (what gen-1 left in force) though no
    manifest names it yet. After `run_lineage.sh --gens 6` that is generation 6."""
    if gen == 0 or read_manifest(rt.root, gen - 1) is None:
        raise LookupError(f"generation {gen} was never started")
    if not generation_over(rt, gen - 1):
        raise LookupError(f"generation {gen} was never started and generation {gen - 1} is not over yet, so "
                          f"what generation {gen} starts from is not decided")


def adopted_after(rt: Runtime, gen: int) -> str:
    """The training tip at the end of generation `gen` (its candidate, whatever the gate decided; its
    parent when none was built; an operator's rollback or adopt in between counts), from the lineage."""
    if read_manifest(rt.root, gen) is None:
        raise LookupError(f"generation {gen} was never started")
    if not generation_over(rt, gen):
        raise LookupError(f"generation {gen} is not over yet")
    ckpt = rt.lineage.current_after(rt.config.track, gen)
    if ckpt is None:
        raise LookupError("the lineage is empty")
    return ckpt


def resolve_ckpt(rt: Runtime, spec: str) -> str:
    """`current`, `base`, `gen:G` (the checkpoint generation G started from, M_G; for the next
    generation of the lineage, not started yet, the checkpoint the last one left in force),
    `after:G` (the checkpoint in force at the end of generation G), `cand:G` or `candidate` (the
    candidate built in generation G / last), or a checkpoint id."""
    track = rt.config.track
    cur = rt.lineage.current(track)
    if spec in ("current", "base"):
        if cur is None:
            raise LookupError("the lineage is empty")
        return cur if spec == "current" else [cur, *rt.lineage.ancestors(cur)][-1]
    kind, _, arg = spec.partition(":")
    if kind == "gen" and arg.isdigit():
        m = read_manifest(rt.root, int(arg))
        if m is None:
            _unstarted(rt, int(arg))
            return adopted_after(rt, int(arg) - 1)
        return m.parent_ckpt
    if kind == "after" and arg.isdigit():
        return adopted_after(rt, int(arg))
    if spec == "candidate" or (kind == "cand" and arg.isdigit()):
        found = built_ckpt(rt, int(arg) if arg else None)
        if found is None:
            raise LookupError(f"no candidate was built ({spec})")
        return found
    rt.lineage.checkpoint(spec)  # raises for an unknown id
    return spec


def next_strategy_id(rt: Runtime, gen: int) -> str:
    """The strategy generation `gen` runs with: its manifest's, or for the next generation of the
    lineage (not started yet) what it will be given - the choice of the last META, else the
    strategy of the generation before (as `GenerationRunner` chooses it)."""
    m = read_manifest(rt.root, gen)
    if m is not None:
        return m.strategy_id
    _unstarted(rt, gen)
    metas = [ref for state, _, ref in rt.registry.done_states(gen - 1) if state == State.META.value]
    if metas:
        return read_envelope(rt.artifacts, metas[-1])["output"]["next_strategy_id"]
    return read_manifest(rt.root, gen - 1).strategy_id


def resolve_strategy(rt: Runtime, spec: str, default: StrategySpec) -> StrategySpec:
    """`config` (the run's initial strategy), `gen:G` (the strategy generation G ran with; for the
    next generation of the lineage, not started yet, the one the last META chose for it),
    `random:SEED` (a random-search strategy on top of the initial one) or `file:PATH`."""
    kind, _, arg = spec.partition(":")
    if spec == "config":
        return default
    if kind == "gen" and arg.isdigit():
        return rt.strategies.get(next_strategy_id(rt, int(arg)))
    if kind == "random" and arg.lstrip("-").isdigit():
        try:
            return spec_with(default, SPACE.sample(random.Random(derive_seed("random-strategy", int(arg)))))
        except SchemaError as e:
            raise ValueError(f"{spec}: a random-search strategy is drawn on top of the run's initial strategy, which is "
                             f"outside the strategy space ({e}); give the run a strategy inside it "
                             "(rsi.meta.strategy_schema: e.g. at least 250 proposal calls)") from None
    if kind == "file" and arg:
        return load_strategy(arg)
    raise ValueError(f"unknown strategy {spec!r}; use config, gen:G, random:SEED or file:PATH")


class _Metered:
    """A completion client whose requests are paid from `budget` (a `StageBudget` on `ledger`):
    each request is checked against its worst case (the output cap) before it is sent, and what
    it used is written to the ledger afterwards - also the request that passes the limit, whose
    cost is spent all the same. After the first refusal nothing more is sent. Requests in flight
    are not counted by the check, so the limit can be passed by at most those."""

    def __init__(self, inner: Any, budget: StageBudget, ledger: BudgetLedger):
        self.inner, self.budget, self.ledger = inner, budget, ledger
        self.exceeded: BudgetExceeded | None = None

    async def complete(self, *, config, **kw):
        if self.exceeded is not None:
            raise self.exceeded
        try:
            self.budget.check(tokens=config.max_tokens)
        except BudgetExceeded as e:
            self.exceeded = e
            raise
        att = await self.inner.complete(config=config, **kw)
        try:
            self.budget.charge(gpu_s=att.gpu_s, tokens=att.out_tokens)
        except BudgetExceeded as e:
            self.ledger.append(self.budget.state, self.budget.input_hash, Usage(att.gpu_s, att.out_tokens))
            self.exceeded = e
            raise
        return att


BOX_SPLITS = ("gate", "sealed")  # drawn only in the eval box when the evaluation is isolated
OWN_SPLIT = "meta_dev"  # META's own trials: evaluated on the training side also under isolation


def _model_entries(rt: Runtime, models: Sequence[tuple[str, str]], conditions: dict, out_dir: Path) -> None:
    """out_dir/<label>.model.json per model - public facts only: the sub-run, checkpoint, served hash, where
    the served adapter is, the conditions of the evaluation, and the GPU time this run consumed when it
    trained the model (`rsi.eval.l2.run_gpu_seconds`; None for a model it did not train)."""
    from rsi.eval.l2 import run_gpu_seconds

    built = {e.ckpt_id for e in rt.lineage.events() if e.kind == LineageEventKind.registered
             and e.reason.startswith(("built in generation", "trained in generation"))}
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, ckpt in models:
        ck = rt.lineage.checkpoint(ckpt)
        gpu = run_gpu_seconds(rt.root) if ckpt in built else None
        write_json_atomic(out_dir / f"{label}.model.json", {
            "v": 1, "label": label, "run": rt.root.name, "ckpt": ckpt, "adapter_hash": ck.adapter_hash,
            "served_hash": ck.served_hash, "base_model": rt.config.base_model,
            "path": None if ck.adapter_hash is None else str((rt.adapter_dir(ck.adapter_hash) / "vllm").resolve()),
            "conditions": conditions, "trained_here": ckpt in built, "gpu_s": gpu and gpu["gpu_s"],
            "gpu_by_state": gpu and gpu["by_state"], "gpu_source": gpu and gpu["source"]})


def _register_for_box(rt: Runtime, models: Sequence[tuple[str, str]], *, split: str, n_per_template: int,
                      n_seeds: int, out_dir: Path) -> dict[str, dict]:
    """`evaluate_ckpts` under isolation: only the model entries (no item, no seed, no result) for
    `rsi.eval.l2 request`, which hands them to the eval box."""
    from rsi.pipeline.evaluate import check_served_files

    check_served_files(rt, models)  # a file replaced after its BUILD is not handed on under the checkpoint's id
    _model_entries(rt, models, {"split": split, "n_per_template": n_per_template, "inference_seeds": n_seeds}, out_dir)
    return {label: {"ckpt": ckpt, "registered_for": "evalbox", "served_hash": rt.lineage.checkpoint(ckpt).served_hash}
            for label, ckpt in models}


def evaluate_ckpts(rt: Runtime, models: Sequence[tuple[str, str]], *, split: str, seed: int, n_per_template: int,
                   n_seeds: int, out_dir: Path, budget: tuple[StageBudget, BudgetLedger] | None = None,
                   register_only: bool | None = None) -> dict[str, dict]:
    """Every `(label, ckpt id)` on the same tasks of a procedural split with the same inference
    seeds at the standard config; per-item results go to out_dir/<label>.jsonl (a file that
    exists is kept, so an interrupted call continues). Returns label -> counts.
    `budget`: (stage budget, its ledger) that pays for the requests (`_Metered`); a request it
    refuses raises `BudgetExceeded` once the evaluation is over, and nothing is kept.

    Isolation (`eval.isolation.enabled`: the runs of a formal experiment and their sub-runs). A
    Level 2 measurement decides what such an experiment concludes, so its items, seeds and per-item
    results must not exist on the training side (PLAN §4.9). With `register_only` - the default
    under isolation for every split but `OWN_SPLIT` (META's trials) - nothing is drawn, served or
    scored: each model is entered as out_dir/<label>.model.json (sub-run, checkpoint, served hash,
    the served adapter's path, the conditions split / items per template / inference seeds - not
    `seed`: the box draws its own - and the GPU time the sub-run consumed if it trained the model),
    and `rsi.eval.l2 request` / `box` evaluate them in the eval box once every hash is fixed. A
    `BOX_SPLITS` split is never scored here under isolation."""
    from rsi.pipeline.evaluate import isolation_enabled

    isolated = isolation_enabled(rt.config)
    if register_only is None:
        register_only = isolated and split != OWN_SPLIT
    if register_only:
        return _register_for_box(rt, models, split=split, n_per_template=n_per_template, n_seeds=n_seeds,
                                 out_dir=out_dir)
    if isolated and split in BOX_SPLITS:
        raise StageFailure(f"the {split} split of an isolated run is drawn and scored only in the eval box "
                           "(rsi.eval.l2 request / box); it is not evaluated on the training side")
    if budget is None and "RSI_ENTRY_GPU_S" in os.environ:
        from rsi.orchestrator.ledger import entry_remaining

        ledger = BudgetLedger(out_dir / "budget.jsonl")
        cap = ledger.total().gpu_s + entry_remaining()
        budget = GenerationBudget(Allotment(gpu_s=cap), {}, ledger).open("L2", content_hash([seed, models])), ledger
    tasks = generate(split, seed, n_per_template)
    seeds = [derive_seed("eval", split, seed, i) for i in range(n_seeds)]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for label, ckpt in models:
        path = out_dir / f"{label}.jsonl"
        if not path.is_file():
            rt.ensure_served([ckpt])

            async def run(ckpt: str = ckpt) -> list[ItemResult]:
                client = rt.client_factory(rt.model_name(ckpt))
                solver = client if budget is None else _Metered(client, *budget)
                try:
                    res = await evaluate(solver, tasks, rt.standard, seeds, ckpt, concurrency=rt.max_concurrency)
                finally:
                    if (close := getattr(client, "aclose", None)) is not None:
                        await close()
                if budget is not None and solver.exceeded is not None:
                    raise solver.exceeded
                return res

            res = asyncio.run(run())
            n_failed = sum(r.failed for r in res)
            if n_failed > MAX_FAILED_FRACTION * len(res):
                raise StageFailure(f"{n_failed} of {len(res)} requests for {label} ({rt.model_name(ckpt)!r}) failed, "
                                   f"e.g. {next(r.error for r in res if r.failed)!r}; nothing was kept")
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(dump_results(res))
            os.replace(tmp, path)
        res = load_results(path.read_bytes())
        summary[label] = {"ckpt": ckpt, "n": len(res), "n_tasks": len(tasks), "correct": sum(r.correct for r in res),
                          "tokens": sum(r.out_tokens for r in res)}
    _model_entries(rt, models, {"split": split, "n_per_template": n_per_template, "inference_seeds": n_seeds,
                                "seed": seed}, out_dir)  # what trained each model, for the Level 2 cost
    return summary


def evaluate_domain_dev(rt: Runtime, ckpt: str, tasks_path: Path, *, seed: int, n_seeds: int, out_dir: Path,
                        budget: tuple[StageBudget, BudgetLedger] | None = None) -> dict[str, dict]:
    """A META trial's candidate on the target domain's meta_dev set (`rsi.pipeline.domain_dev`, made when
    the plan was), at the standard config with the plan's inference seeds; per-item results to
    out_dir/results.jsonl (kept when it exists). Paid from `budget` like `evaluate_ckpts`."""
    from rsi.pipeline import domain_dev

    path = out_dir / "results.jsonl"
    tasks = domain_dev.load_tasks(tasks_path)
    if not path.is_file():
        rt.ensure_served([ckpt])
        seeds = [derive_seed("eval", "domain_meta_dev", seed, i) for i in range(n_seeds)]
        metered: list[_Metered] = []

        def wrap(client: Any) -> Any:
            metered.append(_Metered(client, *budget))
            return metered[-1]

        res = domain_dev.evaluate(rt, None, model=rt.model_name(ckpt), ckpt=ckpt, tasks=tasks, seeds=seeds,
                                  wrap=wrap if budget is not None else None)
        if metered and metered[0].exceeded is not None:
            raise metered[0].exceeded
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(dump_results(res))
        os.replace(tmp, path)
    res = load_results(path.read_bytes())
    return {"results": {"ckpt": ckpt, "n": len(res), "n_tasks": len(tasks), "correct": sum(r.correct for r in res),
                        "tokens": sum(r.out_tokens for r in res), **domain_dev.summary(res)}}


# ---------------------------------------------------------------------- META trials

def _trial(rt: Runtime, gen: int, trial_id: str) -> tuple[dict, dict]:
    plan = load_plan(rt.root, gen)
    if plan is None:
        raise LookupError(f"generation {gen} has no META plan")
    for t in plan["trials"]:
        if t["trial_id"] == trial_id:
            return plan, t
    raise LookupError(f"generation {gen} has no trial {trial_id!r}")


def prepare_trial(rt: Runtime, gen: int, trial_id: str) -> tuple[str, Path]:
    """Make the trial's sub-run (current checkpoint: the plan's base). Returns (run name, config path)."""
    plan, t = _trial(rt, gen, trial_id)
    branch(rt, t["subrun"], [(plan["base_ckpt"], True)])
    return t["subrun"], trial_dir(rt.root, gen, trial_id) / "config" / "base.yaml"


def dev_requests(dev: dict) -> int:
    """Requests of a trial's meta_dev evaluation (plan["dev"]): the domain's meta_dev set when the run has
    a target domain, else the procedural split's tasks; times the seeds."""
    if dev.get("tasks"):
        return int(dev["n_tasks"]) * dev["n_seeds"]
    return len(generate(dev["split"], dev["seed"], dev["n_per_template"])) * dev["n_seeds"]


def dev_reserve(rt: Runtime, gen: int, dev: dict, per_trial: Budget) -> Budget:
    """What a trial keeps back from its training for its meta_dev evaluation. Tokens: the
    evaluation's worst case, every request at the output cap. GPU-seconds: those tokens at the
    GPU-seconds per output token that STUDENT (the same model family, the standard inference
    config) measured in this generation; 0 while nothing was measured. Never more than half of
    the trial's budget: the trial must still be able to train. Whatever the reserve, the
    evaluation is paid from what the trial has left (`collect_trial`)."""
    tokens = dev_requests(dev) * rt.standard.max_tokens
    st = BudgetLedger(gen_dir(rt.root, gen) / "budget.jsonl").by_state().get(State.STUDENT.value)
    gpu_s = tokens * st.gpu_s / st.tokens if st is not None and st.tokens > 0 else 0.0
    return Budget(gpu_s if per_trial.gpu_s is None else min(gpu_s, per_trial.gpu_s / 2),
                  None if per_trial.tokens is None else min(tokens, per_trial.tokens // 2))


def collect_trial(rt: Runtime, gen: int, trial_id: str, accept_failed: bool = False) -> dict:
    """Evaluate the trial's adapter on meta_dev and write its status. A sub-run that ended
    without a candidate for a reason that a rerun cannot change is recorded as a failed trial.

    The evaluation is part of the trial's cost: it is paid from what the trial's budget
    (plan["per_trial"]) has left after training, and written to the sub-run's ledger as
    `DEV_STATE`, so the `spent` that META charges to the generation includes it. A trial whose
    training left nothing, or whose evaluation runs out of budget, fails as `budget_exceeded`
    (its candidate is dropped); nothing of an evaluation that ran out is kept. An evaluation
    that was interrupted is paid again when it is redone."""
    plan, t = _trial(rt, gen, trial_id)
    tdir = trial_dir(rt.root, gen, trial_id)
    sub_root = sub_paths(rt, t["subrun"])[0]
    end = last_run_end(sub_root, 0)
    if end is None:
        raise LookupError(f"trial {trial_id}: the sub-run {t['subrun']} has no finished run of generation 0")
    ledger = BudgetLedger(gen_dir(sub_root, 0) / "budget.jsonl")
    srt = sub_runtime(rt, t["subrun"], tdir / "config" / "base.yaml")
    try:
        status: dict[str, Any] = {"trial_id": trial_id, "subrun": t["subrun"], "run_status": end["status"]}
        cand = built_ckpt(srt, 0)
        if cand is None:
            if end["status"] not in FINAL_FAILURES and not (accept_failed and end["status"] == "failed"):
                raise LookupError(f"trial {trial_id}: the sub-run ended as {end['status']!r} without a candidate "
                                  f"({end.get('detail', '')}); run it again, or pass --accept-failed to drop "
                                  "the trial")
            status |= {"ok": False, "error": end["status"], "detail": str(end.get("detail", ""))[:300]}
        else:
            dev = plan["dev"]
            pay = None
            if not (tdir / "results.jsonl").is_file():
                trial_budget = GenerationBudget(Allotment(**plan["per_trial"]), {}, ledger)
                try:
                    pay = (trial_budget.open(DEV_STATE, content_hash(["meta-dev", trial_id, cand])), ledger)
                except BudgetExceeded as e:
                    status |= {"ok": False, "error": GenStatus.budget_exceeded.value, "ckpt": cand,
                               "detail": f"training left nothing of the trial's budget for its meta_dev evaluation "
                                         f"({e})"[:300]}
            if "ok" not in status:
                try:
                    if dev.get("tasks"):  # the target domain's meta_dev set, made with the plan
                        got = evaluate_domain_dev(srt, cand, rt.root / dev["tasks"], seed=dev["seed"],
                                                  n_seeds=dev["n_seeds"], out_dir=tdir, budget=pay)
                    else:
                        got = evaluate_ckpts(srt, [("results", cand)], split=dev["split"], seed=dev["seed"],
                                             n_per_template=dev["n_per_template"], n_seeds=dev["n_seeds"],
                                             out_dir=tdir, budget=pay)
                except BudgetExceeded as e:
                    status |= {"ok": False, "error": GenStatus.budget_exceeded.value, "ckpt": cand,
                               "detail": f"the meta_dev evaluation ran out of the trial's budget ({e})"[:300]}
                else:
                    status |= {"ok": True, "ckpt": cand, "n_items": got["results"]["n"],
                               "eval_tokens": got["results"]["tokens"]}
    finally:
        srt.registry.close()
    spent = ledger.total()  # training and the evaluation
    dev_spent = ledger.by_state().get(DEV_STATE, Usage())
    status |= {"spent": {"gpu_s": spent.gpu_s, "tokens": spent.tokens},
               "eval_spent": {"gpu_s": dev_spent.gpu_s, "tokens": dev_spent.tokens}}
    write_json_atomic(tdir / "status.json", status)
    return status


# ------------------------------------------------- fixed training set (L2b matched control)

def example_stats(root: Path, gen: int) -> list[dict]:
    """The examples SELECT of a generation chose: id, the student's pass rate on the task,
    tokens of the verified solution, and the training example itself."""
    reg = Registry(root)
    try:
        arts = ArtifactStore(root)
        refs = [ref for state, _, ref in reg.done_states(gen) if state == State.SELECT.value]
        if not refs:
            raise LookupError(f"{root}: generation {gen} has no completed SELECT")
        lines = arts.get_bytes(read_envelope(arts, refs[-1])["output"]["selected_set_ref"]).decode().splitlines()
        exps = {e.exp_id: e for e in reg.iter_records(Experience, gen)}
    finally:
        reg.close()
    out = []
    for line in lines:
        ex = json.loads(line)
        s = exps[ex["id"]].scores
        out.append({"id": ex["id"], "p_s": s["p_s"], "tokens": int(s["solution_tokens"]), "example": ex})
    return out


def train_fixed(rt: Runtime, strategy: StrategySpec, examples: Path, gen: int) -> dict:
    """Train this run's current checkpoint on a given example file with the run's TRAIN stage
    (same trainer, parameters and seed derivation as generation `gen` would use). Training image;
    if the stage hands over to the other container (`NeedsContainer`), run the same command there."""
    from rsi.pipeline.train import Train

    parent = resolve_ckpt(rt, "current")
    sid = rt.strategies.put(strategy)
    ref = rt.artifacts.put_bytes(examples.read_bytes())
    ihash = content_hash(["train-fixed", gen, ref, sid, parent])
    work = rt.root / "work" / "fixed" / f"TRAIN-{ihash}"
    work.mkdir(parents=True, exist_ok=True)
    from rsi.orchestrator.ledger import entry_remaining

    fixed = BudgetLedger(rt.root / "fixed" / "budget.jsonl")
    remaining = entry_remaining()
    limit = None if remaining is None else fixed.total().gpu_s + remaining
    budget = GenerationBudget(Allotment(gpu_s=limit), {}, fixed).open("TRAIN", ihash)
    ctx = StageContext(gen=gen, state=State.TRAIN, track=rt.config.track, parent_ckpt=parent,
                       best_ancestor_ckpt=parent, strategy_id=sid, seed=derive_seed(gen, "TRAIN", "lr_scale=1"),
                       code_version=code_version(), input_hash=ihash, work_dir=work, budget=budget,
                       container=os.environ.get("RSI_CONTAINER") or None)
    out = Train(rt)(ctx, TrainInput(selected_set_ref=ref, parent_ckpt=parent,
                                    learning_rate=strategy.train.learning_rate, lr_scale=1.0))
    rec = {"gen": gen, "parent_ckpt": parent, "strategy_id": sid, "selected_set_ref": ref,
           "train_gpu_s": budget.spent.gpu_s, **out.model_dump(mode="json")}
    write_json_atomic(rt.root / "fixed" / f"train_gen_{gen:04d}.json", rec)
    return rec


def build_fixed(rt: Runtime, gen: int) -> str:
    """Convert the adapter of `train_fixed` for serving and register it as a candidate. Dev image."""
    from rsi.pipeline.build import prepare

    rec = _read_json(rt.root / "fixed" / f"train_gen_{gen:04d}.json")
    if rec is None:
        raise LookupError(f"generation {gen}: train-fixed has not run")
    man = prepare(rt, gen, rec["adapter_hash"], rec["adapter_path"], rec["parent_ckpt"], rec["parent_ckpt"])
    ident = content_hash([rec["parent_ckpt"], rec["adapter_hash"], man["master_hash"], man["served_hash"],
                          rec["strategy_id"]])
    ckpt = Checkpoint(ckpt_id=f"g{gen:04d}-{ident}", parent_id=rec["parent_ckpt"], track=rt.config.track,
                      adapter_hash=rec["adapter_hash"], master_hash=man["master_hash"],
                      served_hash=man["served_hash"], strategy_id=rec["strategy_id"],
                      train_budget_gpu_s=rec["train_gpu_s"], distill_kind=rec["distill_kind"])
    rt.lineage.register_candidate(ckpt, gen, reason=f"built in generation {gen} (fixed training set)")
    return ckpt.ckpt_id


# -------------------------------------------------------------------------------- CLI

def _open(config: str, data_root: str | None) -> tuple[Runtime, StrategySpec]:
    cfg, strategy = load_config(config, data_root)
    reg = Registry(cfg.root())
    return Runtime.from_services(Services(cfg, reg, ArtifactStore(cfg.root()), StrategyStore(cfg.root()),
                                          Lineage(reg))), strategy


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m rsi.pipeline.meta", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    ap.add_argument("--data-root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("state", "trials", "prepare", "collect"):
        sp = sub.add_parser(name)
        sp.add_argument("--gen", type=int, required=True)
        if name == "trials":
            sp.add_argument("--all", action="store_true", help="also the trials that are finished")
        if name in ("prepare", "collect"):
            sp.add_argument("--trial", required=True)
        if name == "collect":
            sp.add_argument("--accept-failed", action="store_true",
                            help="record a sub-run that ended as 'failed' as a failed trial")
    sp = sub.add_parser("adapter", help="print `base`, or the served adapter directory of a checkpoint")
    sp.add_argument("--ckpt", default="current")
    sp = sub.add_parser("branch", help="make a sibling run that starts from checkpoints of this run")
    sp.add_argument("--to-run", required=True)
    sp.add_argument("--current", default="current", help="checkpoint the sub-run trains from (see resolve_ckpt)")
    sp.add_argument("--role", action="append", default=[], metavar="ROLE=CKPT",
                    help="checkpoint that plays a role in the sub-run (student, teacher, proposer)")
    sp.add_argument("--strategy", default="config", help="config | gen:G | random:SEED | file:PATH")
    sp.add_argument("--budget-gpu-s", type=float, default=None)
    sp.add_argument("--budget-tokens", type=int, default=None)
    sp.add_argument("--charge-meta-of", type=int, default=None, metavar="GEN",
                    help="take what META of this generation spent off --budget-gpu-s / --budget-tokens")
    sp.add_argument("--charge-over", type=int, default=1, metavar="K",
                    help="the sub-run trains K generations (an L2c line of depth K): each generation's budget "
                         "bears 1/K of META's cost, so the line bears it once")
    sp.add_argument("--search-mult", type=int, default=1, metavar="M",
                    help="M times the proposal calls of the strategy (more search for verified data)")
    sp.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    sp = sub.add_parser("eval", help="evaluate checkpoints of this run on a procedural split")
    sp.add_argument("--model", action="append", required=True, metavar="LABEL=CKPT")
    sp.add_argument("--split", default="gate")
    sp.add_argument("--seed", type=int, required=True)
    sp.add_argument("--n-per-template", type=int, required=True)
    sp.add_argument("--inference-seeds", type=int, default=3)
    sp.add_argument("--out-dir", required=True)
    sp = sub.add_parser("train-fixed", help="TRAIN the current checkpoint on a given example file")
    sp.add_argument("--examples", required=True)
    sp.add_argument("--gen", type=int, default=0)
    sp = sub.add_parser("build-fixed", help="register the adapter of train-fixed as a candidate")
    sp.add_argument("--gen", type=int, default=0)
    sp = sub.add_parser("match", help="subset of a control run's verified data that matches a target run's")
    sp.add_argument("--target-root", required=True)
    sp.add_argument("--pool-root", required=True)
    sp.add_argument("--gen", type=int, default=0)
    sp.add_argument("--tolerance", type=float, default=0.1)
    sp.add_argument("--out", required=True, help="matched examples (JSONL); a report is written next to it")
    return ap


def _pairs(items: list[str], what: str) -> list[tuple[str, str]]:
    out = []
    for item in items:
        k, sep, v = item.partition("=")
        if not sep or not k or not v:
            raise SystemExit(f"{what} expects NAME=CKPT, got {item!r}")
        out.append((k, v))
    return out


def _branch_cmd(rt: Runtime, strategy: StrategySpec, a) -> None:
    ckpts = [(resolve_ckpt(rt, a.current), True)]
    overrides = list(a.overrides)
    for role, spec in _pairs(a.role, "--role"):
        ckpt = resolve_ckpt(rt, spec)
        ckpts.append((ckpt, False))
        overrides.append(f"roles.{role}={ckpt}")
    budget = None
    if a.budget_gpu_s is not None or a.budget_tokens is not None:
        gpu_s, tokens = a.budget_gpu_s, a.budget_tokens
        if a.charge_meta_of is not None:
            meta = BudgetLedger(gen_dir(rt.root, a.charge_meta_of) / "budget.jsonl").by_state().get("META")
            if a.charge_over < 1:
                raise ValueError("--charge-over must be >= 1")
            if meta is not None:
                gpu_s = None if gpu_s is None else max(gpu_s - meta.gpu_s / a.charge_over, 0.0)
                tokens = None if tokens is None else max(tokens - meta.tokens // a.charge_over, 0)
        budget = Budget(gpu_s, tokens)
    sub_root = branch(rt, a.to_run, ckpts)
    spec = resolve_strategy(rt, a.strategy, strategy)
    if a.search_mult < 1:
        raise ValueError("--search-mult must be >= 1")
    if a.search_mult > 1:
        d = spec.model_dump(mode="json")
        d["curriculum"]["n_tasks"] *= a.search_mult
        if "n_proposals" in d["curriculum"]["params"]:
            d["curriculum"]["params"]["n_proposals"] *= a.search_mult
        spec = StrategySpec.model_validate(d | {"parent_id": spec.strategy_id})
    print(write_run_config(rt.config, spec, sub_root / "branch", budget=budget, overrides=overrides))


def _match_cmd(a) -> int:
    from rsi.eval.l2 import ExampleStat, match_control

    target, pool = example_stats(Path(a.target_root), a.gen), example_stats(Path(a.pool_root), a.gen)
    res = match_control([ExampleStat(e["id"], e["tokens"], e["p_s"]) for e in target],
                        [ExampleStat(e["id"], e["tokens"], e["p_s"]) for e in pool],
                        seed=derive_seed("l2b-match", a.gen), tolerance=a.tolerance)
    out = Path(a.out)
    keep = set(res.selected)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(e["example"], ensure_ascii=False, sort_keys=True) + "\n"
                           for e in pool if e["id"] in keep), encoding="utf-8")
    write_json_atomic(out.with_suffix(".report.json"), {"ok": res.ok, "bands": res.bands,
                                                        "n_target": len(target), "n_pool": len(pool),
                                                        "n_selected": len(res.selected)})
    print(json.dumps({"ok": res.ok, "n_selected": len(res.selected), "bands": res.bands}))
    return 0 if res.ok else EXIT_POOL_SHORT


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if a.cmd == "match":
        return _match_cmd(a)
    rt, strategy = _open(a.config, a.data_root)
    try:
        if a.cmd == "state":
            print(json.dumps(meta_state(rt.root, a.gen), indent=1))
        elif a.cmd == "trials":
            for t in meta_state(rt.root, a.gen)["trials"]:
                if a.all or t["status"] == "pending":
                    print(t["trial_id"])
        elif a.cmd == "prepare":
            name, conf = prepare_trial(rt, a.gen, a.trial)
            print(f"{name} {conf}")
        elif a.cmd == "collect":
            print(json.dumps(collect_trial(rt, a.gen, a.trial, a.accept_failed)))
        elif a.cmd == "adapter":
            h = rt.lineage.checkpoint(resolve_ckpt(rt, a.ckpt)).adapter_hash
            if h is not None:  # an adapter of another domain or base is refused, not served
                rt.check_bindings([h])
            print("base" if h is None else rt.adapter_dir(h) / "vllm")
        elif a.cmd == "branch":
            _branch_cmd(rt, strategy, a)
        elif a.cmd == "eval":
            models = [(label, resolve_ckpt(rt, spec)) for label, spec in _pairs(a.model, "--model")]
            print(json.dumps(evaluate_ckpts(rt, models, split=a.split, seed=a.seed, n_per_template=a.n_per_template,
                                            n_seeds=a.inference_seeds, out_dir=Path(a.out_dir))))
        elif a.cmd == "train-fixed":
            print(json.dumps(train_fixed(rt, strategy, Path(a.examples), a.gen)))
        elif a.cmd == "build-fixed":
            print(build_fixed(rt, a.gen))
    except (LookupError, ValueError, StageFailure, LineageError) as e:
        print(f"rsi.pipeline.meta: {e.args[0] if e.args else e}", file=sys.stderr)
        return 1
    except NeedsContainer as e:
        print(f"rsi.pipeline.meta: {e}; run the same command there (exit status {EXIT_NEEDS_CONTAINER})",
              file=sys.stderr)
        return EXIT_NEEDS_CONTAINER
    finally:
        rt.registry.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
