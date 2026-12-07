"""Deterministic, GPU-free stand-ins for every stage. For tests and dry runs only.

Outputs are pure functions of `(ctx.seed, input)`, so a resumed or replayed
execution reproduces the original. Behaviour is scripted with `FakeScript`
(from the CLI: JSON in $RSI_FAKE_SCRIPT).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field, fields

from rsi.orchestrator.config import StrategyStore
from rsi.orchestrator.stages import (
    AnalyzeOutput, BuildOutput, EvalOutput, MetaOutput, PromoteOutput, ProposeOutput, SelectOutput,
    StageContext, StageFailure, Stages, StudentOutput, TeachOutput, TrainDiverged, TrainOutput, VerifyOutput,
)
from rsi.store.artifacts import ArtifactStore


class SimulatedCrash(BaseException):
    """Stands in for the process dying inside a stage."""


@dataclass
class FakeScript:
    valid_rate: float = 0.8
    relaxed_valid_rate: float = 0.9
    selected_per_round: tuple[int, ...] | None = None  # SELECT result per round (last repeats); None: enough
    diverge_at_lr_scale: float | None = None  # TRAIN diverges when lr_scale >= this
    promote: bool | dict = True  # or {"<gen>": bool, "default": bool}
    build_fails: bool = False
    crash_at: str | None = None  # state name; the stage dies after charging its budget
    crash_mode: str = "raise"  # "raise" SimulatedCrash, or "exit" the process
    usage: dict = field(default_factory=dict)  # state -> [gpu_s, tokens]
    # TRAIN done as sub-steps in two containers: (container or "any", name) in order; each charges 1 GPU-s
    train_substeps: tuple[tuple[str, str], ...] | None = None
    crash_in_substep: str | None = None  # name of a TRAIN sub-step; the stage dies inside it, after it charged
    # A lineage whose accuracy depends on how far training has gone: the base is stage 0 and TRAIN makes the
    # adapter one stage on from the parent it was given (so only a chain that really trains from the previous
    # generation's weights gets far); EVAL reports these accuracies of the candidate and the parent, and
    # PROMOTE confirms an improvement when the candidate's is higher. Needs the registry (the CLI passes it).
    stage_accuracy: tuple[float, ...] | None = None
    insufficient_evidence: bool = False  # PROMOTE: the verdict is insufficient_evidence (no comparison)
    diverge_gens: tuple[int, ...] = ()  # TRAIN diverges (both attempts) in these generations: no candidate

    @classmethod
    def from_env(cls) -> "FakeScript":
        raw = json.loads(os.environ.get("RSI_FAKE_SCRIPT") or "{}")
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"RSI_FAKE_SCRIPT: unknown keys {sorted(unknown)}")
        if raw.get("selected_per_round") is not None:
            raw["selected_per_round"] = tuple(raw["selected_per_round"])
        if raw.get("train_substeps") is not None:
            raw["train_substeps"] = tuple((str(where), str(name)) for where, name in raw["train_substeps"])
        for key in ("stage_accuracy", "diverge_gens"):
            if raw.get(key) is not None:
                raw[key] = tuple(raw[key])
        return cls(**raw)


STAGES_DIR = "fake_stages"  # under the artifact root: per fake adapter, its stage and the parent it was trained from


class FakeStages:
    def __init__(self, artifacts: ArtifactStore, strategies: StrategyStore, script: FakeScript | None = None,
                 registry=None):
        self.artifacts, self.strategies, self.registry = artifacts, strategies, registry
        self.script = script or FakeScript()
        self.calls: Counter[str] = Counter()
        self.substep_calls: Counter[str] = Counter()  # TRAIN sub-steps actually executed by this object

    def bundle(self) -> Stages:
        return Stages(analyze=self._analyze, propose=self._propose, student=self._student, teach=self._teach,
                      verify=self._verify, select=self._select, train=self._train, build=self._build,
                      eval=self._eval, promote=self._promote, meta=self._meta)

    # ---------------------------------------------------------------- helpers

    def _enter(self, ctx: StageContext) -> None:
        name = ctx.state.value
        self.calls[name] += 1
        gpu_s, tokens = self.script.usage.get(name, (1.0, 100))
        ctx.budget.charge(gpu_s=gpu_s, tokens=tokens)
        if self.script.crash_at == name and not ctx.replay:
            if self.script.crash_mode == "exit":
                os._exit(70)
            raise SimulatedCrash(name)

    def _put(self, ctx: StageContext, what: str, inp) -> str:
        blob = json.dumps({"what": what, "gen": ctx.gen, "seed": ctx.seed, "input": inp.model_dump(mode="json")},
                          sort_keys=True).encode()
        if ctx.replay:
            (ctx.work_dir / f"{what}.json").write_bytes(blob)
            return hashlib.sha256(blob).hexdigest()
        return self.artifacts.put_bytes(blob)

    # ----------------------------------------------------------------- stages

    def _analyze(self, ctx, inp):
        self._enter(ctx)
        return AnalyzeOutput(profile_ref=self._put(ctx, "profile", inp))

    def _propose(self, ctx, inp):
        self._enter(ctx)
        rate = self.script.relaxed_valid_rate if inp.relaxed else self.script.valid_rate
        return ProposeOutput(task_set_ref=self._put(ctx, "tasks", inp), n_proposed=inp.n_tasks,
                             n_valid=int(round(inp.n_tasks * rate)))

    def _student(self, ctx, inp):
        self._enter(ctx)
        return StudentOutput(attempt_set_ref=self._put(ctx, "student_attempts", inp), n_tasks=10,
                             n_attempts=10 * inp.n_attempts)

    def _teach(self, ctx, inp):
        self._enter(ctx)
        return TeachOutput(attempt_set_ref=self._put(ctx, "teacher_attempts", inp), n_attempted=6, n_solved=4,
                           unsolved_pool_ref=self._put(ctx, "unsolved", inp))

    def _verify(self, ctx, inp):
        self._enter(ctx)
        return VerifyOutput(verdict_set_ref=self._put(ctx, "verdicts", inp),
                            experience_candidates_ref=self._put(ctx, "candidates", inp),
                            n_verdicts=86, n_passed=40, n_candidates=4)

    def _select(self, ctx, inp):
        self._enter(ctx)
        per = self.script.selected_per_round or (inp.min_experiences,)
        n = per[min(len(inp.candidate_refs) - 1, len(per) - 1)]
        return SelectOutput(selected_set_ref=self._put(ctx, "selected", inp), n_candidates=max(n, 4), n_selected=n)

    def _train(self, ctx, inp):
        self._enter(ctx)
        limit = self.script.diverge_at_lr_scale
        if (limit is not None and inp.lr_scale >= limit) or ctx.gen in self.script.diverge_gens:
            raise TrainDiverged(f"loss is NaN at lr {inp.learning_rate:g}")
        for where, name in self.script.train_substeps or ():
            ctx.steps.run(name, lambda name=name: self._substep(ctx, name), container=None if where == "any" else where)
        h = self._put(ctx, "adapter", inp)
        if self.script.stage_accuracy is not None and not ctx.replay:
            loaded = self._adapter_of(inp.parent_ckpt)  # what this trainer starts from (None: the base)
            self._stage_file(h).parent.mkdir(parents=True, exist_ok=True)
            self._stage_file(h).write_text(json.dumps({"stage": self._stage(loaded) + 1, "gen": ctx.gen,
                                                       "parent_ckpt": inp.parent_ckpt, "loaded_parent_adapter": loaded}))
        return TrainOutput(adapter_hash=h, adapter_path=f"adapters/{h}", n_steps=100, final_loss=0.5)

    def _stage_file(self, adapter_hash: str):
        return self.artifacts.root.parent / STAGES_DIR / f"{adapter_hash}.json"

    def _adapter_of(self, ckpt_id: str) -> str | None:
        from rsi.store.schemas import Checkpoint

        if self.registry is None:
            raise StageFailure("FakeScript.stage_accuracy needs the registry (FakeStages(..., registry=...))")
        ck = self.registry.get(Checkpoint, ckpt_id)
        return None if ck is None else ck.adapter_hash

    def _stage(self, adapter_hash: str | None) -> int:
        if adapter_hash is None:
            return 0
        return int(json.loads(self._stage_file(adapter_hash).read_text())["stage"])

    def _accuracy(self, ckpt_id: str) -> float:
        acc = self.script.stage_accuracy or ()
        return float(acc[min(self._stage(self._adapter_of(ckpt_id)), len(acc) - 1)])

    def _substep(self, ctx, name: str) -> dict:
        self.substep_calls[name] += 1
        ctx.budget.charge(gpu_s=1.0)
        if self.script.crash_in_substep == name and not ctx.replay:
            if self.script.crash_mode == "exit":
                os._exit(70)
            raise SimulatedCrash(f"TRAIN sub-step {name}")
        return {"name": name, "seed": ctx.seed}

    def _build(self, ctx, inp):
        self._enter(ctx)
        if self.script.build_fails:
            raise StageFailure("quantised model differs from the master beyond the threshold")
        master, served = self._put(ctx, "master", inp), self._put(ctx, "served", inp)
        return BuildOutput(master_hash=master, served_hash=served, served_path=f"ckpt/{served}",
                           quant_divergence=0.01)

    def _eval(self, ctx, inp):
        self._enter(ctx)
        if self.script.stage_accuracy is not None:
            put = (lambda d: self.artifacts.put_bytes(json.dumps(d, sort_keys=True).encode())) if not ctx.replay \
                else (lambda d: hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest())
            cand, parent = self._accuracy(inp.ckpt_id), self._accuracy(inp.parent_ckpt)
            return EvalOutput(report_ref=self._put(ctx, "report", inp),
                              cand_results_ref=put({"ckpt": inp.ckpt_id, "accuracy": cand}),
                              parent_results_ref=put({"ckpt": inp.parent_ckpt, "accuracy": parent}),
                              ancestor_results_ref=None, n_items=3 * inp.items_per_domain)
        return EvalOutput(report_ref=self._put(ctx, "report", inp), cand_results_ref=self._put(ctx, "cand", inp),
                          parent_results_ref=self._put(ctx, "parent", inp),
                          ancestor_results_ref=self._put(ctx, "anc", inp) if inp.best_ancestor_ckpt else None,
                          n_items=3 * inp.items_per_domain)

    def _promote(self, ctx, inp):
        self._enter(ctx)
        if self.script.insufficient_evidence:
            return PromoteOutput(promote=False, branch="insufficient_evidence",
                                 reasons=("fake gate: too few evaluation items",),
                                 decision_ref=self._put(ctx, "decision", inp))
        if self.script.stage_accuracy is not None:
            cand = json.loads(self.artifacts.get_bytes(inp.cand_results_ref))["accuracy"]
            parent = json.loads(self.artifacts.get_bytes(inp.parent_results_ref))["accuracy"]
            ok = cand > parent
            return PromoteOutput(promote=ok, branch="main" if ok else "none",
                                 reasons=(f"fake gate: candidate {cand:.2f}, parent {parent:.2f}",),
                                 decision_ref=self._put(ctx, "decision", inp))
        p = self.script.promote
        ok = p if isinstance(p, bool) else bool(p.get(str(ctx.gen), p.get("default", True)))
        return PromoteOutput(promote=ok, branch="main" if ok else "none",
                             reasons=("fake gate: PROMOTE" if ok else "fake gate: REJECT",),
                             decision_ref=self._put(ctx, "decision", inp))

    def _meta(self, ctx, inp):
        self._enter(ctx)
        nxt = inp.current_strategy_id
        if inp.forced:  # a META a former rule forced (old runs) came back with a different strategy
            cur = self.strategies.get(inp.current_strategy_id)
            spec = cur.model_copy(update={"parent_id": inp.current_strategy_id, "curriculum": cur.curriculum.model_copy(
                update={"difficulty": cur.curriculum.fallback_difficulty})})
            nxt = spec.strategy_id if ctx.replay else self.strategies.put(spec)
        return MetaOutput(next_strategy_id=nxt, n_candidates_tried=4 if inp.forced else 0)
