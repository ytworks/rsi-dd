"""PROMOTE stage backed by `rsi.eval.promote.decide` (thresholds stay in rsi.eval).

Track B (`ctx.track`): the decision on the student-pass results gets one more guard, the
candidate's non-inferiority at the teacher pass count (PLAN E5; `rsi.pipeline.trackb.guard_promotion`,
from the results EVAL left for this candidate). It fails closed: without those results the
candidate is rejected.

A designated target (the owner's `use: main` benchmarks and required suites): EVAL's report carries
the `TargetSpec` it planned (`benchmarks.target_spec`), and the decision is the specialised one of
`decide` on it. With `registry`, the report is found through EVAL's completion record (the one whose
result references these are); `require_target` (the run configures a target) fails closed when
there is none. The decision may then be `insufficient_evidence`: not promoted, the current
checkpoint stays (`PromoteOutput.branch`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any

from rsi.eval.harness import ItemResult
from rsi.eval.promote import PublicBenchBound, TargetSpec, decide
from rsi.orchestrator.config import PromotionPointer
from rsi.orchestrator.stages import (
    PromoteInput,
    PromoteOutput,
    StageContext,
    StageFailure,
    State,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.schemas import Track


def dump_results(results: list[ItemResult]) -> bytes:
    """JSONL encoding of gate results, the format `EvalOutput.*_results_ref` points to."""
    return "".join(json.dumps(dataclasses.asdict(r), sort_keys=True) + "\n" for r in results).encode()


def load_results(data: bytes) -> list[ItemResult]:
    return [ItemResult(**json.loads(line)) for line in data.decode().splitlines() if line.strip()]


class DecidePromoter:
    def __init__(self, artifacts: ArtifactStore, *, registry: Any = None, require_target: bool = False):
        self.artifacts, self.registry, self.require_target = artifacts, registry, require_target

    def target_spec(self, ctx: StageContext, inp: PromoteInput) -> TargetSpec | None:
        """The `TargetSpec` the EVAL of these results planned, or None (no designated target)."""
        if self.registry is None:
            if self.require_target:
                raise StageFailure("the run designates a target, but PROMOTE was given no registry to find "
                                   "EVAL's plan of it")
            return None
        from rsi.orchestrator.state_machine import (
            read_envelope,  # here: the state machine imports this module
        )

        report = None
        for state, _, ref in self.registry.done_states(ctx.gen):
            if state != State.EVAL.value:
                continue
            out = read_envelope(self.artifacts, ref).get("output") or {}
            if (out.get("cand_results_ref"), out.get("parent_results_ref")) == (inp.cand_results_ref,
                                                                                 inp.parent_results_ref):
                report = json.loads(self.artifacts.get_bytes(out["report_ref"]))
        spec = ((report or {}).get("benchmarks") or {}).get("target_spec")
        if spec is None and self.require_target:
            raise StageFailure("the run designates a target (use: main benchmarks or required suites), but no EVAL "
                               "report of these results carries its plan (benchmarks.target_spec); rerun EVAL")
        return None if spec is None else TargetSpec.from_json(spec)

    def __call__(self, ctx: StageContext, inp: PromoteInput) -> PromoteOutput:
        cfg = PromotionPointer(config=inp.promotion_config).resolve()
        load = lambda ref: load_results(self.artifacts.get_bytes(ref))
        public = None
        if inp.public_bench_ref is not None:
            public = PublicBenchBound(**json.loads(self.artifacts.get_bytes(inp.public_bench_ref)))
        d = decide(load(inp.cand_results_ref), load(inp.parent_results_ref),
                   best_ancestor=load(inp.ancestor_results_ref) if inp.ancestor_results_ref else None,
                   public_bench=public, config=cfg, target=self.target_spec(ctx, inp))
        if ctx.track == Track.b:
            # imported here: the orchestrator does not depend on the stages
            from rsi.pipeline import trackb

            d = trackb.guard_promotion(self.artifacts, d, inp.cand_results_ref, config=cfg)
        blob = json.dumps(dataclasses.asdict(d), sort_keys=True).encode()
        if ctx.replay:
            (ctx.work_dir / "decision.json").write_bytes(blob)
            ref = hashlib.sha256(blob).hexdigest()
        else:
            ref = self.artifacts.put_bytes(blob)
        return PromoteOutput(promote=d.promote, branch=d.branch, reasons=d.reasons, decision_ref=ref)
