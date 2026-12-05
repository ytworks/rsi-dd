"""PROMOTE stage backed by `rsi.eval.promote.decide` (thresholds stay in rsi.eval)."""
from __future__ import annotations

import dataclasses
import hashlib
import json

from rsi.eval.harness import ItemResult
from rsi.eval.promote import PublicBenchBound, decide
from rsi.orchestrator.config import PromotionPointer
from rsi.orchestrator.stages import PromoteInput, PromoteOutput, StageContext
from rsi.store.artifacts import ArtifactStore


def dump_results(results: list[ItemResult]) -> bytes:
    """JSONL encoding of gate results, the format `EvalOutput.*_results_ref` points to."""
    return "".join(json.dumps(dataclasses.asdict(r), sort_keys=True) + "\n" for r in results).encode()


def load_results(data: bytes) -> list[ItemResult]:
    return [ItemResult(**json.loads(line)) for line in data.decode().splitlines() if line.strip()]


class DecidePromoter:
    def __init__(self, artifacts: ArtifactStore):
        self.artifacts = artifacts

    def __call__(self, ctx: StageContext, inp: PromoteInput) -> PromoteOutput:
        cfg = PromotionPointer(config=inp.promotion_config).resolve()
        load = lambda ref: load_results(self.artifacts.get_bytes(ref))  # noqa: E731
        public = None
        if inp.public_bench_ref is not None:
            public = PublicBenchBound(**json.loads(self.artifacts.get_bytes(inp.public_bench_ref)))
        d = decide(load(inp.cand_results_ref), load(inp.parent_results_ref),
                   best_ancestor=load(inp.ancestor_results_ref) if inp.ancestor_results_ref else None,
                   public_bench=public, config=cfg)
        blob = json.dumps(dataclasses.asdict(d), sort_keys=True).encode()
        if ctx.replay:
            (ctx.work_dir / "decision.json").write_bytes(blob)
            ref = hashlib.sha256(blob).hexdigest()
        else:
            ref = self.artifacts.put_bytes(blob)
        return PromoteOutput(promote=d.promote, branch=d.branch, reasons=d.reasons, decision_ref=ref)
