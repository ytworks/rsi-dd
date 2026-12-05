"""META: a no-op. It carries the current strategy forward unchanged.

The real meta-controller (docs/PLAN.md §4.8: propose strategy candidates, run them on 10%
of the generation budget, inherit the best one only if it beats the default) is not
implemented. This also holds when META is forced after three rejected generations: the
same strategy comes back, so a fourth rejection stops the run as the state machine says.
"""
from __future__ import annotations

from rsi.orchestrator.stages import MetaInput, MetaOutput, StageContext
from rsi.pipeline.runtime import Runtime


class NoOpMeta:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: MetaInput) -> MetaOutput:
        return MetaOutput(next_strategy_id=inp.current_strategy_id, n_candidates_tried=0)
