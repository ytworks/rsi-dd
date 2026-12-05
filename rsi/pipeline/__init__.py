"""Real stage implementations of one self-improvement generation (docs/PLAN.md §5).

    ANALYZE  analyze.py    capability profile from the previous generation's records
    PROPOSE  propose.py    rsi.curriculum.proposer with a persisted reference buffer
    STUDENT  student.py    n samples per task with the current checkpoint, verified
    TEACH    teach.py      rsi.teacher.ladder on tasks with p_S < 1
    VERIFY   verify.py     second verification; experience candidates
    SELECT   select.py     frontier filter; shortest verified answer per task -> SFT examples
    TRAIN    train.py      the strategy's loss (sft, srt, opsd, sft_then_opsd, grpo); training image,
                           with the on-policy sub-steps of a round in the dev image
    BUILD    build.py      adapter conversion, serve manifest, GET /models check
    EVAL     evaluate.py   fresh gate for candidate, parent and best ancestor; with
                           `eval.isolation.enabled` the report of the eval box is imported instead
    PROMOTE  evaluate.py   `promoter_for`: rsi.orchestrator.promoter.DecidePromoter on the per-item
                           results, or with `eval.isolation.enabled` the decision the eval box took
    META     meta.py       strategy search (PLAN §4.8): plans trials, stops until
                           scripts/run_meta_trials.sh has run them, then decides. With
                           `strategy.meta.enabled: false` (the default) the strategy is carried forward.

Stages run in different containers (everything but TRAIN in the dev image, TRAIN in the
training image); scripts/run_generation.sh drives them from the host. It sets
$RSI_ONLY_STATES (comma-separated state names) in each container, and a stage outside
that list refuses to run there with `StageFailure` instead of failing half-way for want
of a sandbox, a server or torch.
"""
from __future__ import annotations

import os

from rsi.orchestrator.stages import StageContext, StageFailure, Stages
from rsi.pipeline.runtime import Runtime


def _guard(stage, allowed: frozenset[str] | None):
    if allowed is None:
        return stage

    def guarded(ctx: StageContext, inp):
        if ctx.state.value not in allowed:
            raise StageFailure(f"{ctx.state.value} is not allowed in this container "
                               f"(RSI_ONLY_STATES={','.join(sorted(allowed))}); run it where it belongs "
                               "(scripts/run_generation.sh sequences the containers)")
        return stage(ctx, inp)

    return guarded


def build_stages(rt: Runtime) -> Stages:
    from rsi.pipeline.analyze import Analyze
    from rsi.pipeline.build import Build
    from rsi.pipeline.evaluate import Evaluate, promoter_for
    from rsi.pipeline.meta import Meta
    from rsi.pipeline.propose import Propose
    from rsi.pipeline.select import Select
    from rsi.pipeline.student import Student
    from rsi.pipeline.teach import Teach
    from rsi.pipeline.train import Train
    from rsi.pipeline.verify import Verify

    only = os.environ.get("RSI_ONLY_STATES", "").strip()
    allowed = frozenset(s.strip() for s in only.split(",") if s.strip()) if only else None
    stages = dict(analyze=Analyze(rt), propose=Propose(rt), student=Student(rt), teach=Teach(rt),
                  verify=Verify(rt), select=Select(rt), train=Train(rt), build=Build(rt), eval=Evaluate(rt),
                  promote=promoter_for(rt), meta=Meta(rt))
    return Stages(**{k: _guard(v, allowed) for k, v in stages.items()})


def build_real_stages(services) -> Stages:
    """Entry point of the "real" stage set (rsi.orchestrator.factories)."""
    return build_stages(Runtime.from_services(services))
