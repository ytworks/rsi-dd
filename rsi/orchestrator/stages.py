"""Stage interfaces of the generation state machine (docs/PLAN.md §5).

One Protocol per state. A stage is a callable `(ctx, inp) -> out`; `inp` and
`out` are small frozen pydantic models that carry references (artifact digests,
record-set ids, paths) and counts, never the data itself. The orchestrator does
not import the packages that implement the stages; they are injected as a
`Stages` bundle.

Contract every stage must honour:

* Deterministic given `(ctx.seed, inp)` as far as the backend allows; any
  randomness derives from `ctx.seed`.
* Idempotent: a stage that was interrupted is called again from its start with
  the same `ctx` and `inp`. Records it wrote before the crash are content
  addressed, so writing them again is harmless.
* Spending is announced *before* it happens with `ctx.budget.charge(...)`,
  which raises `BudgetExceeded` when the request would pass the allotment.
* With `ctx.replay` true the stage writes only under `ctx.work_dir` and leaves
  the main registry and artifact store untouched (it may read them).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, Field

from rsi.store.schemas import DistillKind, InferenceConfig, Track

if TYPE_CHECKING:
    from rsi.orchestrator.budget import StageBudget


class State(str, Enum):
    ANALYZE = "ANALYZE"
    PROPOSE = "PROPOSE"
    STUDENT = "STUDENT"
    TEACH = "TEACH"
    VERIFY = "VERIFY"
    SELECT = "SELECT"
    TRAIN = "TRAIN"
    BUILD = "BUILD"
    EVAL = "EVAL"
    PROMOTE = "PROMOTE"
    META = "META"


STATE_ORDER: tuple[State, ...] = tuple(State)


class TrainDiverged(Exception):
    """Raised by a `Trainer` on NaN or divergence. Retried once with a halved learning rate."""


class StageFailure(Exception):
    """A stage finished and its result is unusable (e.g. BUILD: quantisation gap over the
    threshold). The generation ends as failed; the parent stays current."""


@dataclass(frozen=True)
class StageContext:
    gen: int
    state: State
    track: Track
    parent_ckpt: str
    best_ancestor_ckpt: str  # equals parent_ckpt when the parent is the best ancestor
    strategy_id: str  # look the spec up in the StrategyStore
    seed: int  # derive_seed(gen, state, <attempt key>)
    code_version: str
    input_hash: str
    work_dir: Path  # private to this execution and kept across its reruns (a stage may keep resume state here)
    budget: "StageBudget"
    replay: bool = False


class _IO(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- ANALYZE: previous generation's logs -> CapabilityProfile
class AnalyzeInput(_IO):
    prev_gen: int | None


class AnalyzeOutput(_IO):
    profile_ref: str


# --- PROPOSE: profile -> tasks
class ProposeInput(_IO):
    profile_ref: str
    n_tasks: int
    difficulty: float
    relaxed: bool  # True on the retry after a low valid rate: `difficulty` is the fallback value
    round: int  # 0, then +1 for every loop back from SELECT
    prior_task_set_refs: tuple[str, ...] = ()


class ProposeOutput(_IO):
    task_set_ref: str
    n_proposed: int = Field(ge=0)
    n_valid: int = Field(ge=0)

    @property
    def valid_rate(self) -> float:
        return self.n_valid / self.n_proposed if self.n_proposed else 0.0


# --- STUDENT: tasks -> student attempts (C_std, n_attempts samples per task)
class StudentInput(_IO):
    task_set_ref: str
    n_attempts: int
    inference: InferenceConfig


class StudentOutput(_IO):
    attempt_set_ref: str
    n_tasks: int = Field(ge=0)
    n_attempts: int = Field(ge=0)


# --- TEACH: tasks the student failed -> teacher attempts, cut off at B_max
class TeachInput(_IO):
    task_set_ref: str
    student_attempt_set_ref: str
    b_max_tokens: int


class TeachOutput(_IO):
    attempt_set_ref: str
    n_attempted: int = Field(ge=0)
    n_solved: int = Field(ge=0)
    unsolved_pool_ref: str | None = None


# --- VERIFY: attempts -> verdicts and experience candidates
class VerifyInput(_IO):
    task_set_ref: str
    student_attempt_set_ref: str
    teacher_attempt_set_ref: str


class VerifyOutput(_IO):
    verdict_set_ref: str
    experience_candidates_ref: str
    n_verdicts: int = Field(ge=0)
    n_passed: int = Field(ge=0)
    n_candidates: int = Field(ge=0)
    disabled_verifiers: tuple[str, ...] = ()


# --- SELECT: experience candidates of every round so far -> selected set
class SelectInput(_IO):
    candidate_refs: tuple[str, ...]
    min_experiences: int


class SelectOutput(_IO):
    selected_set_ref: str
    n_candidates: int = Field(ge=0)
    n_selected: int = Field(ge=0)


# --- TRAIN: selected set -> adapter
class TrainInput(_IO):
    selected_set_ref: str
    parent_ckpt: str
    learning_rate: float  # already scaled; lr_scale says by how much
    lr_scale: float


class TrainOutput(_IO):
    adapter_hash: str
    adapter_path: str
    distill_kind: DistillKind = DistillKind.self_
    n_steps: int = Field(default=0, ge=0)
    final_loss: float | None = None


# --- BUILD: adapter -> master (BF16) -> served (NVFP4)
class BuildInput(_IO):
    parent_ckpt: str
    adapter_hash: str
    adapter_path: str


class BuildOutput(_IO):
    master_hash: str
    served_hash: str
    served_path: str
    quant_divergence: float | None = None


# --- EVAL: served candidate vs parent (and best ancestor) on a fresh gate -> report
class EvalInput(_IO):
    ckpt_id: str
    served_hash: str
    served_path: str
    parent_ckpt: str
    best_ancestor_ckpt: str | None  # None: the parent is the best ancestor
    gate_seed: int  # drawn after the candidate's weight hash is fixed
    inference_seeds: tuple[int, ...]
    items_per_domain: int
    inference: InferenceConfig


class EvalOutput(_IO):
    """`*_results_ref` are artifact digests of JSONL files, one `rsi.eval.harness.ItemResult` per line."""

    report_ref: str
    cand_results_ref: str
    parent_results_ref: str
    ancestor_results_ref: str | None = None
    public_bench_ref: str | None = None  # JSON {"estimate":..., "upper":...}
    n_items: int = Field(default=0, ge=0)


# --- PROMOTE: report -> decision (the state machine applies it to the lineage)
class PromoteInput(_IO):
    ckpt_id: str
    parent_ckpt: str
    cand_results_ref: str
    parent_results_ref: str
    ancestor_results_ref: str | None
    public_bench_ref: str | None
    promotion_config: str  # pointer "module:ATTR" to a PromotionConfig inside rsi.eval


class PromoteOutput(_IO):
    promote: bool
    branch: str  # "main", "efficiency" or "none"
    reasons: tuple[str, ...] = ()
    decision_ref: str | None = None


# --- META: strategy candidates -> next StrategyConfig
class MetaInput(_IO):
    current_strategy_id: str
    promoted: bool
    consecutive_rejections: int
    forced: bool  # True after three consecutive rejected generations


class MetaOutput(_IO):
    next_strategy_id: str  # must already be in the StrategyStore; may equal the current one
    n_candidates_tried: int = Field(default=0, ge=0)


class Analyzer(Protocol):
    def __call__(self, ctx: StageContext, inp: AnalyzeInput) -> AnalyzeOutput: ...


class Proposer(Protocol):
    def __call__(self, ctx: StageContext, inp: ProposeInput) -> ProposeOutput: ...


class StudentRunner(Protocol):
    def __call__(self, ctx: StageContext, inp: StudentInput) -> StudentOutput: ...


class Teacher(Protocol):
    def __call__(self, ctx: StageContext, inp: TeachInput) -> TeachOutput: ...


class VerifierStage(Protocol):
    def __call__(self, ctx: StageContext, inp: VerifyInput) -> VerifyOutput: ...


class Selector(Protocol):
    def __call__(self, ctx: StageContext, inp: SelectInput) -> SelectOutput: ...


class Trainer(Protocol):
    """Raises `TrainDiverged` on NaN or divergence."""

    def __call__(self, ctx: StageContext, inp: TrainInput) -> TrainOutput: ...


class Builder(Protocol):
    """Raises `StageFailure` when the quantised model drifts too far from the master."""

    def __call__(self, ctx: StageContext, inp: BuildInput) -> BuildOutput: ...


class Evaluator(Protocol):
    def __call__(self, ctx: StageContext, inp: EvalInput) -> EvalOutput: ...


class Promoter(Protocol):
    def __call__(self, ctx: StageContext, inp: PromoteInput) -> PromoteOutput: ...


class MetaController(Protocol):
    def __call__(self, ctx: StageContext, inp: MetaInput) -> MetaOutput: ...


@dataclass(frozen=True)
class Stages:
    analyze: Analyzer
    propose: Proposer
    student: StudentRunner
    teach: Teacher
    verify: VerifierStage
    select: Selector
    train: Trainer
    build: Builder
    eval: Evaluator
    promote: Promoter
    meta: MetaController

    def get(self, state: State):
        return getattr(self, _FIELD[state])


_FIELD = {
    State.ANALYZE: "analyze", State.PROPOSE: "propose", State.STUDENT: "student", State.TEACH: "teach",
    State.VERIFY: "verify", State.SELECT: "select", State.TRAIN: "train", State.BUILD: "build",
    State.EVAL: "eval", State.PROMOTE: "promote", State.META: "meta",
}
IO_TYPES: dict[State, tuple[type[_IO], type[_IO]]] = {
    State.ANALYZE: (AnalyzeInput, AnalyzeOutput), State.PROPOSE: (ProposeInput, ProposeOutput),
    State.STUDENT: (StudentInput, StudentOutput), State.TEACH: (TeachInput, TeachOutput),
    State.VERIFY: (VerifyInput, VerifyOutput), State.SELECT: (SelectInput, SelectOutput),
    State.TRAIN: (TrainInput, TrainOutput), State.BUILD: (BuildInput, BuildOutput),
    State.EVAL: (EvalInput, EvalOutput), State.PROMOTE: (PromoteInput, PromoteOutput),
    State.META: (MetaInput, MetaOutput),
}
