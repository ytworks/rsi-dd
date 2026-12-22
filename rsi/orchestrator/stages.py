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

Stages that need more than one container. The pipeline runs in two images: "dev"
(sandbox, access to the model servers, no torch) and "train" (torch and the
training GPU, no access to the servers). A stage whose work is split between them
does it as named sub-steps, `ctx.steps.run(name, fn, container="train")`:

* a sub-step that was completed before - by this process or an earlier one, in
  either container - is not run again; its recorded result is returned;
* a sub-step that has to run where this process is not raises `NeedsContainer`.
  The state machine records the hand-over and ends the process with
  `state_machine.EXIT_NEEDS_CONTAINER`; the host driver (scripts/run_generation.sh)
  runs the same command in the other container, the stage is called again with
  the same `ctx.work_dir`, skips what is done and carries on;
* a crash inside a sub-step records nothing for it: on re-entry that sub-step
  starts again, the completed ones do not.

`ctx.container` is None when one process may do everything (tests, a single image).
`NeedsContainer` is a `BaseException` so that no `except Exception` on the way up
can turn a hand-over into a failure.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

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


CONTAINERS: tuple[str, ...] = ("dev", "train")


class NeedsContainer(BaseException):
    """Raised by a stage: the rest of its work needs the other container (see the module docstring)."""

    def __init__(self, container: str, detail: str = ""):
        if container not in CONTAINERS:
            raise ValueError(f"unknown container {container!r}; expected one of {CONTAINERS}")
        super().__init__(f"needs the {container} container" + (f": {detail}" if detail else ""))
        self.container, self.detail = container, detail


_STEP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.=+-]{0,79}$")


class SubSteps:
    """Completed sub-steps of one stage execution: one JSON file each under `directory`
    (`<ctx.work_dir>/substeps`), written with a rename after an fsync.

    A record holds the sub-step's result, where it ran, and what it charged to the stage
    budget, so the cost of the work is known whichever process did it.
    """

    def __init__(self, directory: Path, container: str | None = None, budget: Any = None):
        self.dir, self.container, self.budget = Path(directory), container, budget

    def _path(self, name: str) -> Path:
        if not _STEP_NAME.match(name):
            raise ValueError(f"bad sub-step name {name!r} (letters, digits and _ . = + -, at most 80 characters)")
        return self.dir / f"{name}.json"

    def _records(self) -> list[dict]:
        if not self.dir.is_dir():
            return []
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in self.dir.glob("*.json")]
        return sorted(recs, key=lambda r: (r["seq"], r["name"]))

    def done(self, name: str) -> bool:
        return self._path(name).is_file()

    def result(self, name: str) -> Any:
        """Recorded result of a completed sub-step (KeyError if it is not completed)."""
        p = self._path(name)
        if not p.is_file():
            raise KeyError(f"sub-step {name!r} is not completed")
        return json.loads(p.read_text(encoding="utf-8"))["result"]

    def names(self) -> list[str]:
        """Completed sub-steps, in the order they were completed."""
        return [r["name"] for r in self._records()]

    def usage(self) -> tuple[float, int]:
        """(GPU seconds, tokens) charged by the completed sub-steps, in whichever process."""
        recs = self._records()
        return sum(r["usage"]["gpu_s"] for r in recs), sum(r["usage"]["tokens"] for r in recs)

    def require(self, container: str | None, what: str = "") -> None:
        """Raise `NeedsContainer` unless this process may work in `container` (None: anywhere)."""
        if container is not None and self.container is not None and container != self.container:
            raise NeedsContainer(container, what)

    def run(self, name: str, fn: Callable[[], Any], *, container: str | None = None) -> Any:
        """Result of sub-step `name`: the recorded one if it was completed before, else `fn()`'s.

        `fn` runs only in `container` (None: anywhere); elsewhere `NeedsContainer` is raised
        before anything is done. Its result must be JSON-serialisable and comes back as JSON
        gives it back (tuples as lists), the same on the first run and on every later call.
        If `fn` raises nothing is recorded, so it must cope with its own leftovers when it
        is started again.
        """
        path = self._path(name)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))["result"]
        self.require(container, f"sub-step {name}")
        before = getattr(self.budget, "spent", None)
        t0 = time.monotonic()
        result = fn()
        after = getattr(self.budget, "spent", None)
        usage = {"gpu_s": 0.0, "tokens": 0} if before is None or after is None else {
            "gpu_s": after.gpu_s - before.gpu_s, "tokens": after.tokens - before.tokens}
        rec = {"name": name, "seq": len(self._records()), "container": self.container, "result": result,
               "usage": usage, "wall_s": round(time.monotonic() - t0, 3), "ts": time.time()}
        blob = json.dumps(rec, sort_keys=True, ensure_ascii=False)  # fails here if the result is not JSON
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return json.loads(blob)["result"]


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
    container: str | None = None  # "dev" or "train": where this process runs; None: it may do everything

    @property
    def steps(self) -> SubSteps:
        """The sub-steps of this execution. Derived from `work_dir`, so a context made with
        `dataclasses.replace(ctx, work_dir=...)` gets sub-steps of its own."""
        return SubSteps(self.work_dir / "substeps", self.container, self.budget)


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
    """`master_hash` and `served_hash` are set by a trainer whose adapter already is the model
    that gets served (docs/compat.md: no merge, no re-quantisation). The state machine then
    registers the candidate `Checkpoint` when TRAIN completes and BUILD has to arrive at the
    same hashes; with None the candidate is registered after BUILD, from BUILD's hashes."""

    adapter_hash: str
    adapter_path: str
    distill_kind: DistillKind = DistillKind.self_
    n_steps: int = Field(default=0, ge=0)
    final_loss: float | None = None
    master_hash: str | None = None
    served_hash: str | None = None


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
    forced: bool  # always False now; a former rule forced META after three rejected generations (kept for old runs)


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
    """Raises `TrainDiverged` on NaN or divergence, `NeedsContainer` to continue in the other container."""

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
