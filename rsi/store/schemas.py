"""Record types shared by every module (docs/PLAN.md §4.1).

Records are immutable and addressed by a hash of their content, so the same
input always yields the same id and reruns can be detected.
"""
from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def content_hash(obj: Any) -> str:
    """Stable 16-hex-digit hash of a JSON-serialisable object."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def derive_seed(*parts: Any) -> int:
    """Deterministic 31-bit seed from e.g. (generation, state, task_id)."""
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    def digest(self) -> str:
        return content_hash(self.model_dump(mode="json"))


class Role(str, Enum):
    student = "student"
    teacher = "teacher"


class Track(str, Enum):
    a = "A"  # Inkling 2 Mini, fixed 3 passes
    b = "B"  # varloop research checkpoint


class DistillKind(str, Enum):
    self_ = "self"
    cross_checkpoint = "cross_checkpoint"


class CkptStatus(str, Enum):
    candidate = "candidate"
    promoted = "promoted"
    rejected = "rejected"
    rolled_back = "rolled_back"


class Provenance(Record):
    git_sha: str
    container_digest: str
    seed: int


class InferenceConfig(Record):
    reasoning_effort: float = Field(ge=0.0, le=0.99)
    n_samples: int = Field(default=1, ge=1)
    max_tool_calls: int = Field(default=0, ge=0)
    max_tokens: int = Field(gt=0)
    loop_num_passes: int | None = Field(default=None, ge=1, le=5)  # Track B only


class Task(Record):
    task_id: str
    gen: int = Field(ge=0)
    domain: str
    kind: str
    prompt: str
    verifier_spec: dict[str, Any]
    proposer_ckpt: str
    seed: int
    novelty: float | None = None
    est_difficulty: float | None = None
    parent_ids: tuple[str, ...] = ()
    image_refs: tuple[str, ...] = ()  # ordered SHA256 references into the role's PNG store
    group_id: str | None = None

    def digest(self) -> str:
        # Preserve identifiers in pre-multimodal generation records.
        if not self.image_refs and self.group_id is None:
            return content_hash(self.model_dump(mode="json", exclude={"image_refs", "group_id"}))
        return super().digest()


class Attempt(Record):
    attempt_id: str
    task_id: str
    ckpt: str
    role: Role
    config: InferenceConfig
    level: int = Field(ge=0)  # 0 = student, 1..5 = teacher ladder stage
    text: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    n_api_calls: int = Field(ge=0)
    out_tokens: int = Field(ge=0)
    wall_s: float = Field(ge=0)
    gpu_s: float = Field(ge=0)
    seed: int


class Verdict(Record):
    attempt_id: str
    passed: bool
    verifier_id: str
    verifier_version: str
    evidence_hash: str
    credit: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    component_scores: dict[str, float] = {}

    def model_post_init(self, context: Any, /) -> None:
        if self.credit is None:
            object.__setattr__(self, "credit", float(self.passed))
        if any(not 0 <= v <= 1 for v in self.component_scores.values()):
            raise ValueError("component score outside [0,1]")

    flags: tuple[str, ...] = ()

    def digest(self) -> str:
        if not self.component_scores and self.credit == float(self.passed):
            return content_hash(self.model_dump(mode="json", exclude={"component_scores", "credit"}))
        return super().digest()


class Experience(Record):
    exp_id: str
    task_id: str
    student_attempt_ids: tuple[str, ...]
    teacher_attempt_id: str
    teacher_cost_tokens: int = Field(ge=0)
    scores: dict[str, float] = {}
    selected: bool = False


class Checkpoint(Record):
    ckpt_id: str
    parent_id: str | None
    track: Track
    adapter_hash: str | None
    master_hash: str
    served_hash: str
    strategy_id: str
    train_budget_gpu_s: float = Field(ge=0)
    distill_kind: DistillKind
    status: CkptStatus = CkptStatus.candidate
