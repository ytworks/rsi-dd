"""Typed, strict configuration: `configs/base.yaml` plus a strategy file.

Unknown keys are errors at every level. The promotion thresholds are not
configurable here: the config only names a `PromotionConfig` object that lives
inside `rsi.eval` (see `PromotionPointer`).
"""
from __future__ import annotations

import importlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from rsi.eval.promote import PromotionConfig
from rsi.orchestrator.budget import Allotment
from rsi.orchestrator.stages import State
from rsi.store.artifacts import data_root
from rsi.store.schemas import InferenceConfig, Track, content_hash

EFFORT_NAMES = {"medium": 0.7}  # PLAN §1.2: standard inference C_std


class ConfigError(Exception):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ReplicaConfig(_Strict):
    urls: tuple[str, ...] = Field(min_length=1)

    @field_validator("urls")
    @classmethod
    def _http(cls, v):
        for u in v:
            if not u.startswith(("http://", "https://")):
                raise ValueError(f"replica url must be http(s): {u!r}")
        if len(set(v)) != len(v):
            raise ValueError("duplicate replica url")
        return v


class StandardInference(_Strict):
    reasoning_effort: float | Literal["medium"]
    max_tokens: int = Field(gt=0)
    max_tool_calls: int = Field(default=0, ge=0)

    @field_validator("reasoning_effort")
    @classmethod
    def _range(cls, v):
        if not isinstance(v, str) and not 0.0 <= v <= 0.99:
            raise ValueError("reasoning_effort must be in [0, 0.99] or 'medium'")
        return v

    def to_inference_config(self) -> InferenceConfig:
        e = self.reasoning_effort
        return InferenceConfig(reasoning_effort=EFFORT_NAMES[e] if isinstance(e, str) else e,
                               n_samples=1, max_tool_calls=self.max_tool_calls, max_tokens=self.max_tokens)


class InferenceSection(_Strict):
    standard: StandardInference


class GateConfig(_Strict):
    items_per_domain: int = Field(gt=0)
    seeds_per_item: int = Field(gt=0)


class PromotionPointer(_Strict):
    """`module:ATTRIBUTE` naming a `PromotionConfig`; the module must be inside `rsi.eval`."""

    config: str = "rsi.eval.promote:DEFAULT_CONFIG"

    @field_validator("config")
    @classmethod
    def _inside_eval(cls, v: str):
        mod, sep, attr = v.partition(":")
        if not sep or not attr.isidentifier() or not (mod == "rsi.eval" or mod.startswith("rsi.eval.")):
            raise ValueError("promotion config must be 'rsi.eval.<module>:<ATTRIBUTE>'")
        return v

    def resolve(self) -> PromotionConfig:
        mod, _, attr = self.config.partition(":")
        obj = getattr(importlib.import_module(mod), attr, None)
        if not isinstance(obj, PromotionConfig):
            raise ConfigError(f"{self.config} is not a PromotionConfig")
        return obj


class BudgetConfig(_Strict):
    generation: Allotment = Allotment()
    stages: dict[State, Allotment] = {}


class RunConfig(_Strict):
    data_root: str | None = None  # None: $RSI_DATA_ROOT, else ./data
    track: Track = Track.a
    base_model: str
    stage_set: str = "real"
    replicas: ReplicaConfig
    inference: InferenceSection
    gate: GateConfig
    promotion: PromotionPointer = PromotionPointer()
    budgets: BudgetConfig = BudgetConfig()
    strategy: str  # path of the initial strategy file, relative to this file

    def root(self) -> Path:
        return data_root(self.data_root)

    def result_hash(self) -> str:
        """Hash of the settings that change what stages compute (not budgets, urls or paths)."""
        return content_hash(self.model_dump(mode="json", include={"track", "base_model", "inference", "gate",
                                                                  "promotion"}))


class _Section(_Strict):
    params: dict[str, Any] = {}  # passed through to the stage implementation


class CurriculumStrategy(_Section):
    n_tasks: int = Field(gt=0)
    difficulty: float
    fallback_difficulty: float  # used by the single retry after a low valid rate


class StudentStrategy(_Section):
    n_attempts: int = Field(default=8, gt=0)


class TeacherStrategy(_Section):
    b_max_tokens: int = Field(gt=0)


class SelectStrategy(_Section):
    min_experiences: int = Field(ge=1)


class TrainStrategy(_Section):
    learning_rate: float = Field(gt=0)


class StrategySpec(_Strict):
    """What a MetaController may change (PLAN §4.1 `StrategyConfig`). The retry, loop and stop
    rules of §5 are constants of the state machine and deliberately not part of it."""

    parent_id: str | None = None
    curriculum: CurriculumStrategy
    student: StudentStrategy = StudentStrategy()
    teacher: TeacherStrategy
    select: SelectStrategy
    train: TrainStrategy
    stop: _Section = _Section()

    @property
    def strategy_id(self) -> str:
        return content_hash(self.model_dump(mode="json"))


def _load_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _validate(cls, data: dict, path: Path):
    try:
        return cls.model_validate(data)
    except ValidationError as e:
        lines = [f"  {'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in e.errors()]
        raise ConfigError(f"{path}: invalid configuration\n" + "\n".join(lines)) from e


def load_strategy(path: str | os.PathLike[str]) -> StrategySpec:
    p = Path(path)
    return _validate(StrategySpec, _load_yaml(p), p)


def load_config(path: str | os.PathLike[str], data_root_override: str | None = None,
                stage_set: str | None = None) -> tuple[RunConfig, StrategySpec]:
    """Load the base config and the strategy file it points to."""
    p = Path(path)
    data = _load_yaml(p)
    if data_root_override is not None:
        data["data_root"] = data_root_override
    if stage_set is not None:
        data["stage_set"] = stage_set
    cfg = _validate(RunConfig, data, p)
    cfg.promotion.resolve()
    return cfg, load_strategy(p.parent / cfg.strategy)


class StrategyStore:
    """Strategy specs by id under `<root>/strategies/<strategy_id>.json`."""

    def __init__(self, root: Path):
        self.dir = Path(root) / "strategies"

    def put(self, spec: StrategySpec) -> str:
        sid = spec.strategy_id
        dst = self.dir / f"{sid}.json"
        if not dst.exists():
            self.dir.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(spec.model_dump(mode="json"), f, sort_keys=True, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, dst)
        return sid

    def has(self, strategy_id: str) -> bool:
        return (self.dir / f"{strategy_id}.json").is_file()

    def get(self, strategy_id: str) -> StrategySpec:
        p = self.dir / f"{strategy_id}.json"
        if not p.is_file():
            raise KeyError(f"unknown strategy {strategy_id!r}")
        spec = StrategySpec.model_validate(json.loads(p.read_text(encoding="utf-8")))
        if spec.strategy_id != strategy_id:
            raise ConfigError(f"strategy file {p} does not match its id")
        return spec
