"""Typed, strict configuration: `configs/base.yaml` plus a strategy file.

Unknown keys are errors at every level. The promotion thresholds are not
configurable here: the config only names a `PromotionConfig` object that lives
inside `rsi.eval` (see `PromotionPointer`).

Strategy files carry the fields the meta-controller may search (the whitelist of
`rsi.meta.strategy_schema`) either in a typed field or in `<section>.params[<name>]`;
in a strategy file a whitelisted name in `params` must have the whitelist's type (ranges
are the controller's business: a hand-written strategy may lie outside the search space).
`dump_strategy` writes a spec back as a strategy file; `rsi.pipeline.meta` converts
between a spec and the controller's `Strategy`.

Experiment definitions (`configs/experiments/E*.yaml`, PLAN §8) are loaded by
`load_experiment`.
"""
from __future__ import annotations

import importlib
import itertools
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from rsi.eval.promote import PromotionConfig
from rsi.meta.strategy_schema import WHITELIST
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
    """The procedural gate of EVAL. `power` (rsi.eval.sizing.PowerDesign: the smallest improvement promotion must
    detect, with what power), from which `items_per_domain` is computed over the gate's domains (dev
    instruction 2/2 item 7); an explicit `items_per_domain` (a smoke run, a test) is used as given, and
    `rsi.eval.sizing.mde_for` tells what it can detect."""

    items_per_domain: int | None = Field(default=None, gt=0)
    seeds_per_item: int = Field(gt=0)
    power: Any = None  # rsi.eval.sizing.PowerDesign (typed below: the eval package is imported lazily)

    @model_validator(mode="after")
    def _sized(self):
        if self.power is None:
            if self.items_per_domain is None:
                raise ValueError("gate needs items_per_domain or power")
            return self
        from rsi.eval.holdout_gen import DOMAINS
        from rsi.eval.sizing import PowerDesign, items_needed, per_group

        design = self.power if isinstance(self.power, PowerDesign) else PowerDesign.model_validate(self.power)
        need = per_group(items_needed(design, seeds=self.seeds_per_item), len(DOMAINS), design.min_items)
        object.__setattr__(self, "power", design)
        if self.items_per_domain is None:
            object.__setattr__(self, "items_per_domain", need)
        return self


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


ROLE_NAMES = ("student", "teacher", "proposer")


class RolesConfig(_Strict):
    """Which checkpoint plays each role; None = the generation's parent (the normal case).

    Used by the Level 2 measurements (PLAN §4.9): e.g. M_g as proposer and teacher with a
    fresh M_0 as the student that gets trained. A checkpoint id must exist in the run's
    lineage when the stage that uses it starts.
    """

    student: str | None = None
    teacher: str | None = None
    proposer: str | None = None

    @field_validator(*ROLE_NAMES)
    @classmethod
    def _ckpt_id(cls, v):
        if v is not None and (not v or v != v.strip() or any(c.isspace() for c in v)):
            raise ValueError("a role override must be a checkpoint id (no whitespace) or null")
        return v

    def get(self, role: str) -> str | None:
        if role not in ROLE_NAMES:
            raise KeyError(f"unknown role {role!r}; roles: {', '.join(ROLE_NAMES)}")
        return getattr(self, role)

    def overridden(self) -> dict[str, str]:
        return {r: getattr(self, r) for r in ROLE_NAMES if getattr(self, r) is not None}


class LineageConfig(_Strict):
    """The multi-generation loop (scripts/run_lineage.sh; PLAN §5 and §9 Phase 5)."""

    # Numbers of completed generations after which the sealed evaluation is run (0 = the base
    # model, before generation 0). PLAN §4.9: the sealed split may be used four times at most.
    sealed_generations: tuple[int, ...] = ()
    # Consecutive generations that end without a candidate (too few experiences, diverged
    # training) before the loop stops and asks for attention.
    max_no_candidate: int = Field(default=2, ge=1)

    @field_validator("sealed_generations")
    @classmethod
    def _milestones(cls, v):
        if any(g < 0 for g in v) or list(v) != sorted(set(v)):
            raise ValueError("sealed_generations must be increasing, non-negative and without repeats")
        if len(v) > 4:
            raise ValueError("the sealed split may be used at most 4 times (PLAN §4.9)")
        return v


class EvalIsolationConfig(_Strict):
    """Where EVAL / PROMOTE run (rsi/eval/isolation.py, scripts/eval_isolation.sh)."""

    enabled: bool = False  # True: the gate runs in the eval box; the dev container never generates gate items
    home: str | None = None  # eval home as the containers see it; None: $RSI_EVAL_HOME, else <$RSI_DATA_ROOT>/evalbox
    replica_urls: tuple[str, ...] | None = None  # servers used for evaluation only; None: `replicas.urls`


class EvalAdapterConfig(_Strict):
    """What the eval box accepts as a candidate (rsi/eval/adapter_check.py)."""

    rank: int = Field(default=16, gt=0, le=64)
    lora_alpha: int | None = Field(default=None, gt=0)  # None: equal to the rank
    max_bytes: int = Field(default=256 << 20, gt=0)


class PublicVetoConfig(_Strict):
    """Public-benchmark veto of the promotion rule (rsi/eval/public_veto.py); off unless enabled."""

    enabled: bool = False
    max_requests: int = Field(default=4000, gt=0)  # per generation, candidate and best ancestor together
    seeds_per_item: int = Field(default=1, gt=0)
    benchmarks: tuple[str, ...] | None = None  # None: every fetched benchmark


class EvalSection(_Strict):
    isolation: EvalIsolationConfig = EvalIsolationConfig()
    adapter: EvalAdapterConfig = EvalAdapterConfig()
    public_veto: PublicVetoConfig = PublicVetoConfig()


_BENCH_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")  # rsi.eval.benchmarks.plugins.check_name


class BenchmarkEntry(_Strict):
    """One entry of `benchmarks` (docs/BENCHMARKS.md §5), handed as it is to
    `rsi.eval.benchmarks.plugins.load_configured`. None keeps the spec's (or plug-in's) setting."""

    name: str  # installed by scripts/add_benchmark.py, registered by a plug-in, or bundled
    spec: str | None = None  # a spec file read in place; relative: to the directory of the config file
    use: Literal["main", "veto", "report"] | None = None  # of the gate role in the promotion decision
    roles: dict[str, Any] | None = None  # {steer, gate, sealed, after, after_role}; frozen once installed
    allow_style_references: bool | None = None  # a few steer items shown to the proposer as examples

    @field_validator("name")
    @classmethod
    def _name(cls, v: str):
        if not _BENCH_NAME.match(v):
            raise ValueError("a benchmark name is 1-64 characters of a-z, 0-9, '_' and '-'")
        return v

    @field_validator("roles")
    @classmethod
    def _roles(cls, v):
        if v is None:
            return v
        # imported here: importing rsi.eval.benchmarks loads the adapters
        from rsi.eval.benchmarks.roles import RoleError, RoleSpec

        try:
            return RoleSpec.from_mapping(v).to_json()
        except RoleError as e:
            raise ValueError(str(e)) from None


class SteerEvalConfig(_Strict):
    """ANALYZE: the current checkpoint on a sample of each configured benchmark's steer role."""

    items: int = Field(default=200, ge=0)  # per benchmark; a stable sample, drawn anew every generation; 0: none
    seeds_per_item: int = Field(default=1, gt=0)
    max_requests: int = Field(default=2000, gt=0)  # per generation, all benchmarks together


class RequiredSkillConfig(_Strict):
    """A skill of a required suite: it needs this many gate items in as many clusters, and must not regress."""

    name: str = Field(min_length=1, max_length=64)  # an item's meta[skill_key], else its category
    min_items: int = Field(default=1, gt=0)
    min_clusters: int = Field(default=1, gt=0)


class RequiredSuiteConfig(_Strict):
    """A required suite of the designated target (rsi.eval.benchmarks.target.required_suites): promotion
    rests on it, and its minimum is reserved from the request budget before anything else. Its
    benchmarks must be configured with `use: main`. The promotion config's evidence floors apply too."""

    name: str = Field(min_length=1, max_length=64)
    benchmarks: tuple[str, ...] = ()  # (): the benchmark called `name`
    min_items: int = Field(default=1, gt=0)
    min_clusters: int = Field(default=1, gt=0)
    skills: tuple[RequiredSkillConfig, ...] = ()
    skill_key: str = "skill"


class GateBenchConfig(_Strict):
    """EVAL: candidate, parent and best ancestor on each configured benchmark's gate role."""

    seeds_per_item: int | None = Field(default=None, gt=0)  # None: gate.seeds_per_item
    max_requests: int = Field(default=20000, gt=0)  # per generation, all models together
    main_by: Literal["benchmark", "category"] = "benchmark"  # domain of `use: main` evidence
    # Required suites of the designated target; every `use: main` benchmark that none names is one of its own.
    required: tuple[RequiredSuiteConfig, ...] = ()
    # The base model M0 also answers the target items when it is neither the parent nor the best ancestor
    # (Level 1, "beats the base": reported, never decided on). Counted in max_requests; dropped when only
    # the decision's minimum fits.
    base_reference: bool = True
    # A target domain whose imported gate cannot meet its required evidence (the manifest's
    # evidence_shortfalls) can only end as insufficient_evidence. "continue" (default): the generation trains,
    # the shortfall is recorded in the profile, the verdict says insufficient_evidence and the lineage goes on
    # from the candidate. "stop": ANALYZE refuses to start the generation (nothing is spent).
    insufficient: Literal["stop", "continue"] = "continue"


class BenchmarkEvalConfig(_Strict):
    """How the configured benchmarks are evaluated; read only when `benchmarks` is not empty."""

    steer: SteerEvalConfig = SteerEvalConfig()
    gate: GateBenchConfig = GateBenchConfig()
    style_references: int = Field(default=3, ge=0)  # PROPOSE: per benchmark with allow_style_references


class DiagnosticConfig(_Strict):
    """ANALYZE's diagnostic set (PLAN §4.2): the current checkpoint on a fresh `diag`-split sample of the
    procedural generator (rsi.eval.holdout_gen) every generation, merged into the capability profile."""

    enabled: bool = False
    items_per_template: int = Field(default=2, gt=0)
    seeds_per_item: int = Field(default=1, gt=0)


class ToolUseConfig(_Strict):
    """Tool calls of the `tool_use` task family (rsi/curriculum/families/tool_use.py)."""

    # Cap per attempt at a tool_use task. None: inference.standard.max_tool_calls when it is above 0,
    # else rsi.pipeline.runtime.DEFAULT_TOOL_CALLS. Tasks of other families keep the standard config.
    max_tool_calls: int | None = Field(default=None, gt=0)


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
    roles: RolesConfig = RolesConfig()
    lineage: LineageConfig = LineageConfig()
    eval: EvalSection = EvalSection()  # not part of result_hash: all defaults reproduce the earlier behaviour
    # Track B only (configs/track_b.yaml): pass counts, replica groups, teacher and training settings.
    # Kept as written; its schema is `rsi.pipeline.trackb.TrackBConfig` and `load_config` checks it.
    track_b: dict[str, Any] | None = None
    strategy: str  # path of the initial strategy file, relative to this file
    # The owner's benchmarks (docs/BENCHMARKS.md): steer the curriculum, take part in promotion, are
    # reported at milestones. Part of result_hash (and of the eval box's pinned copy) only when set.
    benchmarks: tuple[BenchmarkEntry, ...] = ()
    benchmark_plugins: tuple[str, ...] = ()  # modules / spec files that call register; relative: to this file
    benchmark_eval: BenchmarkEvalConfig = BenchmarkEvalConfig()
    diagnostic: DiagnosticConfig = DiagnosticConfig()
    tool_use: ToolUseConfig = ToolUseConfig()
    # The target domain (docs/DOMAINS.md): a profile id of configs/domains/, or the path of a profile file
    # (relative: to this file). Checked by `load_config` before anything runs; part of result_hash (with the
    # profile's hash and the imported data version) and of the eval box's pinned copy only when set.
    domain: str | None = None

    @field_validator("domain")
    @classmethod
    def _domain_ref(cls, v):
        if v is not None and (not v.strip() or "\n" in v):
            raise ValueError("domain must be a profile id or the path of a profile file")
        return v

    @model_validator(mode="after")
    def _unique_benchmarks(self):
        names = [e.name for e in self.benchmarks]
        twice = sorted(n for n in set(names) if names.count(n) > 1)
        if twice:
            raise ValueError(f"benchmarks: listed twice: {twice}")
        return self

    def root(self) -> Path:
        return data_root(self.data_root)

    def optional_result_fields(self) -> dict[str, Any]:
        """The result-affecting settings that are part of `result_hash` (and of the eval box's pinned
        copy, `rsi.eval.isolation.result_config`) only when set: a run that sets none of them keeps
        the hash it had before they existed."""
        d: dict[str, Any] = {}
        if self.benchmarks:
            d["benchmarks"] = [e.model_dump(mode="json", exclude_none=True) for e in self.benchmarks]
        if self.benchmark_plugins:
            d["benchmark_plugins"] = list(self.benchmark_plugins)
        for key, default in (("benchmark_eval", BenchmarkEvalConfig()), ("diagnostic", DiagnosticConfig()),
                             ("tool_use", ToolUseConfig())):
            if getattr(self, key) != default:
                d[key] = getattr(self, key).model_dump(mode="json")
        if self.domain is not None:
            d["domain"] = self.domain
        return d

    def domain_profile(self) -> Any:
        """The `DomainProfile` of `domain` (None when no domain is set); `ConfigError` if it does not load."""
        if self.domain is None:
            return None
        from rsi.domain.profile import DomainError, load_profile  # imported here: the domain layer is optional

        try:
            return load_profile(self.domain)
        except DomainError as e:
            raise ConfigError(f"domain: {e}") from e

    def domain_root(self) -> Path:
        """Where this run finds its domain's imported data (`<root>/domains/<id>/`, the local evaluation
        package beside it): its own data root when the domain was imported there, else the shared data
        root ($RSI_DATA_ROOT, /data in the containers: `rsi domain import ID` without --data-root) that
        every run under pipeline/<run>, every META trial and every experiment arm reads alike."""
        from rsi.store.artifacts import data_root as shared_root

        root = self.root()
        profile = self.domain_profile()
        if profile is None:
            return root
        from rsi.domain.data import DOMAINS_DIR

        if (root / DOMAINS_DIR / profile.id).is_dir():
            return root
        shared = shared_root(None)
        return shared if (shared / DOMAINS_DIR / profile.id).is_dir() else root

    def domain_pin(self) -> dict[str, Any] | None:
        """What a generation pins of its domain: profile id, version and hash, and the imported data version
        (`rsi.domain.data.run_pin`; None when no domain is set). A re-import with other data changes it."""
        profile = self.domain_profile()
        if profile is None:
            return None
        from rsi.domain.data import DomainError, run_pin

        try:
            return run_pin(profile, self.domain_root())
        except DomainError as e:
            raise ConfigError(f"domain: {e}") from e

    def benchmark_entries(self) -> list[dict[str, Any]]:
        """`benchmarks` in the form `rsi.eval.benchmarks.plugins.load_configured` takes."""
        return [e.model_dump(mode="json", exclude_none=True) for e in self.benchmarks]

    def result_hash(self) -> str:
        """Hash of the settings that change what stages compute (not budgets, urls or paths).

        Role overrides are part of it only when one is set, so the hash of a run without
        overrides is what it was before `roles` existed. The same holds for the `track_b`
        section: when there is one, its settings without the replica URLs are part of the hash;
        and for the benchmark, diagnostic and tool-use settings (`optional_result_fields`).
        """
        d = self.model_dump(mode="json", include={"track", "base_model", "inference", "gate", "promotion"})
        if self.roles.overridden():
            d["roles"] = self.roles.overridden()
        if self.track_b is not None:
            # imported here: the orchestrator does not depend on the stages
            from rsi.pipeline.trackb import trackb_config

            d["track_b"] = trackb_config(self).result_fields()
        d.update(self.optional_result_fields())
        if self.domain is not None:  # the profile's content and the data it was imported with, not only its name
            d["domain_pin"] = self.domain_pin()
        return content_hash(d)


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


class MetaSection(_Strict):
    """How META searches from this strategy (PLAN §4.8). The controller cannot change this
    section: it is not in the whitelist. With `enabled` false META carries the strategy forward."""

    enabled: bool = False
    k: int = Field(default=4, ge=1, le=8)  # candidates asked from the model
    budget_fraction: float = Field(default=0.10, gt=0, le=0.10)  # of the generation budget, all trials together
    alpha: float = Field(default=0.05, gt=0, lt=0.5)  # one-sided level of the adoption test
    max_queries: int = Field(default=16, ge=1)  # meta_dev queries per generation
    # Size of a trial relative to a generation (proposal calls, minimum of selected experiences).
    # None: the trial's share of the budget, budget_fraction / number of trials.
    trial_scale: float | None = Field(default=None, gt=0, le=1)
    dev_items_per_template: int = Field(default=6, gt=0)  # meta_dev tasks per generator template
    dev_seeds: int = Field(default=1, gt=0)  # inference seeds per meta_dev task
    # with a target domain: proposal calls that write the domain's meta_dev set (rsi.pipeline.domain_dev),
    # besides the operator's meta_dev items; the procedural meta_dev split is not used then
    domain_dev_calls: int = Field(default=48, ge=0)
    # successive halving (dev instruction 2/2 item 6): every trial first trains at 1 / eta^(rungs-1) of its size
    # and budget; after each rung the best 1/eta of the model's proposals go on at eta times the size (the
    # incumbent and the random-search strategy always do). 1 rung: every trial at full size, as before.
    halving_rungs: int = Field(default=1, ge=1, le=4)
    halving_eta: int = Field(default=2, ge=2, le=4)
    use_bandit: bool = False  # bias the random-search baseline with earlier generations' trials

    @model_validator(mode="after")
    def _queries(self):
        if self.max_queries < self.k + 3:  # k candidates + random + incumbent, and one comparison
            raise ValueError("max_queries must be at least k + 3")
        return self


STRATEGY_SECTIONS: tuple[str, ...] = ("curriculum", "student", "teacher", "select", "train", "stop")


def _whitelist_type_error(name: str, value: Any) -> str | None:
    """Why `value` cannot be the whitelisted strategy field `name`, by type only."""
    f = WHITELIST[name]
    if f.kind == "choice":
        kinds = {type(c) for c in f.choices}
        return None if type(value) in kinds else f"expected one of {list(f.choices)}"
    if f.kind == "int":
        return None if type(value) is int else "expected an integer"
    if type(value) not in (int, float) or not math.isfinite(value):
        return "expected a finite number"
    return None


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
    meta: MetaSection = MetaSection()

    def param_type_errors(self) -> list[str]:
        """`<section>.params` entries named like a whitelisted strategy field but of another type."""
        out = []
        for section in STRATEGY_SECTIONS:
            for key, value in getattr(self, section).params.items():
                name = f"{section}.{key}"
                if name in WHITELIST and (why := _whitelist_type_error(name, value)):
                    out.append(f"{section}.params.{key}: {why} (a strategy field of the meta whitelist), "
                               f"got {value!r}")
        return out

    @property
    def strategy_id(self) -> str:
        """Hash of the spec. A `meta` section left at its defaults is not part of it, so the id
        of a strategy written before that section existed is unchanged."""
        d = self.model_dump(mode="json")
        if self.meta == MetaSection():
            del d["meta"]
        return content_hash(d)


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
    """A strategy file. Beyond the schema, a `params` entry named like a whitelisted strategy
    field must have that field's type (checked here, where files written by hand come in;
    a spec built in code may hold anything and is judged when META searches from it)."""
    p = Path(path)
    spec = _validate(StrategySpec, _load_yaml(p), p)
    if errors := spec.param_type_errors():
        raise ConfigError(f"{p}: invalid configuration\n" + "\n".join(f"  {e}" for e in errors))
    return spec


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def dump_strategy(spec: StrategySpec, path: str | os.PathLike[str]) -> Path:
    """Write `spec` as a strategy file; `load_strategy` of it gives an equal spec with the same id."""
    p = Path(path)
    _write_atomic(p, yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=True))
    return p


_PATH_SUFFIXES = (".py", ".yaml", ".yml", ".json")


def _absolute_benchmark_paths(data: dict, base: Path) -> None:
    """Relative `benchmarks[].spec` and path-like `benchmark_plugins` entries (and a path-like `domain`,
    docs/DOMAINS.md §6), made absolute against the directory of the config file (docs/BENCHMARKS.md §5), so
    that every process (the eval box included) finds the same files. Module names, names of installed
    benchmarks and domain ids are left alone."""
    base = Path(os.path.abspath(base))
    for entry in data.get("benchmarks") or ():
        if isinstance(entry, dict) and isinstance(entry.get("spec"), str) and not os.path.isabs(entry["spec"]):
            entry["spec"] = os.path.normpath(base / entry["spec"])
    refs = data.get("benchmark_plugins")
    if isinstance(refs, list):
        data["benchmark_plugins"] = [
            os.path.normpath(base / r) if isinstance(r, str) and not os.path.isabs(r.strip())
            and (r.strip().lower().endswith(_PATH_SUFFIXES) or "/" in r) else r for r in refs]
    dom = data.get("domain")  # a profile path (rsi.domain.profile.profile_path) the same way; an id stays an id
    if isinstance(dom, str) and (dom.strip().lower().endswith(_PATH_SUFFIXES) or "/" in dom) \
            and not os.path.isabs(dom.strip()):
        data["domain"] = os.path.normpath(base / dom.strip())


def load_config(path: str | os.PathLike[str], data_root_override: str | None = None,
                stage_set: str | None = None) -> tuple[RunConfig, StrategySpec]:
    """Load the base config and the strategy file it points to."""
    p = Path(path)
    data = _load_yaml(p)
    if data_root_override is not None:
        data["data_root"] = data_root_override
    if stage_set is not None:
        data["stage_set"] = stage_set
    _absolute_benchmark_paths(data, p.parent)
    cfg = _validate(RunConfig, data, p)
    cfg.promotion.resolve()
    if cfg.domain is not None:  # an unknown scorer / family / tool or an inconsistent profile stops here
        from rsi.domain.profile import check_profile

        profile = cfg.domain_profile()
        imported = cfg.eval.isolation.enabled and cfg.domain_pin()["data_version"] is not None
        problems = check_profile(profile, source_files=not imported)
        if problems:
            raise ConfigError(f"{p}: domain {cfg.domain!r} cannot be used:\n" + "\n".join(f"  {x}" for x in problems))
    if cfg.track_b is not None:  # checked now, not at the first stage that asks for the Track B settings
        # imported here: see `RunConfig.result_hash`
        from rsi.pipeline.trackb import check_run_config

        check_run_config(cfg, str(p))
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


# ------------------------------------------------------------------ experiments (PLAN §8)

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")  # also a valid run name of scripts/run_generation.sh
EXPERIMENT_DRIVERS = ("generation", "lineage", "host", "dev")


def _overrides(v: tuple[str, ...]) -> tuple[str, ...]:
    for item in v:
        key, sep, _ = item.partition("=")
        if not sep or not key or key != key.strip():
            raise ValueError(f"an override is KEY=VALUE, got {item!r}")
    return v


class ExperimentVariable(_Strict):
    name: str
    values: tuple[Any, ...] = Field(min_length=1)
    key: str | None = None  # the override key that realises it, where one exists


class ExperimentArm(_Strict):
    """One condition of an experiment. `overrides` are `--set KEY=VALUE` items for the driver,
    applied after the experiment's own; `args` are further driver arguments. `needs` lists what
    today's pipeline lacks to realise the arm: an arm with needs is not launched."""

    description: str = ""
    control: bool = False
    driver: Literal["generation", "lineage", "host", "dev"] | None = None  # None: the experiment's
    overrides: tuple[str, ...] = ()
    args: tuple[str, ...] = ()
    seeds: int | None = Field(default=None, ge=1)
    needs: tuple[str, ...] = ()
    # GPU-hours set aside for each seed's run of this arm in the experiment's ledger before anything
    # starts (rsi.orchestrator.ledger); None: an equal share of what the fixed reservations leave
    reserve_gpu_hours: float | None = Field(default=None, gt=0)
    # whether a generation arm takes over ANALYZE..SELECT from an earlier arm of the same seed and the same
    # pre-training conditions (rsi.orchestrator.fork; dev instruction 2/2 item 2); false computes them again,
    # which the cost comparison of sharing needs (configs/experiments/COST.yaml)
    share_pretrain: bool = True

    _check = field_validator("overrides")(classmethod(lambda cls, v: _overrides(v)))


class AblationFactor(_Strict):
    set_on: tuple[str, ...] = ()
    set_off: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()  # of the `set_on` setting

    _check = field_validator("set_on", "set_off")(classmethod(lambda cls, v: _overrides(v)))


class AblationSpec(_Strict):
    """PLAN §8 "Ablation": the final configuration minus one component each, and the two-factor
    combinations. The arms are generated (`ExperimentSpec.all_arms`), not written out."""

    needs: tuple[str, ...] = ()  # what the final configuration itself still lacks (arms `full` and `minus-*`)
    components: dict[str, AblationFactor] = {}  # `set_off` removes the component from the final configuration
    factors: dict[str, AblationFactor] = {}
    pairs: tuple[tuple[str, str], ...] = ()

    @model_validator(mode="after")
    def _names(self):
        for name in (*self.components, *self.factors):
            if not _NAME.match(name):
                raise ValueError(f"bad name {name!r}")
        for a, b in self.pairs:
            if a == b or a not in self.factors or b not in self.factors:
                raise ValueError(f"pair ({a}, {b}) must name two different factors")
        return self

    def arms(self) -> dict[str, ExperimentArm]:
        out = {"full": ExperimentArm(description="the final configuration", control=True, needs=self.needs)}
        for name, c in self.components.items():
            out[f"minus-{name}"] = ExperimentArm(description=f"the final configuration without {name}",
                                                 overrides=c.set_off, needs=tuple(dict.fromkeys((*self.needs, *c.needs))))
        # every cell of the 2x2 designs; a factor outside the pair is off. Cells shared by two pairs appear once.
        cells: list[tuple[str, ...]] = []
        for a, b in self.pairs:
            for on in ((), (a,), (b,), (a, b)):
                if on not in cells:
                    cells.append(on)
        for on in cells:
            sets = itertools.chain.from_iterable(f.set_on if n in on else f.set_off for n, f in self.factors.items())
            needs = itertools.chain.from_iterable(self.factors[n].needs for n in on)
            out["cell-" + ("_".join(on) or "none")] = ExperimentArm(
                description="two-factor cell: " + (" and ".join(on) or "no factor") + " on", control=not on,
                overrides=tuple(sets), needs=tuple(dict.fromkeys(needs)))
        return out


class CommonEvalSpec(_Strict):
    """The step after the arms of an experiment (`python -m rsi.eval.compare experiment ID`): every
    arm's candidate and the base model on one common problem set, drawn once every candidate is
    fixed, with the same inference seeds and the experiment's `inference.standard`. Sizes left null
    are those of the run configuration's `gate`. Cost: every evaluated model (each arm x training
    seed, and the base model) answers domains x items_per_domain x inference seeds standard items,
    plus the multi-turn suites - at n = 1000 per domain a difference has a standard error of about
    1.2 pp (PLAN §7); the gate's own size (6000) is `items_per_domain: null`."""

    arms: tuple[str, ...] = ()  # empty: every runnable generation arm; a lineage arm takes part when named
    suites: tuple[Literal["standard", "revision", "tool_use"], ...] = ("standard", "revision", "tool_use")
    items_per_domain: int | None = Field(default=1000, ge=1)  # standard suite; null: gate.items_per_domain
    inference_seeds: int | None = Field(default=None, ge=1)  # null: gate.seeds_per_item
    revision_items_per_domain: int = Field(default=200, ge=1)  # self-revision suite, a subset of the standard items
    revision_turns: int = Field(default=3, ge=1)  # API calls at most per self-revision episode
    tool_per_template: int = Field(default=30, ge=1)  # tool-use suite (rsi.eval.multiturn.TOOL_TEMPLATES)
    # general retention: every model also answers the gate halves of the fetched public benchmarks
    # (rsi.eval.compare.RETENTION), at most this many requests per model (the same stable subset for all)
    retention: bool = False
    retention_max_requests: int = Field(default=20000, ge=1)
    # GPU-hours set aside for the common evaluation in the experiment's ledger before any arm starts
    # (rsi.orchestrator.ledger); None: estimated from the sizes above (ledger.common_eval_estimate)
    reserve_gpu_hours: float | None = Field(default=None, gt=0)
    # size the standard (and domain) items from what the comparison must detect (rsi.eval.sizing.PowerDesign):
    # items_per_domain is then computed (dev instruction 2/2 item 7); null: the fixed sizes above
    power: Any = None

    @model_validator(mode="after")
    def _power(self):
        if self.power is not None:
            from rsi.eval.sizing import PowerDesign

            if not isinstance(self.power, PowerDesign):
                object.__setattr__(self, "power", PowerDesign.model_validate(self.power))
        return self


class ExperimentSpec(_Strict):
    """One experiment of PLAN §8 as data: what is claimed, against what, what varies, what it may
    cost, when it counts as a success and when it stops - plus the overrides that realise each arm."""

    id: str
    title: str
    phase: int = Field(ge=0, le=7)
    hypothesis: str = Field(min_length=1)
    control: str = Field(min_length=1)
    independent_variables: tuple[ExperimentVariable, ...] = Field(min_length=1)
    metrics: tuple[str, ...] = Field(min_length=1)
    budget_gpu_hours: float = Field(gt=0)
    seeds: int = Field(default=3, ge=1)
    success: str = Field(min_length=1)
    stop: tuple[str, ...] = Field(min_length=1)
    driver: Literal["generation", "lineage", "host", "dev"]
    # A formal experiment: its conclusion rests on the independent evaluation (PLAN §4.9), so every
    # arm that runs generations must evaluate in the eval box. `rsi experiment` checks that before
    # anything starts (rsi.cli.formal_problems); smoke runs of the same arms leave it false.
    formal: bool = False
    overrides: tuple[str, ...] = ()  # of every arm
    args: tuple[str, ...] = ()  # driver arguments of every arm
    arms: dict[str, ExperimentArm] = {}
    ablation: AblationSpec | None = None
    common_eval: CommonEvalSpec | None = None  # arm-vs-arm experiments: the common evaluation after the arms
    analysis: tuple[str, ...] = ()  # how the result is read off, for the operator
    notes: str = ""

    _check = field_validator("overrides")(classmethod(lambda cls, v: _overrides(v)))

    @model_validator(mode="after")
    def _arms(self):
        if not _NAME.match(self.id):
            raise ValueError(f"bad experiment id {self.id!r}")
        arms = self.all_arms()
        if not arms:
            raise ValueError("an experiment needs at least one arm")
        for name in arms:
            if not _NAME.match(name):
                raise ValueError(f"bad arm name {name!r}")
        if not any(a.control for a in arms.values()):
            raise ValueError("an experiment needs a control arm")
        if self.common_eval is not None and (unknown := sorted(set(self.common_eval.arms) - set(arms))):
            raise ValueError(f"common_eval names arms the experiment does not have: {unknown}")
        return self

    def all_arms(self) -> dict[str, ExperimentArm]:
        """The arms written in the file, then the generated ablation arms."""
        out = dict(self.ablation.arms()) if self.ablation is not None else {}
        clash = set(out) & set(self.arms)
        if clash:
            raise ValueError(f"arm names {sorted(clash)} are generated by the ablation matrix")
        return {**self.arms, **out}

    def arm_overrides(self, arm: str) -> tuple[str, ...]:
        return (*self.overrides, *self.all_arms()[arm].overrides)


def experiments_dir(repo: Path | None = None) -> Path:
    return (repo or Path(__file__).resolve().parents[2]) / "configs" / "experiments"


def load_experiment(path_or_id: str | os.PathLike[str]) -> ExperimentSpec:
    """An experiment file, or the id of one under configs/experiments (`E3`, `ablation`)."""
    p = Path(path_or_id)
    if not p.suffix and not p.exists():
        p = experiments_dir() / f"{p.name}.yaml"
    spec = _validate(ExperimentSpec, _load_yaml(p), p)
    if spec.id != p.stem:
        raise ConfigError(f"{p}: id {spec.id!r} does not match the file name")
    return spec
