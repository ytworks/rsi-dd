"""Domain profiles: ``configs/domains/<id>.yaml`` (docs/DOMAINS.md; owner's instruction 1/2, step 1).

A profile is what the operator chooses at run time: what the specialised model is for and not for,
its skill taxonomy, the input / output contract, every data source with provenance (version,
licence, whether it may be trained on, which roles it may serve), how the data is split, the tools
the domain allows, the task families that propose its tasks, the scorer that verifies answers and
what promotion needs (required evidence, general capabilities to retain).

Scorers, task families and tools are REGISTERED code (``rsi.domain.scorers``,
``rsi.curriculum.registry``, ``rsi.domain.tools``); a profile names them and cannot define or alter
them, so neither the profile nor the model can change how answers are scored or what promotion asks.

    profile = load_profile("ja_procedures")      # or a path to a profile file
    problems = check_profile(profile)              # [] = usable; run before any GPU is used
    profile.profile_hash                           # sha256 of the canonical profile (+ its schema files)
    profile.dir                                    # configs/domains/ja_procedures/: data and schemas

Data paths are relative to ``profile.dir`` unless absolute; ``$VARS`` are expanded, so
``$RSI_DATA_ROOT/raw/manual/`` names data under the data root.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
)

__all__ = ["DATA_SUFFIXES", "EVAL_ROLES", "KINDS", "ROLES", "ROLE_PURPOSE", "TRAIN_SIDE_ROLES", "DomainError",
           "DomainProfile", "check_profile", "data_files", "load_profile", "profile_path", "profiles_dir",
           "retain_suites"]

EVAL_ROLES: tuple[str, ...] = ("gate", "sealed", "holdout")  # never available to the training side
TRAIN_SIDE_ROLES: tuple[str, ...] = ("train", "steer", "train_dev", "meta_dev")
ROLES = TRAIN_SIDE_ROLES + EVAL_ROLES
KINDS: tuple[str, ...] = ("document", "table", "task_template", "tool_spec", "benchmark")
ROLE_PURPOSE: dict[str, str] = {  # recorded per role in the data manifest
    "train": "material the proposer builds training tasks from; the only role a trainer input may come from",
    "steer": "capability analysis and curriculum hints (only aggregates reach the proposer)",
    "train_dev": "choosing the round (checkpoint) within a generation",
    "meta_dev": "choosing the improvement strategy (META)",
    "gate": "promotion evidence, evaluated in the eval box",
    "sealed": "milestone reports only, evaluated in the eval box; no automated decision",
    "holdout": "fixed final comparison and Level 2 only; never used for model or strategy selection",
}
DATA_SUFFIXES: tuple[str, ...] = (".jsonl", ".json", ".csv", ".md", ".txt")
PROFILES_ENV = "RSI_DOMAINS_DIR"  # default: <repo>/configs/domains
_ID = re.compile(r"[a-z0-9_]{1,64}\Z")
_LANG = re.compile(r"[a-z]{2,3}([-_][A-Za-z0-9]{2,8})*\Z")
_SPACE = re.compile(r"\s+")

Role = Literal["train", "steer", "train_dev", "meta_dev", "gate", "sealed", "holdout"]
Kind = Literal["document", "table", "task_template", "tool_spec", "benchmark"]


class DomainError(ValueError):
    """A profile that cannot be loaded, or domain data that cannot be imported, with the reason."""


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _text(v: Any) -> Any:
    """YAML turns 2026-11-01 into a date and 3 into an int: versions and dates are kept as text."""
    if isinstance(v, datetime.date | datetime.datetime):
        return v.isoformat()
    if isinstance(v, int | float) and not isinstance(v, bool):
        return str(v)
    return v


class IOSpec(_Strict):
    input: Literal["text", "json", "table"] = "text"
    output: Literal["text", "json"] = "text"
    output_schema: str | None = None  # JSON Schema file, relative to the profile directory
    answer_contract: str = ""  # how an answer must be written (shown to proposer and solver)
    abstain: str | tuple[str, ...] | None = None  # (extension) the reply(ies) that abstain; None: the language's


class SkillSpec(_Strict):
    id: str
    description: str = ""
    important: bool = False  # a per-skill lower bound applies in promotion
    min_eval_items: int = Field(default=0, ge=0)  # evidence required per skill in the gate
    min_train_items: int = Field(default=0, ge=0)  # training-example floor per generation


class SourceSpec(_Strict):
    id: str
    kind: Kind
    path: str
    version: str
    license: str
    trainable: bool  # false: never feeds the proposer or a trainer
    roles: tuple[Role, ...]
    group_by: tuple[str, ...] = ()  # record fields that keep revisions / one case / derived templates together
    time_field: str | None = None  # record field with an ISO date, for splits.time_cutoff
    skills: tuple[str, ...] = ()  # (extension) skills of the items that name none
    purpose: str = ""  # (extension) why this source is used, recorded in the manifest
    canary: str | None = None  # (extension) marker string of this source's text; text carrying it never trains

    @field_validator("version", "license", mode="before")
    @classmethod
    def _as_text(cls, v: Any) -> Any:
        return _text(v)


class SplitSpec(_Strict):
    train: float = Field(default=0.0, ge=0.0, le=1.0)
    steer: float = Field(default=0.0, ge=0.0, le=1.0)
    train_dev: float = Field(default=0.0, ge=0.0, le=1.0)
    meta_dev: float = Field(default=0.0, ge=0.0, le=1.0)
    gate: float = Field(default=0.0, ge=0.0, le=1.0)
    sealed: float = Field(default=0.0, ge=0.0, le=1.0)
    holdout: float = Field(default=0.0, ge=0.0, le=1.0)
    time_cutoff: str | None = None  # ISO date: later items only in the evaluation package

    @field_validator("time_cutoff", mode="before")
    @classmethod
    def _as_text(cls, v: Any) -> Any:
        return _text(v)

    def fractions(self) -> dict[str, float]:
        return {r: getattr(self, r) for r in ROLES}


class RequiredSpec(_Strict):
    primary_metric: Literal["solve_rate", "pass_at_1"] = "solve_rate"
    min_clusters: int = Field(default=0, ge=0)


class RetainSpec(_Strict):
    suite: str
    margin_pp: float = Field(ge=0.0)


class DomainProfile(_Strict):
    id: str
    version: int = Field(ge=1)
    title: str
    purpose: str
    out_of_scope: tuple[str, ...] = ()
    language: str
    io: IOSpec = IOSpec()
    skills: tuple[SkillSpec, ...]
    sources: tuple[SourceSpec, ...]
    splits: SplitSpec
    tools: tuple[str, ...] = ()
    families: dict[str, float]
    scorer: str
    required: RequiredSpec = RequiredSpec()
    retain: tuple[RetainSpec, ...] = ()
    protect_steer: bool = False  # (extension) steer text goes to the eval box too; the training side never reads it

    _path: Path | None = PrivateAttr(default=None)
    _hash: str = PrivateAttr(default="")

    @property
    def path(self) -> Path | None:
        """The profile file (None for a profile built in memory)."""
        return self._path

    @property
    def dir(self) -> Path:
        """``<directory of the profile file>/<id>/``: where relative data and schema paths point."""
        base = self._path.parent if self._path is not None else Path.cwd()
        return base / self.id

    @property
    def profile_hash(self) -> str:
        if not self._hash:
            self._hash = _canonical_hash(self)
        return self._hash

    def resolve(self, rel: str) -> Path:
        p = Path(os.path.expandvars(rel))
        return p if p.is_absolute() else self.dir / p

    def canonical(self) -> dict[str, Any]:
        """What ``profile_hash`` covers: every field, and the bytes of the files that change scoring."""
        files: dict[str, str | None] = {}
        if self.io.output_schema:
            p = self.resolve(self.io.output_schema)
            files[self.io.output_schema] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        profile = self.model_dump(mode="json")
        if self.splits.holdout == 0:
            profile["splits"].pop("holdout")  # pre-holdout profile pins stay valid
        return {"profile": profile, "files": files}

    def identity(self) -> dict[str, Any]:
        """What binds a lineage, a task or a checkpoint to this profile."""
        return {"id": self.id, "version": self.version, "profile_hash": self.profile_hash}

    def skill_ids(self) -> list[str]:
        return [s.id for s in self.skills]

    def source(self, sid: str) -> SourceSpec:
        for s in self.sources:
            if s.id == sid:
                return s
        raise DomainError(f"profile {self.id!r} has no source {sid!r}")


def _canonical_hash(profile: DomainProfile) -> str:
    blob = json.dumps(profile.canonical(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def profiles_dir() -> Path:
    env = os.environ.get(PROFILES_ENV)
    return Path(env) if env else Path(__file__).resolve().parents[2] / "configs" / "domains"


def profile_path(id_or_path: str | os.PathLike[str]) -> Path:
    """``configs/domains/<id>.yaml`` for an id, else the path as given."""
    s = os.fspath(id_or_path)
    if s.lower().endswith((".yaml", ".yml", ".json")) or "/" in s or os.sep in s:
        return Path(s)
    if not _ID.match(s):
        raise DomainError(f"{s!r} is neither a domain id ([a-z0-9_]+) nor a profile file")
    return profiles_dir() / f"{s}.yaml"


def _errors(e: ValidationError) -> str:
    return "\n".join(f"  {'.'.join(str(p) for p in err['loc']) or '(top)'}: {err['msg']}" for err in e.errors())


def load_profile(id_or_path: str | os.PathLike[str]) -> DomainProfile:
    """Read and type-check a profile (unknown keys are errors). ``check_profile`` checks the rest."""
    path = profile_path(id_or_path)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f) if path.suffix.lower() == ".json" else yaml.safe_load(f)
    except FileNotFoundError:
        raise DomainError(f"no domain profile {path}" + (f"; profiles in {profiles_dir()}: "
                                                         f"{', '.join(available()) or 'none'}")) from None
    except OSError as e:
        raise DomainError(f"{path}: cannot read the profile ({e.strerror or e})") from None
    except (ValueError, yaml.YAMLError) as e:
        raise DomainError(f"{path}: not valid YAML / JSON ({e})") from None
    if not isinstance(data, dict):
        raise DomainError(f"{path}: a profile is a mapping")
    try:
        profile = DomainProfile.model_validate(data)
    except ValidationError as e:
        raise DomainError(f"{path}: invalid domain profile\n{_errors(e)}") from None
    profile._path = path.resolve()
    return profile


def available() -> list[str]:
    d = profiles_dir()
    return sorted(p.stem for p in d.glob("*.yaml")) if d.is_dir() else []


def data_files(path: Path) -> Iterator[Path]:
    """The data files of a source path: the file itself, or every data file below a directory, sorted."""
    if path.is_file():
        yield path
    elif path.is_dir():
        yield from sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in DATA_SUFFIXES
                          and not any(part.startswith(".") for part in p.relative_to(path).parts))


def retain_suites() -> list[str]:
    """General capabilities a profile may require to be retained: the procedural gate (whole or per
    domain), the multi-turn suites of the common evaluation, and every registered benchmark."""
    from rsi.eval.benchmarks import BENCHMARKS
    from rsi.eval.holdout_gen import DOMAINS
    from rsi.eval.multiturn import SUITES

    return (["procedural_gate"] + [f"procedural_gate:{d}" for d in DOMAINS] + [f"multiturn:{s}" for s in SUITES]
            + [f"benchmark:{b}" for b in sorted(BENCHMARKS)])


def _iso_date(v: str) -> bool:
    try:
        datetime.date.fromisoformat(v[:10])
        return True
    except ValueError:
        return False


def _tool_names(path: Path) -> list[str]:
    """The ``tool`` field of every record of a tool_spec source (raises DomainError on a bad file)."""
    from rsi.domain.data import read_records  # data imports this module

    return [str(r.get("tool")) for r, _ in read_records(path, "tool_spec")]


def check_profile(profile: DomainProfile, *, registries: bool = True, source_files: bool = True) -> list[str]:
    """Everything wrong with ``profile`` (empty: usable). Reads the files it names but not the model.

    ``registries=False`` leaves out the scorer / family / tool / retain-suite lookups, for importing
    data before the implementations are installed; a run always checks with them.
    An isolated run after import uses ``source_files=False`` because the raw evaluation
    sources must be unmounted. The scoring schema remains required.
    """
    p: list[str] = []
    if not _ID.match(profile.id):
        p.append(f"id {profile.id!r}: use 1-64 characters of a-z, 0-9 and '_'")
    if profile.path is not None and profile.path.stem != profile.id:
        p.append(f"the file of profile {profile.id!r} must be named {profile.id}.yaml (it is {profile.path.name})")
    if not _LANG.match(profile.language):
        p.append(f"language {profile.language!r}: a language code such as ja or en")
    for key in ("title", "purpose"):
        if not getattr(profile, key).strip():
            p.append(f"{key} is empty")
    skills = profile.skill_ids()
    if not skills:
        p.append("skills: at least one skill is needed")
    for sid in sorted({s for s in skills if skills.count(s) > 1}):
        p.append(f"skills: {sid!r} is listed twice")
    for s in profile.skills:
        if not _ID.match(s.id):
            p.append(f"skill {s.id!r}: use a-z, 0-9 and '_'")
        if s.important and s.min_eval_items == 0:
            p.append(f"skill {s.id!r} is important but min_eval_items is 0: its lower bound could not be measured")

    fr = profile.splits.fractions()
    total = sum(fr.values())
    if abs(total - 1.0) > 1e-9:
        p.append(f"splits: the fractions must sum to 1, they sum to {total:g}")
    if profile.splits.time_cutoff is not None:
        if not _iso_date(profile.splits.time_cutoff):
            p.append(f"splits.time_cutoff {profile.splits.time_cutoff!r} is not an ISO date (YYYY-MM-DD)")
        if not any(s.time_field for s in profile.sources):
            p.append("splits.time_cutoff is set but no source has a time_field")
        if not any(fr[role] for role in EVAL_ROLES):
            p.append("splits.time_cutoff is set but all evaluation roles are empty: later items would have no role")
    if fr["gate"] <= 0:
        p.append("splits.gate is 0: the domain would have no promotion evidence")

    ids = [s.id for s in profile.sources]
    if not ids:
        p.append("sources: at least one source is needed")
    for sid in sorted({s for s in ids if ids.count(s) > 1}):
        p.append(f"sources: {sid!r} is listed twice")
    split_sources = [s for s in profile.sources if s.kind != "tool_spec"]
    for role in ROLES:
        if fr[role] > 0 and not any(role in s.roles for s in split_sources):
            p.append(f"splits.{role} is {fr[role]:g} but no source may serve the role {role}")
    for s in profile.sources:
        where = f"source {s.id!r}"
        if not _ID.match(s.id):
            p.append(f"{where}: use a-z, 0-9 and '_' in the id")
        if not s.version.strip() or not s.license.strip():
            p.append(f"{where}: version and license are required")
        if not s.roles:
            p.append(f"{where}: roles is empty")
        if len(set(s.roles)) != len(s.roles):
            p.append(f"{where}: a role is listed twice")
        if not s.trainable and "train" in s.roles:
            p.append(f"{where}: trainable is false, so it may not have the role train")
        if s.kind == "tool_spec" and not s.trainable:
            p.append(f"{where}: a tool_spec documents a tool for the proposer; it must be trainable")
        if s.kind != "tool_spec" and s.roles and not any(fr[r] > 0 for r in s.roles):
            p.append(f"{where}: every role it may serve ({', '.join(s.roles)}) has the fraction 0 in splits")
        for sk in s.skills:
            if sk not in skills:
                p.append(f"{where}: unknown skill {sk!r}")
        if len(set(s.group_by)) != len(s.group_by) or any(not g.strip() for g in s.group_by):
            p.append(f"{where}: group_by must list distinct field names")
        if s.canary is not None and len(_SPACE.sub("", s.canary)) < 12:
            p.append(f"{where}: canary must have at least 12 non-space characters")
        if not source_files:
            continue
        path = profile.resolve(s.path)
        if not path.exists():
            p.append(f"{where}: {path} does not exist")
            continue
        files = list(data_files(path))
        if not files:
            p.append(f"{where}: {path} holds no data file ({', '.join(DATA_SUFFIXES)})")
        for f in files:
            if not os.access(f, os.R_OK):
                p.append(f"{where}: {f} is not readable")
        if s.kind == "tool_spec" and files:
            try:
                names = _tool_names(path)
            except DomainError as e:
                p.append(f"{where}: {e}")
            else:
                for n in sorted(set(names) - set(profile.tools)):
                    p.append(f"{where}: documents tool {n!r}, which is not in the profile's tools")

    if profile.io.output_schema:
        if profile.io.output != "json":
            p.append("io.output_schema is set but io.output is not json")
        sp = profile.resolve(profile.io.output_schema)
        try:
            schema = json.loads(sp.read_text(encoding="utf-8"))
        except FileNotFoundError:
            p.append(f"io.output_schema: {sp} does not exist")
        except (OSError, ValueError) as e:
            p.append(f"io.output_schema: {sp} is not readable JSON ({e})")
        else:
            from rsi.domain.schema_check import check_schema

            p += [f"io.output_schema {profile.io.output_schema}: {e}" for e in check_schema(schema)]

    if not profile.families:
        p.append("families: at least one task family is needed")
    for name, w in profile.families.items():
        if not isinstance(w, int | float) or not math.isfinite(w) or w <= 0:
            p.append(f"families.{name}: the weight must be a positive number")
    if len(set(profile.tools)) != len(profile.tools):
        p.append("tools: a tool is listed twice")
    suites = [r.suite for r in profile.retain]
    if len(set(suites)) != len(suites):
        p.append("retain: a suite is listed twice")

    if registries:
        p += _check_registered(profile, suites)
    return p


def _implementation_problems(impl: Any, profile: DomainProfile) -> list[str]:
    """``impl.check_profile``: returns problems, or raises ``ValueError`` for one. A domain task family
    (``rsi.curriculum.families.domain_common.DomainFamily``) checks the ``ProfileView`` it works with."""
    check = getattr(impl, "check_profile", None)
    if not callable(check):
        return []
    arg: Any = profile
    try:
        from rsi.curriculum.families.domain_common import DomainFamily, ProfileView
    except ImportError:
        pass
    else:
        if isinstance(impl, DomainFamily):
            try:
                arg = ProfileView.of(profile)
            except (ValueError, OSError) as e:
                return [f"{getattr(impl, 'name', type(impl).__name__)}: {e}"]
    try:
        return [str(x) for x in check(arg) or ()]
    except ValueError as e:
        return [str(e)]
    except Exception as e:  # an implementation that cannot judge the profile does not accept it
        return [f"{type(impl).__name__}.check_profile failed: {type(e).__name__}: {e}"]


def _check_registered(profile: DomainProfile, suites: list[str]) -> list[str]:
    from rsi.domain.registry import RegistryError, ensure_loaded

    try:
        ensure_loaded()
    except RegistryError as e:
        return [str(e)]
    from rsi.curriculum.registry import FAMILIES
    from rsi.domain.scorers import SCORERS
    from rsi.domain.tools import TOOLS

    p: list[str] = []
    scorer = SCORERS.get(profile.scorer)
    if scorer is None:
        p.append(f"unknown scorer {profile.scorer!r}; registered: {', '.join(sorted(SCORERS)) or 'none'}")
    for name in profile.families:
        if name not in FAMILIES:
            p.append(f"unknown task family {name!r}; registered: {', '.join(sorted(FAMILIES))}")
    for name in profile.tools:
        if name not in TOOLS:
            p.append(f"unknown tool {name!r}; registered: {', '.join(sorted(TOOLS)) or 'none'}")
    # what a registered implementation needs of a profile (e.g. a JSON scorer needs io.output_schema)
    for impl in [scorer, *(FAMILIES.get(n) for n in profile.families)]:
        p += _implementation_problems(impl, profile)
    if suites:
        known = set(retain_suites())
        for s in suites:
            if s not in known:
                p.append(f"retain: unknown suite {s!r}; known: procedural_gate[:<domain>], multiturn:<suite>, "
                         "benchmark:<name>")
    return p
