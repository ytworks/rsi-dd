"""Track B: loop self-distillation of the variable-loop checkpoint (docs/PLAN.md §1.2, §4.4
level L5, §4.7 item 3, experiment E5).

The student is the checkpoint at `student_passes` (1) with the current adapter; the teacher
is the same weights at `teacher_passes` (3). vLLM fixes the pass count when a server starts,
so the replicas come in groups, one per pass count (docker/compose.yaml `vllm-b*`,
scripts/serve_trackb.sh), and every request has to go to the right group:

    role                      group             weights
    student, proposer         student passes    the role's checkpoint (its adapter, or the base)
    teacher, ladder L1-L4     student passes    the role's checkpoint: more samples and revisions
    teacher, ladder L5        teacher passes    the base weights (default), or the adapter also
                              (or another       loaded there (`teacher_weights: adapter`)
                              step's count)
    EVAL, non-inferiority     teacher passes    candidate and parent adapters

`Runtime.urls` (run config `replicas.urls`, or $RSI_REPLICA_URLS) IS the student group, so
every stage that knows nothing about Track B talks to the student-pass replicas. The other
groups are in the `track_b` section of the configuration (configs/track_b.yaml).

What is here, as functions the stages call when the run's track is B (`ctx.track`; the call
sites in rsi/pipeline/{train,build,teach,evaluate}.py and rsi/orchestrator/promoter.py are
listed in each section; nothing else in those files knows Track B):

    configuration   `TrackBConfig`, `load_trackb_config`, `trackb_config`
    groups          `TrackB` (`group`, `resolve`, `client`, `serve`), `Endpoint`
    serving         `TrackB.verify_serving`, `serving_groups`: before a stage computes on a group, the
                    replicas must be shown to serve its pass count - attested on the host from the
                    servers' start arguments and a probe, probed again here (`rsi.serve.passcheck`);
                    a mismatch stops the stage, the verified count goes with its results
    loop-SD data    `student_stage_attempts`, `student_stage_samples`, `choose_tasks`, `loop_sd_records`
    TRAIN           `train_trackb`: rounds of `rsi.train.loop_sd.train_loop_sd` on student rollouts
                    (teacher "base" by default), optionally followed by SFT at the student pass
                    count on the verified solutions (`train_sft_at_passes`)
    BUILD           `build_trackb`: convert, then load into both replica groups as needed
    TEACH           `more_passes` / `MorePasses`: ladder level 5 on the teacher-pass replicas;
                    `loopcd_teach`: LoopCD on what is still unsolved (generated in the training
                    image, verified in the dev image)
    EVAL, PROMOTE   `eval_teacher_passes`, `guard_promotion` / `decide_trackb`: the E5 success
                    condition "accuracy at the student passes improves, accuracy at the teacher
                    passes is non-inferior" as inputs of `rsi.eval.promote`

Nothing in this module has run against the real model or a real server.

    python -m rsi.pipeline.trackb check configs/track_b.yaml     validate a Track B configuration
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import gc
import hashlib
import json
import math
import os
import shutil
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from rsi.eval.harness import ItemResult, evaluate
from rsi.eval.promote import (
    DEFAULT_CONFIG,
    Check,
    Decision,
    PromotionConfig,
    PublicBenchBound,
    decide,
)
from rsi.orchestrator.config import ConfigError, RunConfig, StrategySpec, load_config
from rsi.orchestrator.stages import (
    BuildInput,
    BuildOutput,
    EvalInput,
    StageContext,
    StageFailure,
    State,
    TrainDiverged,
    TrainInput,
    TrainOutput,
)
from rsi.pipeline import runtime as _runtime
from rsi.pipeline.runtime import (
    RecordingClient,
    Runtime,
    adapter_name,
    adapter_rel,
    stage_runs,
    write_json_atomic,
)
from rsi.pipeline.select import clean_records
from rsi.store.schemas import (
    Attempt,
    DistillKind,
    InferenceConfig,
    Role,
    Task,
    Track,
    Verdict,
    derive_seed,
)
from rsi.teacher import ladder
from rsi.teacher.ladder import TeacherResult
from rsi.train import loop_sd as ls
from rsi.train import loop_utils as lu
from rsi.train.data import served_effort_name

CONFIG_ENV = "RSI_TRACKB_CONFIG"              # a file with a `track_b` section, when the run config has none
TEACHER_URLS_ENV = "RSI_TRACKB_TEACHER_URLS"  # comma-separated; overrides the teacher-pass group's URLs
MORE_PASSES_LEVEL = 5                         # `Attempt.level` of ladder level 5
LOSSES = ("loop_sd", "loop_sd_then_sft")
MIN_CALL_TOKENS = 256                         # as the ladder: no request with less budget left


# =============================================================================== configuration

class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _check_urls(v: tuple[str, ...]) -> tuple[str, ...]:
    for u in v:
        if not u.startswith(("http://", "https://")):
            raise ValueError(f"replica url must be http(s): {u!r}")
    if len(set(v)) != len(v):
        raise ValueError("duplicate replica url")
    return v


class ReplicaGroup(_Strict):
    """Replicas that were started with the same pass count (`--hf-overrides loop_num_passes`)."""

    passes: int = Field(ge=1, le=lu.MAX_PASSES)
    urls: tuple[str, ...] = Field(min_length=1)

    _http = field_validator("urls")(classmethod(lambda cls, v: _check_urls(v)))


class MorePassesStep(_Strict):
    """One step of ladder level 5: `samples` answers at `passes` passes, the verifier picks."""

    passes: int = Field(ge=1, le=lu.MAX_PASSES)
    samples: int = Field(default=1, ge=1)


class LoopCDSettings(_Strict):
    """LoopCD as the last teacher step (`rsi.serve.loop_runner`, in the training image)."""

    enabled: bool = False
    first_passes: int = Field(default=1, ge=1, le=lu.MAX_PASSES)
    last_passes: int | None = Field(default=None, ge=2, le=lu.MAX_PASSES)  # None: teacher_passes
    omega: float = Field(default=1.0, ge=0)  # ω, or ω_max with `adaptive`
    adaptive: bool = False
    plausibility: float = Field(default=0.0, ge=0, lt=1)
    samples: int = Field(default=1, ge=1)  # per unsolved task
    temperature: float = Field(default=1.0, ge=0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    cache: Literal["none", "per_pass"] = "none"
    batch_rows: int = Field(default=16, ge=1)
    max_seq_len: int = Field(default=8192, ge=1)


class TeachSettings(_Strict):
    # ladder level 5, tried in order after L1-L4; None: one sample at teacher_passes; []: no level 5
    more_passes: tuple[MorePassesStep, ...] | None = None
    loopcd: LoopCDSettings = LoopCDSettings()


class TrainDefaults(_Strict):
    """Track B training. The strategy's `train.params` override the fields of the same name
    (`loss` only when it names a Track B loss), `rank` / `lora_rank`, `top_k` and `est_gpu_s`."""

    loss: Literal["loop_sd", "loop_sd_then_sft"] = "loop_sd"
    loop_teacher: Literal["base", "snapshot", "live"] = "base"  # see rsi.train.loop_sd
    rounds: int = Field(default=3, ge=1)
    steps_per_round: int = Field(default=200, ge=1)
    rollouts: Literal["frontier", "all"] = "frontier"  # tasks whose student samples did not all pass, or all
    rollouts_per_task: int = Field(default=2, ge=1)
    max_tasks: int | None = Field(default=None, ge=1)
    heldout_tasks: int = Field(default=16, ge=0)  # their round-1 rollouts measure the KL to the teacher
    loop_sd: dict[str, Any] = {}  # further keyword arguments of train_loop_sd
    sft: dict[str, Any] = {}      # further keyword arguments of train_sft (loss loop_sd_then_sft)


class EvalSettings(_Strict):
    # candidate vs parent at the teacher pass count must be non-inferior (PLAN E5)
    teacher_passes_check: bool = True


class TrackBConfig(_Strict):
    student_passes: int = Field(default=1, ge=1, le=lu.MAX_PASSES)
    teacher_passes: int = Field(default=3, ge=1, le=lu.MAX_PASSES)
    replica_groups: tuple[ReplicaGroup, ...] = Field(min_length=2)
    # weights of ladder level 5: the released ones, or the role's adapter loaded into that group too
    teacher_weights: Literal["base", "adapter"] = "base"
    teach: TeachSettings = TeachSettings()
    train: TrainDefaults = TrainDefaults()
    eval: EvalSettings = EvalSettings()

    @model_validator(mode="after")
    def _consistent(self):
        if self.teacher_passes <= self.student_passes:
            raise ValueError(f"teacher_passes ({self.teacher_passes}) must be above student_passes "
                             f"({self.student_passes})")
        counts = [g.passes for g in self.replica_groups]
        if len(set(counts)) != len(counts):
            raise ValueError("replica_groups: one group per pass count")
        urls = [u for g in self.replica_groups for u in g.urls]
        if len(set(urls)) != len(urls):
            raise ValueError("replica_groups: a replica serves one pass count, a url is in two groups")
        for name, p in (("student_passes", self.student_passes), ("teacher_passes", self.teacher_passes)):
            if p not in counts:
                raise ValueError(f"replica_groups: no group for {name} = {p}")
        for s in self.steps():
            if s.passes <= self.student_passes:
                raise ValueError(f"teach.more_passes: {s.passes} passes are not more than the student's")
            if s.passes not in counts:
                raise ValueError(f"teach.more_passes: no replica group serves {s.passes} passes")
        if self.teach.loopcd.first_passes >= self.loopcd_last:
            raise ValueError("teach.loopcd: first_passes must be below last_passes")
        return self

    def urls(self, passes: int) -> tuple[str, ...]:
        for g in self.replica_groups:
            if g.passes == passes:
                return g.urls
        raise KeyError(f"no replica group serves {passes} pass(es)")

    def steps(self) -> tuple[MorePassesStep, ...]:
        """Ladder level 5 as configured."""
        if self.teach.more_passes is None:
            return (MorePassesStep(passes=self.teacher_passes),)
        return self.teach.more_passes

    @property
    def loopcd_last(self) -> int:
        return self.teach.loopcd.last_passes or self.teacher_passes

    def serving_passes(self) -> tuple[int, ...]:
        """The pass counts whose replica groups the stages compute on: the student's (STUDENT, the
        ladder's levels 1-4, TRAIN's rollouts and probes, the gate), every level-5 step's, and the
        teacher's when EVAL checks there. (LoopCD runs in-process; BUILD only loads adapters.)"""
        out = {self.student_passes, *(s.passes for s in self.steps())}
        if self.eval.teacher_passes_check:
            out.add(self.teacher_passes)
        return tuple(sorted(out))

    def result_fields(self) -> dict[str, Any]:
        """The settings that change what the stages compute (everything but the URLs)."""
        return self.model_dump(mode="json", exclude={"replica_groups"})


@dataclass(frozen=True)
class TrackBSetup:
    run: RunConfig
    strategy: StrategySpec
    track_b: TrackBConfig


def _validated(cls, data: Any, where: str):
    try:
        return cls.model_validate(data)
    except ValidationError as e:
        lines = [f"  {'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in e.errors()]
        raise ConfigError(f"{where}: invalid configuration\n" + "\n".join(lines)) from e


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def check_supported(run: RunConfig, tb: TrackBConfig) -> None:
    """Combinations of settings that Track B cannot honour yet: `NotImplementedError` with the reason."""
    ecfg = getattr(run, "eval", None)
    if tb.eval.teacher_passes_check and ecfg is not None and ecfg.isolation.enabled:
        raise NotImplementedError(
            "Track B with eval.isolation.enabled: the eval box evaluates on the student-pass replicas only, and "
            "the teacher-pass non-inferiority guard (track_b.eval.teacher_passes_check, PLAN E5) is not wired "
            "into it (rsi.pipeline.evaluate box_run / BoxPromoter), so PROMOTE would decide without the guard. "
            "Run Track B with eval.isolation.enabled: false, or give the guard up explicitly with "
            "track_b.eval.teacher_passes_check: false")


def check_run_config(run: RunConfig, where: str = "the run config") -> TrackBConfig:
    """Checks of a run configuration that has a `track_b` section (`rsi.orchestrator.config.load_config`
    calls this): the section's own schema, `track` is B, and `replicas.urls` are exactly the
    student-pass group (the stages that do not know Track B use them)."""
    tb = _validated(TrackBConfig, run.track_b, f"{where}: track_b")
    if run.track != Track.b:
        raise ConfigError(f"{where}: a `track_b` section needs `track: B`, got {run.track.value}")
    if set(run.replicas.urls) != set(tb.urls(tb.student_passes)):
        raise ConfigError(f"{where}: replicas.urls must be the replicas of the student-pass group "
                          f"(track_b.replica_groups, passes = {tb.student_passes})")
    check_supported(run, tb)
    return tb


def load_trackb_config(path: str | os.PathLike[str], data_root_override: str | None = None,
                       stage_set: str | None = None) -> TrackBSetup:
    """A Track B configuration file: the keys of the run config (`rsi.orchestrator.config.RunConfig`)
    with its `track_b` section, which must be there. The orchestrator's own loader reads the same
    file (`check_run_config` runs inside it); this adds the parsed section."""
    p = Path(path)
    if _read_yaml(p).get("track_b") is None:
        raise ConfigError(f"{p}: no `track_b` section")
    run, strategy = load_config(p, data_root_override, stage_set)
    return TrackBSetup(run, strategy, trackb_config(run))


def trackb_config(config: RunConfig) -> TrackBConfig:
    """The Track B settings of a run: the run config's `track_b` field when it has one, else the
    `track_b` section of the file $RSI_TRACKB_CONFIG names (a file that is only that section is
    accepted too)."""
    section, where = getattr(config, "track_b", None), "the run config: track_b"
    if section is None:
        path = os.environ.get(CONFIG_ENV)
        if not path:
            raise ConfigError("Track B needs its settings (pass counts, replica groups): a `track_b` section in "
                              f"the run config, or ${CONFIG_ENV} naming a file that has one (configs/track_b.yaml)")
        data = _read_yaml(Path(path))
        section, where = data.get("track_b", data), f"{path}: track_b"
    if isinstance(section, TrackBConfig):
        return section
    return _validated(TrackBConfig, section, where)


def inference_at(config: InferenceConfig, passes: int) -> InferenceConfig:
    """The same inference config with the pass count recorded (`InferenceConfig.loop_num_passes`;
    the count itself is a property of the replica that answers)."""
    return config.model_copy(update={"loop_num_passes": lu.check_passes(passes)})


# =============================================================================== replica groups

ClientFactory = Callable[[tuple[str, ...], str], Any]  # (URLs of a group, served model name) -> client
# (pass count -> URLs of the groups a stage is about to use) -> per count the verification record
# (`rsi.serve.passcheck.check_serving`); raises `rsi.serve.passcheck.PassMismatch`
ServingCheck = Callable[[Mapping[int, tuple[str, ...]]], dict[str, dict]]


def _env_urls(value: str | None) -> tuple[str, ...]:
    return tuple(u.strip() for u in (value or "").split(",") if u.strip())


def group_urls_of(cfg: TrackBConfig, passes: int, student_urls: Sequence[str],
                  env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The URLs of the replica group of `passes` as a run uses them: the student group is the
    runtime's (`student_urls`: $RSI_REPLICA_URLS, else `replicas.urls`), the teacher group is
    $RSI_TRACKB_TEACHER_URLS when set, every other group the configured one. KeyError when none."""
    if passes == cfg.student_passes:
        return tuple(student_urls)
    env = os.environ if env is None else env
    urls = _env_urls(env.get(TEACHER_URLS_ENV)) if passes == cfg.teacher_passes else ()
    return urls or cfg.urls(passes)


def serving_groups(run: RunConfig, cfg: TrackBConfig, env: Mapping[str, str] | None = None) -> dict[int, tuple[str, ...]]:
    """Pass count -> URLs of every group a run of this configuration computes on
    (`TrackBConfig.serving_passes`), resolved as the run will resolve them (`group_urls_of`). The
    experiment driver checks exactly these before it starts an arm (rsi.cli, scripts/serve_trackb.sh
    ensure)."""
    env = os.environ if env is None else env
    student = _env_urls(env.get("RSI_REPLICA_URLS")) or tuple(run.replicas.urls)
    return {p: group_urls_of(cfg, p, student, env) for p in cfg.serving_passes()}


def default_serving_check(rt: Runtime) -> ServingCheck:
    """The check of a real run: the host's attestation (<data root>/trackb/serving.json, written by
    scripts/serve_trackb.sh) and a fresh probe of every replica (`rsi.serve.passcheck`)."""
    from rsi.serve import passcheck

    def check(groups: Mapping[int, tuple[str, ...]]) -> dict[str, dict]:
        return passcheck.check_serving(groups, model=rt.config.base_model, attestation=passcheck.load_attestation(),
                                       probe=passcheck.http_probe)

    return check


def serving_record_path(artifacts: Any, gen: int, state: str, input_hash: str) -> Path:
    """<data root>/artifacts/trackb_serving/gen_<gen>/<state>-<input hash>.json: the pass counts a
    stage execution verified before it computed (next to `teacher_eval_path`)."""
    return Path(artifacts.root).parent / "trackb_serving" / f"gen_{gen:04d}" / f"{state}-{input_hash[:16]}.json"


def record_serving(rt: Runtime, ctx: StageContext, serving: Mapping[str, Any], what: str) -> None:
    """Append one verification (`TrackB.verify_serving`) to the stage execution's record."""
    if ctx.replay:
        return
    state = getattr(ctx.state, "value", ctx.state)
    path = serving_record_path(rt.artifacts, ctx.gen, str(state), ctx.input_hash)
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"gen": ctx.gen, "state": state,
                                                                               "checks": []}
    old["checks"].append({"what": what, "serving": dict(serving)})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, old)


@dataclass(frozen=True)
class Endpoint:
    """Where a role's requests go: a replica group and the model to ask it for."""

    role: str
    level: int
    passes: int
    urls: tuple[str, ...]
    model: str                 # served model name
    ckpt: str                  # checkpoint id recorded in the attempts
    adapter_hash: str | None   # None: the base weights


@dataclass
class TrackB:
    """A `Runtime` of a Track B run with its replica groups.

    `client_factory` builds the client of a group (default: `rsi.serve.client.Client` on the
    group's URLs through the runtime). The student group is the runtime itself. `serving_check`
    verifies the pass counts the groups really serve (default: `default_serving_check`).
    """

    rt: Runtime
    cfg: TrackBConfig
    client_factory: ClientFactory | None = None
    serving_check: ServingCheck | None = None
    _groups: dict[int, Runtime] = field(default_factory=dict, init=False, repr=False)
    _verified: dict[int, dict] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def open(cls, rt: Runtime, cfg: TrackBConfig | None = None, *,
             client_factory: ClientFactory | None = None) -> TrackB:
        if rt.config.track != Track.b:
            raise StageFailure(f"Track B stage logic was called in a track {rt.config.track.value} run")
        try:
            cfg = cfg or trackb_config(rt.config)
        except ConfigError as e:
            raise StageFailure(str(e)) from e
        check_supported(rt.config, cfg)  # also for settings that came through $RSI_TRACKB_CONFIG
        return cls(rt, cfg, client_factory)

    def group_urls(self, passes: int) -> tuple[str, ...]:
        try:
            return group_urls_of(self.cfg, passes, self.rt.urls)
        except KeyError as e:
            raise StageFailure(f"track_b.replica_groups: {e.args[0]}") from e

    def verify_serving(self, *passes: int) -> dict[str, dict]:
        """Check, on the servers, that the groups of these pass counts serve them, before anything
        is computed there: per count the record of `rsi.serve.passcheck.check_serving`
        (`verified_passes`, the attestation it rests on, the probe distances). A count verified
        once by this object is not asked again. `StageFailure` when a group does not serve its
        count or cannot be shown to."""
        from rsi.serve.passcheck import PassMismatch

        want = sorted(set(passes))
        todo = {p: self.group_urls(p) for p in want if p not in self._verified}
        if todo:
            check = self.serving_check or default_serving_check(self.rt)
            try:
                got = check(todo)
            except PassMismatch as e:
                raise StageFailure(f"Track B: the replica groups do not verifiably serve the pass counts "
                                   f"{sorted(todo)} this stage computes at - {e}. Switch or restart them with "
                                   "scripts/serve_trackb.sh ensure (the experiment driver does this before every "
                                   "arm)") from e
            for p, urls in todo.items():
                rec = got.get(str(p)) or {}
                if rec.get("verified_passes") != p:
                    raise StageFailure(f"Track B: the replicas {list(urls)} were not verified at {p} passes "
                                       f"({rec or 'no record'})")
                self._verified[p] = dict(rec)
        return {str(p): self._verified[p] for p in want}

    def group(self, passes: int) -> Runtime:
        """The runtime pointed at the replicas of one pass count: same stores, other URLs."""
        if passes not in self._groups:
            urls = self.group_urls(passes)
            if passes == self.cfg.student_passes and self.client_factory is None:
                self._groups[passes] = self.rt
            else:
                make = self.client_factory
                factory = None if make is None else (lambda model, _urls=urls: make(_urls, model))
                self._groups[passes] = dataclasses.replace(self.rt, urls=urls, client_factory=factory)
        return self._groups[passes]

    def base_ckpt(self, ckpt_id: str) -> str:
        """The checkpoint without an adapter that `ckpt_id` descends from (itself, if it has none)."""
        lineage = self.rt.lineage
        for cid in [ckpt_id, *lineage.ancestors(ckpt_id)]:
            if lineage.checkpoint(cid).adapter_hash is None:
                return cid
        raise StageFailure(f"checkpoint {ckpt_id} has no ancestor without an adapter to record base-weight "
                           "answers under; use track_b.teacher_weights: adapter")

    def resolve(self, ctx: StageContext, role: Role | str, level: int = 0, *, passes: int | None = None) -> Endpoint:
        """Replica group and model of a role (table in the module docstring). `passes` selects
        the pass count of a level-5 step other than `teacher_passes`."""
        role = getattr(role, "value", role)
        ckpt = self.rt.role_ckpt(ctx, role)
        more = role == "teacher" and level >= MORE_PASSES_LEVEL
        if passes is not None and not more:
            raise ValueError("only ladder level 5 of the teacher chooses a pass count")
        if more:
            n = self.cfg.teacher_passes if passes is None else passes
            if self.cfg.teacher_weights == "base":
                ckpt = self.base_ckpt(ckpt)
        else:
            n = self.cfg.student_passes
        adapter = self.rt.lineage.checkpoint(ckpt).adapter_hash
        return Endpoint(role=role, level=level, passes=n, urls=self.group_urls(n),
                        model=self.rt.model_name(ckpt), ckpt=ckpt, adapter_hash=adapter)

    def client(self, ep: Endpoint) -> Any:
        """A completion client for an endpoint. Create it inside the event loop that uses it."""
        return self.group(ep.passes).client_factory(ep.model)

    def serve(self, *endpoints: Endpoint) -> None:
        """Make each endpoint's group serve what the endpoints ask of it, nothing else of ours
        (`Runtime.ensure_served` per group; raises `StageFailure`)."""
        want: dict[int, list[Endpoint]] = {}
        for ep in endpoints:
            want.setdefault(ep.passes, []).append(ep)
        for passes, eps in want.items():
            self.group(passes).ensure_served(adapter_hashes=[e.adapter_hash for e in eps],
                                             base=any(e.adapter_hash is None for e in eps))


# =============================================================================== loop-SD data
#
# Loop self-distillation trains on what the STUDENT wrote (on-policy), whether it is right or
# not: the target is the teacher-pass distribution along the student's own tokens. A record is a
# rollout as `rsi.train.loop_sd.train_loop_sd` reads it (`parse_record`): the task prompt as the
# single user turn, the sampled answer and reasoning, `complete: false` when it hit the token cap.
# "Samples" are dicts in the format of `rsi.pipeline.rollout` (task_id, index, answer, reasoning,
# out_tokens, complete, passed, flags, source).

def student_stage_attempts(rt: Runtime, gen: int) -> dict[str, list[str]]:
    """task id -> attempt ids, as the STUDENT stage's outputs of generation `gen` name them (every
    completed execution, in completion order; an id once). These are the canonical attempts: one
    per sample of a task. The registry also holds the requests a family's function-calling loop
    made on its own (task id "<task id>/turn<k>"), which are no samples of any task."""
    out: dict[str, list[str]] = {}
    seen: set[str] = set()
    for _, output in stage_runs(rt, gen, State.STUDENT):
        for task_id, ids in rt.get_json(output["attempt_set_ref"]).get("attempts", {}).items():
            got = out.setdefault(task_id, [])
            for aid in ids:
                if aid not in seen:
                    seen.add(aid)
                    got.append(aid)
    return out


def student_stage_samples(rt: Runtime, gen: int, ckpt: str, config: InferenceConfig | None = None) -> list[dict]:
    """What the STUDENT stage sampled from `ckpt` in generation `gen` (`student_stage_attempts`),
    ordered by task, then by sampling order. Only single plain requests with the task prompt, as
    loop self-distillation renders them: an attempt of a task whose family offers tools (its
    request declared them) and one composed from several requests are left out. With `config`,
    only samples drawn at exactly that inference config."""
    from rsi.pipeline.rollout import task_tools

    by_task: dict[str, list[Attempt]] = {}
    for task_id, ids in student_stage_attempts(rt, gen).items():
        task = rt.registry.get(Task, task_id)
        if task is None or task_tools(task):
            continue
        for a in (rt.registry.get(Attempt, aid) for aid in ids):
            if a is None or a.task_id != task_id or a.role != Role.student or a.level != 0 or a.ckpt != ckpt \
                    or a.n_api_calls != 1 or a.tool_calls:
                continue
            if config is not None and a.config != config:
                continue
            by_task.setdefault(task_id, []).append(a)
    extra = rt.extras.load(gen, [a.attempt_id for atts in by_task.values() for a in atts])
    verdicts = rt.verdict_index(gen)
    out = []
    for task_id, atts in by_task.items():
        for i, a in enumerate(atts):
            e, v = extra.get(a.attempt_id, {}), verdicts.get(a.attempt_id)
            truncated = a.out_tokens >= a.config.max_tokens or e.get("finish_reason") == "length"
            out.append({"task_id": task_id, "index": i, "answer": a.text, "reasoning": e.get("reasoning") or None,
                        "out_tokens": a.out_tokens, "complete": not truncated,
                        "passed": None if v is None else v.passed, "flags": [] if v is None else list(v.flags),
                        "source": "student_stage", "attempt_id": a.attempt_id})
    return out


def _usable(sample: Mapping[str, Any]) -> bool:
    return bool(sample.get("answer") or sample.get("reasoning"))


def choose_tasks(samples: Sequence[Mapping[str, Any]], *, which: str = "frontier", max_tasks: int | None = None,
                 heldout_tasks: int = 0, seed: int = 0) -> tuple[list[str], list[str]]:
    """(training task ids, held-out task ids) for loop self-distillation.

    "frontier": tasks with a usable sample on which the student did not pass every time (an
    unknown verdict counts as not passed); "all": every task with a usable sample. Tasks are
    ordered by sha256(seed, task id), so `max_tasks` keeps a pseudo-random subset that is
    stable when tasks are added. The first `heldout_tasks` of the kept ones are held out,
    but always at least one task is left to train on.
    """
    if which not in ("frontier", "all"):
        raise ValueError(f"which must be 'frontier' or 'all', got {which!r}")
    usable: dict[str, bool] = {}  # task -> every usable sample passed
    for s in samples:
        if _usable(s):
            usable[s["task_id"]] = usable.get(s["task_id"], True) and s.get("passed") is True
    ids = [t for t, all_passed in usable.items() if which == "all" or not all_passed]
    ids.sort(key=lambda t: hashlib.sha256(f"{seed}\0{t}".encode()).hexdigest())
    ids = ids[:max_tasks]
    n_held = max(0, min(heldout_tasks, len(ids) - 1))
    return ids[n_held:], ids[:n_held]


def loop_sd_records(samples: Sequence[Mapping[str, Any]], prompts: Mapping[str, str], task_ids: Iterable[str], *,
                    effort: str | float | None, round_no: int = 1,
                    per_task: int | None = None) -> tuple[list[dict], dict[str, int]]:
    """Rollout records for `train_loop_sd` from the samples of `task_ids` (up to `per_task` usable
    samples of a task, in sampling order). `prompts`: task id -> prompt. Every record is checked
    with the trainer's own parser. Returns (records, counts)."""
    wanted = list(dict.fromkeys(task_ids))
    by_task: dict[str, list[Mapping[str, Any]]] = {t: [] for t in wanted}
    n_empty = 0
    for s in samples:
        if s["task_id"] in by_task:
            if _usable(s):
                by_task[s["task_id"]].append(s)
            else:
                n_empty += 1
    records = []
    for task_id in wanted:
        for s in by_task[task_id][:per_task]:
            rec = {"id": f"{task_id}:r{round_no}:{s['index']}",
                   "messages": [{"role": "user", "content": prompts[task_id]}], "answer": s["answer"] or "",
                   "reasoning": s.get("reasoning") or None, "complete": bool(s["complete"]),
                   "reasoning_effort": effort}
            if not isinstance(ls.parse_record(rec), ls.Rollout):
                raise ValueError(f"record {rec['id']} is not a rollout")
            records.append(rec)
    return records, {"n_records": len(records), "n_tasks": sum(bool(v) for v in by_task.values()),
                     "n_tasks_without_sample": sum(not v for v in by_task.values()),
                     "n_incomplete": sum(not r["complete"] for r in records), "n_empty_samples": n_empty}


def write_records(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# =============================================================================== TRAIN
#
# Call site (rsi/pipeline/train.py, `Train.__call__`, before anything reads the strategy's loss):
#     if ctx.track == Track.b:
#         return trackb.train_trackb(self.rt, ctx, inp, trainers=self.trainers)
#
# Sub-steps (`ctx.steps`; names as in the Track A stage, each in the container that can do it):
#     tasks         [any]    which tasks to distil on, and the held-out rollouts (round-1 student samples)
#     rN.rollouts   [any/dev] round 1: the STUDENT stage's own samples (they are on-policy for the
#                            adapter training starts from). Later rounds, or when the registry has
#                            none: the round's adapter is loaded into the student-pass replicas and
#                            samples the tasks at the standard config (`rsi.pipeline.rollout`).
#     rN.train      [train]  `train_loop_sd(rounds=1, steps=steps_per_round, init_adapter=<round's start>)`
#     rN.probe      [dev]    accuracy at the STUDENT pass count on dev-split tasks, with more than one
#                            round: recorded per round. Every configured round runs from the latest
#                            weights and the last round's adapter is the result; the best-probe round
#                            is recorded beside it. Only with `stop.params.early_stop` do the rounds stop
#                            after `stop.params.patience` rounds without a better score
#     sft           [train]  loss loop_sd_then_sft: SFT on SELECT's examples at the student pass count
# After every training call the adapter is installed under its hash and converted for vLLM.

SHARED = ("base", "alpha", "max_seq_len", "gc_keep_layers")  # train.params keys every trainer gets
SFT_PASS_THROUGH = ("epochs", "max_steps", "batch_size", "grad_accum", "max_batch_tokens", "warmup_steps",
                    "schedule", "weight_decay", "max_grad_norm")


@dataclass(frozen=True)
class TrainPlan:
    loss: str
    loop_teacher: str
    rounds: int
    steps_per_round: int
    rollouts: str
    rollouts_per_task: int
    max_tasks: int | None
    heldout_tasks: int
    patience: int
    early_stop: bool       # stop the rounds on a probe plateau (off: every round runs, the last one is the result)
    rank: int | None       # of a new adapter; None: the trainer's default
    top_k: int | None      # None: the trainer's default
    probe_items_per_template: int
    probe_seeds: int
    est_gpu_s: float
    shared: dict[str, Any]
    loop_sd: dict[str, Any]
    sft: dict[str, Any]
    notes: tuple[str, ...] = ()


def _param(section: str, params: Mapping[str, Any], key: str, kind: type, default: Any, lo: float | None = None) -> Any:
    """`params[key]` as `kind` (bool, int or float), `default` when absent; `StageFailure` when it is not one."""
    if key not in params:
        return default
    v = params[key]
    if kind is bool:
        ok = isinstance(v, bool)
    else:
        ok = (isinstance(v, int) if kind is int else isinstance(v, (int, float)) and math.isfinite(v)) \
            and not isinstance(v, bool)
    if not ok or (lo is not None and v < lo):
        need = {bool: "true or false", int: "an integer"}.get(kind, "a number")
        raise StageFailure(f"strategy {section}.params.{key}: expected {need}"
                           + (f" >= {lo:g}" if lo is not None else "") + f", got {v!r}")
    return kind(v)


def train_plan(cfg: TrackBConfig, spec: StrategySpec, base_model: str) -> TrainPlan:
    """Track B training settings: `track_b.train`, overridden by the strategy where it says something."""
    t, d, notes = spec.train.params, cfg.train, []
    loss = d.loss
    if "loss" in t:
        if t["loss"] in LOSSES:
            loss = t["loss"]
        else:  # a strategy shared with Track A, or one the meta-controller wrote: its losses do not exist here
            notes.append(f"strategy train.params.loss={t['loss']!r} is not a Track B loss; using {loss!r}")
    teacher = t.get("loop_teacher", d.loop_teacher)
    if teacher not in ls.TEACHER_KINDS:
        raise StageFailure(f"strategy train.params.loop_teacher: {teacher!r} is not one of {ls.TEACHER_KINDS}")
    ranks = {_param("train", t, k, int, None, 1) for k in ("rank", "lora_rank") if k in t}
    if len(ranks) > 1:
        raise StageFailure(f"strategy train.params: rank ({t['rank']}) and lora_rank ({t['lora_rank']}) disagree")
    for name in ("loop_sd", "sft"):
        if not isinstance(t.get(name, {}), dict):
            raise StageFailure(f"strategy train.params.{name}: expected a mapping of trainer arguments")
    shared = {"base": base_model} | {k: t[k] for k in SHARED if k in t}
    return TrainPlan(
        loss=loss, loop_teacher=teacher,
        rounds=_param("train", t, "rounds", int, d.rounds, 1),
        steps_per_round=_param("train", t, "steps_per_round", int, d.steps_per_round, 1),
        rollouts=d.rollouts, rollouts_per_task=_param("train", t, "rollouts_per_task", int, d.rollouts_per_task, 1),
        max_tasks=d.max_tasks, heldout_tasks=d.heldout_tasks,
        patience=_param("stop", spec.stop.params, "patience", int, 2, 1),
        early_stop=_param("stop", spec.stop.params, "early_stop", bool, False),
        rank=next(iter(ranks), None),
        top_k=_param("train", t, "top_k", int, None, 1) if t.get("top_k") is not None else None,
        probe_items_per_template=_param("train", t, "probe_items_per_template", int, 2, 1),
        probe_seeds=_param("train", t, "probe_seeds", int, 1, 1),
        est_gpu_s=_param("train", t, "est_gpu_s", float, 0.0, 0.0),
        shared=shared, loop_sd={**d.loop_sd, **t.get("loop_sd", {})},
        sft={**{k: t[k] for k in SFT_PASS_THROUGH if k in t}, **d.sft, **t.get("sft", {})},
        notes=tuple(notes))


def train_sft_at_passes(examples_path: str | Path, out_dir: str | Path, *, passes: int, **kw: Any) -> dict[str, Any]:
    """`rsi.train.sft.train_sft` with every forward at `passes` passes.

    `train_sft` has no pass-count argument and trains at the checkpoint's default count. The
    count is read from the model's config on every forward, so it is set once, right after
    the model is loaded: `rsi.train._runtime.load_model` is wrapped for the duration of the
    call. If the trainer did not load its model through that function the wrapper never
    runs, and this raises instead of returning an adapter trained at another count.
    """
    from rsi.train import _runtime as trt
    from rsi.train import sft

    lu.check_passes(passes)
    original, applied = trt.load_model, []

    def load_model(*args: Any, **kwargs: Any):
        model, tok, info = original(*args, **kwargs)
        info["loop_num_passes_default"] = lu.set_passes(model, passes)
        info["loop_num_passes"] = passes
        applied.append(model)
        return model, tok, info

    trt.load_model = load_model
    try:
        metrics = sft.train_sft(examples_path, out_dir, **kw)
    finally:
        trt.load_model = original
    if not applied:
        raise RuntimeError("train_sft did not load its model through rsi.train._runtime.load_model: the pass "
                           f"count {passes} was not applied; the adapter in {out_dir} must not be used")
    if lu.get_passes(applied[-1]) != passes:
        raise RuntimeError("the pass count changed during SFT")
    return {**metrics, "loop_num_passes": passes}


def install_adapter(src: Path, dst: Path) -> None:
    """Copy an adapter directory to its content-addressed place; a no-op if it is there."""
    if dst.is_dir():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp-{dst.name}-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    try:
        os.replace(tmp, dst)
    except OSError:  # another process installed the same content first
        shutil.rmtree(tmp, ignore_errors=True)
        if not dst.is_dir():
            raise


def _slim(metrics: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    """A trainer's metrics as stored with a sub-step: scalars only (no loss curve, no per-rollout
    lists), `loss_last` at the top level, hash and servability from the saved adapter if absent."""
    from rsi.train import _runtime as trt

    rounds = metrics.get("rounds") if isinstance(metrics.get("rounds"), list) else []
    m = {k: v for k, v in metrics.items() if isinstance(v, (str, int, float, bool)) or v is None}
    for key in ("loss_first", "loss_last"):
        if key not in m and rounds:
            m[key] = rounds[-1].get(key)
    after = metrics.get("heldout_after")
    if isinstance(after, dict):
        m["kl_teacher_adapter_to_base"] = after.get("kl_teacher_adapter_to_base")
    adapter = Path(out_dir) / "adapter"
    if "adapter_sha256" not in m:
        m["adapter_sha256"] = trt.tensors_sha256(adapter)
    if "servable" not in m:
        m["servable"] = trt.is_servable(adapter)
    return json.loads(json.dumps(m, default=str))


@dataclass(frozen=True)
class _Adapter:
    sha: str
    peft: Path  # the PEFT directory; its sibling `vllm` is the converted form


def train_trackb(rt: Runtime, ctx: StageContext, inp: TrainInput, *, tb: TrackB | None = None,
                 trainers: Mapping[str, Callable[..., Any]] | None = None) -> TrainOutput:
    """TRAIN of a Track B generation (see the section comment).

    `trainers` replaces what needs the training image, by name: "loop_sd" (the signature of
    `train_loop_sd`) and "sft" (`train_sft_at_passes`: `train_sft` plus `passes`). Without an
    "sft" entry `Runtime.train_fn`, when set, is used for the SFT phase (tests; it is not
    given the pass count).
    """
    return _Train(tb or TrackB.open(rt), ctx, inp, dict(trainers or {})).run()


class _Train:
    def __init__(self, tb: TrackB, ctx: StageContext, inp: TrainInput, trainers: dict[str, Callable[..., Any]]):
        self.tb, self.rt, self.ctx, self.inp, self.trainers = tb, tb.rt, ctx, inp, trainers
        spec = self.rt.strategy(ctx)
        self.plan = train_plan(tb.cfg, spec, self.rt.config.base_model)
        self.steps = ctx.steps
        self.student_rt = tb.group(tb.cfg.student_passes)
        self.effort = served_effort_name(self.rt.standard.reasoning_effort)
        # who is trained: as in Track A, the generation's parent unless the student role was given away
        self.student_ckpt = self.rt.role_ckpt(ctx, "student") if ctx.parent_ckpt == inp.parent_ckpt \
            else inp.parent_ckpt
        self.work = ctx.work_dir
        self.notes = list(self.plan.notes)

    # ------------------------------------------------------------------ flow

    def run(self) -> TrainOutput:
        from rsi.pipeline import rollout as ro

        plan = self.plan
        try:
            ls.check_setup(self.tb.cfg.student_passes, self.tb.cfg.teacher_passes, plan.loop_teacher, 1,
                           plan.steps_per_round, plan.top_k)
        except (ValueError, TypeError) as e:
            raise StageFailure(f"Track B TRAIN: {e}") from e
        start = self._start_adapter()
        chosen = self.steps.run("tasks", self._tasks)
        if not chosen["train"]:
            raise StageFailure("Track B TRAIN found no student rollout to distil on: the STUDENT stage of generation "
                               f"{self.ctx.gen} recorded no usable sample of {self.student_ckpt}"
                               + (" on a task it did not always solve (track_b.train.rollouts: frontier)"
                                  if plan.rollouts == "frontier" else ""))
        phases: list[dict] = []
        current, candidates, scores = start, [], []
        probing = plan.rounds > 1
        info: dict[str, Any] = {"rounds": [], "stopped": "all rounds done"}
        for r in range(1, plan.rounds + 1):
            roll = self._rollouts(r, chosen, current, start)
            if roll["n_rollouts"] == 0:
                raise StageFailure(f"Track B TRAIN round {r}: the student produced no rollout with any text")
            m = self._round_train(r, roll, chosen, current)
            current = self._trained(f"r{r}", m, self.work / "rounds" / f"r{r}" / "train", phases)
            candidates.append(current)
            info["rounds"].append({"round": r, "rollouts": dict(roll), "adapter_hash": current.sha,
                                   "heldout_kl_before": m.get("heldout_kl_before"),
                                   "heldout_kl_after": m.get("heldout_kl_after"),
                                   "kl_teacher_adapter_to_base": m.get("kl_teacher_adapter_to_base")})
            if probing:
                scores.append(self._probe(r, current, start))
                if plan.early_stop and ro.stop_after(scores, plan.patience):
                    info["stopped"] = f"round {r}: no better probe score for {plan.patience} round(s) (early_stop)"
                    break
        # the result is the latest weights (what training goes on from); the best probe is a record beside it
        last = candidates[-1]
        info.update(probe_scores=scores if probing else None, best_adapter=last.sha, last_adapter=last.sha,
                    best_probe_adapter=(candidates[ro.best_round(scores)] if probing else last).sha,
                    best_probe_round=ro.best_round(scores) if probing else None)
        if plan.loss == "loop_sd_then_sft":
            last = self._sft(last, phases)
        return self._finish(start, last, phases, info, chosen)

    def _start_adapter(self) -> _Adapter | None:
        """The adapter training continues from (None: the base model)."""
        h = self.rt.lineage.checkpoint(self.student_ckpt).adapter_hash
        if h is None:
            return None
        peft = self.rt.adapter_dir(h) / "peft"
        if not (peft / "adapter_config.json").is_file():
            raise StageFailure(f"parent adapter {peft} is missing; it is needed to continue training")
        have = self._rank(peft)
        if self.plan.rank is not None and self.plan.rank != have:
            raise StageFailure(f"the strategy asks for LoRA rank {self.plan.rank}, but training continues from the "
                               f"adapter of {self.student_ckpt}, which has rank {have}")
        return _Adapter(h, peft)

    @staticmethod
    def _rank(peft: Path) -> int:
        return int(json.loads((peft / "adapter_config.json").read_text())["r"])

    def _model_kw(self, current: _Adapter | None) -> dict[str, Any]:
        kw = dict(self.plan.shared)
        rank = self._rank(current.peft) if current is not None else self.plan.rank
        if rank is not None:
            kw["rank"] = rank
        return kw

    # ---------------------------------------------------------------- data

    def _prompts(self, task_ids: Sequence[str]) -> dict[str, str]:
        return {t.task_id: t.prompt for t in self.rt.tasks(task_ids)}

    def _tasks(self) -> dict:
        plan, ctx = self.plan, self.ctx
        samples = student_stage_samples(self.rt, ctx.gen, self.student_ckpt)
        train, held = choose_tasks(samples, which=plan.rollouts, max_tasks=plan.max_tasks,
                                   heldout_tasks=plan.heldout_tasks, seed=ctx.seed)
        out: dict[str, Any] = {"train": train, "heldout": held, "heldout_path": None,
                               "n_student_samples": len(samples),
                               "n_student_tasks": len({s["task_id"] for s in samples})}
        if held:
            records, _ = loop_sd_records(samples, self._prompts(held), held, effort=self.effort, round_no=0,
                                         per_task=plan.rollouts_per_task)
            records = clean_records(records, extra=self.rt.domain_exclusion())  # benchmark material: silently out
            write_records(self.work / "data" / "heldout.jsonl", records)
            out.update(heldout_path="data/heldout.jsonl", n_heldout_records=len(records))
        return out

    def _label(self, adapter: _Adapter | None, start: _Adapter | None) -> str:
        """`Attempt.ckpt` of samples: the student's checkpoint, plus the adapter once it has been trained on."""
        if adapter is None or (start is not None and adapter.sha == start.sha):
            return self.student_ckpt
        return f"{self.student_ckpt}+{adapter_name(adapter.sha)}"

    def _model(self, adapter: _Adapter | None) -> str:
        return self.rt.config.base_model if adapter is None else adapter_name(adapter.sha)

    def _serve(self, adapter: _Adapter | None) -> dict[str, dict]:
        """Verify that the student-pass replicas serve the student pass count (`TrackB.verify_serving`,
        `StageFailure` if not), then load an adapter of this stage into them. Returns the verification,
        which the sub-step records with what it computed there."""
        serving = self.tb.verify_serving(self.tb.cfg.student_passes)
        if adapter is None:
            self.student_rt.ensure_served(base=True)
        else:
            self.student_rt.ensure_served(adapter_hashes=[adapter.sha])
        return serving

    def _rollouts(self, r: int, chosen: Mapping[str, Any], current: _Adapter | None, start: _Adapter | None) -> dict:
        plan, ctx, rt = self.plan, self.ctx, self.rt
        name, d = f"r{r}.rollouts", self.work / "rounds" / f"r{r}"
        task_ids = list(chosen["train"])
        reuse = r == 1 and chosen["n_student_samples"] > 0  # round 1 starts from the adapter STUDENT sampled with

        def fn() -> dict:
            serving = None  # round 1: STUDENT's samples, taken before TEACH verified the student group
            if reuse:
                samples = student_stage_samples(rt, ctx.gen, self.student_ckpt)
            else:
                from rsi.pipeline import rollout as ro

                serving = self._serve(current)
                samples = ro.sample_rollouts(
                    self.student_rt, ctx, model=self._model(current), ckpt=self._label(current, start),
                    tasks=rt.tasks(task_ids), k=plan.rollouts_per_task, config=rt.standard,
                    seed=derive_seed(ctx.seed, "round", r), verify=False, cache_dir=d / "samples")
            records, counts = loop_sd_records(samples, self._prompts(task_ids), task_ids, effort=self.effort,
                                              round_no=r, per_task=plan.rollouts_per_task)
            records = clean_records(records, extra=self.rt.domain_exclusion())  # benchmark material: silently out
            write_records(d / "rollouts.jsonl", records)
            return {"path": str((d / "rollouts.jsonl").relative_to(self.work)), "n_rollouts": len(records),
                    **{k: v for k, v in counts.items() if k != "n_records"},
                    "source": "student_stage" if reuse else "sampled", "model": self._model(current),
                    "passes": self.tb.cfg.student_passes, "serving": serving}

        return self.steps.run(name, fn, container=None if reuse else "dev")

    # ---------------------------------------------------------------- trainers

    def _trainer(self, kind: str) -> Callable[..., Any]:
        if kind in self.trainers:
            return self.trainers[kind]
        if kind == "sft" and self.rt.train_fn is not None:
            return lambda examples, out_dir, *, passes, **kw: self.rt.train_fn(examples, out_dir, **kw)
        if kind == "loop_sd":
            return ls.train_loop_sd
        if kind == "sft":
            return train_sft_at_passes
        raise KeyError(kind)

    def _call(self, kind: str, data: Path, out_dir: Path, **kw: Any) -> dict[str, Any]:
        """One training call: the estimate is checked against the budget before it starts (the
        pre-start check); its wall time (one GPU) is settled under its own execution id when it
        ends - also when it diverged, failed or went past the limit. A completed call made again
        is reused, an interrupted one resumes from its checkpoint (`rsi.pipeline.metered`)."""
        from rsi.pipeline.metered import train_call

        def cleanup() -> None:
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return train_call(self.ctx, kind, self._trainer(kind), data, out_dir, kw, slim=_slim, cleanup=cleanup,
                          est_gpu_s=self.plan.est_gpu_s)

    def _round_train(self, r: int, roll: Mapping[str, Any], chosen: Mapping[str, Any],
                     current: _Adapter | None) -> dict:
        plan, cfg = self.plan, self.tb.cfg

        def fn() -> dict:
            kw = self._model_kw(current) | plan.loop_sd
            lr = float(kw.pop("lr")) * self.inp.lr_scale if "lr" in kw else self.inp.learning_rate
            if plan.top_k is not None:
                kw.setdefault("top_k", plan.top_k)
            heldout = chosen.get("heldout_path")
            return self._call(
                "loop_sd", self.work / roll["path"], self.work / "rounds" / f"r{r}" / "train",
                student_passes=cfg.student_passes, teacher_passes=cfg.teacher_passes, teacher=plan.loop_teacher,
                rounds=1, steps=plan.steps_per_round, heldout_path=None if heldout is None else self.work / heldout,
                lr=lr, seed=derive_seed(self.ctx.seed, "round", r),
                init_adapter=None if current is None else current.peft, **kw)

        return self.steps.run(f"r{r}.train", fn, container="train")

    def _trained(self, name: str, m: Mapping[str, Any], out_dir: Path, phases: list[dict]) -> _Adapter:
        """Checks on a completed training sub-step (from its recorded metrics), then the adapter
        under its hash, converted for vLLM."""
        from rsi.pipeline.build import convert_adapter
        from rsi.serve import binding
        from rsi.train.adapter_convert import UnsupportedAdapter

        loss = m.get("loss_last")
        if loss is not None and not math.isfinite(float(loss)):
            raise TrainDiverged(f"final loss is {loss}")
        if not m.get("servable", False):
            raise StageFailure("the trained adapter has tensors vLLM cannot load (not attention-only)")
        sha, src = m["adapter_sha256"], out_dir / "adapter"
        try:
            if self.ctx.replay:  # a replay writes under its work directory only
                convert_adapter(src)
                peft = src
            else:
                peft = self.rt.ckpt_dir / adapter_rel(sha) / "peft"
                install_adapter(src, peft)
                convert_adapter(peft)
                binding.write(peft.parent, self.rt.config, peft)  # rsi.serve.binding
        except (UnsupportedAdapter, FileNotFoundError) as e:
            raise StageFailure(f"cannot convert the trained adapter for serving: {e}") from e
        except binding.BindingError as e:
            raise StageFailure(str(e)) from e
        phases.append({"name": name, "adapter_hash": sha, "steps": int(m.get("steps") or 0),
                       "loss_last": None if loss is None else float(loss), "metrics": dict(m)})
        return _Adapter(sha, peft)

    def _probe(self, r: int, adapter: _Adapter, start: _Adapter | None) -> float:
        plan, ctx = self.plan, self.ctx

        def fn() -> dict:
            from rsi.pipeline import rollout as ro

            serving = self._serve(adapter)
            tasks = ro.probe_tasks(derive_seed(ctx.seed, "probe"), plan.probe_items_per_template)
            seeds = [derive_seed(ctx.seed, "probe-infer", i) for i in range(plan.probe_seeds)]
            return {**ro.run_probe(self.student_rt, ctx, model=self._model(adapter), ckpt=self._label(adapter, start),
                                   tasks=tasks, seeds=seeds), "serving": serving}

        return float(self.steps.run(f"r{r}.probe", fn, container="dev")["accuracy"])

    def _sft(self, best: _Adapter, phases: list[dict]) -> _Adapter:
        examples = self.rt.artifacts.get_path(self.inp.selected_set_ref)
        if not any(line.strip() for line in Path(examples).read_text(encoding="utf-8").splitlines()):
            self.notes.append("loss loop_sd_then_sft: the selected set is empty, the SFT phase was skipped")
            return best
        out_dir = self.work / "sft"

        def fn() -> dict:
            kw = self._model_kw(best) | self.plan.sft
            lr = float(kw.pop("lr")) * self.inp.lr_scale if "lr" in kw else self.inp.learning_rate
            return self._call("sft", examples, out_dir, passes=self.tb.cfg.student_passes, lr=lr, seed=self.ctx.seed,
                              attention_only=True, init_adapter=best.peft, **kw)

        return self._trained("sft", self.steps.run("sft", fn, container="train"), out_dir, phases)

    # ---------------------------------------------------------------- result

    def _finish(self, start: _Adapter | None, best: _Adapter, phases: list[dict], rounds: dict,
                chosen: Mapping[str, Any]) -> TrainOutput:
        from rsi.pipeline.build import checkpoint_hashes

        rt, ctx, inp, cfg = self.rt, self.ctx, self.inp, self.tb.cfg
        master_hash, served_hash = checkpoint_hashes(rt.config.base_model, best.sha, best.peft.parent / "vllm")
        phase = next(p for p in phases if p["adapter_hash"] == best.sha)
        if not ctx.replay:
            gpu_s, tokens = self.steps.usage()
            write_json_atomic(rt.adapter_dir(best.sha) / "train_record.json", {
                "gen": ctx.gen, "track": "B", "adapter_hash": best.sha, "parent_ckpt": inp.parent_ckpt,
                "student_ckpt": self.student_ckpt, "parent_adapter_hash": None if start is None else start.sha,
                "selected_set_ref": inp.selected_set_ref, "learning_rate": inp.learning_rate,
                "lr_scale": inp.lr_scale, "seed": ctx.seed, "strategy_id": ctx.strategy_id,
                "code_version": ctx.code_version, "loss": self.plan.loss, "loop_teacher": self.plan.loop_teacher,
                "student_passes": cfg.student_passes, "teacher_passes": cfg.teacher_passes,
                "master_hash": master_hash, "served_hash": served_hash, "train_gpu_s": gpu_s, "train_tokens": tokens,
                "substeps": self.steps.names(), "metrics": phase["metrics"],
                "phases": [{k: v for k, v in p.items() if k != "metrics"} for p in phases], "rounds": rounds,
                "tasks": {"n_train": len(chosen["train"]), "n_heldout": len(chosen["heldout"]),
                          "n_student_samples": chosen["n_student_samples"]},
                "notes": self.notes})
        return TrainOutput(adapter_hash=best.sha, adapter_path=f"{adapter_rel(best.sha)}/peft",
                           distill_kind=DistillKind.self_, n_steps=sum(p["steps"] for p in phases),
                           final_loss=phase["loss_last"], master_hash=master_hash, served_hash=served_hash)


# =============================================================================== BUILD
#
# Call site (rsi/pipeline/build.py, `Build.__call__`):
#     if ctx.track == Track.b:
#         return trackb.build_trackb(self.rt, ctx, inp)

def build_groups(cfg: TrackBConfig) -> list[int]:
    """Pass counts whose replicas need the candidate: the student group always; the teacher
    group when EVAL compares there, or when ladder level 5 uses the adapter."""
    out = [cfg.student_passes]
    if cfg.eval.teacher_passes_check or cfg.teacher_weights == "adapter":
        out.append(cfg.teacher_passes)
    return out


def build_trackb(rt: Runtime, ctx: StageContext, inp: BuildInput, *, tb: TrackB | None = None) -> BuildOutput:
    """BUILD of a Track B generation: convert the adapter and write the serve manifest
    (`rsi.pipeline.build.prepare`, as Track A), then load the candidate and the parent's adapter
    into every replica group that needs them. No server is restarted."""
    from rsi.pipeline import build as _build
    from rsi.train.adapter_convert import UnsupportedAdapter

    tb = tb or TrackB.open(rt)
    try:
        man = _build.prepare(rt, ctx.gen, inp.adapter_hash, inp.adapter_path, inp.parent_ckpt, ctx.best_ancestor_ckpt)
    except (UnsupportedAdapter, FileNotFoundError) as e:
        raise StageFailure(f"cannot convert the adapter for serving: {e}") from e
    for passes in build_groups(tb.cfg):
        tb.group(passes).ensure_served([inp.parent_ckpt], adapter_hashes=[inp.adapter_hash])
    return BuildOutput(master_hash=man["master_hash"], served_hash=man["served_hash"],
                       served_path=rt.serve_path(inp.adapter_hash), quant_divergence=None)


# =============================================================================== TEACH: ladder level 5
#
# Call sites (rsi/pipeline/teach.py, `Teach.__call__`), for `ctx.track == Track.b`:
#     l5 = trackb.MorePasses(trackb.TrackB.open(rt), ctx); l5.prepare()          # next to rt.ensure_served
#     res = await solve(...)                                                     # unchanged, L1-L4
#     res = await l5.extend(res, task, verify_fn, seed=ctx.seed, budget_tokens=inp.b_max_tokens,
#                           feedback_fn=family_for(task).feedback)               # before _summary(res, ...)
#     await l5.aclose(); l5.raise_if_exceeded()                                  # next to the client's
#     results = trackb.loopcd_teach(rt, ctx, todo, results, b_max_tokens=inp.b_max_tokens)   # after `results = {...}`

@dataclass(frozen=True)
class PassStep:
    """One step of ladder level 5: up to `samples` answers from `client`, the verifier picks.
    `client` is a server client of a replica group, or an in-process `rsi.teacher.loopcd.LoopCDClient`."""

    name: str        # distinguishes the steps' seeds: "passes3", "loopcd"
    client: Any
    ckpt: str        # checkpoint id recorded in the attempts
    passes: int      # recorded as `InferenceConfig.loop_num_passes`
    samples: int = 1


# (step, task, *, config, seed, messages) -> Attempt
SampleFn = Callable[..., Awaitable[Attempt]]


async def _complete(step: PassStep, task: Task, *, config: InferenceConfig, seed: int,
                    messages: list[dict] | None) -> Attempt:
    return await step.client.complete(task_id=task.task_id, prompt=task.prompt, config=config, seed=seed,
                                      role=Role.teacher, level=MORE_PASSES_LEVEL, ckpt=step.ckpt, messages=messages)


def _no_attempt(task_id: str, reason: str) -> TeacherResult:
    return TeacherResult(task_id=task_id, solved=False, winner=None, attempts=(), verdicts=(), total_tokens=0,
                         wall_s=0.0, start_level=MORE_PASSES_LEVEL, final_level=MORE_PASSES_LEVEL,
                         stop_reason=reason)


def merge_results(first: TeacherResult | None, then: TeacherResult) -> TeacherResult:
    """The result of a ladder that ran `first` and continued with level 5 (`then`)."""
    if first is None:
        return dataclasses.replace(then, start_level=MORE_PASSES_LEVEL, final_level=MORE_PASSES_LEVEL)

    def links(res: TeacherResult) -> tuple:
        got = tuple(getattr(res, "revision_of", ()))
        return got + (None,) * (len(res.attempts) - len(got))

    changes: dict[str, Any] = dict(
        solved=first.solved or then.solved, winner=first.winner or then.winner,
        attempts=first.attempts + then.attempts, verdicts=first.verdicts + then.verdicts,
        total_tokens=first.total_tokens + then.total_tokens, wall_s=first.wall_s + then.wall_s,
        final_level=MORE_PASSES_LEVEL, stop_reason=then.stop_reason, n_errors=first.n_errors + then.n_errors)
    if any(f.name == "revision_of" for f in dataclasses.fields(first)):
        changes["revision_of"] = links(first) + links(then)
    return dataclasses.replace(first, **changes)


async def more_passes(steps: Sequence[PassStep], task: Task, verify_fn: ladder.VerifyFn, *, seed: int,
                      budget_tokens: int, reasoning_effort: float, max_tokens: int, max_parallel: int = 16,
                      sample: SampleFn | None = None, feedback_fn: ladder.FeedbackFn | None = None) -> TeacherResult:
    """Ladder level 5 on one task: the steps in order, stopping at the first verified answer.

    Each step is the ladder's own level 2 (`rsi.teacher.ladder.solve`: k samples in budget-sized
    waves, a cut-off answer fails unverified, the verifier picks) on the step's client, so the
    token bound and the verdict handling are the ladder's. The attempts are recorded at level 5
    with the step's pass count in their config; every step derives its own seeds from `seed`
    and its name. `budget_tokens` bounds the output tokens of all steps together. `sample`
    replaces the plain request (a task family's attempt).
    """
    if not steps:
        raise ValueError("ladder level 5 needs at least one step")
    if len({s.name for s in steps}) != len(steps):
        raise ValueError("the steps of ladder level 5 need distinct names (their seeds derive from them)")
    sample = sample or _complete
    merged: TeacherResult | None = None
    for step in steps:
        remaining = budget_tokens - (merged.total_tokens if merged is not None else 0)
        if remaining < 1:
            res = _no_attempt(task.task_id, "budget")
        else:
            async def attempt_fn(t: Task, *, config: InferenceConfig, seed: int, level: int,
                                 messages: list[dict] | None, _step: PassStep = step) -> Attempt:
                return await sample(_step, t, config=inference_at(config, _step.passes), seed=seed,
                                    messages=messages)

            policy = ladder.LadderPolicy(start_level=2, max_level=2, reasoning_effort=reasoning_effort,
                                         max_tokens=max_tokens, k_schedule=(step.samples,),
                                         max_parallel=max_parallel, min_call_tokens=MIN_CALL_TOKENS)
            res = await ladder.solve(step.client, task, verify_fn, ckpt=step.ckpt,
                                     seed=derive_seed(seed, "L5", step.name), policy=policy,
                                     budget_tokens=remaining, attempt_fn=attempt_fn, feedback_fn=feedback_fn)
        merged = merge_results(merged, res)
        if merged.solved or res.stop_reason == "budget":
            break
    return merged


class MorePasses:
    """Ladder level 5 of one TEACH execution on the replica groups (`track_b.teach.more_passes`).

    Requests go through `RecordingClient` (registry, resume, stage budget) and through the
    task's family when the runtime dispatches on families.
    """

    def __init__(self, tb: TrackB, ctx: StageContext, *, params: Mapping[str, Any] | None = None):
        self.tb, self.ctx = tb, ctx
        p = tb.rt.strategy(ctx).teacher.params if params is None else params
        std = tb.rt.standard
        self.reasoning_effort = float(p.get("reasoning_effort", std.reasoning_effort))
        self.max_tokens = int(p.get("max_tokens", std.max_tokens))
        self.max_parallel = int(p.get("max_parallel", 16))
        self.steps = [(s, tb.resolve(ctx, Role.teacher, MORE_PASSES_LEVEL, passes=s.passes)) for s in tb.cfg.steps()]
        self._clients: dict[int, RecordingClient] = {}
        self.serving: dict[str, dict] | None = None  # what `prepare` verified

    @property
    def enabled(self) -> bool:
        return bool(self.steps)

    def prepare(self) -> None:
        """Before the ladder runs (blocking): verify on the servers that the student group (levels
        1-4) and the group of every level-5 step serve their pass counts - `StageFailure` if not;
        the record is kept with this TEACH execution (`serving_record_path`) and every level-5
        attempt carries the verified count in its config - then make the teacher-pass replicas
        serve what level 5 asks them for."""
        self.serving = self.tb.verify_serving(self.tb.cfg.student_passes, *[ep.passes for _, ep in self.steps])
        record_serving(self.tb.rt, self.ctx, self.serving, "ladder (levels 1-4 at the student passes, level 5)")
        self.tb.serve(*[ep for _, ep in self.steps])

    def verified_passes(self, passes: int) -> int:
        rec = (self.serving or {}).get(str(passes))
        if rec is None or rec.get("verified_passes") != passes:
            raise StageFailure(f"ladder level 5 at {passes} passes before the replicas were verified (prepare())")
        return int(rec["verified_passes"])

    def _client(self, ep: Endpoint) -> RecordingClient:
        if ep.passes not in self._clients:
            self._clients[ep.passes] = RecordingClient(self.tb.group(ep.passes), self.ctx, self.tb.client(ep))
        return self._clients[ep.passes]

    async def _sample(self, step: PassStep, task: Task, *, config: InferenceConfig, seed: int,
                      messages: list[dict] | None) -> Attempt:
        family_attempt = getattr(_runtime, "family_attempt", None)
        if family_attempt is None:
            return await _complete(step, task, config=config, seed=seed, messages=messages)
        return await family_attempt(self.tb.rt, self.ctx, step.client, task, config=config, seed=seed,
                                    ckpt=step.ckpt, role=Role.teacher, level=MORE_PASSES_LEVEL, messages=messages)

    async def extend(self, res: TeacherResult, task: Task, verify_fn: ladder.VerifyFn, *, seed: int,
                     budget_tokens: int, feedback_fn: ladder.FeedbackFn | None = None) -> TeacherResult:
        """Continue an unsolved ladder result with level 5, within what is left of `budget_tokens`.
        A solved result, or one that stopped for lack of budget, is returned unchanged."""
        if not self.steps or res.solved or res.stop_reason == "budget":
            return res
        steps = [PassStep(f"passes{s.passes}", self._client(ep), ep.ckpt, self.verified_passes(s.passes), s.samples)
                 for s, ep in self.steps]
        more = await more_passes(steps, task, verify_fn, seed=seed, budget_tokens=budget_tokens - res.total_tokens,
                                 reasoning_effort=self.reasoning_effort, max_tokens=self.max_tokens,
                                 max_parallel=self.max_parallel, sample=self._sample, feedback_fn=feedback_fn)
        return merge_results(res, more)

    @property
    def exceeded(self) -> BaseException | None:
        """The budget refusal one of the level-5 clients met, if any (as `RecordingClient.exceeded`)."""
        return next((c.exceeded for c in self._clients.values() if c.exceeded is not None), None)

    def raise_if_exceeded(self) -> None:
        for c in self._clients.values():
            c.raise_if_exceeded()

    async def aclose(self) -> None:
        for c in self._clients.values():
            await c.aclose()


def loopcd_decode(cfg: TrackBConfig, *, max_new_tokens: int, use_adapter: bool):
    """`rsi.serve.loop_runner.DecodeConfig` of the configured LoopCD teacher."""
    from rsi.serve.loop_runner import DecodeConfig

    s = cfg.teach.loopcd
    return DecodeConfig(mode="loopcd", passes=cfg.loopcd_last, first_passes=s.first_passes, omega=s.omega,
                        adaptive=s.adaptive, plausibility=s.plausibility, temperature=s.temperature, top_k=s.top_k,
                        top_p=s.top_p, max_new_tokens=max_new_tokens, cache=s.cache, use_adapter=use_adapter)


def loopcd_teach(rt: Runtime, ctx: StageContext, tasks: Sequence[Task], results: Mapping[str, Mapping[str, Any]], *,
                 b_max_tokens: int, tb: TrackB | None = None, params: Mapping[str, Any] | None = None,
                 client_factory: Callable[[Any, Path | None], Any] | None = None) -> dict[str, dict]:
    """LoopCD as the last teacher step of a TEACH execution, on the tasks still unsolved.

    `results`: task id -> the stage's summary of the ladder on that task (`solved`, `winner`,
    `attempts`, `passed`, `total_tokens`, ...; other keys are kept). Returns the summaries with
    the LoopCD attempts added: `track_b.teach.loopcd.samples` per unsolved task, each capped so
    that the task stays within `b_max_tokens`; a task without `MIN_CALL_TOKENS` per sample left
    is skipped. With LoopCD disabled the summaries come back unchanged.

    Generation needs torch and the model in this process, so it is the sub-step
    `loopcd.generate` in the training image (`ctx.steps`; all tasks in one go, batched by the
    runner); verification and the records are done where the sandbox is, in the dev image.
    `client_factory(decode config, adapter directory or None)` replaces
    `rsi.teacher.loopcd.LoopCDClient.load`.
    """
    tb = tb or TrackB.open(rt)
    s = tb.cfg.teach.loopcd
    out = {tid: dict(r) for tid, r in results.items()}
    if not s.enabled:
        return out
    p = rt.strategy(ctx).teacher.params if params is None else params
    std = rt.standard
    effort, max_tokens = float(p.get("reasoning_effort", std.reasoning_effort)), int(p.get("max_tokens", std.max_tokens))
    ep = tb.resolve(ctx, Role.teacher, MORE_PASSES_LEVEL, passes=tb.cfg.loopcd_last)
    by_id = {t.task_id: t for t in tasks}
    jobs = []
    for t in tasks:
        r = out.get(t.task_id)
        if r is None or r["solved"]:
            continue
        cap = min(max_tokens, (b_max_tokens - int(r["total_tokens"])) // s.samples)
        if cap >= MIN_CALL_TOKENS:
            jobs += [{"task_id": t.task_id, "max_tokens": cap, "seed": derive_seed(ctx.seed, t.task_id, "loopcd", i)}
                     for i in range(s.samples)]
    if not jobs:
        return out

    def generate() -> dict:
        from rsi.teacher.loopcd import LoopCDClient

        decode = loopcd_decode(tb.cfg, max_new_tokens=max_tokens, use_adapter=ep.adapter_hash is not None)
        adapter = None if ep.adapter_hash is None else rt.adapter_dir(ep.adapter_hash) / "peft"
        ctx.budget.check(tokens=sum(j["max_tokens"] for j in jobs))

        async def main():
            if client_factory is not None:
                client = client_factory(decode, adapter)
            else:
                client = LoopCDClient.load(rt.config.base_model, decode, adapter=adapter,
                                           max_seq_len=s.max_seq_len, batch_rows=s.batch_rows)
            try:
                return await asyncio.gather(*[client.complete_full(
                    task_id=j["task_id"], prompt=by_id[j["task_id"]].prompt, seed=j["seed"], role=Role.teacher,
                    level=MORE_PASSES_LEVEL, ckpt=ep.ckpt,
                    config=InferenceConfig(reasoning_effort=effort, max_tokens=j["max_tokens"],
                                           loop_num_passes=tb.cfg.loopcd_last)) for j in jobs],
                    return_exceptions=True)
            finally:
                await client.aclose()

        # the training GPU for the whole generation, settled however it ends (rsi.orchestrator.budget)
        from rsi.orchestrator.budget import MeteredRun

        with MeteredRun(ctx.budget, ctx.work_dir, "loopcd") as job:
            got = asyncio.run(main())
            done = [g for g in got if not isinstance(g, BaseException)]
            job.tokens = sum(g.attempt.out_tokens for g in done)
            job.note(n_requests=len(got), n_failed=len(got) - len(done))
        errors = [f"{type(g).__name__}: {g}"[:300] for g in got if isinstance(g, BaseException)]
        if errors and not done:
            raise StageFailure(f"every LoopCD generation failed ({len(errors)}), e.g. {errors[0]}")
        return {"attempts": [{"attempt": g.attempt.model_dump(mode="json"), "reasoning": g.reasoning,
                              "finish_reason": g.finish_reason,
                              "omega_mean": (g.usage or {}).get("omega_mean")} for g in done],
                "n_errors": len(errors), "errors": errors[:5],
                "decode": {"first_passes": s.first_passes, "last_passes": tb.cfg.loopcd_last, "omega": s.omega,
                           "adaptive": s.adaptive, "plausibility": s.plausibility, "cache": s.cache,
                           "weights": "adapter" if ep.adapter_hash else "base"}}

    gen = ctx.steps.run("loopcd.generate", generate, container="train")
    ctx.steps.require("dev", "verifying the LoopCD answers")
    rows = [(Attempt.model_validate(a["attempt"]), a) for a in gen["attempts"]]

    async def verify_all() -> list[Verdict]:
        sem = asyncio.Semaphore(rt.verify_concurrency)
        verify_answer = getattr(_runtime, "verify_answer", None)

        async def one(att: Attempt) -> Verdict:
            if verify_answer is not None:
                return await verify_answer(rt, by_id[att.task_id], att, sem)
            return await rt.verify_attempt(by_id[att.task_id], att, sem)

        return await asyncio.gather(*[one(att) for att, _ in rows])

    verdicts = asyncio.run(verify_all())
    for (att, extra), verdict in zip(rows, verdicts):
        if not ctx.replay and (extra["reasoning"] or extra["finish_reason"]):
            rt.extras.append(ctx.gen, att.attempt_id, extra["reasoning"], extra["finish_reason"])
        rt.put_record(ctx, att)
        rt.put_verdict(ctx, verdict)
        r = out[att.task_id]
        r["attempts"] = [*r["attempts"], att.attempt_id]
        r["passed"] = [*r["passed"], verdict.passed]
        for key, value in (("levels", MORE_PASSES_LEVEL), ("revision_of", None)):
            if key in r:
                r[key] = [*r[key], value]
        r["total_tokens"] = int(r["total_tokens"]) + att.out_tokens
        r["final_level"] = MORE_PASSES_LEVEL
        if verdict.passed and not r["solved"]:
            r.update(solved=True, winner=att.attempt_id, stop_reason="solved")
        r.setdefault("loopcd", {**gen["decode"], "attempts": []})["attempts"].append(att.attempt_id)
    return out


# =============================================================================== EVAL and PROMOTE
#
# PLAN E5: Track B succeeds when accuracy at the student pass count improves and accuracy at the
# teacher pass count is non-inferior. The first half is the ordinary gate: EVAL on `Runtime.urls`
# (the student-pass replicas) and `rsi.eval.promote.decide`. The second half is a guard on the SAME
# gate tasks and seeds at the teacher pass count, judged by `decide`'s own checks (no threshold
# lives outside rsi.eval):
#   candidate vs parent        accuracy non-inferiority, `PromotionConfig.efficiency_acc_margin`
#   candidate vs base weights  only when the parent has an adapter: the anchor that keeps the margins
#                              of successive generations from adding up (as PLAN §4.9 condition 4 does
#                              at the student passes), `PromotionConfig.ancestor_margin`
#
# Call sites:
#   rsi/pipeline/evaluate.py, `Evaluate.__call__`, after `refs = {...}` (not wired for the isolated
#   eval box):
#       if ctx.track == Track.b:
#           report["track_b"] = trackb.eval_teacher_passes(rt, ctx, inp, tasks, cand_results_ref=refs["cand"])
#   rsi/orchestrator/promoter.py, `DecidePromoter.__call__`, after `d = decide(...)`:
#       if ctx.track == Track.b:
#           d = trackb.guard_promotion(self.artifacts, d, inp.cand_results_ref, config=cfg)
# `EvalOutput` / `PromoteInput` have no field for a second pair of results, so EVAL leaves a
# pointer file keyed by the candidate's result reference, which PROMOTE receives.

TEACHER_CHECK = "trackb.teacher_passes"
TEACHER_BASE_CHECK = "trackb.teacher_passes.base"
EVAL_CHUNK_TASKS = 200
EVAL_MAX_FAILED_FRACTION = 0.02


def teacher_eval_path(artifacts: Any, cand_results_ref: str) -> Path:
    """<data root>/artifacts/trackb_eval/<reference of the candidate's student-pass results>.json"""
    return Path(artifacts.root).parent / "trackb_eval" / f"{cand_results_ref}.json"


def _accuracy(results: Sequence[ItemResult]) -> dict[str, Any]:
    n = max(len(results), 1)
    return {"n": len(results), "accuracy": round(sum(r.correct for r in results) / n, 6),
            "failed": sum(r.failed for r in results), "truncated": sum(r.truncated for r in results)}


def eval_teacher_passes(rt: Runtime, ctx: StageContext, inp: EvalInput, tasks: Sequence[Task], *,
                        cand_results_ref: str, tb: TrackB | None = None) -> dict[str, Any]:
    """Candidate, parent and (when the parent has an adapter) the base weights on the gate tasks
    at the TEACHER pass count, interleaved on the teacher-pass replicas with the gate's
    inference seeds. The results go to the artifact store and a pointer to them to
    `teacher_eval_path`; the returned dict is that pointer (for the report). With
    `track_b.eval.teacher_passes_check: false` nothing is evaluated and the pointer says so.
    Finished (model, chunk) pairs are kept in the work directory.

    Before anything is evaluated at the teacher passes, both groups are verified on the servers
    (`TrackB.verify_serving`: the student group the gate ran on, the teacher group): the pointer
    carries the record as `serving` (`verified_passes` per count), PROMOTE's guard requires it, and
    a group that does not serve its count stops the stage. A rerun with nothing left to evaluate
    keeps the record of the run that evaluated."""
    from rsi.orchestrator.promoter import dump_results, load_results

    tb = tb or TrackB.open(rt)
    passes = tb.cfg.teacher_passes
    side: dict[str, Any] = {"gen": ctx.gen, "cand_results_ref": cand_results_ref, "passes": passes,
                            "student_passes": tb.cfg.student_passes, "required": tb.cfg.eval.teacher_passes_check}
    counts = (tb.cfg.student_passes, passes) if tb.cfg.eval.teacher_passes_check else (tb.cfg.student_passes,)
    serving_log = ctx.work_dir / "eval_teacher_passes" / "serving.json"

    def verify() -> dict[str, dict]:
        serving = tb.verify_serving(*counts)
        history = json.loads(serving_log.read_text(encoding="utf-8")) if serving_log.is_file() else []
        write_json_atomic(serving_log, [*history, serving])
        record_serving(rt, ctx, serving, "gate (student passes) and its check at the teacher passes")
        return serving

    def verified_before() -> dict[str, dict] | None:
        if not serving_log.is_file():
            return None
        last = json.loads(serving_log.read_text(encoding="utf-8"))[-1]
        return last if all(str(p) in last for p in counts) else None

    if not tb.cfg.eval.teacher_passes_check:
        side["serving"] = verified_before() or verify()
    else:
        group = tb.group(passes)
        models = [("cand", inp.ckpt_id), ("parent", inp.parent_ckpt)]
        if rt.lineage.checkpoint(inp.parent_ckpt).adapter_hash is not None:
            try:
                models.append(("base", tb.base_ckpt(inp.parent_ckpt)))
            except StageFailure:  # a lineage without a base checkpoint: no anchor to compare with
                side["base"] = "the lineage has no checkpoint without an adapter"
        config, seeds = inference_at(inp.inference, passes), list(inp.inference_seeds)
        chunks = [list(tasks[i:i + EVAL_CHUNK_TASKS]) for i in range(0, len(tasks), EVAL_CHUNK_TASKS)]
        cache = ctx.work_dir / "eval_teacher_passes"
        cache.mkdir(parents=True, exist_ok=True)

        def path(label: str, k: int) -> Path:
            return cache / f"{label}-p{passes}-{k:05d}.jsonl"

        async def main() -> dict[str, list[ItemResult]]:
            clients = {label: RecordingClient(group, ctx, group.client_factory(group.model_name(ckpt)), store=False)
                       for label, ckpt in models}
            out: dict[str, list[ItemResult]] = {label: [] for label, _ in models}

            async def one(label: str, ckpt: str, k: int, chunk: list[Task]) -> list[ItemResult]:
                if path(label, k).is_file():
                    return load_results(path(label, k).read_bytes())
                res = await evaluate(clients[label], chunk, config, seeds, ckpt, concurrency=group.max_concurrency)
                clients[label].raise_if_exceeded()
                n_failed = sum(r.failed for r in res)
                if n_failed > EVAL_MAX_FAILED_FRACTION * len(res):
                    raise StageFailure(
                        f"{n_failed} of {len(res)} gate requests at {passes} passes for {label} "
                        f"({group.model_name(ckpt)!r}) failed, e.g. {next(r.error for r in res if r.failed)!r}; "
                        "rerun to continue from this chunk")
                tmp = path(label, k).with_name(path(label, k).name + ".tmp")
                tmp.write_bytes(dump_results(res))
                os.replace(tmp, path(label, k))
                return res

            try:
                for k, chunk in enumerate(chunks):
                    got = await asyncio.gather(*[one(label, ckpt, k, chunk) for label, ckpt in models])
                    for (label, _), res in zip(models, got):
                        out[label] += res
            finally:
                for c in clients.values():
                    await c.aclose()
            return out

        if any(not path(label, k).is_file() for label, _ in models for k in range(len(chunks))):
            side["serving"] = verify()
            group.ensure_served([ckpt for _, ckpt in models])  # a finished evaluation needs no server
        else:
            side["serving"] = verified_before() or verify()
        results = asyncio.run(main())
        side["models"] = {label: {"ckpt": ckpt, "model": group.model_name(ckpt),
                                  "results_ref": rt.put_blob(ctx, f"results-{label}-p{passes}.jsonl",
                                                             dump_results(results[label])),
                                  **_accuracy(results[label])} for label, ckpt in models}
    if not ctx.replay:
        write_json_atomic(teacher_eval_path(rt.artifacts, cand_results_ref), side)
    return side


def _fmt(c: Check) -> str:
    b = "n/a" if c.bound is None else f"{c.bound:+.4f}"
    e = "n/a" if c.estimate is None else f"{c.estimate:+.4f}"
    return f"{c.name}: estimate {e}, bound {b}, need {c.rule.replace('threshold', f'{c.threshold:+.4f}')}"


def teacher_pass_check(cand: list[ItemResult], parent: list[ItemResult], *, passes: int,
                       config: PromotionConfig = DEFAULT_CONFIG) -> Check:
    """Non-inferiority of the candidate at the teacher pass count: `decide`'s paired macro-accuracy
    bound against `config.efficiency_acc_margin`."""
    c = decide(cand, parent, config=config).check("efficiency.accuracy")
    return dataclasses.replace(c, name=TEACHER_CHECK, note=f"accuracy at {passes} passes, candidate vs parent")


def teacher_base_check(cand: list[ItemResult], base: list[ItemResult], *, passes: int,
                       config: PromotionConfig = DEFAULT_CONFIG) -> Check:
    """The anchor: the candidate against the base weights at the teacher pass count, `decide`'s
    ancestor check (`config.ancestor_margin`)."""
    c = decide(cand, base, config=config).check("ancestor")
    return dataclasses.replace(c, name=TEACHER_BASE_CHECK,
                               note=f"accuracy at {passes} passes, candidate vs the base weights")


def with_guard(decision: Decision, check: Check) -> Decision:
    """`decision` with one more guard: promotion also needs `check` to pass."""
    promote = decision.promote and check.passed
    reasons = [r for r in decision.reasons if r not in ("PROMOTE", "REJECT")]
    if not check.passed:
        reasons.append("guard failed: " + _fmt(check) + (f" ({check.note})" if check.note else ""))
    reasons.append("PROMOTE" if promote else "REJECT")
    return dataclasses.replace(decision, promote=promote, checks=decision.checks + (check,), reasons=tuple(reasons))


def decide_trackb(cand: list[ItemResult], parent: list[ItemResult], teacher_cand: list[ItemResult],
                  teacher_parent: list[ItemResult], *, teacher_passes: int,
                  teacher_base: list[ItemResult] | None = None, best_ancestor: list[ItemResult] | None = None,
                  public_bench: PublicBenchBound | None = None,
                  config: PromotionConfig = DEFAULT_CONFIG) -> Decision:
    """The Track B promotion decision from its result sets: `rsi.eval.promote.decide` on the
    student-pass results (`cand`, `parent`), guarded by `teacher_pass_check` on the teacher-pass
    ones and, with `teacher_base` (the base weights at the teacher passes; None when the parent
    is the base), by `teacher_base_check`."""
    d = decide(cand, parent, best_ancestor=best_ancestor, public_bench=public_bench, config=config)
    d = with_guard(d, teacher_pass_check(teacher_cand, teacher_parent, passes=teacher_passes, config=config))
    if teacher_base is not None:
        d = with_guard(d, teacher_base_check(teacher_cand, teacher_base, passes=teacher_passes, config=config))
    return d


def guard_promotion(artifacts: Any, decision: Decision, cand_results_ref: str, *,
                    config: PromotionConfig | None = None) -> Decision:
    """PROMOTE of Track B: add the teacher-pass guard to a decision taken on the student-pass
    results, from what `eval_teacher_passes` left for this candidate. Fails closed: without
    that pointer, or without its results, the guard does not pass."""
    from rsi.orchestrator.promoter import load_results

    config = config or decision.config
    path = teacher_eval_path(artifacts, cand_results_ref)

    def fixed(passed: bool, note: str) -> Check:
        return Check(TEACHER_CHECK, passed, None, None, config.efficiency_acc_margin, "bound > threshold", note)

    if not path.is_file():
        return with_guard(decision, fixed(False, "EVAL left no teacher-pass results for this candidate"))
    side = json.loads(path.read_text(encoding="utf-8"))
    if not side.get("required", True):
        return with_guard(decision, fixed(True, "disabled: track_b.eval.teacher_passes_check is false"))
    try:
        res = {label: load_results(artifacts.get_bytes(m["results_ref"])) for label, m in side["models"].items()}
        cand, parent = res["cand"], res["parent"]
    except KeyError as e:
        return with_guard(decision, fixed(False, f"the teacher-pass results are incomplete ({e})"))
    passes = int(side["passes"])
    unverified = [p for p in (int(side.get("student_passes", 1)), passes)
                  if ((side.get("serving") or {}).get(str(p)) or {}).get("verified_passes") != p]
    if unverified:
        return with_guard(decision, fixed(False, f"the replicas were not verified to serve {unverified} pass(es) when "
                                                 "EVAL evaluated (no `serving` record with verified_passes)"))
    decision = with_guard(decision, teacher_pass_check(cand, parent, passes=passes, config=config))
    if "base" in res:
        decision = with_guard(decision, teacher_base_check(cand, res["base"], passes=passes, config=config))
    return decision


# =============================================================================== CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.pipeline.trackb", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("check", help="validate a Track B configuration and print what it says")
    sp.add_argument("config")
    a = ap.parse_args(argv)
    try:
        setup = load_trackb_config(a.config)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    tb = setup.track_b
    print(json.dumps({
        "base_model": setup.run.base_model, "student_passes": tb.student_passes, "teacher_passes": tb.teacher_passes,
        "replica_groups": {str(g.passes): list(g.urls) for g in tb.replica_groups},
        "serving_groups": {str(p): list(u) for p, u in serving_groups(setup.run, tb).items()},
        "teacher_weights": tb.teacher_weights, "more_passes": [s.model_dump() for s in tb.steps()],
        "loopcd": tb.teach.loopcd.enabled, "train": tb.train.model_dump(mode="json"),
        "standard": setup.run.inference.standard.model_dump(mode="json")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
