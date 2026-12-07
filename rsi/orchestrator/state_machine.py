"""Runs one generation through ANALYZE .. META (docs/PLAN.md §5).

Every stage execution is keyed by an input hash over

    (generation, state, refs of the upstream outputs it depends on, the stage
     input, strategy id, parent checkpoint id, code version, result-config hash)

and completed executions are recorded with `Registry.mark_done`; the output
ref is the digest of a small JSON envelope in the artifact store that holds the
stage input, output and usage. Rerunning the same generation therefore skips
every completed execution (its output is read back from the envelope) and
calls an interrupted one again from its start. The parent checkpoint, strategy
and code version are pinned in a manifest when the generation first starts, so
that a resume after PROMOTE changed the lineage still computes the same hashes.

A stage may need more than one container (`rsi.orchestrator.stages`, module docstring).
When it raises `NeedsContainer` the execution is not marked done: what its processes spent
so far is kept in `<work dir>/handoff.json`, `<generation dir>/handoff.json` says which
container is wanted, and `GenerationRunner.run` ends by raising `ContainerHandoff`, a
`SystemExit` with status `EXIT_NEEDS_CONTAINER`. The same command in the other container
skips the completed executions, calls the stage again with the same work directory (its
completed sub-steps are on disk there) and goes on from that point.

The candidate `Checkpoint` is registered when TRAIN completes if the trainer reports the
hashes of the served model (`TrainOutput.master_hash` / `served_hash`), else after BUILD.
Its `train_budget_gpu_s` is what the budget ledger holds for the generation's TRAIN
executions: every accepted charge of every process that worked on them.

Rules of §5 implemented here (constants below, deliberately not configurable
by a strategy): PROPOSE retry with the fallback difficulty when the valid rate
is under 20%; SELECT looping back to PROPOSE at most twice; TRAIN retry with a
halved learning rate after `TrainDiverged`. A candidate whose weights BUILD made and
verified becomes the training tip of the track at once (`Lineage.inherit`): the next
generation trains from it whatever EVAL and PROMOTE say, and PROMOTE's verdict (improvement
confirmed or not, or insufficient evidence) is a record of its own. Nothing stops a lineage
or forces META because generations were not confirmed better (owner's policy, review of
2026-12-07); a generation without a candidate (too few experiences, diverged training)
leaves the tip where it was.
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from rsi.orchestrator.budget import BudgetExceeded, BudgetLedger, GenerationBudget, Usage
from rsi.orchestrator.config import RunConfig, StrategySpec, StrategyStore
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import (
    CONTAINERS, IO_TYPES, STATE_ORDER, AnalyzeInput, BuildInput, EvalInput, MetaInput, NeedsContainer,
    PromoteInput, ProposeInput, SelectInput, StageContext, StageFailure, Stages, State, StudentInput,
    TeachInput, TrainDiverged, TrainInput, TrainOutput, VerifyInput,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Checkpoint, Track, content_hash, derive_seed

MIN_VALID_RATE = 0.20  # PROPOSE: below this, retry once with the fallback difficulty
MAX_PROPOSE_LOOPS = 2  # SELECT: loops back to PROPOSE at most this many times
DIVERGENCE_LR_FACTOR = 0.5  # TRAIN: learning-rate factor of the single retry
# Process exit status that asks for the same command in the other container (EX_TEMPFAIL of
# sysexits.h: "try again"). Not one of the command line's own 0 / 1 / 2.
EXIT_NEEDS_CONTAINER = 75


class GenStatus(str, Enum):
    promoted = "promoted"  # the gate confirmed an improvement (the candidate is the tip either way)
    rejected = "rejected"  # the gate did not confirm one; the lineage goes on from the candidate all the same
    paused = "paused"  # stopped at --until
    stopped = "stopped"  # a former rule (consecutive rejections); no longer produced, kept to read old runs
    insufficient_experiences = "insufficient_experiences"
    train_diverged = "train_diverged"
    budget_exceeded = "budget_exceeded"
    failed = "failed"  # a stage raised StageFailure
    needs_container = "needs_container"  # a stage continues in the other container (`ContainerHandoff`)


OK_STATUSES = (GenStatus.promoted, GenStatus.rejected, GenStatus.paused)


class DriftError(Exception):
    """The code or configuration changed since this generation was started."""


class BusyError(Exception):
    """Another process is running this generation."""


class GenManifest(BaseModel):
    """What a generation was started with; fixed for all its runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    gen: int
    track: Track
    parent_ckpt: str
    best_ancestor_ckpt: str
    strategy_id: str
    strategy_source: str  # "config" or "meta:gen<N>"
    result_config_hash: str
    code_version: str
    rejections_before: int
    # hash of the strategy sections the stages up to SELECT read (`pretrain_key`): their input hashes use it
    # instead of the whole strategy, so two runs whose strategies differ only in TRAIN / stop / META settings
    # compute the same ANALYZE..SELECT and can share them (rsi.orchestrator.fork). None: a manifest written
    # before it existed, whose stages keep the whole strategy in their input hashes.
    pretrain_key: str | None = None


@dataclass(frozen=True)
class Execution:
    label: str  # e.g. "PROPOSE[round=0,relaxed]"
    state: State
    input_hash: str
    output_ref: str
    status: str  # "ok" or "diverged"
    ran: bool  # False: skipped because it was already done


@dataclass(frozen=True)
class GenerationResult:
    gen: int
    status: GenStatus
    detail: str
    parent_ckpt: str
    candidate_ckpt: str | None
    current_ckpt: str | None
    executions: tuple[Execution, ...]

    @property
    def outputs(self) -> dict[str, str]:
        """label -> output ref of every execution, in order."""
        return {e.label: e.output_ref for e in self.executions}


class ContainerHandoff(SystemExit):
    """`GenerationRunner.run` stopped because a stage needs the other container.

    It is a `SystemExit` with status `EXIT_NEEDS_CONTAINER`, so a process that does not
    catch it ends with that exit status whatever its entry point is; the host driver then
    runs the same command in `container`. Nothing is lost and nothing is marked done.
    `result` is the `GenerationResult` (status `needs_container`) for callers that catch it.
    """

    def __init__(self, result: GenerationResult, state: State, label: str, container: str):
        super().__init__(EXIT_NEEDS_CONTAINER)
        self.result, self.state, self.label, self.container = result, state, label, container

    def __str__(self) -> str:
        return f"generation {self.result.gen}: {self.result.detail}"


class _Halt(Exception):
    def __init__(self, status: GenStatus, detail: str):
        self.status, self.detail = status, detail


class _Handoff(Exception):
    def __init__(self, state: State, label: str, container: str, detail: str):
        self.state, self.label, self.container, self.detail = state, label, container, detail


@dataclass
class _Step:
    ref: str
    status: str
    out: BaseModel | None
    usage: Usage


@dataclass
class _Run:
    manifest: GenManifest
    strategy: StrategySpec
    budget: GenerationBudget
    until: State | None
    executions: list[Execution] = field(default_factory=list)
    candidate: str | None = None


def code_version(repo: Path | None = None) -> str:
    """$RSI_CODE_VERSION, else the git commit of the checkout this package lives in, else "unknown".

    The commit does not reflect uncommitted edits; set RSI_CODE_VERSION to be exact.
    """
    env = os.environ.get("RSI_CODE_VERSION")
    if env:
        return env
    git = (repo or Path(__file__).resolve().parents[2]) / ".git"
    try:
        if git.is_file():  # worktree: "gitdir: <path>"
            git = Path(git.read_text().split(":", 1)[1].strip())
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(None, 1)[1]
        common = git / (git / "commondir").read_text().strip() if (git / "commondir").exists() else git
        for base in (git, common):
            if (base / ref).is_file():
                return (base / ref).read_text().strip()
        for line in (common / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except (OSError, IndexError):
        pass
    return "unknown"


def gen_dir(root: Path, gen: int) -> Path:
    """Orchestrator files of one generation: manifest.json, run_log.jsonl, budget.jsonl."""
    return Path(root) / "orchestrator" / f"gen_{gen:04d}"


def read_manifest(root: Path, gen: int) -> GenManifest | None:
    p = gen_dir(root, gen) / "manifest.json"
    return GenManifest.model_validate_json(p.read_text(encoding="utf-8")) if p.is_file() else None


def read_envelope(artifacts: ArtifactStore, ref: str) -> dict:
    return json.loads(artifacts.get_bytes(ref))


def read_handoff(root: Path, gen: int) -> dict | None:
    """The last hand-over of a generation: state, label, input_hash, container (the one that is
    wanted), from. It is removed when that execution completes; None if there is none."""
    p = gen_dir(root, gen) / "handoff.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pending_container(registry: Registry, gen: int) -> str | None:
    """The container a stage of this generation is waiting for, or None."""
    h = read_handoff(registry.root, gen)
    if h is None or registry.is_done(gen, h["state"], h["input_hash"]):
        return None
    return h["container"]


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


PRETRAIN_STATES = ("ANALYZE", "PROPOSE", "STUDENT", "TEACH", "VERIFY", "SELECT")
PRETRAIN_SECTIONS = ("curriculum", "student", "teacher", "select")  # what those stages read of a strategy


def pretrain_key(strategy: StrategySpec) -> str:
    """Hash of the strategy sections the stages up to SELECT read (`PRETRAIN_SECTIONS`)."""
    d = strategy.model_dump(mode="json")
    return content_hash({"v": 1, **{k: d.get(k) for k in PRETRAIN_SECTIONS}})


def compute_input_hash(manifest: GenManifest, state: State, upstream: dict[str, str], inp: BaseModel) -> str:
    strategy: dict[str, str] = {"strategy": manifest.strategy_id}
    if manifest.pretrain_key is not None and state.value in PRETRAIN_STATES:
        strategy = {"strategy_pretrain": manifest.pretrain_key}
    return content_hash({
        "v": 1, "gen": manifest.gen, "state": state.value, "upstream": upstream,
        "input": inp.model_dump(mode="json"), **strategy, "parent": manifest.parent_ckpt,
        "code": manifest.code_version, "config": manifest.result_config_hash,
    })


class RunLog:
    """Human-readable JSONL: one line per transition."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event,
               **{k: v for k, v in fields.items() if v is not None}}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


class GenerationRunner:
    def __init__(self, *, config: RunConfig, strategy: StrategySpec, stages: Stages, registry: Registry,
                 artifacts: ArtifactStore, version: str | None = None, container: str | None = None):
        """`container`: where this process runs ("dev" or "train"; default $RSI_CONTAINER).
        None means it is not bound to one: stages then do all of their work here."""
        self.config, self.default_strategy, self.stages = config, strategy, stages
        self.registry, self.artifacts = registry, artifacts
        self.root = registry.root
        self.lineage = Lineage(registry)
        self.strategies = StrategyStore(self.root)
        self.version = version or code_version()
        self.container = container or os.environ.get("RSI_CONTAINER") or None
        if self.container is not None and self.container not in CONTAINERS:
            raise ValueError(f"unknown container {self.container!r} (RSI_CONTAINER); expected one of {CONTAINERS}")

    # ------------------------------------------------------------------ public

    def bootstrap_base(self) -> str:
        """Make the base model the current checkpoint of the track if the lineage is empty."""
        track = self.config.track
        cur = self.lineage.current(track)
        if cur is not None:
            return cur
        h = content_hash(["base", track.value, self.config.base_model])
        ck = Checkpoint(ckpt_id=f"base-{h}", parent_id=None, track=track, adapter_hash=None, master_hash=h,
                        served_hash=h, strategy_id="base", train_budget_gpu_s=0.0, distill_kind="self")
        self.lineage.bootstrap(ck, reason=f"base model {self.config.base_model}")
        return ck.ckpt_id

    def run(self, gen: int, until: State | None = None, allow_drift: bool = False) -> GenerationResult:
        """Run generation `gen`, or continue it. Completed stage executions are never repeated.

        Raises `ContainerHandoff` (a `SystemExit`) when a stage has to continue in the other container.
        """
        gdir = gen_dir(self.root, gen)
        gdir.mkdir(parents=True, exist_ok=True)
        lock = os.open(gdir / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise BusyError(f"generation {gen} is being run by another process") from e
            self.log = RunLog(gdir / "run_log.jsonl")
            manifest = self._manifest(gen, allow_drift)
            run = _Run(manifest, self.strategies.get(manifest.strategy_id),
                       GenerationBudget(self.config.budgets.generation,
                                        {s.value: a for s, a in self.config.budgets.stages.items()},
                                        BudgetLedger(gdir / "budget.jsonl")), until)
            self.log.write("generation_start", gen=gen, parent=manifest.parent_ckpt, strategy=manifest.strategy_id,
                           code=manifest.code_version, until=until.value if until else None)
            t0 = time.monotonic()
            handoff = None
            try:
                status, detail = self._flow(run)
            except _Halt as h:
                status, detail = h.status, h.detail
            except _Handoff as h:
                handoff = h
                status = GenStatus.needs_container
                detail = (f"{h.label} continues in the {h.container} container" + (f" ({h.detail})" if h.detail else "")
                          + "; run the same command there")
            result = GenerationResult(gen, status, detail, manifest.parent_ckpt, run.candidate,
                                      self.lineage.current(manifest.track), tuple(run.executions))
            self.log.write("generation_end", gen=gen, status=status.value, detail=detail,
                           candidate=run.candidate, current=result.current_ckpt,
                           duration_s=round(time.monotonic() - t0, 3))
            if handoff is not None:
                print(f"rsi: generation {gen}: {detail} (exit status {EXIT_NEEDS_CONTAINER})", file=sys.stderr)
                raise ContainerHandoff(result, handoff.state, handoff.label, handoff.container)
            return result
        finally:
            os.close(lock)

    # ---------------------------------------------------------------- manifest

    def _next_strategy(self, gen: int) -> tuple[str, str]:
        """Strategy for `gen`: the output of the latest earlier META, else the configured one."""
        for g in range(gen - 1, -1, -1):
            m = read_manifest(self.root, g)
            if m is None:
                continue
            metas = [ref for state, _, ref in self.registry.done_states(g) if state == State.META.value]
            if metas:
                return read_envelope(self.artifacts, metas[-1])["output"]["next_strategy_id"], f"meta:gen{g}"
            return m.strategy_id, m.strategy_source
        return self.strategies.put(self.default_strategy), "config"

    def start(self, gen: int, allow_drift: bool = False) -> GenManifest:
        """The manifest of generation `gen`, written now when the generation was never started (what
        `run` does first; `rsi fork` needs it before any stage runs)."""
        gen_dir(self.root, gen).mkdir(parents=True, exist_ok=True)
        return self._manifest(gen, allow_drift)

    def _manifest(self, gen: int, allow_drift: bool) -> GenManifest:
        cfg_hash = self.config.result_hash()
        m = read_manifest(self.root, gen)
        if m is None:
            track = self.config.track
            parent = self.lineage.current(track)
            if parent is None:
                raise RuntimeError(f"track {track.value} has no checkpoint to train from; bootstrap a base first")
            sid, source = self._next_strategy(gen)
            m = GenManifest(gen=gen, track=track, parent_ckpt=parent,
                            best_ancestor_ckpt=self.lineage.best_ancestor(parent), strategy_id=sid,
                            strategy_source=source, result_config_hash=cfg_hash, code_version=self.version,
                            rejections_before=self.lineage.consecutive_rejections(track, before_gen=gen),
                            pretrain_key=pretrain_key(self.strategies.get(sid)))
            path = gen_dir(self.root, gen) / "manifest.json"
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(m.model_dump_json(indent=1))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            return m
        drift = []
        if m.code_version != self.version:
            drift.append(f"code version {m.code_version} -> {self.version}")
        if m.result_config_hash != cfg_hash or m.track != self.config.track:
            drift.append("track / base model / inference / gate / promotion settings changed")
        if m.strategy_source == "config" and m.strategy_id != self.default_strategy.strategy_id:
            drift.append("strategy file changed")
        if drift:
            msg = f"generation {gen} was started with different inputs: " + "; ".join(drift)
            if not allow_drift:
                raise DriftError(msg + ". Revert the change, or pass --allow-drift to continue with the "
                                 "completed stages kept as they are (their hashes stay pinned to the manifest).")
            self.log.write("drift_accepted", gen=gen, detail=msg)
        return m

    # -------------------------------------------------------------------- flow

    def _flow(self, run: _Run) -> tuple[GenStatus, str]:
        m, st, gen = run.manifest, run.strategy, run.manifest.gen
        std = self.config.inference.standard.to_inference_config()

        a = self._step(run, State.ANALYZE, "", AnalyzeInput(prev_gen=gen - 1 if gen > 0 else None), {})
        up_loop = {"ANALYZE": a.ref}
        task_refs: list[str] = []
        cand_refs: list[str] = []
        for rnd in range(MAX_PROPOSE_LOOPS + 1):
            def propose(relaxed: bool, extra: dict[str, str]) -> _Step:
                c = st.curriculum
                inp = ProposeInput(profile_ref=a.out.profile_ref, n_tasks=c.n_tasks, relaxed=relaxed, round=rnd,
                                   difficulty=c.fallback_difficulty if relaxed else c.difficulty,
                                   prior_task_set_refs=tuple(task_refs))
                return self._step(run, State.PROPOSE, f"round={rnd}" + (",relaxed" if relaxed else ""), inp,
                                  {**up_loop, **extra}, pause=False)

            p = propose(False, {})
            if p.out.valid_rate < MIN_VALID_RATE:
                self.log.write("retry", gen=gen, state="PROPOSE", round=rnd,
                               detail=f"valid rate {p.out.valid_rate:.3f} < {MIN_VALID_RATE}; "
                                      "retrying once with the fallback difficulty")
                p = propose(True, {"PROPOSE.low_valid": p.ref})
                if p.out.valid_rate < MIN_VALID_RATE:
                    self.log.write("warning", gen=gen, state="PROPOSE", round=rnd,
                                   detail=f"valid rate still {p.out.valid_rate:.3f} after the retry; continuing")
            self._pause(run, State.PROPOSE)
            task_refs.append(p.out.task_set_ref)
            s = self._step(run, State.STUDENT, f"round={rnd}", StudentInput(
                task_set_ref=p.out.task_set_ref, n_attempts=st.student.n_attempts, inference=std),
                {"PROPOSE": p.ref})
            t = self._step(run, State.TEACH, f"round={rnd}", TeachInput(
                task_set_ref=p.out.task_set_ref, student_attempt_set_ref=s.out.attempt_set_ref,
                b_max_tokens=st.teacher.b_max_tokens), {"PROPOSE": p.ref, "STUDENT": s.ref})
            v = self._step(run, State.VERIFY, f"round={rnd}", VerifyInput(
                task_set_ref=p.out.task_set_ref, student_attempt_set_ref=s.out.attempt_set_ref,
                teacher_attempt_set_ref=t.out.attempt_set_ref), {"STUDENT": s.ref, "TEACH": t.ref})
            cand_refs.append(v.out.experience_candidates_ref)
            up_loop[f"VERIFY.{rnd}"] = v.ref
            sel = self._step(run, State.SELECT, f"round={rnd}", SelectInput(
                candidate_refs=tuple(cand_refs), min_experiences=st.select.min_experiences),
                {k: r for k, r in up_loop.items() if k.startswith("VERIFY.")}, pause=False)
            enough = sel.out.n_selected >= st.select.min_experiences
            detail = f"{sel.out.n_selected} experiences selected, {st.select.min_experiences} required"
            if not enough and rnd == MAX_PROPOSE_LOOPS:  # the last round came up short: the generation is over,
                raise _Halt(GenStatus.insufficient_experiences,  # also under --until SELECT
                            f"{detail} after {MAX_PROPOSE_LOOPS} loops back to PROPOSE; no candidate was trained")
            # `--until SELECT` stops after the SELECT this invocation ran, or at the one that selected enough;
            # a short SELECT that an earlier invocation already completed goes on to the next round
            if enough or run.executions[-1].ran:
                self._pause(run, State.SELECT)
            if enough:
                break
            self.log.write("loop", gen=gen, state="SELECT", to="PROPOSE", round=rnd + 1, detail=detail)
            up_loop[f"SELECT.{rnd}"] = sel.ref

        def train(scale: float, extra: dict[str, str]) -> _Step:
            inp = TrainInput(selected_set_ref=sel.out.selected_set_ref, parent_ckpt=m.parent_ckpt,
                             learning_rate=st.train.learning_rate * scale, lr_scale=scale)
            return self._step(run, State.TRAIN, f"lr_scale={scale:g}", inp, {"SELECT": sel.ref, **extra},
                              pause=False)

        tr = train(1.0, {})
        if tr.status == "diverged":
            self.log.write("retry", gen=gen, state="TRAIN",
                           detail=f"diverged; retrying once with the learning rate x{DIVERGENCE_LR_FACTOR}")
            tr = train(DIVERGENCE_LR_FACTOR, {"TRAIN.diverged": tr.ref})
            if tr.status == "diverged":
                raise _Halt(GenStatus.train_diverged, "training diverged again with the halved learning rate; "
                            "no candidate was built")
        ckpt = None
        if tr.out.master_hash is not None and tr.out.served_hash is not None:
            ckpt = self._register_candidate(run, tr.out, tr.out.master_hash, tr.out.served_hash, "trained")
        self._pause(run, State.TRAIN)

        b = self._step(run, State.BUILD, "", BuildInput(
            parent_ckpt=m.parent_ckpt, adapter_hash=tr.out.adapter_hash, adapter_path=tr.out.adapter_path),
            {"TRAIN": tr.ref}, pause=False)
        if ckpt is None:
            ckpt = self._register_candidate(run, tr.out, b.out.master_hash, b.out.served_hash, "built")
        elif (b.out.master_hash, b.out.served_hash) != (ckpt.master_hash, ckpt.served_hash):
            raise _Halt(GenStatus.failed, f"BUILD produced master {b.out.master_hash} / served {b.out.served_hash}, "
                        f"but candidate {ckpt.ckpt_id} was registered after TRAIN with master {ckpt.master_hash} / "
                        f"served {ckpt.served_hash}; the adapter changed between TRAIN and BUILD")
        # BUILD made the weights and checked them (hashes, served by every replica): the lineage trains on
        # from them, whatever the evaluation finds. Idempotent, so a resume inherits once.
        self.lineage.inherit(ckpt.ckpt_id, gen, f"built in generation {gen} from {m.parent_ckpt}")
        self.log.write("inherited", gen=gen, ckpt=ckpt.ckpt_id, parent=m.parent_ckpt)
        self._pause(run, State.BUILD)

        anc = None if m.best_ancestor_ckpt == m.parent_ckpt else m.best_ancestor_ckpt
        n_seeds = self.config.gate.seeds_per_item
        e = self._step(run, State.EVAL, "", EvalInput(
            ckpt_id=ckpt.ckpt_id, served_hash=b.out.served_hash, served_path=b.out.served_path,
            parent_ckpt=m.parent_ckpt, best_ancestor_ckpt=anc,
            gate_seed=derive_seed(gen, "EVAL", "gate", b.out.served_hash),
            inference_seeds=tuple(derive_seed(gen, "EVAL", "infer", i) for i in range(n_seeds)),
            items_per_domain=self.config.gate.items_per_domain, inference=std), {"BUILD": b.ref})

        pr = self._step(run, State.PROMOTE, "", PromoteInput(
            ckpt_id=ckpt.ckpt_id, parent_ckpt=m.parent_ckpt, cand_results_ref=e.out.cand_results_ref,
            parent_results_ref=e.out.parent_results_ref, ancestor_results_ref=e.out.ancestor_results_ref,
            public_bench_ref=e.out.public_bench_ref, promotion_config=self.config.promotion.config),
            {"EVAL": e.ref}, pause=False)
        reason = "; ".join(pr.out.reasons) or ("promoted" if pr.out.promote else "rejected")
        # The verdict only: applied after the stage is marked done and again on every resume; both calls are
        # idempotent, so a crash between the marker and the lineage event cannot lose or flip it. The tip is
        # the candidate either way (inherited after BUILD).
        if pr.out.promote:
            self.lineage.promote(ckpt.ckpt_id, gen, reason, branch=pr.out.branch)
        else:
            self.lineage.reject(ckpt.ckpt_id, gen, reason, branch=pr.out.branch)
        unconfirmed = self.lineage.consecutive_rejections(m.track, before_gen=gen + 1)
        self.log.write("promoted" if pr.out.promote else "rejected", gen=gen, ckpt=ckpt.ckpt_id,
                       current=self.lineage.current(m.track), generations_unconfirmed=unconfirmed, detail=reason)
        self._pause(run, State.PROMOTE)
        outcome = GenStatus.promoted if pr.out.promote else GenStatus.rejected

        mo = self._step(run, State.META, "", MetaInput(
            current_strategy_id=m.strategy_id, promoted=pr.out.promote, consecutive_rejections=unconfirmed,
            forced=False), {"PROMOTE": pr.ref}, pause=False)
        if not self.strategies.has(mo.out.next_strategy_id):
            raise RuntimeError(f"META returned strategy {mo.out.next_strategy_id!r} that is not in the store")
        return outcome, reason

    # --------------------------------------------------------------- candidate

    def _train_gpu_s(self, run: _Run) -> float:
        """GPU seconds the generation's TRAIN executions consumed (a diverged first attempt included).

        Taken from the budget ledger, i.e. every accepted charge of every process that worked
        on them: both containers, and processes that crashed after doing part of the work.
        """
        done = [e for e in run.executions if e.state == State.TRAIN]
        hashes = {e.input_hash for e in done}
        ledger = run.budget.ledger
        if ledger is None:
            return sum(read_envelope(self.artifacts, e.output_ref)["usage"]["gpu_s"] for e in done)
        return sum(x["gpu_s"] for x in ledger.entries() if x["state"] == State.TRAIN.value and x["input_hash"] in hashes)

    def _register_candidate(self, run: _Run, out: TrainOutput, master_hash: str, served_hash: str,
                            when: str) -> Checkpoint:
        """Store the candidate and its `registered` lineage event (both idempotent)."""
        m, gen = run.manifest, run.manifest.gen
        ident = content_hash([m.parent_ckpt, out.adapter_hash, master_hash, served_hash, m.strategy_id])
        ckpt = self.registry.get(Checkpoint, f"g{gen:04d}-{ident}")
        if ckpt is None:  # the first registration fixes the record; a later run does not recompute the budget
            ckpt = Checkpoint(ckpt_id=f"g{gen:04d}-{ident}", parent_id=m.parent_ckpt, track=m.track,
                              adapter_hash=out.adapter_hash, master_hash=master_hash, served_hash=served_hash,
                              strategy_id=m.strategy_id, train_budget_gpu_s=self._train_gpu_s(run),
                              distill_kind=out.distill_kind)
        if self.lineage.register_candidate(ckpt, gen, reason=f"{when} in generation {gen}"):
            self.log.write("candidate_registered", gen=gen, ckpt=ckpt.ckpt_id, parent=m.parent_ckpt,
                           train_gpu_s=ckpt.train_budget_gpu_s)
        run.candidate = ckpt.ckpt_id
        return ckpt

    # ------------------------------------------------------------------- steps

    def _pause(self, run: _Run, state: State) -> None:
        if run.until == state:
            raise _Halt(GenStatus.paused, f"stopped after {state.value} as requested")

    def _step(self, run: _Run, state: State, key: str, inp: BaseModel, upstream: dict[str, str],
              pause: bool = True) -> _Step:
        """Run one stage execution unless it is already done. `key` distinguishes rounds and retries."""
        m, gen = run.manifest, run.manifest.gen
        label = f"{state.value}[{key}]" if key else state.value
        ihash = compute_input_hash(m, state, upstream, inp)
        ref = self.registry.done_ref(gen, state.value, ihash)
        ran = ref is None
        if ref is None:
            ref = self._execute(run, state, label, key, inp, ihash)
        else:
            self.log.write("skip", gen=gen, state=state.value, label=label, input_hash=ihash, output_ref=ref,
                           detail="already done")
        env = read_envelope(self.artifacts, ref)
        out = IO_TYPES[state][1].model_validate(env["output"]) if env["status"] == "ok" else None
        run.executions.append(Execution(label, state, ihash, ref, env["status"], ran))
        if pause:
            self._pause(run, state)
        return _Step(ref, env["status"], out, Usage(**env["usage"]))

    def _context(self, m: GenManifest, state: State, key: str, ihash: str, work_dir: Path, budget,
                 replay: bool = False) -> StageContext:
        return StageContext(gen=m.gen, state=state, track=m.track, parent_ckpt=m.parent_ckpt,
                            best_ancestor_ckpt=m.best_ancestor_ckpt, strategy_id=m.strategy_id,
                            seed=derive_seed(m.gen, state.value, key), code_version=m.code_version,
                            input_hash=ihash, work_dir=work_dir, budget=budget, replay=replay,
                            container=self.container)

    def _call(self, state: State, ctx: StageContext, inp: BaseModel) -> tuple[str, dict | None, str | None]:
        """(status, output, error). Only a diverged TRAIN is a recorded non-ok result."""
        try:
            out = self.stages.get(state)(ctx, inp)
        except TrainDiverged as e:
            if state != State.TRAIN:
                raise
            return "diverged", None, str(e)
        if not isinstance(out, IO_TYPES[state][1]):
            raise TypeError(f"{state.value} stage returned {type(out).__name__}, "
                            f"expected {IO_TYPES[state][1].__name__}")
        return "ok", out.model_dump(mode="json"), None

    def _execute(self, run: _Run, state: State, label: str, key: str, inp: BaseModel, ihash: str) -> str:
        m, gen = run.manifest, run.manifest.gen
        common = dict(gen=gen, state=state.value, label=label, input_hash=ihash)
        try:
            budget = run.budget.open(state.value, ihash)
        except BudgetExceeded as e:
            self.log.write("budget_exceeded", **common, detail=str(e))
            raise _Halt(GenStatus.budget_exceeded, f"{label} not started: {e}") from e
        work = self.root / "work" / f"gen_{gen:04d}" / f"{state.value}-{ihash}"
        work.mkdir(parents=True, exist_ok=True)
        ctx = self._context(m, state, key, ihash, work, budget)
        # What earlier processes of this execution spent before they handed over to another container.
        carry_path = work / "handoff.json"
        carry = json.loads(carry_path.read_text(encoding="utf-8")) if carry_path.is_file() else {
            "handoffs": 0, "usage": {"gpu_s": 0.0, "tokens": 0}}
        self.log.write("start", **common, seed=ctx.seed, container=self.container,
                       resumed_after_handoffs=carry["handoffs"] or None)
        t0 = time.monotonic()

        def spent() -> dict:
            return {"duration_s": round(time.monotonic() - t0, 3), "gpu_s": budget.spent.gpu_s,
                    "tokens": budget.spent.tokens}

        def total() -> dict:
            return {"gpu_s": carry["usage"]["gpu_s"] + budget.spent.gpu_s,
                    "tokens": carry["usage"]["tokens"] + budget.spent.tokens}

        try:
            status, output, error = self._call(state, ctx, inp)
        except NeedsContainer as e:
            if self.container is None:
                raise RuntimeError(f"{label} asked for the {e.container} container, but this process is not "
                                   "bound to one (RSI_CONTAINER is not set)") from e
            if e.container == self.container:
                raise RuntimeError(f"{label} asked for the {e.container} container while running in it") from e
            _write_json(carry_path, {"handoffs": carry["handoffs"] + 1, "usage": total(), "from": self.container,
                                     "container": e.container, "detail": e.detail, "ts": time.time()})
            _write_json(gen_dir(self.root, gen) / "handoff.json", {
                **common, "from": self.container, "container": e.container, "detail": e.detail, "ts": time.time()})
            self.log.write("handoff", **common, **spent(), container=e.container, detail=e.detail or None)
            raise _Handoff(state, label, e.container, e.detail) from e
        except BudgetExceeded as e:
            self.log.write("budget_exceeded", **common, **spent(), detail=str(e))
            raise _Halt(GenStatus.budget_exceeded, f"{label} stopped: {e}. Raise the budget and rerun; "
                        "the stage restarts from its beginning.") from e
        except StageFailure as e:
            self.log.write("stage_failed", **common, **spent(), detail=str(e))
            raise _Halt(GenStatus.failed, f"{label} failed: {e}") from e
        except BaseException as e:
            self.log.write("error", **common, **spent(), detail=f"{type(e).__name__}: {e}"[:500])
            raise
        env = {"v": 1, "gen": gen, "state": state.value, "label": label, "key": key, "input_hash": ihash,
               "seed": ctx.seed, "status": status, "input": inp.model_dump(mode="json"), "output": output,
               "error": error, "usage": total()}
        ref = self.artifacts.put_bytes(json.dumps(env, sort_keys=True, ensure_ascii=False).encode())
        self.registry.mark_done(gen, state.value, ihash, ref)
        pointer = read_handoff(self.root, gen)
        if pointer is not None and (pointer["state"], pointer["input_hash"]) == (state.value, ihash):
            (gen_dir(self.root, gen) / "handoff.json").unlink(missing_ok=True)
        self.log.write("done" if status == "ok" else "diverged", **common, output_ref=ref, **spent(),
                       detail=error)
        return ref

    # ------------------------------------------------------------------ replay

    def replay(self, gen: int, state: State, scratch: Path) -> list[dict]:
        """Recompute every completed execution of `state` into `scratch` and compare with the stored result.

        Nothing is written to the registry, the artifact store, the budget ledger or the run log.
        Returns one dict per execution: label, input_hash, match, differences.
        """
        m = read_manifest(self.root, gen)
        if m is None:
            raise LookupError(f"generation {gen} was never started")
        refs = [(h, ref) for s, h, ref in self.registry.done_states(gen) if s == state.value]
        if not refs:
            raise LookupError(f"generation {gen} has no completed {state.value}")
        budgets = GenerationBudget(self.config.budgets.generation, {}, None)
        reports = []
        for ihash, ref in refs:
            env = read_envelope(self.artifacts, ref)
            inp = IO_TYPES[state][0].model_validate(env["input"])
            work = Path(scratch) / f"gen_{gen:04d}" / f"{state.value}-{ihash}"
            work.mkdir(parents=True, exist_ok=True)
            ctx = self._context(m, state, env["key"], ihash, work, budgets.open(state.value, ihash), replay=True)
            try:
                status, output, _ = self._call(state, ctx, inp)
            except NeedsContainer as e:  # a replay is one process; it cannot follow the stage to the other container
                reports.append({"label": env["label"], "input_hash": ihash, "match": False, "scratch": str(work),
                                "differences": [f"not replayable in one process: the stage {e}"]})
                continue
            diffs = []
            if status != env["status"]:
                diffs.append(f"status: stored {env['status']!r}, replayed {status!r}")
            old, new = env["output"] or {}, output or {}
            diffs += [f"{k}: stored {old.get(k)!r}, replayed {new.get(k)!r}"
                      for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
            (work / "replay.json").write_text(json.dumps(
                {"stored": env["output"], "replayed": output, "differences": diffs}, indent=1, sort_keys=True))
            reports.append({"label": env["label"], "input_hash": ihash, "match": not diffs, "differences": diffs,
                            "scratch": str(work)})
        return reports


def state_table(registry: Registry, artifacts: ArtifactStore, gen: int) -> list[dict]:
    """Per-state completion of a generation: executions done and the last output ref."""
    done: dict[str, list[tuple[str, str]]] = {}
    for state, _, ref in registry.done_states(gen):
        done.setdefault(state, []).append((read_envelope(artifacts, ref)["label"], ref))
    return [{"state": s.value, "done": len(done.get(s.value, [])),
             "executions": [lab for lab, _ in done.get(s.value, [])],
             "last_output_ref": done[s.value][-1][1] if s.value in done else None} for s in STATE_ORDER]
