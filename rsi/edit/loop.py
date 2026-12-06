"""The SELFWRITE generation loop with every stage injected. Pure Python.

    prepare(gen, parent, gen_dir) -> Prepared      review + extraction for this parent
    propose(prompt, seeds)        -> [raw text]    one model reply per seed
    build(BuildRequest)           -> outcome       sandbox, validation, adapter (`rsi.edit.build`)
    evaluate(GradeRequest)        -> Grade         candidate vs parent on a hidden set

Rules (docs/PLAN.md §2, §8 E10):

- K candidate programs per generation (`k_candidates`, default 8).
- Each built candidate is graded exactly ONCE; a recorded grade is never recomputed.
  Candidates whose program or adapter is byte-identical to an earlier one of the same
  generation are marked `duplicate` and not graded again.
- The candidate with the largest strictly positive score becomes the next parent.
  Ties with the parent (0) and negatives are rejected. The score is the paired
  difference `delta` (default) or its bootstrap lower bound (`accept_on="lower"`).
- A generation that accepts nothing is barren; `max_barren` (3) barren generations in
  a row stop the loop.

Every step is idempotent and persists what it did, so a run can be driven step by
step from different containers (scripts/run_selfwrite.py) and resumed after a crash:

    <run_dir>/config.json            the `LoopConfig`; a different one later is refused
    <run_dir>/state.json             next generation, current parent, barren streak
    <run_dir>/gen_NNN/record.json    full provenance of the generation: parent, review
                                     and extraction, prompt hash, and for EVERY candidate
                                     (accepted, rejected, failed, unparsable) the raw
                                     reply, program, sandbox result, validation and
                                     composition reports, adapter hash, grade, decision
    <run_dir>/gen_NNN/prompt.txt, cK/raw_output.txt, cK/program.py, cK/...
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rsi.edit import api, prompts
from rsi.store.schemas import derive_seed

LOOP_VERSION = "1.0.0"
GRADED = "graded"
BUILT = "built"
NO_PROGRAM = "no_program"
DUPLICATE = "duplicate"
PENDING = "pending"


class LoopStopped(RuntimeError):
    """The loop has reached its stopping rule; no further generation may start."""


class StepOrderError(RuntimeError):
    """A step was asked for before the steps it depends on were complete."""


@dataclass(frozen=True)
class LoopConfig:
    k_candidates: int = 8
    max_barren: int = 3
    max_generations: int | None = None
    accept_on: str = "delta"        # "delta": point estimate (the paper's rule); "lower": its lower bound
    min_improvement: float = 0.0    # the score must be strictly greater than this
    run_name: str = "selfwrite"

    def __post_init__(self) -> None:
        if self.k_candidates < 1 or self.max_barren < 1:
            raise ValueError("k_candidates and max_barren must be >= 1")
        if self.max_generations is not None and self.max_generations < 1:
            raise ValueError("max_generations must be >= 1")
        if self.accept_on not in ("delta", "lower"):
            raise ValueError("accept_on must be 'delta' or 'lower'")
        if not self.min_improvement >= 0:
            raise ValueError("min_improvement must be >= 0: an edit must never be accepted for a loss")


@dataclass(frozen=True)
class ParentRef:
    """The current model: an adapter directory (PEFT names), or the unedited base."""

    adapter_dir: str | None = None
    sha256: str | None = None
    candidate_id: str | None = None      # the accepted candidate that produced it
    serve: dict[str, Any] | None = None  # what the build recorded about it (e.g. its vLLM directory)


@dataclass(frozen=True)
class Prepared:
    inputs_dir: str
    review: dict[str, Any]               # `rsi.edit.grading.review_summary`
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BuildRequest:
    gen: int
    index: int
    candidate_id: str
    program: str
    inputs_dir: str
    parent: ParentRef
    work_dir: str


@dataclass(frozen=True)
class GradeRequest:
    gen: int
    candidate_id: str
    adapter: dict[str, Any]
    parent: ParentRef
    work_dir: str
    gen_dir: str


@dataclass
class LoopState:
    next_gen: int = 0
    parent: ParentRef = field(default_factory=ParentRef)
    barren: int = 0
    stopped: bool = False
    stop_reason: str = ""
    accepted: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LoopState:
        return cls(next_gen=d["next_gen"], parent=ParentRef(**d["parent"]), barren=d["barren"],
                   stopped=d["stopped"], stop_reason=d.get("stop_reason", ""), accepted=list(d.get("accepted", [])))


Prepare = Callable[[int, ParentRef, Path], Prepared]
Propose = Callable[[str, list[int]], Sequence[str]]
Build = Callable[[BuildRequest], Any]
Evaluate = Callable[[GradeRequest], Any]


def candidate_id(gen: int, index: int) -> str:
    return f"g{gen:03d}c{index}"


def _sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8", "replace") if isinstance(data, str) else data).hexdigest()


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def _as_dict(x: Any) -> dict[str, Any]:
    if isinstance(x, dict):
        return dict(x)
    if hasattr(x, "to_dict"):
        return dict(x.to_dict())
    return asdict(x)


def score_of(cand: dict[str, Any], accept_on: str) -> float | None:
    """The number a graded candidate is judged by, or None if it has no usable one."""
    g = cand.get("grade") or {}
    v = g.get(accept_on)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def select_best(candidates: Sequence[dict[str, Any]], accept_on: str = "delta",
                min_improvement: float = 0.0) -> dict[str, Any] | None:
    """The graded candidate with the largest score strictly above `min_improvement`, or
    None. Equal scores go to the larger lower bound, then to the smaller index."""
    def key(c: dict[str, Any]):
        lower = score_of(c, "lower")
        return (score_of(c, accept_on), lower if lower is not None else -math.inf, -c["index"])

    ok = []
    for c in candidates:
        s = score_of(c, accept_on) if c.get("status") == GRADED else None
        if s is not None and s > min_improvement:
            ok.append(c)
    return max(ok, key=key) if ok else None


def history_entries(records: Sequence[dict[str, Any]]) -> list[prompts.HistoryEntry]:
    """Prompt history from the records of decided generations."""
    out = []
    for rec in records:
        if not rec.get("decision"):
            continue
        for c in rec["candidates"]:
            build, grade = c.get("build") or {}, c.get("grade") or {}
            run = build.get("run") or {}
            program = ""
            if c.get("program_path") and Path(c["program_path"]).is_file():
                program = Path(c["program_path"]).read_text(errors="replace")
            if c["status"] == GRADED:
                projected = (build.get("validation") or {}).get("projected") or []
                reason = f"the caps were applied to {len(projected)} module(s)" if projected else ""
            elif c["status"] == NO_PROGRAM:
                reason = (c.get("parse") or {}).get("error", "")
            elif c["status"] == DUPLICATE:
                reason = f"identical to {c.get('duplicate_of')}"
            else:
                reason = ": ".join(x for x in (build.get("reason", ""), build.get("detail", "")[:300]) if x)
            out.append(prompts.HistoryEntry(
                gen=rec["gen"], index=c["index"], status=c["status"], accepted=c.get("decision") == "accepted",
                delta=grade.get("delta"), acc_candidate=grade.get("acc_candidate"),
                acc_parent=grade.get("acc_parent"), reason=reason, program=program,
                stdout_tail=run.get("stdout_tail", ""), stderr_tail=run.get("stderr_tail", "")))
    return out


class SelfWriteLoop:
    """Drives generations in `run_dir`. Steps whose callable was not given raise
    `StepOrderError` when asked for; a CLI step passes only the callable it needs."""

    def __init__(self, run_dir: str | Path, config: LoopConfig = LoopConfig(), *,
                 prepare: Prepare | None = None, propose: Propose | None = None,
                 build: Build | None = None, evaluate: Evaluate | None = None,
                 prompt_options: dict[str, Any] | None = None, code_version: str = "",
                 clock: Callable[[], float] = time.time):
        self.run_dir = Path(run_dir)
        self.config = config
        self._prepare, self._propose, self._build, self._evaluate = prepare, propose, build, evaluate
        self.prompt_options = dict(prompt_options or {})
        self.code_version = code_version
        self._clock = clock
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.run_dir / "config.json"
        if cfg_path.is_file():
            stored = json.loads(cfg_path.read_text())
            if stored != asdict(config):
                changed = sorted(k for k in set(stored) | set(asdict(config)) if stored.get(k) != asdict(config).get(k))
                raise ValueError(f"this run was started with a different loop config (changed: {changed})")
        else:
            write_json_atomic(cfg_path, asdict(config))

    # ------------------------------------------------------------ persistence

    def gen_dir(self, gen: int) -> Path:
        return self.run_dir / f"gen_{gen:03d}"

    def state(self) -> LoopState:
        p = self.run_dir / "state.json"
        return LoopState.from_dict(json.loads(p.read_text())) if p.is_file() else LoopState()

    def _save_state(self, st: LoopState) -> None:
        write_json_atomic(self.run_dir / "state.json", st.to_dict())

    def set_initial_parent(self, parent: ParentRef) -> None:
        """Start the run from an existing adapter instead of the unedited base model.
        Only possible before generation 0 has begun."""
        st = self.state()
        if st.next_gen != 0 or st.accepted or self.record(0) is not None:
            raise StepOrderError("the initial parent can only be set before the first generation starts")
        st.parent = parent
        self._save_state(st)

    def record(self, gen: int) -> dict[str, Any] | None:
        p = self.gen_dir(gen) / "record.json"
        return json.loads(p.read_text()) if p.is_file() else None

    def _save(self, rec: dict[str, Any]) -> None:
        write_json_atomic(self.gen_dir(rec["gen"]) / "record.json", rec)

    def records(self, before: int | None = None) -> list[dict[str, Any]]:
        n = self.state().next_gen + 1 if before is None else before
        return [r for r in (self.record(g) for g in range(n)) if r is not None]

    def _open(self, gen: int | None, create: bool = False) -> tuple[dict[str, Any], bool]:
        """(record of `gen`, whether it may still change). `gen` defaults to the next one;
        only `step_prepare` starts a generation (`create`)."""
        st = self.state()
        gen = st.next_gen if gen is None else gen
        if gen > st.next_gen:
            raise StepOrderError(f"generation {gen} cannot start before generation {st.next_gen} is decided")
        if gen < st.next_gen:
            rec = self.record(gen)
            if rec is None:
                raise StepOrderError(f"generation {gen} has no record")
            return rec, False
        rec = self.record(gen)
        if rec is not None and rec.get("decision"):
            return rec, False  # decided, state not yet advanced: step_decide finishes the job
        if st.stopped:
            raise LoopStopped(st.stop_reason)
        if rec is None and not create:
            raise StepOrderError(f"generation {gen} has not started: its first step is prepare")
        if rec is None:
            rec = {"loop_version": LOOP_VERSION, "gen": gen, "run_name": self.config.run_name,
                   "config": asdict(self.config), "code_version": self.code_version,
                   "parent": asdict(st.parent), "barren_before": st.barren, "started_at": self._clock(),
                   "prepared": None, "prompt": None, "candidates": [], "decision": None}
            self._save(rec)
        return rec, True

    @staticmethod
    def _need(fn: Any, name: str) -> Any:
        if fn is None:
            raise StepOrderError(f"no `{name}` callable was given to this loop")
        return fn

    # ------------------------------------------------------------ steps

    def step_prepare(self, gen: int | None = None) -> dict[str, Any]:
        rec, live = self._open(gen, create=True)
        if not live or rec["prepared"]:
            return rec
        prep = self._need(self._prepare, "prepare")(rec["gen"], ParentRef(**rec["parent"]), self.gen_dir(rec["gen"]))
        manifest = api.load_manifest(prep.inputs_dir)
        rec["prepared"] = {"inputs_dir": str(prep.inputs_dir), "manifest_sha256": manifest.sha256,
                           "caps": manifest.caps.to_dict(), "n_editable_modules": len(manifest.modules),
                           "review": prep.review, "extra": prep.extra, "at": self._clock()}
        self._save(rec)
        return rec

    def build_prompt(self, rec: dict[str, Any]) -> str:
        manifest = api.load_manifest(rec["prepared"]["inputs_dir"])
        if manifest.sha256 != rec["prepared"]["manifest_sha256"]:
            raise RuntimeError("the extraction directory changed after it was recorded")
        ctx = prompts.PromptContext(
            caps=manifest.caps, modules=manifest.modules, review=rec["prepared"]["review"],
            history=history_entries(self.records(before=rec["gen"])), k_candidates=self.config.k_candidates,
            **self.prompt_options)
        return prompts.build_prompt(ctx)

    def step_propose(self, gen: int | None = None) -> dict[str, Any]:
        rec, live = self._open(gen)
        if not live:
            return rec
        if not rec["prepared"]:
            raise StepOrderError("propose needs the review and extraction of this generation (prepare)")
        g, gdir = rec["gen"], self.gen_dir(rec["gen"])
        if rec["prompt"] is None:
            prompt = self.build_prompt(rec)
            (gdir / "prompt.txt").write_text(prompt)
            rec["prompt"] = {"path": str(gdir / "prompt.txt"), "sha256": _sha256(prompt), "chars": len(prompt),
                             "version": prompts.PROMPT_VERSION}
            rec["candidates"] = [
                {"candidate_id": candidate_id(g, i), "gen": g, "index": i, "status": PENDING,
                 "seed": derive_seed("selfwrite", self.config.run_name, g, i), "raw_output_path": None,
                 "raw_output_sha256": None, "parse": None, "program_path": None, "program_sha256": None,
                 "duplicate_of": None, "build": None, "grade": None, "decision": None, "decision_reason": "",
                 "timestamps": {}}
                for i in range(self.config.k_candidates)]
            self._save(rec)
        todo = [c for c in rec["candidates"] if c["raw_output_path"] is None]
        if not todo:
            return rec
        prompt = Path(rec["prompt"]["path"]).read_text()
        if _sha256(prompt) != rec["prompt"]["sha256"]:
            raise RuntimeError("prompt.txt changed after it was recorded")
        replies = list(self._need(self._propose, "propose")(prompt, [c["seed"] for c in todo]))
        if len(replies) != len(todo):
            raise RuntimeError(f"propose returned {len(replies)} replies for {len(todo)} seeds")
        for c, reply in zip(todo, replies):
            cdir = gdir / f"c{c['index']}"
            cdir.mkdir(parents=True, exist_ok=True)
            text = reply if isinstance(reply, str) else ""
            (cdir / "raw_output.txt").write_text(text, errors="replace")
            parsed = prompts.extract_program(reply)
            c.update(raw_output_path=str(cdir / "raw_output.txt"), raw_output_sha256=_sha256(text),
                     parse={"ok": parsed.ok, "error": parsed.error, "n_blocks": parsed.n_blocks})
            c["timestamps"]["proposed"] = self._clock()
            if parsed.ok:
                (cdir / "program.py").write_text(parsed.program)
                c.update(program_path=str(cdir / "program.py"), program_sha256=_sha256(parsed.program))
            else:
                c["status"] = NO_PROGRAM
        self._save(rec)
        return rec

    def step_build(self, gen: int | None = None) -> dict[str, Any]:
        rec, live = self._open(gen)
        if not live:
            return rec
        if not rec["candidates"] or any(c["raw_output_path"] is None for c in rec["candidates"]):
            raise StepOrderError("build needs every candidate of this generation to be proposed")
        parent = ParentRef(**rec["parent"])
        programs: dict[str, str] = {}  # program hash -> first candidate that ran it (whatever came of it)
        adapters: dict[str, str] = {}  # adapter hash -> first candidate that produced it
        for c in rec["candidates"]:
            if c["build"] is not None:
                programs.setdefault(c["program_sha256"], c["candidate_id"])
            if c["status"] in (BUILT, GRADED):
                adapters.setdefault(c["build"]["adapter"]["sha256"], c["candidate_id"])
        for c in rec["candidates"]:
            if c["status"] != PENDING:
                continue
            if c["program_sha256"] in programs:
                c.update(status=DUPLICATE, duplicate_of=programs[c["program_sha256"]])
                self._save(rec)
                continue
            cdir = self.gen_dir(rec["gen"]) / f"c{c['index']}"
            outcome = _as_dict(self._need(self._build, "build")(BuildRequest(
                rec["gen"], c["index"], c["candidate_id"], Path(c["program_path"]).read_text(),
                rec["prepared"]["inputs_dir"], parent, str(cdir))))
            c["build"] = outcome
            c["timestamps"]["built"] = self._clock()
            status = outcome["status"]
            if status == BUILT:
                sha = outcome["adapter"]["sha256"]
                if sha == parent.sha256:
                    status, outcome["reason"] = "no_op", "the adapter is identical to the parent's"
                elif sha in adapters:
                    status, c["duplicate_of"] = DUPLICATE, adapters[sha]
                else:
                    adapters[sha] = c["candidate_id"]
            programs[c["program_sha256"]] = c["candidate_id"]
            c["status"] = status
            self._save(rec)
        return rec

    def step_grade(self, gen: int | None = None) -> dict[str, Any]:
        rec, live = self._open(gen)
        if not live:
            return rec
        if not rec["candidates"] or any(c["status"] == PENDING for c in rec["candidates"]):
            raise StepOrderError("grade needs every candidate of this generation to be built")
        parent = ParentRef(**rec["parent"])
        gdir = self.gen_dir(rec["gen"])
        for c in rec["candidates"]:
            if c["status"] != BUILT:
                continue  # graded ones keep their grade: a candidate is graded once
            grade = _as_dict(self._need(self._evaluate, "evaluate")(GradeRequest(
                rec["gen"], c["candidate_id"], c["build"]["adapter"], parent, str(gdir / f"c{c['index']}"),
                str(gdir))))
            if "delta" not in grade:
                raise RuntimeError("the evaluator must return a grade with a 'delta'")
            c["grade"] = grade
            c["status"] = GRADED
            c["timestamps"]["graded"] = self._clock()
            self._save(rec)
        return rec

    def step_decide(self, gen: int | None = None) -> dict[str, Any]:
        rec, live = self._open(gen)
        st = self.state()
        if not live and rec["gen"] < st.next_gen:
            return rec
        if not rec.get("decision"):
            if not rec["candidates"] or any(c["status"] in (PENDING, BUILT) for c in rec["candidates"]):
                raise StepOrderError("decide needs every built candidate of this generation to be graded")
            cfg = self.config
            best = select_best(rec["candidates"], cfg.accept_on, cfg.min_improvement)
            for c in rec["candidates"]:
                if best is not None and c["candidate_id"] == best["candidate_id"]:
                    c.update(decision="accepted", decision_reason=f"best strictly positive {cfg.accept_on}")
                elif c["status"] == GRADED:
                    s = score_of(c, cfg.accept_on)
                    c.update(decision="rejected", decision_reason=(
                        "the grade is not a finite number" if s is None else
                        "not strictly positive" if not s > cfg.min_improvement else "not the best candidate"))
                else:
                    c.update(decision="rejected", decision_reason=f"not graded: {c['status']}")
            barren = 0 if best is not None else rec["barren_before"] + 1
            stop_reason = ""
            if barren >= cfg.max_barren:
                stop_reason = f"{barren} generations in a row without an accepted edit"
            elif cfg.max_generations is not None and rec["gen"] + 1 >= cfg.max_generations:
                stop_reason = f"reached max_generations={cfg.max_generations}"
            rec["decision"] = {
                "accepted": None if best is None else best["candidate_id"],
                "score": None if best is None else score_of(best, cfg.accept_on), "accept_on": cfg.accept_on,
                "n_graded": sum(c["status"] == GRADED for c in rec["candidates"]),
                "barren_after": barren, "stopped": bool(stop_reason), "stop_reason": stop_reason,
                "decided_at": self._clock()}
            self._save(rec)
        if st.next_gen == rec["gen"]:  # also completes a decision whose state update was interrupted
            d = rec["decision"]
            if d["accepted"] is not None:
                c = next(x for x in rec["candidates"] if x["candidate_id"] == d["accepted"])
                a = c["build"]["adapter"]
                st.parent = ParentRef(adapter_dir=a.get("peft_dir"), sha256=a["sha256"],
                                      candidate_id=c["candidate_id"], serve=a)
                st.accepted.append({"gen": rec["gen"], "candidate_id": c["candidate_id"], "sha256": a["sha256"],
                                    "delta": (c["grade"] or {}).get("delta"), "score": d["score"]})
            st.barren, st.stopped, st.stop_reason = d["barren_after"], d["stopped"], d["stop_reason"]
            st.next_gen = rec["gen"] + 1
            self._save_state(st)
        return rec

    # ------------------------------------------------------------ whole loop

    def run_generation(self) -> dict[str, Any]:
        """All five steps of the next generation in this process."""
        gen = self.state().next_gen
        for step in (self.step_prepare, self.step_propose, self.step_build, self.step_grade):
            step(gen)
        return self.step_decide(gen)

    def run(self) -> LoopState:
        """Generations until the stopping rule fires."""
        while not self.state().stopped:
            self.run_generation()
        return self.state()
