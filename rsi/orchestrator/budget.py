"""GPU-second and token budgets per generation and per stage, with a hard stop.

A stage announces spending before it happens (`StageBudget.charge`). The charge
is refused with `BudgetExceeded` when it would pass either the stage allotment
of this execution or what is left of the generation budget. Accepted charges
are appended to a ledger file, so spending of an execution that later crashed
still counts against the generation.

Spending that has already happened - a model response that came back - is not
announced but settled (`StageBudget.settle`): it is entered in the ledger whatever
the limits say, then `BudgetExceeded` is raised if a limit is now passed. A
settlement may carry a key (the attempt id of a stored response); a key is entered
once per generation, so a response that is reused later is never charged twice,
and `StageBudget.settled` tells whether a stored response still has to be charged
(a process that stored it and stopped before settling, or code from before keys).

An execution of a stage is (state, input hash). Its allotment covers every process
that works on it: what earlier processes of the same execution spent (a crash and
a rerun, a hand-over between containers) is read from the ledger and counts against
the stage limit; an execution whose earlier processes already passed the stage limit
is not started again with the same limit (`GenerationBudget.open`).

Ledger lines written by this version carry `"v": 2`. In a generation whose ledger
holds older lines, stored responses cannot be told settled or not; they are taken
as settled (the behaviour of the code that wrote them).

A line may carry details of the spending under `"d"` (`BudgetLedger.append(detail=...)`):
what kind of work it was (`kind`: request, train, select, loopcd), how it ended (`outcome`:
ok, error, overrun, interrupted, reused, failed), wall time, reserved GPU time, queue wait,
the share of failed tries, peak VRAM, bytes read and written, and for training how many
optimiser steps a resume took over from a checkpoint (`steps_reused`) and how many it
computed (`steps_recomputed`). Sums are always taken over `gpu_s` / `tokens`; the details
never add to them.

A GPU job of a stage (a training call: one GPU for its whole duration) is measured by
`MeteredRun`: the pre-start check (`StageBudget.check_start`) refuses a job when the
stage or the generation has nothing left; the job is settled under its own execution id
when it ends - successfully, with an exception, or past the limit - so what it used is in
the ledger before `BudgetExceeded` is raised. While it runs, a journal file under the
stage's work directory holds its elapsed time (refreshed every `heartbeat_s`); a process
that was killed leaves the journal behind, and the next job of the same execution settles
it first (`outcome: interrupted`), so a hard kill loses at most one heartbeat interval.
"""
from __future__ import annotations

import contextlib
import inspect
import json
import os
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_EPS = 1e-9


class Allotment(BaseModel):
    """Limits; None means unlimited."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    gpu_s: float | None = Field(default=None, ge=0)
    tokens: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class Usage:
    gpu_s: float = 0.0
    tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.gpu_s + other.gpu_s, self.tokens + other.tokens)


class BudgetExceeded(Exception):
    def __init__(self, scope: str, resource: str, limit: float, spent: float, requested: float):
        self.scope, self.resource, self.limit, self.spent, self.requested = scope, resource, limit, spent, requested
        super().__init__(
            f"{scope} budget exceeded: {resource} limit {limit:g}, already spent {spent:g}, requested {requested:g}"
        )


LEDGER_VERSION = 2  # lines with settlement keys; older lines have no "v"


class BudgetLedger:
    """Append-only JSONL of accepted charges and settled spending for one generation."""

    def __init__(self, path: Path):
        self.path = path

    def append(self, state: str, input_hash: str, usage: Usage, key: str | None = None,
               detail: Mapping[str, Any] | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = {"ts": time.time(), "state": state, "input_hash": input_hash, "gpu_s": usage.gpu_s,
                "tokens": usage.tokens, "v": LEDGER_VERSION}
        if key is not None:
            line["key"] = key
        if detail:
            line["d"] = json.loads(json.dumps(dict(detail), default=str))
        with open(self.path, "a+b") as f:
            if f.tell() > 0:  # a crash can leave an unterminated last line; do not glue onto it
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write((json.dumps(line) + "\n").encode())

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:  # last line cut off by a crash
                continue
        return out

    def total(self, *, physical: bool = False) -> Usage:
        """Logical cost includes a sibling's shared stages. Only new work draws down a reservation."""
        return sum((Usage(e["gpu_s"], e["tokens"]) for e in self.entries()
                    if not physical or not e.get("shared_from")), Usage())

    def by_state(self) -> dict[str, Usage]:
        out: dict[str, Usage] = {}
        for e in self.entries():
            out[e["state"]] = out.get(e["state"], Usage()) + Usage(e["gpu_s"], e["tokens"])
        return out


class StageBudget:
    """Budget of one stage execution. `spent` is what this process charged and settled;
    `stage_spent` is what earlier processes of the same execution did (from the ledger)."""

    def __init__(self, state: str, input_hash: str, stage: Allotment, generation: Allotment,
                 generation_spent: Usage, ledger: BudgetLedger | None, *, stage_spent: Usage = Usage(),
                 keys: set[str] | None = None, legacy: bool = False):
        self.state, self.input_hash = state, input_hash
        self._stage, self._gen, self._gen_spent0, self._ledger = stage, generation, generation_spent, ledger
        self.stage_spent = stage_spent
        self._keys = set(keys or ())
        self._legacy = legacy
        self.spent = Usage()

    def _limits(self):
        g = self._gen_spent0 + self.spent
        s = self.stage_spent + self.spent
        yield f"stage {self.state}", "gpu_s", self._stage.gpu_s, s.gpu_s
        yield f"stage {self.state}", "tokens", self._stage.tokens, s.tokens
        yield "generation", "gpu_s", self._gen.gpu_s, g.gpu_s
        yield "generation", "tokens", self._gen.tokens, g.tokens

    def check(self, *, gpu_s: float = 0.0, tokens: int = 0) -> None:
        """Raise `BudgetExceeded` if spending this much more would pass a limit."""
        if gpu_s < 0 or tokens < 0:
            raise ValueError("charges must be non-negative")
        req = {"gpu_s": gpu_s, "tokens": tokens}
        for scope, resource, limit, spent in self._limits():
            if limit is not None and spent + req[resource] > limit + _EPS:
                raise BudgetExceeded(scope, resource, limit, spent, req[resource])

    def check_start(self, *, gpu_s: float = 0.0) -> None:
        """The pre-start check of a GPU job whose cost is known only when it ends: `check(gpu_s=...)`
        for its estimate, and a refusal when a GPU-second limit is already used up (a job started
        then could only pass it). What the job used is entered afterwards with `settle`."""
        self.check(gpu_s=gpu_s)
        for scope, resource, limit, spent in self._limits():
            if resource == "gpu_s" and limit is not None and spent >= limit - _EPS:
                raise BudgetExceeded(scope, resource, limit, spent, gpu_s)

    def charge(self, *, gpu_s: float = 0.0, tokens: int = 0) -> None:
        """Reserve spending. Call before the work is started; nothing is recorded if it is refused."""
        self.check(gpu_s=gpu_s, tokens=tokens)
        use = Usage(gpu_s, tokens)
        if self._ledger is not None and (gpu_s or tokens):
            self._ledger.append(self.state, self.input_hash, use)
        self.spent = self.spent + use

    def settled(self, key: str) -> bool:
        """Whether the spending of a stored response, entered under `key`, is in the ledger, i.e.
        whether reusing the response is free. Also true without a ledger (a replay writes none) and
        in a generation whose ledger was begun by code without keys (see the module docstring)."""
        return self._ledger is None or self._legacy or key in self._keys

    def settle(self, key: str | None = None, *, gpu_s: float = 0.0, tokens: int = 0,
               detail: Mapping[str, Any] | None = None) -> None:
        """Enter spending that has already happened, whatever the limits say; then raise
        `BudgetExceeded` if this execution or the generation is now past a limit.

        With a `key`, the spending is entered once: a key that is in the ledger already is not
        entered again (and nothing is raised for it). Without one, every call is entered.
        `detail` goes with the line (module docstring); it does not change the sums."""
        if gpu_s < 0 or tokens < 0:
            raise ValueError("charges must be non-negative")
        if key is not None:
            if key in self._keys:
                return
            self._keys.add(key)
        prior = list(self._limits())
        use = Usage(gpu_s, tokens)
        if self._ledger is not None and (gpu_s or tokens or key is not None or detail):
            self._ledger.append(self.state, self.input_hash, use, key=key, detail=detail)
        self.spent = self.spent + use
        req = {"gpu_s": gpu_s, "tokens": tokens}
        for scope, resource, limit, spent in prior:
            if limit is not None and spent + req[resource] > limit + _EPS:
                raise BudgetExceeded(scope, resource, limit, spent, req[resource])

    def remaining(self) -> Allotment:
        """What can still be charged (None = unlimited)."""
        left: dict[str, float | None] = {"gpu_s": None, "tokens": None}
        for _, resource, limit, spent in self._limits():
            if limit is not None:
                r = max(limit - spent, 0)
                left[resource] = r if left[resource] is None else min(left[resource], r)
        return Allotment(gpu_s=left["gpu_s"], tokens=None if left["tokens"] is None else int(left["tokens"]))


class GenerationBudget:
    def __init__(self, generation: Allotment, stages: dict[str, Allotment], ledger: BudgetLedger | None):
        self.generation, self.stages, self.ledger = generation, stages, ledger

    def spent(self) -> Usage:
        return self.ledger.total() if self.ledger is not None else Usage()

    def open(self, state: str, input_hash: str) -> StageBudget:
        """Budget for one execution of `state`. Raises `BudgetExceeded` if the generation budget is used up,
        or if earlier processes of this execution already went past its stage allotment."""
        entries = self.ledger.entries() if self.ledger is not None else []
        spent, mine = Usage(), Usage()
        keys: set[str] = set()
        legacy = False
        for e in entries:
            if not e.get("shared_from"):
                use = Usage(e["gpu_s"], e["tokens"])
                spent = spent + use
                if e["state"] == state and e["input_hash"] == input_hash:
                    mine = mine + use
            if "key" in e:
                keys.add(e["key"])
            legacy = legacy or "v" not in e
        for resource, limit, used in (("gpu_s", self.generation.gpu_s, spent.gpu_s),
                                      ("tokens", self.generation.tokens, spent.tokens)):
            if limit is not None and limit > 0 and used >= limit - _EPS:
                raise BudgetExceeded("generation", resource, limit, used, 0)
        stage = self.stages.get(state, Allotment())
        for resource, limit, used in (("gpu_s", stage.gpu_s, mine.gpu_s), ("tokens", stage.tokens, mine.tokens)):
            if limit is not None and used > limit + _EPS:  # only a settled overrun gets there
                raise BudgetExceeded(f"stage {state}", resource, limit, used, 0)
        return StageBudget(state, input_hash, stage, self.generation, spent, self.ledger, stage_spent=mine,
                           keys=keys, legacy=legacy)


# ------------------------------------------------------------------ GPU jobs (training calls)

def _takes(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def settle_on(budget: Any, key: str | None, *, gpu_s: float = 0.0, tokens: int = 0,
              detail: Mapping[str, Any] | None = None) -> None:
    """`StageBudget.settle` on whatever budget a stage holds: a `StageBudget`, a wrapper that settles
    without details (`rsi.meta.stage.TrialMeter`), or an older one that can only be charged (which
    may refuse - then nothing is entered, as before)."""
    settle = getattr(budget, "settle", None)
    if settle is None:
        budget.charge(gpu_s=gpu_s, tokens=tokens)
    elif detail and _takes(settle, "detail"):
        settle(key, gpu_s=gpu_s, tokens=tokens, detail=detail)
    else:
        settle(key, gpu_s=gpu_s, tokens=tokens)


def check_start_on(budget: Any, *, gpu_s: float = 0.0) -> None:
    """`StageBudget.check_start`, or `check` on a budget that does not have it."""
    f = getattr(budget, "check_start", None)
    if f is not None:
        f(gpu_s=gpu_s)
    else:
        budget.check(gpu_s=gpu_s)


def process_io() -> dict[str, int] | None:
    """Bytes this process read from and wrote to storage so far (Linux /proc/self/io), else None."""
    try:
        text = Path("/proc/self/io").read_text()
    except OSError:
        return None
    vals = dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)
    try:
        return {"read_bytes": int(vals.get("read_bytes", 0)), "write_bytes": int(vals.get("write_bytes", 0))}
    except ValueError:
        return None


JOURNAL_DIR = "gpu_jobs"  # under the stage execution's work directory
_clock = time.monotonic  # the job clock; tests replace it


def _write_atomic(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(dict(obj), default=str), encoding="utf-8")
    os.replace(tmp, path)


def recover_jobs(budget: Any, work_dir: Path, *, completed: Mapping[str, Any] | None = None) -> list[dict]:
    """Settle the GPU jobs of this execution that a killed process left unsettled (their journals),
    with the elapsed time their last heartbeat recorded. A job that was settled already (the
    process stopped between settling and removing its journal) is not entered again: settlement
    is keyed by the execution id. Returns the journals found. May raise `BudgetExceeded` once
    they are entered."""
    d = Path(work_dir) / JOURNAL_DIR
    # A completed call record is a more recent reading of the same job than the
    # heartbeat. Settle once under its original key, even if the inputs have changed.
    if completed and completed.get("exec_id"):
        key = completed["exec_id"]
        path = d / f"{key.replace(':', '_')}.json"
        if path.parent != d:
            raise ValueError("invalid execution id in training record")
        cost = float(completed["gpu_s"])
        if path.is_file():
            with contextlib.suppress(ValueError, OSError):
                beat = json.loads(path.read_text(encoding="utf-8"))
                cost = max(cost, float(beat.get("wall_s") or 0) * int(beat.get("gpus") or 1))
        if not getattr(budget, "settled", lambda _: False)(key):
            try:
                settle_on(budget, key, gpu_s=cost, detail={
                    "kind": completed["kind"], "gpu_job": True, "exec_id": key, "outcome": "ok",
                    "recovered": True, **completed.get("detail", {})})
            finally:
                path.unlink(missing_ok=True)
        else:
            path.unlink(missing_ok=True)
    found = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else ():
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found.append(j)
        gpu_s = float(j.get("wall_s") or 0.0) * int(j.get("gpus") or 1)
        detail = {"kind": j.get("kind"), "gpu_job": True, "exec_id": j.get("exec_id"), "outcome": "interrupted",
                  "wall_s": round(float(j.get("wall_s") or 0.0), 3), "gpus": int(j.get("gpus") or 1),
                  "reserved_gpu_s": gpu_s, "pid": j.get("pid"), "started": j.get("started"),
                  "note": "the process was killed; elapsed time up to its last heartbeat"}
        try:
            settle_on(budget, j.get("exec_id"), gpu_s=gpu_s, detail=detail)
        finally:
            p.unlink(missing_ok=True)
    return found


class MeteredRun:
    """One GPU job of a stage execution (module docstring), as a context manager:

        with MeteredRun(ctx.budget, ctx.work_dir, "sft", est_gpu_s=est) as job:
            metrics = trainer(...)
            job.note(peak_vram_gb=metrics.get("peak_vram_gb"))

    `gpus` GPUs are held for the whole job, so it costs wall time x gpus (also its reserved
    GPU time: a training GPU is not shared). Entering settles what killed processes of the same
    execution left behind (`recover_jobs`), then runs the pre-start check with `est_gpu_s`.
    Leaving settles the job under `exec_id` whatever happened: success, an exception (`error`),
    a pass over the limit (`overrun`; `BudgetExceeded` is raised after the line is written), or
    a `BaseException` such as an interrupt or a container hand-over (`interrupted`; that one
    goes on, the spending is entered). `elapsed` is the job's wall time once it has ended."""

    def __init__(self, budget: Any, work_dir: Path, kind: str, *, est_gpu_s: float = 0.0, gpus: int = 1,
                 heartbeat_s: float | None = 30.0, tokens: int = 0, detail: Mapping[str, Any] | None = None):
        self.budget, self.work_dir, self.kind = budget, Path(work_dir), kind
        self.est_gpu_s, self.gpus, self.heartbeat_s, self.tokens = est_gpu_s, gpus, heartbeat_s, tokens
        self.exec_id = f"{kind}:{uuid.uuid4().hex}"
        self.extra: dict[str, Any] = dict(detail or {})
        self.elapsed = 0.0
        self.outcome: str | None = None
        self._t0 = 0.0
        self._started = 0.0
        self._io0: dict[str, int] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def journal(self) -> Path:
        return self.work_dir / JOURNAL_DIR / f"{self.exec_id.replace(':', '_')}.json"

    def note(self, **fields: Any) -> None:
        """Details for the ledger line (peak VRAM, steps taken over from a checkpoint, ...)."""
        self.extra.update({k: v for k, v in fields.items() if v is not None})

    def so_far(self) -> float:
        """GPU seconds of the job up to now (it is still running)."""
        return max(0.0, _clock() - self._t0) * self.gpus

    def _journal(self, wall_s: float) -> None:
        _write_atomic(self.journal, {"exec_id": self.exec_id, "kind": self.kind, "gpus": self.gpus,
                                     "wall_s": wall_s, "started": self._started, "pid": os.getpid(),
                                     "heartbeat": time.time()})

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat_s):
            with contextlib.suppress(OSError):
                self._journal(max(0.0, _clock() - self._t0))

    def __enter__(self) -> MeteredRun:
        recover_jobs(self.budget, self.work_dir)
        check_start_on(self.budget, gpu_s=self.est_gpu_s)
        self._io0 = process_io()
        self._started = time.time()
        self._t0 = _clock()
        self._journal(0.0)
        if self.heartbeat_s:
            self._thread = threading.Thread(target=self._beat, name=f"metered-{self.kind}", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.elapsed = max(0.0, _clock() - self._t0)
        gpu_s = self.elapsed * self.gpus
        if exc_type is None:
            self.outcome = "ok"
        elif issubclass(exc_type, Exception):
            self.outcome = "error"
        else:
            self.outcome = "interrupted"
        if self.outcome == "ok":
            try:
                self.budget.check(gpu_s=gpu_s)
            except BudgetExceeded:
                self.outcome = "overrun"
        detail: dict[str, Any] = {"kind": self.kind, "gpu_job": True, "exec_id": self.exec_id, "outcome": self.outcome,
                                  "wall_s": round(self.elapsed, 3), "gpus": self.gpus, "reserved_gpu_s": gpu_s,
                                  "started": self._started}
        io1 = process_io()
        if self._io0 is not None and io1 is not None:
            detail |= {"io_read_bytes": io1["read_bytes"] - self._io0["read_bytes"],
                       "io_write_bytes": io1["write_bytes"] - self._io0["write_bytes"]}
        if exc is not None:
            detail["error"] = f"{type(exc).__name__}: {exc}"[:300]
        detail |= self.extra
        try:
            settle_on(self.budget, self.exec_id, gpu_s=gpu_s, tokens=self.tokens, detail=detail)
        except BudgetExceeded as e:
            self.journal.unlink(missing_ok=True)
            if self.outcome == "interrupted":
                return False  # the interrupt goes on; what the job used is entered
            raise e from exc
        self.journal.unlink(missing_ok=True)
        return False
