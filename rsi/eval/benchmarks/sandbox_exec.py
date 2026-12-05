"""Run benchmark solutions in the bubblewrap sandbox (``rsi.verify.sandbox``).

Two harnesses, both started as ``/sandbox/main.py`` by ``run_python``:

``run_calls``
    Loads a candidate module in the sandbox and calls one function (or a
    method of ``Solution()``) once per test input. Each return value is sent
    back in the tagged encoding of ``_wire``; a very large one as a digest.

``run_stdin``
    Runs a candidate program once per test in a fresh child process inside the
    same sandbox, with the test input on stdin, and sends back what it printed.

In both cases only test *inputs* enter the sandbox. Expected outputs stay in
the caller, which does every comparison itself, so the sandbox never produces
a pass/fail signal that generated code could forge. Per-test time limits are
enforced inside the sandbox (SIGALRM / killing the child); the CPU, memory and
wall-clock limits of the sandbox are the hard bound behind them.

``SandboxUnavailable`` (an infrastructure fault) propagates to the caller.
"""
from __future__ import annotations

import inspect
import json
import math
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rsi.eval.benchmarks import _wire
from rsi.verify.sandbox import SandboxLimits, SandboxResult, run_python

MEMORY_MB = 4096  # address space per process; the reference harnesses of EvalPlus and LiveCodeBench allow 4 GB
DIGEST_OVER = 256 << 10  # return values whose encoding is larger are reported as a digest
REPORT_MB = 512  # all results of one run_calls (at most ~DIGEST_OVER per case)
_MAX_CODE_CHARS = 400_000

_CALL_MAIN = r'''
def _main():
    import json, os, signal, sys, time
    nonce = sys.argv[1]
    out_fd = os.dup(1)
    os.dup2(os.open("/dev/null", os.O_WRONLY), 1)
    sys.stdout = open("/dev/null", "w")
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    _pack, _decode, _dumps, _write = encode_or_digest, decode, json.dumps, os.write
    _clock, _timer, _REAL = time.perf_counter, signal.setitimer, signal.ITIMER_REAL

    def emit(obj):
        data = (nonce + _dumps(obj) + "\n").encode()
        while data:
            data = data[_write(out_fd, data):]

    class _Timeout(BaseException):
        pass

    def _on_alarm(signum, frame):
        raise _Timeout()

    signal.signal(signal.SIGALRM, _on_alarm)
    with open("/sandbox/spec.json") as f:
        spec = json.loads(f.read())
    with open("/sandbox/cases.json") as f:
        cases = json.loads(f.read())
    with open("/sandbox/candidate.py") as f:
        src = f.read()
    limits, phases, digest_over = spec["limits"], spec["phases"], spec["digest_over"]
    ns = {"__name__": "candidate"}
    try:
        _timer(_REAL, spec["load_limit"])
        try:
            exec(compile(src, "candidate.py", "exec"), ns)
            if spec["cls"] is None:
                fn = ns[spec["entry"]]
            else:
                fn = getattr(ns[spec["cls"]](), spec["entry"])
        finally:
            _timer(_REAL, 0)
    except BaseException as e:
        emit({"done": True, "load_error": str(type(e).__name__)[:80]})
        return
    stop = False
    for start, end, budget, fail_fast in phases:
        if stop:
            break
        spent = 0.0  # seconds inside the solution; packing the return value is not charged
        for i in range(start, end):
            if spent > budget:
                emit({"i": i, "ok": False, "err": "budget"})
                stop = True
                break
            t0 = _clock()
            try:
                args = _decode(cases[i])
                t0 = _clock()
                _timer(_REAL, limits[i])
                try:
                    value = fn(*args)
                finally:
                    _timer(_REAL, 0)
                elapsed = _clock() - t0
                _timer(_REAL, spec["pack_limit"])
                try:
                    rec = _pack(value, digest_over)
                finally:
                    _timer(_REAL, 0)
                del value
                rec["i"], rec["ok"], rec["t"] = i, True, elapsed
            except _Timeout:
                elapsed = _clock() - t0
                rec = {"i": i, "ok": False, "err": "timeout"}
            except BaseException as e:
                elapsed = _clock() - t0
                rec = {"i": i, "ok": False, "err": str(type(e).__name__)[:80]}
            spent += elapsed
            try:
                emit(rec)
            except BaseException:
                rec = {"i": i, "ok": False, "err": "unserialisable"}
                emit(rec)
            if fail_fast and not rec["ok"]:
                stop = True
                break
    emit({"done": True, "load_error": None})


_main()
'''
_CALL_HARNESS = inspect.getsource(_wire) + _CALL_MAIN

_STDIN_MAIN = r'''
def _main():
    import json, os, resource, subprocess, sys, time
    nonce = sys.argv[1]
    out_fd = os.dup(1)
    os.dup2(os.open("/dev/null", os.O_WRONLY), 1)
    with open("/sandbox/spec.json") as f:
        spec = json.loads(f.read())
    cap, limit, budget = spec["out_cap"], spec["time_limit"], spec["budget"]

    def emit(obj):
        data = (nonce + json.dumps(obj) + "\n").encode()
        while data:
            data = data[os.write(out_fd, data):]

    def limit_child():
        resource.setrlimit(resource.RLIMIT_FSIZE, (cap + 1, cap + 1))

    t_all = time.perf_counter()
    for i in range(spec["n"]):
        if time.perf_counter() - t_all > budget:
            emit({"i": i, "rc": None, "timeout": True, "out": "", "trunc": False, "t": 0.0})
            break
        out_path = "/tmp/.rsi_out_%d" % i
        timed_out = False
        with open("/sandbox/in_%d.txt" % i, "rb") as fin, open(out_path, "wb") as fout:
            t0 = time.perf_counter()
            p = subprocess.Popen(
                [sys.executable, "-s", "-P", "-B", "/sandbox/child.py"], stdin=fin, stdout=fout,
                stderr=subprocess.DEVNULL, preexec_fn=limit_child, close_fds=True, cwd="/tmp",
            )
            try:
                rc = p.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                timed_out = True
                p.kill()
                rc = p.wait()
            elapsed = time.perf_counter() - t0
        with open(out_path, "rb") as f:
            data = f.read(cap + 1)
        os.unlink(out_path)
        emit({"i": i, "rc": rc, "timeout": timed_out, "out": data[:cap].decode("utf-8", "replace"),
              "trunc": len(data) > cap, "t": elapsed})
        if timed_out or rc != 0:
            break
    emit({"done": True})


_main()
'''

# SystemExit is not an error (the LiveCodeBench reference runner swallows it too).
_STDIN_CHILD = r'''
import runpy, sys
try:
    runpy.run_path("/sandbox/candidate.py", run_name="__main__")
except SystemExit:
    pass
finally:
    try:
        sys.stdout.flush()
    except BaseException:
        pass
'''


@dataclass(frozen=True)
class CallRun:
    """Outcome of ``run_calls``. ``results[i]`` is None when case ``i`` was not reached."""

    results: tuple[dict[str, Any] | None, ...]
    load_error: str | None = None
    flags: tuple[str, ...] = ()  # non-empty: the run as a whole is invalid (hard timeout, crash, bad report)
    wall_s: float = 0.0
    killed_by: str | None = None


@dataclass(frozen=True)
class StdinRun:
    """Outcome of ``run_stdin``. ``results[i]`` is None when test ``i`` was not reached."""

    results: tuple[dict[str, Any] | None, ...]
    flags: tuple[str, ...] = ()
    wall_s: float = 0.0
    killed_by: str | None = None


@dataclass(frozen=True)
class Phase:
    """Cases ``[start, end)`` share a time budget.

    With ``fail_fast`` the first failing case ends the whole run (later phases included);
    so does running out of budget.
    """

    start: int
    end: int
    budget_s: float
    fail_fast: bool = False


def _hard_flags(res: SandboxResult, *, finished: bool) -> list[str]:
    flags: list[str] = []
    if res.timed_out:
        flags.append("timeout")
    if res.killed_by:
        flags.append(f"killed:{res.killed_by}")
    if res.exit_status != 0:
        flags.append("sandbox_crash")
    if not flags and not finished:
        flags.append("protocol_violation")
    return flags


def _report_lines(res: SandboxResult, nonce: str) -> list[dict[str, Any]] | None:
    out: list[dict[str, Any]] = []
    for line in res.stdout.split("\n"):
        if not line.startswith(nonce):
            continue
        try:
            rec = json.loads(line[len(nonce):])
        except ValueError:
            return None
        if not isinstance(rec, dict):
            return None
        out.append(rec)
    return out


def run_calls(
    program: str,
    entry: str,
    cases: Sequence[Any],
    *,
    cls: str | None = None,
    time_limits: Sequence[float] | float = 4.0,
    phases: Sequence[Phase] | None = None,
    load_limit_s: float = 10.0,
    memory_mb: int = MEMORY_MB,
    report_mb: int = REPORT_MB,
    digest_over: int | None = DIGEST_OVER,
    pack_allowance_s: float = 300.0,
    hash_seed: int = 0,
) -> CallRun:
    """Call ``entry(*args)`` (or ``cls().entry(*args)``) for every wire-encoded argument list in ``cases``.

    A result is ``{"ok": True, "v": <wire value>, "t": seconds}``, or, when the
    encoded return value would exceed about ``digest_over`` bytes,
    ``{"ok": True, "h": <_wire.digest of the value, or None>, "t": seconds}``, or
    ``{"ok": False, "err": "timeout" | "budget" | <exception type>}``.
    Time limits and phase budgets count the time spent inside the solution;
    ``pack_allowance_s`` is the extra time granted for encoding results (per
    case and in total), which is our cost and not the solution's.
    """
    if not entry.isidentifier() or (cls is not None and not cls.isidentifier()):
        raise ValueError("entry point and class must be identifiers")
    n = len(cases)
    limits = [float(time_limits)] * n if isinstance(time_limits, (int, float)) else [float(t) for t in time_limits]
    if len(limits) != n:
        raise ValueError("one time limit per case is required")
    phases = list(phases) if phases is not None else [Phase(0, n, sum(limits) + 1.0)]
    if len(program) > _MAX_CODE_CHARS:
        return CallRun((None,) * n, load_error="code_too_long", flags=("load_error",))
    budget = (sum(p.budget_s for p in phases) + load_limit_s + max(limits, default=0.0) * len(phases)
              + pack_allowance_s)
    sandbox_limits = SandboxLimits(
        cpu_s=int(math.ceil(budget)) + 2, wall_s=budget + 15.0, memory_mb=memory_mb,
        fsize_mb=report_mb, max_output_bytes=report_mb << 20,
    )
    nonce = secrets.token_hex(16)
    spec = {
        "entry": entry, "cls": cls, "limits": limits, "load_limit": load_limit_s, "digest_over": digest_over,
        "pack_limit": max(1.0, pack_allowance_s),
        "phases": [[p.start, p.end, p.budget_s, p.fail_fast] for p in phases],
    }
    res = run_python(
        _CALL_HARNESS, limits=sandbox_limits,
        files={"candidate.py": program, "cases.json": json.dumps(list(cases)), "spec.json": json.dumps(spec)},
        argv=[nonce], hash_seed=hash_seed,
    )
    results: list[dict[str, Any] | None] = [None] * n
    load_error: str | None = None
    finished = False
    lines = None if res.truncated else _report_lines(res, nonce)
    if lines is None:
        return CallRun(tuple(results), flags=tuple(_hard_flags(res, finished=False)), wall_s=res.wall_s,
                       killed_by=res.killed_by)
    for rec in lines:
        if rec.get("done") is True:
            finished = True
            le = rec.get("load_error")
            load_error = le if isinstance(le, str) else None
            continue
        i = rec.get("i")
        if type(i) is not int or not 0 <= i < n or results[i] is not None or type(rec.get("ok")) is not bool:
            return CallRun((None,) * n, flags=("protocol_violation",), wall_s=res.wall_s, killed_by=res.killed_by)
        results[i] = rec
    flags = _hard_flags(res, finished=finished)
    if load_error is not None:
        flags.append("load_error")
    return CallRun(tuple(results), load_error=load_error, flags=tuple(flags), wall_s=res.wall_s,
                   killed_by=res.killed_by)


def run_stdin(
    program: str,
    inputs: Sequence[str],
    *,
    time_limit_s: float = 6.0,
    out_cap: int = 1 << 20,
    budget_s: float | None = None,
    memory_mb: int = MEMORY_MB,
    hash_seed: int = 0,
) -> StdinRun:
    """Run ``program`` once per input; stop at the first timeout or non-zero exit.

    A result is ``{"rc": int | None, "timeout": bool, "out": str, "trunc": bool, "t": seconds}``.
    ``out_cap`` bounds the bytes returned per test; longer output is cut and marked ``trunc``.
    """
    n = len(inputs)
    if len(program) > _MAX_CODE_CHARS:
        return StdinRun((None,) * n, flags=("code_too_long",))
    budget = budget_s if budget_s is not None else (time_limit_s + 1.0) * n + 5.0
    report_bytes = n * (out_cap * 6 + 256) + 4096  # worst case of JSON string escaping
    sandbox_limits = SandboxLimits(
        cpu_s=int(math.ceil(max(60.0, time_limit_s * 2 + 10))), wall_s=budget + 15.0, memory_mb=memory_mb,
        tmp_mb=max(64, (out_cap >> 20) + 16), fsize_mb=(report_bytes >> 20) + 8, max_output_bytes=report_bytes,
    )
    nonce = secrets.token_hex(16)
    files: dict[str, bytes | str] = {
        "candidate.py": program, "child.py": _STDIN_CHILD,
        "spec.json": json.dumps({"n": n, "time_limit": time_limit_s, "out_cap": out_cap, "budget": budget}),
    }
    for i, text in enumerate(inputs):
        files[f"in_{i}.txt"] = text.encode("utf-8", "surrogatepass")
    res = run_python(_STDIN_MAIN, limits=sandbox_limits, files=files, argv=[nonce], hash_seed=hash_seed)
    results: list[dict[str, Any] | None] = [None] * n
    finished = False
    lines = None if res.truncated else _report_lines(res, nonce)
    if lines is None:
        return StdinRun(tuple(results), flags=tuple(_hard_flags(res, finished=False)), wall_s=res.wall_s,
                        killed_by=res.killed_by)
    for rec in lines:
        if rec.get("done") is True:
            finished = True
            continue
        i = rec.get("i")
        if type(i) is not int or not 0 <= i < n or results[i] is not None or not isinstance(rec.get("out"), str):
            return StdinRun((None,) * n, flags=("protocol_violation",), wall_s=res.wall_s, killed_by=res.killed_by)
        results[i] = rec
    return StdinRun(tuple(results), flags=tuple(_hard_flags(res, finished=finished)), wall_s=res.wall_s,
                    killed_by=res.killed_by)
