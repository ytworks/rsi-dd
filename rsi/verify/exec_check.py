"""Execution-based verifiers built on the sandbox.

``check_hidden_tests``
    Runs a candidate function against test cases supplied by the caller. Only
    the *inputs* enter the sandbox. The harness serialises each return value
    with a strict type-tagged encoding (``_canon``) and the comparison with the
    expected values happens here, outside the sandbox. The sandbox never emits
    a pass/fail signal, so faking output, patching builtins or returning an
    object whose ``__eq__`` is always true cannot produce a pass: the only way
    to pass is to output the right values for inputs the model has not seen.

``check_program_input`` / ``run_program_input``
    AZR-style validity of a ``(program, input)`` pair: the program passes the
    static policy (no forbidden imports or escape-hatch names), runs without
    error, returns a value of plain built-in types, and returns the same value
    in two independent runs with different hash seeds.

The static policy is a cheap first filter and an explicit rule ("submissions
that reach for the OS fail"); containment is the sandbox's job.

A sandbox timeout, crash or protocol violation is always a fail.
``SandboxUnavailable`` (an infrastructure fault, not a model fault) propagates.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import secrets
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rsi.store.schemas import Verdict, content_hash
from rsi.verify import _canon
from rsi.verify.sandbox import (
    DEFAULT_LIMITS,
    SANDBOX_ID,
    SANDBOX_VERSION,
    SandboxLimits,
    SandboxResult,
    run_python,
)

HIDDEN_TESTS_ID = "exec.hidden_tests"
PROGRAM_INPUT_ID = "exec.program_input"
VERSION = f"1.0.0+{SANDBOX_ID}-{SANDBOX_VERSION}"

DEFAULT_FORBIDDEN_MODULES: frozenset[str] = frozenset({
    # OS, processes, files
    "os", "sys", "subprocess", "shutil", "pathlib", "tempfile", "glob", "fnmatch", "io",
    "posix", "posixpath", "pwd", "grp", "resource", "fcntl", "pty", "tty", "termios", "mmap",
    "signal", "platform", "sysconfig", "site", "atexit", "faulthandler",
    # network
    "socket", "ssl", "select", "selectors", "asyncio", "http", "urllib", "ftplib", "smtplib",
    "poplib", "imaplib", "telnetlib", "xmlrpc", "socketserver", "requests", "httpx",
    # concurrency
    "multiprocessing", "threading", "concurrent", "_thread",
    # interpreter internals and dynamic code
    "builtins", "importlib", "imp", "runpy", "code", "codeop", "ctypes", "gc", "inspect",
    "traceback", "pickle", "marshal", "shelve", "dbm", "pkgutil", "zipimport", "types",
    # nondeterminism
    "random", "secrets", "time", "datetime", "uuid",
    # tooling that should not appear in a submission
    "pytest", "unittest", "doctest", "pdb", "rsi",
})
FORBIDDEN_NAMES: frozenset[str] = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "__builtins__", "__loader__", "__spec__", "exit", "quit",
})
FORBIDDEN_ATTRS: frozenset[str] = frozenset({
    "__class__", "__bases__", "__base__", "__mro__", "__subclasses__", "__globals__",
    "__builtins__", "__code__", "__closure__", "__dict__", "__getattribute__", "__import__",
    "__loader__", "__spec__", "__reduce__", "__reduce_ex__", "__traceback__", "__self__",
    "__func__", "__wrapped__", "__module__", "tb_frame", "f_globals", "f_builtins", "f_back",
    "f_locals", "gi_frame", "cr_frame", "ag_frame",
})

_MAX_CODE_CHARS = 100_000


@dataclass(frozen=True)
class HiddenCase:
    """One hidden test: ``entry_point(*args, **kwargs)`` must return ``expected``."""
    args: tuple[Any, ...] = ()
    expected: Any = None
    kwargs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProgramInputOutcome:
    verdict: Verdict
    output: Any = None  # the program's return value when the verdict passed


def static_scan(code: str, forbidden_modules: Iterable[str] = DEFAULT_FORBIDDEN_MODULES) -> tuple[str, ...]:
    """Flags for policy violations found in the AST (empty tuple = clean)."""
    if len(code) > _MAX_CODE_CHARS:
        return ("code_too_long",)
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ("syntax_error",)
    forbidden = frozenset(forbidden_modules)
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = ["rsi"] if node.level else [node.module or ""]
        else:
            mods = []
        for m in mods:
            top = m.split(".")[0]
            if top in forbidden:
                flags.add(f"forbidden_import:{top}")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            flags.add(f"forbidden_name:{node.id}")
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            flags.add(f"forbidden_attr:{node.attr}")
    return tuple(sorted(flags))


# --- sandbox harness ---------------------------------------------------------

_HARNESS_MAIN = r'''
def _main():
    import io, json, os, sys
    nonce, entry = sys.argv[1], sys.argv[2]
    dumps, loads, write, enc, dec = json.dumps, json.loads, os.write, encode, decode
    out_fd = os.dup(1)
    os.dup2(os.open("/dev/null", os.O_WRONLY), 1)
    sys.stdout = open("/dev/null", "w")
    with open("/sandbox/cases.json") as f:
        cases = loads(f.read())
    with open("/sandbox/candidate.py") as f:
        src = f.read()
    report = {"load_error": None, "results": []}
    ns = {"__name__": "candidate"}
    try:
        exec(compile(src, "candidate.py", "exec"), ns)
        fn = ns[entry]
    except BaseException as e:
        report["load_error"] = str(type(e).__name__)[:80]
    else:
        for case in cases:
            try:
                value = fn(*dec(case["args"]), **dec(case["kwargs"]))
                rec = {"ok": True, "value": enc(value)}
            except BaseException as e:
                rec = {"ok": False, "error": str(type(e).__name__)[:80]}
            report["results"].append(rec)
    write(out_fd, (nonce + dumps(report) + "\n").encode())


_main()
'''
_HARNESS = inspect.getsource(_canon) + _HARNESS_MAIN


@dataclass(frozen=True)
class _Run:
    sandbox: SandboxResult
    flags: tuple[str, ...]            # non-empty = the run itself is invalid
    load_error: str | None = None
    results: tuple[dict[str, Any], ...] = ()

    def summary(self) -> dict[str, Any]:
        return {
            "exit_status": self.sandbox.exit_status,
            "timed_out": self.sandbox.timed_out,
            "killed_by": self.sandbox.killed_by,
            "flags": list(self.flags),
            "load_error": self.load_error,
            "results": list(self.results),
        }


def _run_cases(
    code: str, entry_point: str, cases: Sequence[tuple[Sequence[Any], Mapping[str, Any]]],
    limits: SandboxLimits, hash_seed: int,
) -> _Run:
    enc_cases = []
    for args, kwargs in cases:
        e = {"args": _canon.encode(list(args)), "kwargs": _canon.encode(dict(kwargs))}
        if _canon.has_opaque(e):
            raise TypeError("test inputs must be plain built-in values")
        enc_cases.append(e)
    nonce = secrets.token_hex(16)
    res = run_python(
        _HARNESS,
        limits=limits,
        files={"candidate.py": code, "cases.json": json.dumps(enc_cases)},
        argv=[nonce, entry_point],
        hash_seed=hash_seed,
    )
    flags: list[str] = []
    if res.timed_out:
        flags.append("timeout")
    if res.killed_by:
        flags.append(f"killed:{res.killed_by}")
    if res.exit_status != 0:
        flags.append("sandbox_crash")
    if flags:
        return _Run(res, tuple(flags))

    lines = [ln for ln in res.stdout.split("\n") if ln.startswith(nonce)]
    report: Any = None
    if len(lines) == 1 and not res.truncated:
        try:
            report = json.loads(lines[0][len(nonce):])
        except ValueError:
            report = None
    valid = (
        isinstance(report, dict)
        and set(report) == {"load_error", "results"}
        and isinstance(report["results"], list)
        and (report["load_error"] is None or isinstance(report["load_error"], str))
        and all(
            isinstance(r, dict) and (
                (r.get("ok") is True and set(r) == {"ok", "value"})
                or (r.get("ok") is False and set(r) == {"ok", "error"} and isinstance(r["error"], str))
            )
            for r in report["results"]
        )
    )
    if not valid:
        return _Run(res, ("protocol_violation",))
    if report["load_error"] is not None:
        return _Run(res, ("load_error",), load_error=report["load_error"])
    if len(report["results"]) != len(cases):
        return _Run(res, ("protocol_violation",))
    return _Run(res, (), results=tuple(report["results"]))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _verdict(attempt_id: str, vid: str, passed: bool, evidence: dict[str, Any], flags: Iterable[str]) -> Verdict:
    uniq = tuple(dict.fromkeys(flags))
    return Verdict(
        attempt_id=attempt_id, passed=passed, verifier_id=vid, verifier_version=VERSION,
        evidence_hash=content_hash(evidence), flags=uniq,
    )


def _check_entry_point(entry_point: str) -> None:
    if not entry_point.isidentifier():
        raise ValueError(f"entry_point must be an identifier: {entry_point!r}")


# --- verifiers ---------------------------------------------------------------

def check_hidden_tests(
    attempt_id: str,
    code: str,
    entry_point: str,
    tests: Sequence[HiddenCase],
    *,
    limits: SandboxLimits = DEFAULT_LIMITS,
    float_tol: float = 0.0,
    forbidden_modules: Iterable[str] | None = DEFAULT_FORBIDDEN_MODULES,
) -> Verdict:
    """Pass iff ``entry_point`` returns the expected value for every hidden case.

    ``forbidden_modules=None`` disables the static policy (the sandbox still
    contains the code). ``float_tol`` > 0 compares floats with that relative
    and absolute tolerance.
    """
    _check_entry_point(entry_point)
    if not tests:
        raise ValueError("at least one hidden test is required")
    expected = [_canon.encode(t.expected) for t in tests]
    if any(_canon.has_opaque(e) for e in expected):
        raise TypeError("expected values must be plain built-in values")
    evidence: dict[str, Any] = {
        "code": _sha(code), "entry_point": entry_point, "float_tol": float_tol,
        "tests": content_hash([
            [_canon.encode(list(t.args)), _canon.encode(dict(t.kwargs)), e]
            for t, e in zip(tests, expected)
        ]),
    }
    if forbidden_modules is not None:
        static = static_scan(code, forbidden_modules)
        evidence["static"] = list(static)
        if static:
            return _verdict(attempt_id, HIDDEN_TESTS_ID, False, evidence, static)

    run = _run_cases(code, entry_point, [(t.args, t.kwargs) for t in tests], limits, hash_seed=0)
    evidence["run"] = run.summary()
    if run.flags:
        return _verdict(attempt_id, HIDDEN_TESTS_ID, False, evidence, run.flags)
    flags: list[str] = []
    for rec, exp in zip(run.results, expected):
        if not rec["ok"]:
            flags.append("runtime_error")
        elif not _canon.equal(rec["value"], exp, float_tol):
            flags.append("unsupported_output_type" if _canon.has_opaque(rec["value"]) else "wrong_answer")
    return _verdict(attempt_id, HIDDEN_TESTS_ID, not flags, evidence, flags)


def run_program_input(
    attempt_id: str,
    program: str,
    args: Sequence[Any],
    *,
    entry_point: str = "f",
    limits: SandboxLimits = DEFAULT_LIMITS,
    forbidden_modules: Iterable[str] = DEFAULT_FORBIDDEN_MODULES,
) -> ProgramInputOutcome:
    """AZR validity check; also returns the program's output when valid."""
    _check_entry_point(entry_point)
    enc_args = _canon.encode(list(args))
    if _canon.has_opaque(enc_args):
        raise TypeError("program inputs must be plain built-in values")
    evidence: dict[str, Any] = {"program": _sha(program), "entry_point": entry_point, "args": enc_args}
    static = static_scan(program, forbidden_modules)
    evidence["static"] = list(static)
    if static:
        return ProgramInputOutcome(_verdict(attempt_id, PROGRAM_INPUT_ID, False, evidence, static))

    values = []
    for i, seed in enumerate((1, 2)):
        run = _run_cases(program, entry_point, [(args, {})], limits, hash_seed=seed)
        evidence[f"run{i}"] = run.summary()
        flags = list(run.flags)
        if not flags:
            rec = run.results[0]
            if not rec["ok"]:
                flags.append("runtime_error")
            elif _canon.has_opaque(rec["value"]):
                flags.append("unsupported_output_type")
        if flags:
            return ProgramInputOutcome(_verdict(attempt_id, PROGRAM_INPUT_ID, False, evidence, flags))
        values.append(run.results[0]["value"])
    if values[0] != values[1]:
        return ProgramInputOutcome(_verdict(attempt_id, PROGRAM_INPUT_ID, False, evidence, ["nondeterministic"]))
    return ProgramInputOutcome(_verdict(attempt_id, PROGRAM_INPUT_ID, True, evidence, ()), _canon.decode(values[0]))


def check_program_input(attempt_id: str, program: str, args: Sequence[Any], **kwargs: Any) -> Verdict:
    """AZR validity of a ``(program, input)`` pair. See ``run_program_input``."""
    return run_program_input(attempt_id, program, args, **kwargs).verdict
