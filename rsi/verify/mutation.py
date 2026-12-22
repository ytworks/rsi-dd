"""Mutation testing: can a set of tests tell a correct function from a broken one? (docs/PLAN.md §4.5)

``generate_mutants`` applies small AST edits to a program, one edit per mutant:

comparison          ``<`` -> ``<=`` / ``>=``, ``==`` -> ``!=``, ``in`` -> ``not in``, ...
arithmetic          ``+`` -> ``-``, ``*`` -> ``//`` / ``+``, ``%`` -> ``//``, ... (also augmented assignment)
boolean             ``and`` <-> ``or``, ``not x`` -> ``x``, negated ``if`` / ``while`` / comprehension conditions
constant            ``0`` -> ``1``, ``n`` -> ``0`` / ``-n``, ``True`` <-> ``False``, ``"abc"`` -> ``""``
off_by_one          ``n`` -> ``n ± 1``, ``range(.., stop ± 1)``, slice bounds ± 1, index ± 1
statement_deletion  an assignment, call, ``return``, ``break``, ``continue`` or else-less ``if`` becomes ``pass``

``mutation_score`` runs the program and its mutants on the tests' inputs and reports the
fraction of mutants that the tests kill (a wrong value, an exception, a crash or a timeout
on at least one test). Model-written tests are accepted only above a threshold (0.6).

Everything executes in one sandbox invocation: the harness forks one child per program, so a
mutant that loops forever or dies takes only itself down. As in ``exec_check`` only inputs
enter the sandbox and only type-tagged values leave it; the comparison with the expected
values happens here. A sandbox-level failure makes the whole measurement invalid (score 0).
"""
from __future__ import annotations

import ast
import copy
import inspect
import json
import random
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rsi.store.schemas import content_hash, derive_seed
from rsi.verify import _canon
from rsi.verify.exec_check import HiddenCase
from rsi.verify.sandbox import DEFAULT_LIMITS, SandboxLimits, run_python

VERSION = "1.0.0"
OPERATORS: tuple[str, ...] = ("comparison", "arithmetic", "boolean", "constant", "off_by_one",
                              "statement_deletion")
DEFAULT_MIN_SCORE = 0.6

_PARSE_ERRORS = (SyntaxError, ValueError, RecursionError, MemoryError)


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    operator: str
    lineno: int
    detail: str        # e.g. "< -> <="
    source: str


# --- mutation operators ------------------------------------------------------

_CMP: dict[type, tuple[type, ...]] = {
    ast.Lt: (ast.LtE, ast.GtE), ast.LtE: (ast.Lt, ast.Gt), ast.Gt: (ast.GtE, ast.LtE), ast.GtE: (ast.Gt, ast.Lt),
    ast.Eq: (ast.NotEq,), ast.NotEq: (ast.Eq,), ast.In: (ast.NotIn,), ast.NotIn: (ast.In,),
    ast.Is: (ast.IsNot,), ast.IsNot: (ast.Is,),
}
_ARITH: dict[type, tuple[type, ...]] = {
    ast.Add: (ast.Sub,), ast.Sub: (ast.Add,), ast.Mult: (ast.FloorDiv, ast.Add), ast.FloorDiv: (ast.Mult,),
    ast.Div: (ast.Mult,), ast.Mod: (ast.FloorDiv,), ast.Pow: (ast.Mult,), ast.LShift: (ast.RShift,),
    ast.RShift: (ast.LShift,), ast.BitAnd: (ast.BitOr,), ast.BitOr: (ast.BitAnd,), ast.BitXor: (ast.BitAnd,),
}
_SYMBOL = {
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=", ast.In: "in",
    ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not", ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
    ast.FloorDiv: "//", ast.Div: "/", ast.Mod: "%", ast.Pow: "**", ast.LShift: "<<", ast.RShift: ">>",
    ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^", ast.And: "and", ast.Or: "or",
}
_DELETABLE = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.Return, ast.Break, ast.Continue)
_BLOCKS = (ast.FunctionDef, ast.If, ast.For, ast.While, ast.With, ast.Try, ast.ExceptHandler)

Edit = Callable[[ast.AST], None]


def _is_docstring(stmt: ast.AST) -> bool:
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def _plus(expr: ast.expr, delta: int) -> ast.expr:
    return ast.BinOp(left=expr, op=ast.Add() if delta > 0 else ast.Sub(), right=ast.Constant(value=abs(delta)))


def _is_int_const(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def _set(attr: str, value_of: Callable[[ast.AST], Any]) -> Edit:
    def edit(node: ast.AST) -> None:
        setattr(node, attr, value_of(node))
    return edit


def _set_item(attr: str, index: int, value_of: Callable[[ast.AST], Any]) -> Edit:
    def edit(node: ast.AST) -> None:
        getattr(node, attr)[index] = value_of(node)
    return edit


def _node_edits(node: ast.AST, skip_constant: bool) -> list[tuple[str, str, Edit, int]]:
    """``(operator, detail, edit, line)`` for every mutation of ``node``; ``edit`` changes the node in place."""
    out: list[tuple[str, str, Edit]] = []
    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            for new in _CMP.get(type(op), ()):
                out.append(("comparison", f"{_SYMBOL[type(op)]} -> {_SYMBOL[new]}",
                            _set_item("ops", i, lambda _n, new=new: new())))
    elif isinstance(node, (ast.BinOp, ast.AugAssign)):
        for new in _ARITH.get(type(node.op), ()):
            out.append(("arithmetic", f"{_SYMBOL[type(node.op)]} -> {_SYMBOL[new]}",
                        _set("op", lambda _n, new=new: new())))
    elif isinstance(node, ast.BoolOp):
        new = ast.Or if isinstance(node.op, ast.And) else ast.And
        out.append(("boolean", f"{_SYMBOL[type(node.op)]} -> {_SYMBOL[new]}", _set("op", lambda _n: new())))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        out.append(("boolean", "not x -> x",
                    _set("operand", lambda n: ast.UnaryOp(op=ast.Not(), operand=n.operand))))
    elif isinstance(node, (ast.If, ast.While, ast.IfExp)):
        out.append(("boolean", "condition negated", _set("test", lambda n: ast.UnaryOp(op=ast.Not(), operand=n.test))))
    elif isinstance(node, ast.comprehension):
        for i in range(len(node.ifs)):
            out.append(("boolean", "filter negated",
                        _set_item("ifs", i, lambda n, i=i: ast.UnaryOp(op=ast.Not(), operand=n.ifs[i]))))
    elif isinstance(node, ast.Constant) and not skip_constant:
        v = node.value
        if type(v) is bool:
            out.append(("constant", f"{v} -> {not v}", _set("value", lambda _n: not v)))
        elif type(v) is int:
            out.append(("constant", f"{v} -> {0 if v else 1}", _set("value", lambda _n: 0 if v else 1)))
            if abs(v) > 1:
                out.append(("constant", f"{v} -> {-v}", _set("value", lambda _n: -v)))
            out.append(("off_by_one", f"{v} -> {v + 1}", _set("value", lambda _n: v + 1)))
            out.append(("off_by_one", f"{v} -> {v - 1}", _set("value", lambda _n: v - 1)))
        elif type(v) is float:
            out.append(("constant", f"{v} -> {v + 1.0}", _set("value", lambda _n: v + 1.0)))
        elif type(v) is str:
            new_s = "" if v else "x"
            out.append(("constant", "string emptied" if v else "string filled", _set("value", lambda _n: new_s)))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range" \
            and 1 <= len(node.args) <= 3 and not node.keywords:
        stop = 0 if len(node.args) == 1 else 1
        if not _is_int_const(node.args[stop]) and not isinstance(node.args[stop], ast.Starred):
            for delta in (1, -1):
                out.append(("off_by_one", f"range stop {delta:+d}",
                            _set_item("args", stop, lambda n, d=delta: _plus(n.args[stop], d))))
        if len(node.args) >= 2 and not _is_int_const(node.args[0]) and not isinstance(node.args[0], ast.Starred):
            out.append(("off_by_one", "range start +1", _set_item("args", 0, lambda n: _plus(n.args[0], 1))))
    elif isinstance(node, ast.Slice):
        if node.lower is not None and not _is_int_const(node.lower):
            out.append(("off_by_one", "slice start +1", _set("lower", lambda n: _plus(n.lower, 1))))
        if node.upper is not None and not _is_int_const(node.upper):
            for delta in (1, -1):
                out.append(("off_by_one", f"slice stop {delta:+d}",
                            _set("upper", lambda n, d=delta: _plus(n.upper, d))))
    elif isinstance(node, ast.Subscript) and isinstance(node.slice, (ast.Name, ast.BinOp, ast.Attribute, ast.Call)):
        for delta in (1, -1):
            out.append(("off_by_one", f"index {delta:+d}", _set("slice", lambda n, d=delta: _plus(n.slice, d))))

    deletions: list[tuple[str, str, Edit, int]] = []
    if isinstance(node, _BLOCKS):
        for attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, attr, None)
            if not isinstance(stmts, list):
                continue
            for j, stmt in enumerate(stmts):
                deletable = (isinstance(stmt, _DELETABLE) and not _is_docstring(stmt)
                             and not (isinstance(stmt, ast.AnnAssign) and stmt.value is None)) \
                    or (isinstance(stmt, ast.If) and not stmt.orelse)
                if deletable:
                    kind = type(stmt).__name__.lower()
                    deletions.append(("statement_deletion", f"{kind} deleted",
                                      _set_item(attr, j, lambda n, a=attr, j=j: ast.copy_location(
                                          ast.Pass(), getattr(n, a)[j])), int(stmt.lineno)))
    line = int(getattr(node, "lineno", 0) or 0)
    return [(op, detail, edit, line) for op, detail, edit in out] + deletions


def generate_mutants(program: str, *, max_mutants: int = 40, seed: int = 0,
                     operators: Sequence[str] = OPERATORS) -> list[Mutant]:
    """Distinct single-edit mutants of ``program`` that still compile.

    When more than ``max_mutants`` exist, a seeded sample is drawn round-robin over the
    operators so that every kind of edit is represented. Deterministic for a given seed.
    An unparsable program has no mutants.
    """
    unknown = set(operators) - set(OPERATORS)
    if unknown:
        raise ValueError(f"unknown mutation operators: {sorted(unknown)}")
    try:
        tree = ast.parse(program)
        original = ast.unparse(tree)
    except _PARSE_ERRORS:
        return []
    nodes = list(ast.walk(tree))
    docstrings = {id(stmt.value) for n in nodes if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
                  and n.body and _is_docstring(n.body[0]) for stmt in n.body[:1]}

    by_operator: dict[str, list[Mutant]] = {op: [] for op in OPERATORS}
    seen = {original}
    for idx, node in enumerate(nodes):
        skip = id(node) in docstrings
        for k, (operator, detail, _edit, lineno) in enumerate(_node_edits(node, skip)):
            if operator not in operators:
                continue
            clone = copy.deepcopy(tree)
            target = list(ast.walk(clone))[idx]
            _node_edits(target, skip)[k][2](target)
            ast.fix_missing_locations(clone)
            try:
                source = ast.unparse(clone)
                compile(source, "<mutant>", "exec")
            except (*_PARSE_ERRORS, TypeError):
                continue
            if source in seen:
                continue
            seen.add(source)
            by_operator[operator].append(Mutant(content_hash(source)[:12], operator, lineno, detail,
                                                source + "\n"))
    groups = []
    for op in OPERATORS:
        group = by_operator[op]
        random.Random(derive_seed(seed, "mutants", op)).shuffle(group)
        groups.append(group)
    picked: list[Mutant] = []
    depth = 0
    while len(picked) < max_mutants and any(depth < len(g) for g in groups):
        for g in groups:
            if depth < len(g) and len(picked) < max_mutants:
                picked.append(g[depth])
        depth += 1
    return picked


# --- running many programs on the same inputs --------------------------------

_BATCH_MAIN = r'''
def _run_one(src, entry, cases, enc, dec):
    ns = {"__name__": "candidate"}
    try:
        exec(compile(src, "candidate.py", "exec"), ns)
        fn = ns[entry]
    except BaseException as e:
        return {"status": "load_error", "error": str(type(e).__name__)[:80], "results": []}
    results = []
    for case in cases:
        try:
            value = fn(*dec(case["args"]), **dec(case["kwargs"]))
            results.append({"ok": True, "value": enc(value)})
        except BaseException as e:
            results.append({"ok": False, "error": str(type(e).__name__)[:80]})
    return {"status": "ok", "results": results}


def _main():
    import json, os, select, signal, sys, time
    nonce, entry = sys.argv[1], sys.argv[2]
    per_s, min_s, factor = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    max_bytes, parallel, first_must_pass = int(sys.argv[6]), int(sys.argv[7]), sys.argv[8] == "1"
    sys.argv = sys.argv[:1]
    out_fd = os.dup(1)
    os.dup2(os.open("/dev/null", os.O_WRONLY), 1)
    sys.stdout = open("/dev/null", "w")
    with open("/sandbox/job.json") as f:
        job = json.loads(f.read())
    cases, programs, plan = job["cases"], job["programs"], job["plan"]
    report = [None] * len(plan)
    active = {}
    state = {"limit": per_s, "next": 0}

    def spawn(i):
        src, mine = programs[plan[i][0]], [cases[j] for j in plan[i][1]]
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                os.close(r)
                os.close(out_fd)
                os.close(0)
                for fd in active:
                    os.close(fd)
                data = json.dumps(_run_one(src, entry, mine, encode, decode)).encode()
                view = memoryview(data)
                while len(view):
                    view = view[os.write(w, view):]
                code = 0
            except BaseException:
                pass
            finally:
                os._exit(code)
        os.close(w)
        active[r] = {"i": i, "pid": pid, "t0": time.monotonic(), "chunks": [], "size": 0}

    def finish(r, status):
        st = active.pop(r)
        os.close(r)
        if status is not None:
            try:
                os.kill(st["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
        os.waitpid(st["pid"], 0)
        took = time.monotonic() - st["t0"]
        rec = None
        if status is None:
            try:
                rec = json.loads(b"".join(st["chunks"]))
            except ValueError:
                rec = None
        if not isinstance(rec, dict):
            rec = {"status": status or "crash", "results": []}
        rec["wall_s"] = round(took, 4)
        report[st["i"]] = rec
        if st["i"] == 0 and factor > 0:
            state["limit"] = min(per_s, max(min_s, factor * took + min_s))

    while state["next"] < len(plan) or active:
        # the first entry runs alone: it sets the time limit of the others
        width = 1 if report[0] is None else parallel
        if first_must_pass and report[0] is not None and report[0].get("status") != "ok":
            break                      # nothing else is worth running; the rest stays unreported
        while state["next"] < len(plan) and len(active) < width:
            spawn(state["next"])
            state["next"] += 1
        now = time.monotonic()
        wait = min(st["t0"] + state["limit"] for st in active.values()) - now
        ready = select.select(list(active), [], [], max(0.0, wait))[0]
        for r in ready:
            block = os.read(r, 1 << 16)
            st = active[r]
            if not block:
                finish(r, None)
                continue
            st["size"] += len(block)
            if st["size"] > max_bytes:
                finish(r, "crash")
            else:
                st["chunks"].append(block)
        now = time.monotonic()
        for r, st in list(active.items()):
            if now >= st["t0"] + state["limit"]:
                finish(r, "timeout")
    report = [rec if rec is not None else {"status": "skipped", "results": []} for rec in report]
    os.write(out_fd, (nonce + json.dumps(report) + "\n").encode())


_main()
'''
_BATCH_HARNESS = inspect.getsource(_canon) + _BATCH_MAIN
_STATUSES = ("ok", "load_error", "timeout", "crash", "skipped")


@dataclass(frozen=True)
class ProgramRun:
    status: str                              # ok | load_error | timeout | crash | skipped
    results: tuple[dict[str, Any], ...] = ()  # per case: {"ok": True, "value": enc} | {"ok": False, "error": name}
    wall_s: float = 0.0


@dataclass(frozen=True)
class BatchRun:
    flags: tuple[str, ...]                   # non-empty: the sandbox run itself failed, ``runs`` is empty
    runs: tuple[ProgramRun, ...] = ()


def _valid_result(r: Any) -> bool:
    return isinstance(r, dict) and (
        (r.get("ok") is True and set(r) == {"ok", "value"})
        or (r.get("ok") is False and set(r) == {"ok", "error"} and isinstance(r["error"], str)))


def run_plan(
    programs: Sequence[str],
    entry_point: str,
    inputs: Sequence[Sequence[Any]],
    plan: Sequence[tuple[int, Sequence[int]]],
    *,
    limits: SandboxLimits = DEFAULT_LIMITS,
    per_program_s: float = 2.0,
    min_program_s: float = 0.25,
    adaptive_factor: float = 20.0,
    max_wall_s: float = 120.0,
    parallel: int = 4,
    first_must_pass: bool = False,
    hash_seed: int = 0,
) -> BatchRun:
    """Execute ``plan`` in one sandbox invocation, every entry in a process of its own.

    A plan entry ``(p, [i, j, ...])`` calls ``entry_point(*inputs[i])``, ``entry_point(*inputs[j])``, ...
    of ``programs[p]`` in that order; the result has one ``ProgramRun`` per entry. An entry that
    does not finish (endless loop, crash) is stopped alone and has no results.

    The first entry runs alone and sets the pace: with ``adaptive_factor > 0`` the later ones
    are stopped after ``adaptive_factor * (time of the first) + min_program_s`` seconds (at most
    ``per_program_s``), so mutants that loop forever cost little. After it, up to ``parallel``
    entries run at a time (each needs one of ``limits.max_pids``). With ``first_must_pass`` the
    other entries are ``skipped`` when the first one does not finish normally.
    ``SandboxUnavailable`` propagates.
    """
    if not entry_point.isidentifier():
        raise ValueError(f"entry_point must be an identifier: {entry_point!r}")
    parallel = max(1, min(int(parallel), limits.max_pids - 2))
    for p, idxs in plan:
        if not 0 <= p < len(programs) or any(not 0 <= i < len(inputs) for i in idxs):
            raise ValueError("plan refers to a program or an input that does not exist")
    if not plan:
        return BatchRun(())
    cases = []
    for args in inputs:
        e = {"args": _canon.encode(list(args)), "kwargs": _canon.encode({})}
        if _canon.has_opaque(e):
            raise TypeError("inputs must be plain built-in values")
        cases.append(e)
    nonce = secrets.token_hex(16)
    wall = min(max_wall_s, len(plan) * per_program_s / parallel + per_program_s + 5.0)
    res = run_python(
        _BATCH_HARNESS,
        limits=replace(limits, wall_s=max(limits.wall_s, wall)),
        files={"job.json": json.dumps({"cases": cases, "programs": list(programs),
                                       "plan": [[p, list(idxs)] for p, idxs in plan]})},
        argv=[nonce, entry_point, repr(float(per_program_s)), repr(float(min_program_s)),
              repr(float(adaptive_factor)), str(max(4096, limits.max_output_bytes // (2 * len(plan)))),
              str(parallel), "1" if first_must_pass else "0"],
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
        return BatchRun(tuple(flags))
    lines = [ln for ln in res.stdout.split("\n") if ln.startswith(nonce)]
    report: Any = None
    if len(lines) == 1 and not res.truncated:
        try:
            report = json.loads(lines[0][len(nonce):])
        except ValueError:
            report = None
    if not isinstance(report, list) or len(report) != len(plan):
        return BatchRun(("protocol_violation",))
    runs = []
    for rec, (_, idxs) in zip(report, plan):
        status = rec.get("status") if isinstance(rec, dict) else None
        results = rec.get("results") if isinstance(rec, dict) else None
        wall_s = rec.get("wall_s") if isinstance(rec, dict) else 0.0
        wall_s = float(wall_s) if isinstance(wall_s, (int, float)) else 0.0
        if status not in _STATUSES or not isinstance(results, list):
            runs.append(ProgramRun("crash", (), wall_s))
        elif status == "ok" and (len(results) != len(idxs) or not all(_valid_result(r) for r in results)):
            runs.append(ProgramRun("crash", (), wall_s))
        else:
            runs.append(ProgramRun(status, tuple(results) if status == "ok" else (), wall_s))
    return BatchRun((), tuple(runs))


def run_programs(programs: Sequence[str], entry_point: str, inputs: Sequence[Sequence[Any]],
                 **kwargs: Any) -> BatchRun:
    """Every program on every input, each program in its own process (see ``run_plan``)."""
    everything = list(range(len(inputs)))
    return run_plan(programs, entry_point, inputs, [(p, everything) for p in range(len(programs))], **kwargs)


# --- the score ---------------------------------------------------------------

@dataclass(frozen=True)
class MutantOutcome:
    mutant: Mutant
    killed: bool
    reason: str                  # "" | wrong_answer | runtime_error | timeout | crash | load_error
    failing: tuple[int, ...]     # indices of the tests it fails (empty when it did not finish)
    results: tuple[dict[str, Any], ...] = ()   # raw record per test (empty when it did not finish)


@dataclass(frozen=True)
class MutationReport:
    score: float                 # killed / mutants; 0.0 whenever ``flags`` is non-empty
    n_mutants: int
    n_killed: int
    outcomes: tuple[MutantOutcome, ...]
    flags: tuple[str, ...]
    reference_results: tuple[dict[str, Any], ...] = ()   # raw record per test of the unmutated program
    extra_results: tuple[dict[str, Any] | None, ...] = ()  # unmutated program on each extra input; None = no result

    @property
    def valid(self) -> bool:
        return not self.flags

    def passes(self, min_score: float = DEFAULT_MIN_SCORE) -> bool:
        return self.valid and self.score >= min_score


def failing_tests(results: Sequence[dict[str, Any]], expected: Sequence[Any],
                  float_tol: float = 0.0) -> tuple[tuple[int, ...], str]:
    """Indices of the tests whose record differs from the encoded expected value, and the first reason."""
    failing, reason = [], ""
    for i, (rec, exp) in enumerate(zip(results, expected)):
        if not rec["ok"]:
            failing.append(i)
            reason = reason or "runtime_error"
        elif not _canon.equal(rec["value"], exp, float_tol):
            failing.append(i)
            reason = reason or "wrong_answer"
    return tuple(failing), reason


def mutation_score(
    program: str,
    tests: Sequence[HiddenCase],
    *,
    entry_point: str,
    max_mutants: int = 40,
    seed: int = 0,
    operators: Sequence[str] = OPERATORS,
    extra_inputs: Sequence[Sequence[Any]] = (),
    limits: SandboxLimits = DEFAULT_LIMITS,
    per_program_s: float = 2.0,
    hash_seed: int = 0,
    float_tol: float = 0.0,
) -> MutationReport:
    """Fraction of the mutants of ``program`` that ``tests`` kill.

    The unmutated program must pass every test, otherwise the report is invalid
    (``reference_fails_tests``). ``extra_inputs`` do not count towards the score: the unmutated
    program is run on each of them in a process of its own (``extra_results``), so an input it
    cannot handle costs only that input. Tests with keyword arguments are not supported.
    """
    if not tests:
        raise ValueError("at least one test is required")
    if any(t.kwargs for t in tests):
        raise ValueError("tests with keyword arguments are not supported")
    expected = [_canon.encode(t.expected) for t in tests]
    if any(_canon.has_opaque(e) for e in expected):
        raise TypeError("expected values must be plain built-in values")
    mutants = generate_mutants(program, max_mutants=max_mutants, seed=seed, operators=operators)
    if not mutants:
        return MutationReport(0.0, 0, 0, (), ("no_mutants",))
    n = len(tests)
    inputs = [tuple(t.args) for t in tests] + [tuple(a) for a in extra_inputs]
    on_tests = list(range(n))
    plan = [(p, on_tests) for p in range(len(mutants) + 1)] + [(0, [n + j]) for j in range(len(extra_inputs))]
    batch = run_plan([program, *(m.source for m in mutants)], entry_point, inputs, plan, limits=limits,
                     per_program_s=per_program_s, first_must_pass=True, hash_seed=hash_seed)
    if batch.flags:
        return MutationReport(0.0, len(mutants), 0, (), batch.flags)
    ref = batch.runs[0]
    extra = tuple(r.results[0] if r.status == "ok" else None for r in batch.runs[len(mutants) + 1:])
    if ref.status != "ok":
        return MutationReport(0.0, len(mutants), 0, (), (f"reference_{ref.status}",))
    if failing_tests(ref.results, expected, float_tol)[0]:
        return MutationReport(0.0, len(mutants), 0, (), ("reference_fails_tests",), ref.results, extra)
    outcomes = []
    for m, run in zip(mutants, batch.runs[1:len(mutants) + 1]):
        if run.status != "ok":
            outcomes.append(MutantOutcome(m, True, run.status, ()))
            continue
        failing, reason = failing_tests(run.results, expected, float_tol)
        outcomes.append(MutantOutcome(m, bool(failing), reason, failing, run.results))
    n_killed = sum(o.killed for o in outcomes)
    return MutationReport(n_killed / len(mutants), len(mutants), n_killed, tuple(outcomes), (), ref.results, extra)
