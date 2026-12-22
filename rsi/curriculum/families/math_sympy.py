"""Exact computations checked with SymPy (docs/PLAN.md §4.3 "数学").

The model proposes a problem as one JSON object: a statement in words and a formal definition
in the whitelisted expression language of ``rsi.verify.sympy_check``:

    {"statement": "...", "op": "evaluate", "expr": "binomial(8, 3) - gcd(84, 126)"}
    {"statement": "...", "op": "evaluate", "expr": "x**2 + y/2", "where": {"x": "3", "y": "5"}}
    {"statement": "...", "op": "derivative_at", "expr": "x**3*exp(2*x)", "var": "x", "at": "0"}
    {"statement": "...", "op": "sum", "expr": "k*(k+1)", "var": "k", "from": "1", "to": "20"}
    {"statement": "...", "op": "integral", "expr": "3*x**2 - x", "var": "x", "from": "0", "to": "2"}

The answer is not taken from the model: ``_math_worker`` (a killable subprocess that reuses the
whitelisted parser and the SymPy builder of the verifier, never ``eval``) computes it. A
proposal becomes a task only if that value is a finite rational number of moderate size and
the definition is not already a bare number.

The statement is model-written and unchecked, so the task prompt always shows the formal
definition and says that it is authoritative. Answers must be a plain number (an integer, a
fraction ``p/q`` or a decimal): echoing the expression back is a parse error, not a pass.
Verification is ``sympy_check.check_answer`` (exact rational comparison).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from rsi.curriculum.families.base import (
    Built,
    Candidate,
    ProposalContext,
    ProposalFamily,
    Reject,
    difficulty_word,
    final_answer,
    json_objects,
    make_verdict,
    scale,
)
from rsi.store.schemas import Task, Verdict, content_hash
from rsi.verify import sympy_check
from rsi.verify.sympy_check import AnswerParseError

KIND = "math_value"
TYPE = "math.value"
VERSION = "1.0.0"
OPS = ("evaluate", "derivative_at", "sum", "integral")

MAX_STATEMENT_CHARS = 1_200
MIN_STATEMENT_CHARS = 15
MAX_WHERE = 6


# --- parsing -----------------------------------------------------------------

@dataclass(frozen=True)
class ParsedProblem:
    statement: str
    request: dict[str, Any]       # normalised request for ``_math_worker``
    n_ops: int                    # operations (binary operators and function calls) in the expression


def _norm(text: Any) -> str:
    """Normalised source of an expression of the whitelisted language (raises ``AnswerParseError``)."""
    src = sympy_check.normalize(text)
    sympy_check.parse(src)
    return src.replace(" ", "")


def _count_ops(src: str) -> int:
    return sum(isinstance(n, (ast.BinOp, ast.Call)) for n in ast.walk(sympy_check.parse(src)))


def _is_number(src: str) -> bool:
    """True if the expression is a bare number: a literal, a signed literal or a quotient of two."""
    node = sympy_check.parse(src)

    def lit(n: ast.AST) -> bool:
        if isinstance(n, ast.UnaryOp):
            return lit(n.operand)
        return isinstance(n, ast.Constant)

    return lit(node) or (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                         and lit(node.left) and lit(node.right))


def _is_name(src: str) -> bool:
    return isinstance(sympy_check.parse(src), ast.Name) and src not in sympy_check.CONSTANTS


def parse_proposal(text: str) -> ParsedProblem | str:
    """Parse a proposal, or return the reason it cannot be used."""
    objs = [o for o in json_objects(text) if "expr" in o]
    if not objs:
        return "no_json"
    obj = objs[-1]
    op = obj.get("op", "evaluate")
    if op not in OPS:
        return "unknown_op"
    statement = obj.get("statement")
    if not isinstance(statement, str) or len(statement.strip()) < MIN_STATEMENT_CHARS:
        return "no_statement"
    try:
        req: dict[str, Any] = {"op": op, "expr": _norm(obj["expr"])}
        if op == "evaluate":
            where = obj.get("where") or {}
            if not isinstance(where, dict) or len(where) > MAX_WHERE:
                return "bad_where"
            req["where"] = {}
            for name, value in sorted(where.items()):
                if not isinstance(name, str) or not _is_name(_norm(name)):
                    return "bad_where"
                req["where"][_norm(name)] = _norm(value if isinstance(value, str) else str(value))
        else:
            req["var"] = _norm(obj.get("var"))
            if not _is_name(req["var"]):
                return "bad_variable"
            keys = ("at",) if op == "derivative_at" else ("from", "to")
            for k in keys:
                v = obj.get(k)
                req[k] = _norm(v if isinstance(v, str) else str(v) if type(v) is int else v)
    except AnswerParseError:
        return "bad_expression"
    statement = " ".join(statement.split())[:MAX_STATEMENT_CHARS]
    return ParsedProblem(statement, req, _count_ops(req["expr"]))


# --- prompts -----------------------------------------------------------------

def formal_definition(req: dict[str, Any]) -> str:
    op, expr = req["op"], req["expr"]
    if op == "evaluate":
        where = ", ".join(f"{k} = {v}" for k, v in req.get("where", {}).items())
        return f"the value of\n    {expr}" + (f"\nwhere {where}" if where else "")
    var = req["var"]
    if op == "derivative_at":
        return f"the derivative with respect to {var} of\n    {expr}\nevaluated at {var} = {req['at']}"
    if op == "sum":
        return f"the sum, for every integer {var} from {req['from']} to {req['to']} (both included), of\n    {expr}"
    return f"the definite integral, for {var} from {req['from']} to {req['to']}, of\n    {expr}"


_NOTATION = (
    "Notation: `**` is exponentiation and `*` multiplication; `sqrt`, `exp`, `sin`, ... are the usual functions; "
    "`log(x)` and `ln(x)` are the natural logarithm and `log(x, b)` the logarithm to base b; `binomial(n, k)`, "
    "`factorial(n)`, `gcd`, `lcm`, `floor`, `ceiling`, `abs` and `root(x, n)` (n-th root) have their usual "
    "meaning; `pi` and `E` are the constants."
)


def task_prompt(statement: str, req: dict[str, Any]) -> str:
    return (
        f"{statement.strip()}\n\n"
        "The quantity asked for is defined exactly as follows; where the description above differs from it, "
        f"this definition is what counts. Compute {formal_definition(req)}\n\n"
        f"{_NOTATION}\n\n"
        "The result is a rational number. Give it exactly, as a single integer or fraction, on the last line in "
        "the form `Answer: <number>` (for example `Answer: 42` or `Answer: -7/3`). An unevaluated expression is "
        "not accepted."
    )


def build_prompt(*, difficulty: float, capability_hint: str = "", examples: Sequence[Any] = ()) -> str:
    lo, hi = scale(difficulty, 2, 6), scale(difficulty, 4, 14)
    parts = [
        "You are writing mathematics exercises for yourself. The answer of each exercise is computed by a "
        "computer algebra system from a formal definition, so write only what can be computed exactly.\n\n"
        "Write ONE new exercise as a single JSON object with the keys\n"
        '- "statement": the exercise in words (one to four sentences; a word problem or a direct question),\n'
        '- "op": one of "evaluate", "derivative_at", "sum", "integral",\n'
        '- "expr": the expression, and depending on "op":\n'
        '    "evaluate": optionally "where": {"x": "3", ...} giving a value to every letter in the expression;\n'
        '    "derivative_at": "var" and "at" (derivative of expr with respect to var, at var = at);\n'
        '    "sum": "var", "from", "to" (sum of expr for the integers var = from..to, at most 2000 terms);\n'
        '    "integral": "var", "from", "to" (definite integral of expr).\n\n'
        "Expression language: integers, decimals, + - * / ** and parentheses, the constants pi and E, letters as "
        "variables, and the functions sqrt, cbrt, root(x, n), exp, log (natural; log(x, b) for base b), ln, sin, "
        "cos, tan, asin, acos, atan, sinh, cosh, tanh, abs, factorial, binomial(n, k), gcd, lcm, floor, ceiling. "
        "Nothing else.\n\n"
        "Rules:\n"
        "- The exact result must be a rational number (an integer or a fraction), not a huge one. Results that "
        "are irrational, undefined or that the system cannot compute are discarded.\n"
        f"- The expression needs {lo} to {hi} operations; a bare number is not an exercise.\n"
        "- The statement must describe exactly the quantity the formal definition computes.\n"
        "- The exercise must differ in idea from the examples below.\n\n"
        f"Target difficulty: {difficulty:.2f} on a scale from 0 to 1 ({difficulty_word(difficulty)}): harder "
        "exercises need more steps and more care (nested functions, cancellations, combinatorial identities), "
        "not bigger numbers.",
    ]
    if capability_hint.strip():
        parts.append(f"\nWhat is known about the solver: {capability_hint.strip()}")
    shown = [e for e in examples if isinstance(e, dict) and e.get("statement")]
    if shown:
        parts.append("\n\nExercises that already exist (do not repeat them):")
        for e in shown:
            parts.append(f"\n- {e['statement'][:300]}")
    parts.append("\n\nReply with the JSON object only.")
    return "".join(parts)


# --- computing (subprocess) --------------------------------------------------

def _worker_limits() -> None:  # pragma: no cover - runs in the child
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def compute_value(request: dict[str, Any], *, timeout_s: float = 20.0) -> dict[str, Any]:
    """``{"status": "ok", "value": "p/q"}`` or ``{"status": reason}`` (see ``_math_worker``)."""
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "PYTHONPATH", "LANG", "LC_ALL")}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "rsi.curriculum.families._math_worker"], input=json.dumps(request).encode(),
            capture_output=True, timeout=timeout_s, env=env, preexec_fn=_worker_limits, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    if proc.returncode != 0:
        return {"status": "worker_crash"}
    try:
        out = json.loads(proc.stdout)
        if not isinstance(out, dict) or not isinstance(out.get("status"), str):
            raise ValueError
    except ValueError:
        return {"status": "worker_crash"}
    return out


# --- the family --------------------------------------------------------------

def plain_number(answer: str) -> bool:
    """True if ``answer`` is a number and not an expression: ``12``, ``-7/3``, ``0.25``, ``\\frac{7}{3}``."""
    try:
        src = sympy_check.normalize(answer)
        return _is_number(src)
    except AnswerParseError:
        return False


class MathSympyFamily(ProposalFamily):
    name = "math_sympy"
    domain = "math"
    kinds = (KIND,)
    flag_text: ClassVar[Mapping[str, str]] = {
        "not_a_number": "The answer must be a single number (an integer or a fraction such as -7/3), not an "
                        "expression that still has to be evaluated.",
        "parse_error": "The last line could not be read as a number in the required answer format.",
    }

    def __init__(self, *, timeout_s: float = 20.0, min_ops: int = 2):
        self.timeout_s = timeout_s
        self.min_ops = min_ops

    def build_prompt(self, *, difficulty: float, capability_hint: str, examples: Sequence[Any],
                     call_seed: int) -> str:
        return build_prompt(difficulty=difficulty, capability_hint=capability_hint, examples=examples)

    def parse(self, text: str, *, call_seed: int) -> Candidate | str:
        parsed = parse_proposal(text)
        if isinstance(parsed, str):
            return parsed
        return Candidate(json.dumps(parsed.request, sort_keys=True), parsed)

    def build(self, cand: Candidate, ctx: ProposalContext) -> Built | Reject:
        p: ParsedProblem = cand.payload
        req = p.request
        min_ops = self.min_ops if req["op"] == "evaluate" else 1
        if _is_number(req["expr"]) or p.n_ops < min_ops:
            return Reject("invalid:trivial", (f"operations={p.n_ops}",))
        res = compute_value(req, timeout_s=self.timeout_s)
        if res["status"] != "ok":
            return Reject(f"invalid:{res['status']}")
        expected = res["value"]
        if not plain_number(expected):                       # the worker's contract; checked, not assumed
            return Reject("invalid:worker_crash")
        spec = {"type": TYPE, "version": VERSION, "request": req, "expected": expected}
        task = Task(
            task_id="math-" + content_hash({"kind": KIND, "spec": spec}), gen=ctx.gen, domain=self.domain, kind=KIND,
            prompt=task_prompt(p.statement, req), verifier_spec=spec, proposer_ckpt=ctx.ckpt, seed=ctx.seed,
            novelty=ctx.novelty, est_difficulty=ctx.difficulty,
        )
        return Built([task], {"statement": p.statement}, (f"operations={p.n_ops}",))

    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "") -> Verdict:
        spec = self._spec(task, TYPE)
        line = final_answer(attempt_text)
        evidence = {"expected": spec["expected"], "answer": line}
        if line is None:
            return make_verdict(attempt_id, sympy_check.VERIFIER_ID, sympy_check.VERSION, False, evidence,
                                ["no_answer"])
        try:
            src = sympy_check.normalize(line)
            sympy_check.parse(src)
        except AnswerParseError:
            return make_verdict(attempt_id, sympy_check.VERIFIER_ID, sympy_check.VERSION, False, evidence,
                                ["parse_error"])
        if not _is_number(src):
            return make_verdict(attempt_id, sympy_check.VERIFIER_ID, sympy_check.VERSION, False, evidence,
                                ["not_a_number"])
        return sympy_check.check_answer(attempt_id, line, spec["expected"])
