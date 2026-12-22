"""Compare a model's final answer string with an expected value.

Nothing in the answer is ever passed to ``eval``/``sympify``/``parse_expr``.
The string is normalised (a little LaTeX, ``^``, implicit ``2x``), parsed with
``ast.parse`` and walked with a whitelist: numbers, names, ``+ - * / **``,
unary sign and calls to the functions in ``FUNCTIONS``. Anything else is a
parse error, and a parse error is a fail.

Two stages:

1. Exact rational arithmetic in-process (``fractions.Fraction``) when both
   sides are plain numbers. Powers are size-bounded before they are computed.
2. Otherwise a worker subprocess (``rsi.verify._sympy_worker``) builds SymPy
   objects from the same whitelisted AST and decides ``answer - expected == 0``.
   The worker runs under CPU/memory rlimits and is killed at ``timeout_s``;
   a timeout or an undecided comparison is a fail.

``expected`` may be an ``int``, a ``Fraction`` or an expression string.
Decimal literals are exact ("0.5" equals 1/2). "x = 5" is read as "5".
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from typing import Any

from rsi.store.schemas import Verdict, content_hash

VERIFIER_ID = "math.sympy_answer"
VERSION = "1.0.0"

MAX_CHARS = 400
MAX_NODES = 200
MAX_DEPTH = 40
MAX_POW_BITS = 20_000     # bound on the size of an integer power
MAX_FACTORIAL = 2_000
CONSTANTS = ("pi", "E", "I", "oo")
FUNCTIONS = (
    "sqrt", "cbrt", "exp", "log", "ln", "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "abs", "Abs", "factorial", "binomial", "gcd", "lcm",
    "floor", "ceiling", "Rational", "root",
)
_DECIMAL_RE = re.compile(r"^(\d[\d_]{0,60})?\.?\d{0,60}([eE][-+]?\d{1,3})?$")
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")


class AnswerParseError(ValueError):
    pass


# --- normalisation and parsing ----------------------------------------------

def _strip_braced(s: str, macro: str, fmt: str, n_args: int) -> str:
    """Rewrite ``\\macro{a}{b}`` using ``fmt`` (positional ``{0}``, ``{1}``)."""
    while True:
        i = s.find(macro + "{")
        if i < 0:
            return s
        pos, args = i + len(macro), []
        for _ in range(n_args):
            if pos >= len(s) or s[pos] != "{":
                raise AnswerParseError("malformed LaTeX")
            depth, j = 0, pos
            while j < len(s):
                depth += s[j] == "{"
                depth -= s[j] == "}"
                if depth == 0:
                    break
                j += 1
            else:
                raise AnswerParseError("unbalanced braces")
            args.append(s[pos + 1:j])
            pos = j + 1
        s = s[:i] + fmt.format(*args) + s[pos:]


def normalize(text: str) -> str:
    if not isinstance(text, str):
        raise AnswerParseError("answer is not a string")
    if len(text) > MAX_CHARS:
        raise AnswerParseError("answer too long")
    s = text.strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _strip_braced(s, "\\boxed", "{0}", 1)
    s = _strip_braced(s, "\\frac", "(({0})/({1}))", 2)
    s = _strip_braced(s, "\\sqrt", "sqrt({0})", 1)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi").replace("\\infty", "oo")
    s = s.replace("−", "-").replace("×", "*").replace("÷", "/").replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    s = s.strip().rstrip(".").strip()
    m = re.match(r"^[A-Za-z][A-Za-z0-9_]{0,15}\s*=(?!=)\s*(.+)$", s, re.DOTALL)
    if m:
        s = m.group(1)
    # implicit multiplication: "2x", "3(x+1)", ")(" — but not the exponent in "2e5"
    s = re.sub(r"(\d)\s*(?![eE][-+]?\d)([A-Za-z(])", r"\1*\2", s)
    s = re.sub(r"\)\s*\(", ")*(", s)
    if not s or "\\" in s or "\n" in s:
        raise AnswerParseError("unsupported syntax")
    return s


_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_UNARY = (ast.UAdd, ast.USub)


def parse(text: str) -> ast.expr:
    """Normalise and parse; raise ``AnswerParseError`` unless every node is whitelisted."""
    s = normalize(text)
    try:
        tree = ast.parse(s, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise AnswerParseError("not an expression") from e
    count = 0

    def visit(node: ast.AST, depth: int) -> None:
        nonlocal count
        count += 1
        if count > MAX_NODES or depth > MAX_DEPTH:
            raise AnswerParseError("expression too large")
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise AnswerParseError("unsupported literal")
        elif isinstance(node, ast.Name):
            if not _NAME_RE.match(node.id) or node.id in FUNCTIONS:
                raise AnswerParseError("unsupported name")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, _BINOPS):
            visit(node.left, depth + 1)
            visit(node.right, depth + 1)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, _UNARY):
            visit(node.operand, depth + 1)
        elif isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS) or node.keywords:
                raise AnswerParseError("unsupported call")
            if not 1 <= len(node.args) <= 2:
                raise AnswerParseError("unsupported call")
            for a in node.args:
                visit(a, depth + 1)
        else:
            raise AnswerParseError(f"unsupported syntax: {type(node).__name__}")

    visit(tree.body, 0)
    return tree.body


def _literal(node: ast.Constant, src: str) -> Fraction:
    if type(node.value) is int:
        return Fraction(node.value)
    seg = ast.get_source_segment(src, node) or ""
    if not _DECIMAL_RE.match(seg):  # also keeps exponents small before Fraction() expands them
        raise AnswerParseError("unsupported literal")
    try:
        value = Fraction(seg.replace("_", ""))  # exact decimal, not the binary float
    except (ValueError, ZeroDivisionError) as e:
        raise AnswerParseError("unsupported literal") from e
    if max(abs(value.numerator), value.denominator).bit_length() > MAX_POW_BITS:
        raise AnswerParseError("number too large")
    return value


def _pow_ok(base: Fraction, exp: Fraction) -> bool:
    if exp.denominator != 1:
        return False
    size = max(abs(base.numerator), base.denominator).bit_length()
    return abs(exp.numerator) * max(size, 1) <= MAX_POW_BITS


def to_fraction(node: ast.expr, src: str) -> Fraction | None:
    """Exact value if the expression is rational arithmetic, else ``None``."""
    if isinstance(node, ast.Constant):
        return _literal(node, src)
    if isinstance(node, ast.UnaryOp):
        v = to_fraction(node.operand, src)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
    if isinstance(node, ast.BinOp):
        a, b = to_fraction(node.left, src), to_fraction(node.right, src)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            if b == 0:
                raise AnswerParseError("division by zero")
            return a / b
        if a == 0 and b < 0:
            raise AnswerParseError("division by zero")
        if not _pow_ok(a, b):
            if b.denominator == 1:
                raise AnswerParseError("power too large")
            return None
        return a ** b.numerator
    return None


# --- comparison --------------------------------------------------------------

def _worker_limits() -> None:  # pragma: no cover - runs in the child
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _symbolic_equal(answer: str, expected: str, timeout_s: float) -> tuple[bool, str | None]:
    """(equal, flag). Runs the SymPy comparison in a killable subprocess."""
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "PYTHONPATH", "LANG", "LC_ALL")}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "rsi.verify._sympy_worker"],
            input=json.dumps({"a": answer, "b": expected}).encode(),
            capture_output=True, timeout=timeout_s, env=env, preexec_fn=_worker_limits, check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode != 0:
        return False, "worker_crash"
    try:
        out = json.loads(proc.stdout)
        result = out["result"]
    except (ValueError, KeyError, TypeError):
        return False, "worker_crash"
    if result == "equal":
        return True, None
    return False, {"different": "wrong_answer", "undecided": "undecided"}.get(result, "parse_error")


def check_answer(
    attempt_id: str,
    answer: str,
    expected: int | Fraction | str,
    *,
    timeout_s: float = 10.0,
) -> Verdict:
    """Pass iff ``answer`` is provably equal to ``expected``."""
    if isinstance(expected, bool) or not isinstance(expected, (int, Fraction, str)):
        raise TypeError("expected must be int, Fraction or an expression string")
    exp_src = normalize(expected if isinstance(expected, str) else str(expected))
    exp_node = parse(exp_src)             # a malformed *expected* is the caller's bug: raise
    exp_val = to_fraction(exp_node, exp_src)

    evidence: dict[str, Any] = {"answer": answer if isinstance(answer, str) else None, "expected": exp_src}
    passed, flag, stage = False, None, "parse"
    try:
        ans_src = normalize(answer)
        ans_node = parse(ans_src)
        ans_val = to_fraction(ans_node, ans_src)
    except AnswerParseError:
        flag = "parse_error"
    else:
        evidence["normalized"] = ans_src
        if ans_val is not None and exp_val is not None:
            stage = "rational"
            passed = ans_val == exp_val
            flag = None if passed else "wrong_answer"
        else:
            stage = "symbolic"
            passed, flag = _symbolic_equal(ans_src, exp_src, timeout_s)
    evidence.update(stage=stage, passed=passed, flag=flag)
    return Verdict(
        attempt_id=attempt_id, passed=passed, verifier_id=VERIFIER_ID, verifier_version=VERSION,
        evidence_hash=content_hash(evidence), flags=(flag,) if flag else (),
    )
