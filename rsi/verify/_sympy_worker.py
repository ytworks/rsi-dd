"""Subprocess side of ``sympy_check``: decide whether two expressions are equal.

Reads ``{"a": str, "b": str}`` (already normalised) from stdin and prints
``{"result": "equal" | "different" | "undecided" | "parse_error"}``.
Expressions are rebuilt from the whitelisted AST; nothing is evaluated as code.
"""
from __future__ import annotations

import ast
import json
import sys

import sympy as sp

from rsi.verify.sympy_check import MAX_FACTORIAL, MAX_POW_BITS, AnswerParseError, _literal, parse

_CONSTANTS = {"pi": sp.pi, "E": sp.E, "I": sp.I, "oo": sp.oo}
_FUNCS = {
    "sqrt": sp.sqrt, "cbrt": sp.cbrt, "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos,
    "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "abs": sp.Abs,
    "Abs": sp.Abs, "factorial": sp.factorial, "binomial": sp.binomial, "gcd": sp.gcd,
    "lcm": sp.lcm, "floor": sp.floor, "ceiling": sp.ceiling, "Rational": sp.Rational,
    "root": sp.root,
}
_ARITY = {"log": (1, 2), "binomial": (2, 2), "gcd": (2, 2), "lcm": (2, 2), "Rational": (1, 2), "root": (2, 2)}


def build(node: ast.expr, src: str) -> sp.Expr:
    if isinstance(node, ast.Constant):
        f = _literal(node, src)
        return sp.Rational(f.numerator, f.denominator)
    if isinstance(node, ast.Name):
        return _CONSTANTS[node.id] if node.id in _CONSTANTS else sp.Symbol(node.id)
    if isinstance(node, ast.UnaryOp):
        v = build(node.operand, src)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = build(node.left, src), build(node.right, src)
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
        if a.is_Rational and b.is_Integer:
            size = max(abs(a.p), a.q).bit_length()
            if abs(int(b)) * max(size, 1) > MAX_POW_BITS:
                raise AnswerParseError("power too large")
        if b.is_Rational and abs(b) > MAX_POW_BITS:
            raise AnswerParseError("power too large")
        return sp.Pow(a, b)
    if isinstance(node, ast.Call):
        name = node.func.id  # type: ignore[attr-defined]
        lo, hi = _ARITY.get(name, (1, 1))
        if not lo <= len(node.args) <= hi:
            raise AnswerParseError("wrong number of arguments")
        args = [build(a, src) for a in node.args]
        if name in ("factorial", "binomial"):
            for a in args:
                if a.is_number and (not a.is_Integer or abs(a) > MAX_FACTORIAL):
                    raise AnswerParseError("argument too large")
        if name == "Rational":
            if not all(a.is_Rational for a in args) or (len(args) == 2 and args[1] == 0):
                raise AnswerParseError("bad Rational")
            return args[0] / args[1] if len(args) == 2 else args[0]
        return _FUNCS[name](*args)
    raise AnswerParseError("unsupported syntax")


def compare(a_src: str, b_src: str) -> str:
    try:
        a, b = build(parse(a_src), a_src), build(parse(b_src), b_src)
    except (AnswerParseError, ZeroDivisionError, OverflowError, RecursionError, MemoryError):
        return "parse_error"
    if a.has(sp.nan, sp.zoo) or b.has(sp.nan, sp.zoo):
        return "parse_error"
    if a == b:
        return "equal"
    diff = a - b
    if sp.simplify(diff) == 0:
        return "equal"
    verdict = diff.equals(0)
    if verdict is True:
        return "equal"
    return "different" if verdict is False else "undecided"


def main() -> None:
    req = json.loads(sys.stdin.read())
    result = compare(req["a"], req["b"])
    sys.stdout.write(json.dumps({"result": result}))


if __name__ == "__main__":
    main()
