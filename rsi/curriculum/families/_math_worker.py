"""Subprocess side of the math family: compute the exact value a proposed problem defines.

Reads one JSON request from stdin and prints ``{"status": "ok", "value": "p/q"}`` or
``{"status": <reason>}``. Requests (every expression is a string in the whitelisted language of
``rsi.verify.sympy_check``; it is parsed with that module's parser and turned into SymPy objects
by ``rsi.verify._sympy_worker.build`` - model text is never evaluated as code):

``{"op": "evaluate", "expr": E, "where": {"x": E, ...}}``         E with the symbols replaced
``{"op": "derivative_at", "expr": E, "var": "x", "at": E}``        d/dx E at x = at
``{"op": "sum", "expr": E, "var": "k", "from": E, "to": E}``       sum of E for k = from .. to (integers)
``{"op": "integral", "expr": E, "var": "x", "from": E, "to": E}``  definite integral

The value must be a finite rational number; anything else is reported as a reason
(``parse_error``, ``free_symbols``, ``non_rational``, ``bad_bounds``, ``too_many_terms``,
``value_too_large``). The parent kills this process at a time limit, so a computation SymPy
cannot finish is a rejection too.
"""
from __future__ import annotations

import json
import sys
from typing import Any

import sympy as sp

from rsi.verify._sympy_worker import build
from rsi.verify.sympy_check import AnswerParseError, normalize, parse

MAX_TERMS = 2_000
MAX_VALUE_DIGITS = 40
OPS = ("evaluate", "derivative_at", "sum", "integral")


class Rejected(Exception):
    pass


def _expr(text: Any) -> sp.Expr:
    if not isinstance(text, str):
        raise Rejected("parse_error")
    try:
        src = normalize(text)
        return build(parse(src), src)
    except (AnswerParseError, ZeroDivisionError, OverflowError, RecursionError, MemoryError, KeyError) as e:
        raise Rejected("parse_error") from e


def _closed(text: Any) -> sp.Expr:
    e = _expr(text)
    if e.free_symbols:
        raise Rejected("free_symbols")
    return e


def _symbol(name: Any) -> sp.Symbol:
    e = _expr(name)
    if not isinstance(e, sp.Symbol):
        raise Rejected("parse_error")
    return e


def compute(req: dict[str, Any]) -> sp.Expr:
    op = req.get("op")
    if op not in OPS:
        raise Rejected("unknown_op")
    expr = _expr(req.get("expr"))
    if op == "evaluate":
        where = req.get("where") or {}
        if not isinstance(where, dict):
            raise Rejected("parse_error")
        subs = {_symbol(k): _closed(v) for k, v in where.items()}
        if expr.free_symbols - set(subs):
            raise Rejected("free_symbols")
        return expr.subs(subs, simultaneous=True)
    var = _symbol(req.get("var"))
    if expr.free_symbols - {var}:
        raise Rejected("free_symbols")
    if op == "derivative_at":
        return sp.diff(expr, var).subs(var, _closed(req.get("at")))
    lo, hi = _closed(req.get("from")), _closed(req.get("to"))
    if op == "sum":
        if not (lo.is_Integer and hi.is_Integer) or hi < lo:
            raise Rejected("bad_bounds")
        if hi - lo + 1 > MAX_TERMS:
            raise Rejected("too_many_terms")
        return sp.Add(*[expr.subs(var, k) for k in range(int(lo), int(hi) + 1)])
    if not (lo.is_Rational and hi.is_Rational):
        raise Rejected("bad_bounds")
    return sp.integrate(expr, (var, lo, hi))


def answer(req: dict[str, Any]) -> dict[str, Any]:
    try:
        value = compute(req)
        if value.has(sp.nan, sp.zoo, sp.oo, -sp.oo) or value.has(sp.Integral, sp.Derivative):
            return {"status": "non_rational"}
        if not value.is_Rational:
            value = sp.simplify(value)     # exact rewriting only; no numeric guessing
        if not value.is_Rational:
            return {"status": "non_rational"}
    except Rejected as e:
        return {"status": str(e)}
    except (ZeroDivisionError, OverflowError, RecursionError, MemoryError, TypeError, ValueError,
            NotImplementedError, AttributeError):
        return {"status": "computation_failed"}
    p, q = int(value.p), int(value.q)
    if max(len(str(abs(p))), len(str(q))) > MAX_VALUE_DIGITS:
        return {"status": "value_too_large"}
    return {"status": "ok", "value": str(p) if q == 1 else f"{p}/{q}"}


def main() -> None:
    sys.stdout.write(json.dumps(answer(json.loads(sys.stdin.read()))))


if __name__ == "__main__":
    main()
