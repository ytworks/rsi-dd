"""Check a claimed satisfying assignment against a set of constraints.

Spec (JSON)::

    {
      "vars": {"x": "int", "y": "real", "p": "bool"},
      "constraints": [EXPR, ...]          # all must hold
    }

    EXPR := true | false                  boolean literal
          | 42                            integer literal
          | {"real": "3/4"}               rational literal ("3/4", "0.75" or "3")
          | "x"                           variable declared in "vars"
          | [OP, EXPR, ...]               operator application

    OP   := "+" "*"                (n >= 1 numeric args)
          | "-"                    (1 arg = negation, 2 args = subtraction)
          | "/"                    (real division; integer operands are promoted)
          | "div" "mod"            (integer; SMT-LIB semantics)
          | "abs"                  (1 numeric arg)
          | "==" "!=" "<" "<=" ">" ">="   (2 args)
          | "distinct"             (n >= 2 args)
          | "and" "or"             (n >= 1 boolean args)
          | "not"                  (1 boolean arg)
          | "xor" "=>"             (2 boolean args)
          | "ite"                  (condition, then, else)

Assignment (JSON)::

    {"x": 3, "y": "3/4", "p": true}

Every declared variable must be assigned and nothing else may appear. ``int``
takes a JSON integer (not a bool, not a float), ``real`` takes an integer or
a rational/decimal string, ``bool`` takes a JSON boolean.

The verdict passes iff every constraint evaluates to true under the
assignment. A constraint in which any divisor (of "/", "div" or "mod")
evaluates to zero fails, even inside an untaken "ite" branch, rather than
being left to the solver's uninterpreted choice. Evaluation uses Z3
substitution + simplification, with a solver call (bounded by ``timeout_ms``)
only if simplification does not reach a literal; "unknown" is a fail.

A malformed *spec* is the caller's bug and raises ``SpecError``; a malformed
*assignment* comes from the model and yields a failing verdict.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

import z3

from rsi.store.schemas import Verdict, content_hash

VERIFIER_ID = "logic.z3_assignment"
VERSION = "1.0.0"

MAX_NODES = 20_000
MAX_DEPTH = 100
MAX_INT_DIGITS = 1_000
_INT_BOUND = 10 ** MAX_INT_DIGITS
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_RATIONAL_RE = re.compile(r"^-?\d{1,400}(/\d{1,400}|\.\d{1,400})?$")
_SORTS = ("int", "real", "bool")


class SpecError(ValueError):
    pass


class _DivisionByZero(Exception):
    pass


def _rational(text: Any, err: type[Exception]) -> Fraction:
    if not isinstance(text, str) or not _RATIONAL_RE.match(text):
        raise err(f"bad rational literal: {text!r}")
    try:
        return Fraction(text)
    except ZeroDivisionError as e:
        raise err("zero denominator") from e


def _int_ok(v: Any) -> bool:
    return type(v) is int and abs(v) < _INT_BOUND


class _Builder:
    def __init__(self, variables: dict[str, Any]) -> None:
        self.vars = variables
        self.nodes = 0
        self.zero_divisors: list[Any] = []

    def num(self, e: Any, depth: int) -> Any:
        t = self.build(e, depth)
        if z3.is_bool(t):
            raise SpecError("numeric operand expected")
        return t

    def boolean(self, e: Any, depth: int) -> Any:
        t = self.build(e, depth)
        if not z3.is_bool(t):
            raise SpecError("boolean operand expected")
        return t

    def build(self, e: Any, depth: int = 0) -> Any:
        self.nodes += 1
        if self.nodes > MAX_NODES or depth > MAX_DEPTH:
            raise SpecError("constraint too large")
        if type(e) is bool:
            return z3.BoolVal(e)
        if type(e) is int:
            if not _int_ok(e):
                raise SpecError("integer literal too large")
            return z3.IntVal(e)
        if type(e) is str:
            if e not in self.vars:
                raise SpecError(f"undeclared variable: {e!r}")
            return self.vars[e]
        if type(e) is dict:
            if set(e) != {"real"}:
                raise SpecError("unknown literal object")
            f = _rational(e["real"], SpecError)
            return z3.RatVal(f.numerator, f.denominator)
        if type(e) is not list or not e or type(e[0]) is not str:
            raise SpecError(f"bad expression: {e!r:.80}")
        op, raw = e[0], e[1:]
        n = len(raw)
        d = depth + 1

        def need(ok: bool) -> None:
            if not ok:
                raise SpecError(f"wrong number of arguments for {op!r}")

        if op in ("+", "*"):
            need(n >= 1)
            args = [self.num(a, d) for a in raw]
            out = args[0]
            for a in args[1:]:
                out = out + a if op == "+" else out * a
            return out
        if op == "-":
            need(n in (1, 2))
            args = [self.num(a, d) for a in raw]
            return -args[0] if n == 1 else args[0] - args[1]
        if op == "/":
            need(n == 2)
            a, b = (z3.ToReal(x) if z3.is_int(x) else x for x in (self.num(raw[0], d), self.num(raw[1], d)))
            self.zero_divisors.append(b)
            return a / b
        if op in ("div", "mod"):
            need(n == 2)
            a, b = self.num(raw[0], d), self.num(raw[1], d)
            if not (z3.is_int(a) and z3.is_int(b)):
                raise SpecError(f"{op} needs integer operands")
            self.zero_divisors.append(b)
            return a / b if op == "div" else a % b
        if op == "abs":
            need(n == 1)
            a = self.num(raw[0], d)
            return z3.If(a >= 0, a, -a)
        if op in ("==", "!="):
            need(n == 2)
            a, b = self.build(raw[0], d), self.build(raw[1], d)
            if z3.is_bool(a) != z3.is_bool(b):
                raise SpecError("cannot compare boolean with number")
            return a == b if op == "==" else a != b
        if op in ("<", "<=", ">", ">="):
            need(n == 2)
            a, b = self.num(raw[0], d), self.num(raw[1], d)
            return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
        if op == "distinct":
            need(n >= 2)
            args = [self.build(a, d) for a in raw]
            if len({z3.is_bool(a) for a in args}) != 1:
                raise SpecError("distinct needs operands of one kind")
            if not z3.is_bool(args[0]) and len({z3.is_int(a) for a in args}) != 1:
                args = [z3.ToReal(a) if z3.is_int(a) else a for a in args]
            return z3.Distinct(*args)
        if op in ("and", "or"):
            need(n >= 1)
            args = [self.boolean(a, d) for a in raw]
            return z3.And(*args) if op == "and" else z3.Or(*args)
        if op == "not":
            need(n == 1)
            return z3.Not(self.boolean(raw[0], d))
        if op in ("xor", "=>"):
            need(n == 2)
            a, b = self.boolean(raw[0], d), self.boolean(raw[1], d)
            return z3.Xor(a, b) if op == "xor" else z3.Implies(a, b)
        if op == "ite":
            need(n == 3)
            c, a, b = self.boolean(raw[0], d), self.build(raw[1], d), self.build(raw[2], d)
            if z3.is_bool(a) != z3.is_bool(b):
                raise SpecError("ite branches must have the same kind")
            if not z3.is_bool(a) and z3.is_int(a) != z3.is_int(b):
                a, b = (z3.ToReal(x) if z3.is_int(x) else x for x in (a, b))
            return z3.If(c, a, b)
        raise SpecError(f"unknown operator: {op!r}")


def _compile(spec: Any) -> tuple[dict[str, str], dict[str, Any], list[tuple[Any, list[Any]]]]:
    if not isinstance(spec, dict) or set(spec) != {"vars", "constraints"}:
        raise SpecError('spec must be {"vars": ..., "constraints": ...}')
    sorts, constraints = spec["vars"], spec["constraints"]
    if not isinstance(sorts, dict) or not isinstance(constraints, list) or not constraints:
        raise SpecError("vars must be an object and constraints a non-empty list")
    variables: dict[str, Any] = {}
    for name, sort in sorts.items():
        if not isinstance(name, str) or not _NAME_RE.match(name) or sort not in _SORTS:
            raise SpecError(f"bad variable declaration: {name!r}: {sort!r}")
        variables[name] = {"int": z3.Int, "real": z3.Real, "bool": z3.Bool}[sort](name)
    builder = _Builder(variables)
    compiled = []
    for c in constraints:
        builder.zero_divisors = []
        compiled.append((builder.boolean(c, 0), builder.zero_divisors))
    return sorts, variables, compiled


def _value(sort: str, v: Any) -> Any:
    """Z3 value for an assigned value, or ``None`` if it has the wrong type."""
    if sort == "bool":
        return z3.BoolVal(v) if type(v) is bool else None
    if sort == "int":
        return z3.IntVal(v) if _int_ok(v) else None
    if _int_ok(v):
        return z3.RealVal(v)
    try:
        f = _rational(v, ValueError)
    except ValueError:
        return None
    return z3.RatVal(f.numerator, f.denominator)


def _holds(expr: Any, pairs: list[tuple[Any, Any]], timeout_ms: int) -> bool | None:
    ground = z3.simplify(z3.substitute(expr, *pairs))
    if z3.is_true(ground):
        return True
    if z3.is_false(ground):
        return False
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(z3.Not(ground))
    res = solver.check()
    return True if res == z3.unsat else False if res == z3.sat else None


def check_assignment(
    attempt_id: str,
    spec: dict[str, Any],
    assignment: Any,
    *,
    timeout_ms: int = 2_000,
) -> Verdict:
    """Pass iff ``assignment`` satisfies every constraint of ``spec``."""
    sorts, variables, compiled = _compile(spec)
    flags: list[str] = []
    violated: list[int] = []
    pairs: list[tuple[Any, Any]] = []

    if not isinstance(assignment, dict):
        flags.append("malformed_assignment")
    else:
        if set(assignment) - set(sorts):
            flags.append("unknown_variable")
        if set(sorts) - set(assignment):
            flags.append("missing_variable")
        for name in sorted(set(sorts) & set(assignment)):
            val = _value(sorts[name], assignment[name])
            if val is None:
                flags.append("type_error")
            else:
                pairs.append((variables[name], val))

    if not flags:
        for i, (expr, divisors) in enumerate(compiled):
            ok: bool | None
            if any(_holds(dv == 0, pairs, timeout_ms) is not False for dv in divisors):
                ok = False
                flags.append("division_by_zero")
            else:
                ok = _holds(expr, pairs, timeout_ms)
            if ok is None:
                flags.append("unknown")
            if ok is not True:
                violated.append(i)
        if violated:
            flags.append("constraint_violated")

    passed = not flags
    try:
        assignment_repr: Any = content_hash(assignment)
    except (TypeError, ValueError):
        assignment_repr = "unserialisable"
    evidence = {
        "spec": content_hash(spec), "assignment": assignment_repr,
        "violated": violated, "flags": sorted(set(flags)), "passed": passed,
    }
    return Verdict(
        attempt_id=attempt_id, passed=passed, verifier_id=VERIFIER_ID, verifier_version=VERSION,
        evidence_hash=content_hash(evidence), flags=tuple(dict.fromkeys(flags)),
    )
