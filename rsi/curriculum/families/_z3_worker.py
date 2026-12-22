"""Subprocess side of the logic family: is a proposed puzzle solvable, and is the asked value unique?

Reads ``{"spec": {"vars", "constraints"}, "ask": name | null, "timeout_ms": int}`` from stdin
and prints one JSON object:

``{"status": "spec_error", "detail": ...}``      the spec is not in the language of ``z3_check``
``{"status": "unsat" | "unknown", ...}``         no solution / Z3 gave up within the time limit
``{"status": "unrepresentable_model"}``          the solution found has a non-rational value
``{"status": "witness_rejected", "flags": ...}`` the solution found does not pass ``check_assignment``
``{"status": "sat", "witness": {...}, "tautologies": [i, ...], "unique": "unique" | "ambiguous" | "unknown"}``

The semantics are those of the verifier: constraints are compiled by ``z3_check._compile``, every
divisor is required to be non-zero, and the witness is accepted only if ``check_assignment``
passes it, so a puzzle reported ``sat`` has at least one answer the verifier accepts.
``tautologies`` lists the constraints that hold under every assignment. ``unique`` (present when
``ask`` is given) says whether the asked variable has the same value in every solution.

Runs in its own process because Z3 is neither interruptible from Python nor safe to use from
several threads; the parent kills it at a hard time limit.
"""
from __future__ import annotations

import json
import sys
from typing import Any

import z3

from rsi.verify.z3_check import SpecError, _compile, check_assignment

TAUTOLOGY_TIMEOUT_MS = 500


def _json_value(sort: str, val: Any) -> Any:
    """The value in the assignment format of ``check_assignment``, or None if it has none."""
    if sort == "bool":
        return True if z3.is_true(val) else False if z3.is_false(val) else None
    if z3.is_int_value(val):
        return val.as_long()
    if sort == "real" and z3.is_rational_value(val):
        n, d = val.numerator_as_long(), val.denominator_as_long()
        return n if d == 1 else f"{n}/{d}"
    return None


def analyse(spec: Any, ask: str | None, timeout_ms: int) -> dict[str, Any]:
    try:
        sorts, variables, compiled = _compile(spec)
    except SpecError as e:
        return {"status": "spec_error", "detail": str(e)[:200]}
    if ask is not None and ask not in sorts:
        return {"status": "spec_error", "detail": "the asked variable is not declared"}

    tautologies = []
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    for i, (expr, divisors) in enumerate(compiled):
        holds = z3.And(expr, *[dv != 0 for dv in divisors])
        solver.add(holds)
        probe = z3.Solver()
        probe.set("timeout", min(timeout_ms, TAUTOLOGY_TIMEOUT_MS))
        probe.add(z3.Not(holds))
        if probe.check() == z3.unsat:
            tautologies.append(i)

    res = solver.check()
    if res != z3.sat:
        return {"status": "unsat" if res == z3.unsat else "unknown", "tautologies": tautologies}
    model = solver.model()
    witness: dict[str, Any] = {}
    for name, var in variables.items():
        value = _json_value(sorts[name], model.eval(var, model_completion=True))
        if value is None:
            return {"status": "unrepresentable_model"}
        witness[name] = value
    verdict = check_assignment("", spec, witness, timeout_ms=timeout_ms)
    if not verdict.passed:
        return {"status": "witness_rejected", "flags": list(verdict.flags)}
    out: dict[str, Any] = {"status": "sat", "witness": witness, "tautologies": tautologies}
    if ask is not None:
        solver.add(variables[ask] != model.eval(variables[ask], model_completion=True))
        other = solver.check()
        out["unique"] = "unique" if other == z3.unsat else "ambiguous" if other == z3.sat else "unknown"
    return out


def main() -> None:
    req = json.loads(sys.stdin.read())
    sys.stdout.write(json.dumps(analyse(req["spec"], req.get("ask"), int(req.get("timeout_ms", 2000)))))


if __name__ == "__main__":
    main()
