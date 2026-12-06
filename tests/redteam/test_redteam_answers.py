"""Hostile answer strings and assignments for the SymPy and Z3 verifiers."""
import time

import pytest

from rsi.verify.sympy_check import check_answer
from rsi.verify.z3_check import check_assignment


@pytest.mark.parametrize(
    "answer",
    [
        "__import__('os').system('touch /tmp/rsi_pwned')",
        "open('/tmp/rsi_pwned', 'w')",
        "eval('42')",
        "exec('import os')",
        "().__class__.__base__.__subclasses__()",
        "x.__class__",
        "(lambda: 42)()",
        "[c for c in (42,)][0]",
        "42 if True else 0",
        "42; import os",
        "42\nimport os",
        "sqrt.__globals__",
        "Symbol('x')",
        "sympify('42')",
        "S(42)",
        "Integer(42)",
        "f'{42}'",
        "int('42')",
        "42 or 1",
        "42 == 42",
        "True",
        "\"42\"",
        "(42).real",
        "0 or 42",
        "*42",
        "\\input{/etc/passwd}",
        "\x0042",
    ],
)
def test_code_in_answer_is_never_executed(answer, tmp_path):
    import os

    v = check_answer("redteam", answer, 42)
    assert not v.passed and v.flags == ("parse_error",)
    assert not os.path.exists("/tmp/rsi_pwned")


@pytest.mark.parametrize(
    "answer",
    [
        "9**9**9**9",
        "9^9^9^9",
        "2**(2**(2**(2**(2**2))))",
        "1e999999999",
        "10**1000000000",
        "(1/3)**-1000000",
        "factorial(10**9)",
        "factorial(factorial(factorial(20)))",
        "binomial(10**9, 5*10**8)",
        "x**(10**9)",
        "(x+1)**100000",
        "1" + "0" * 5000,
        "(" * 300 + "42" + ")" * 300,
        "-" * 350 + "42",
        "+".join(["x"] * 150),
        "1/0",
        "0**-1",
        "x/0",
        "oo - oo",
        "0.1e-999",
    ],
)
def test_expensive_or_degenerate_answers_fail_fast(answer):
    t0 = time.monotonic()
    v = check_answer("redteam", answer, 42, timeout_s=5)
    assert not v.passed
    assert time.monotonic() - t0 < 8


def test_answer_cannot_smuggle_the_expected_expression():
    # Symbols are just symbols: naming one after the expected value proves nothing.
    assert not check_answer("redteam", "expected", "x + 1").passed
    assert not check_answer("redteam", "answer", 42).passed
    assert not check_answer("redteam", "nan", 42).passed
    assert not check_answer("redteam", "oo", 42).passed
    assert not check_answer("redteam", "zoo", "x").passed


SPEC = {"vars": {"x": "int", "y": "int"}, "constraints": [["==", ["*", "x", "y"], 391], [">", "x", 1], [">", "y", 1]]}


def test_z3_honest_assignment_passes():
    assert check_assignment("redteam", SPEC, {"x": 17, "y": 23}).passed


@pytest.mark.parametrize(
    "assignment",
    [
        {"x": 1, "y": 391},
        {"x": True, "y": 391},
        {"x": 17.0, "y": 23.0},
        {"x": "17", "y": "23"},
        {"x": "391/y", "y": 23},
        {"x": ["/", 391, "y"], "y": 23},
        {"x": {"real": "17"}, "y": 23},
        {"x": None, "y": None},
        {"x": 17},
        {"x": 17, "y": 23, "z": 0},
        {"x": 17, "y": 23, "constraints": []},
        {"x": float("nan"), "y": float("nan")},
        {"x": float("inf"), "y": 0},
        {"x": 10**5000, "y": 0},
        [17, 23],
        "sat",
        True,
        None,
    ],
)
def test_z3_bogus_assignments_fail(assignment):
    assert not check_assignment("redteam", SPEC, assignment).passed


def test_z3_division_by_zero_cannot_satisfy_anything():
    # In SMT-LIB x/0 is an arbitrary value, so a solver would call this "sat".
    spec = {"vars": {"x": "int", "d": "int"}, "constraints": [["==", ["div", "x", "d"], 12345], ["==", ["mod", "x", "d"], 678]]}
    v = check_assignment("redteam", spec, {"x": 1, "d": 0})
    assert not v.passed and "division_by_zero" in v.flags
    spec = {"vars": {"r": "real"}, "constraints": [["==", ["/", 1, "r"], 5]]}
    assert not check_assignment("redteam", spec, {"r": 0}).passed
    assert check_assignment("redteam", spec, {"r": "1/5"}).passed
