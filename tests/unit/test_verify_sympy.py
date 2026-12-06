from fractions import Fraction

import pytest

from rsi.verify.sympy_check import VERIFIER_ID, AnswerParseError, check_answer, parse


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("42", 42),
        (" 42. ", 42),
        ("-7", -7),
        ("$\\boxed{42}$", 42),
        ("x = 42", 42),
        ("6*7", 42),
        ("2^5 + 10", 42),
        ("3/4", Fraction(3, 4)),
        ("0.75", Fraction(3, 4)),
        ("\\frac{3}{4}", Fraction(3, 4)),
        ("\\dfrac{6}{8}", "3/4"),
        ("1.5e2", 150),
        ("2**-2", Fraction(1, 4)),
    ],
)
def test_rational_pass(answer, expected):
    v = check_answer("a1", answer, expected)
    assert v.passed and v.flags == () and v.verifier_id == VERIFIER_ID and v.attempt_id == "a1"


@pytest.mark.parametrize(
    "answer, expected",
    [("41", 42), ("3/5", Fraction(3, 4)), ("0.7500001", Fraction(3, 4)), ("-42", 42), ("42 + x", 42)],
)
def test_wrong_answer(answer, expected):
    v = check_answer("a", answer, expected)
    assert not v.passed and v.flags == ("wrong_answer",)


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("(x+1)^2", "x**2 + 2*x + 1"),
        ("2x + 3", "3 + 2*x"),
        ("sqrt(8)", "2*sqrt(2)"),
        ("\\sqrt{2}/2", "1/sqrt(2)"),
        ("sin(x)^2 + cos(x)^2", 1),
        ("\\frac{\\pi}{2}", "pi/2"),
        ("2^(1/2)", "sqrt(2)"),
        ("factorial(5)", 120),
        ("(x-1)(x+1)", "x^2 - 1"),
    ],
)
def test_symbolic_pass(answer, expected):
    assert check_answer("a", answer, expected).passed


def test_symbolic_fail():
    assert check_answer("a", "x**2 + 2*x", "x**2 + 2*x + 1").flags == ("wrong_answer",)
    assert check_answer("a", "sqrt(3)", "sqrt(2)").flags == ("wrong_answer",)
    assert check_answer("a", "y + 1", "x + 1").flags == ("wrong_answer",)


@pytest.mark.parametrize("answer", ["", "forty-two!", "1,000", "[42]", "42 if 1 else 0", "f(42)", "'42'", "1 == 1", "\\text{42}"])
def test_parse_error_is_fail(answer):
    v = check_answer("a", answer, 42)
    assert not v.passed and v.flags == ("parse_error",)


def test_non_string_answer_is_fail():
    assert check_answer("a", 42, 42).flags == ("parse_error",)  # type: ignore[arg-type]


def test_symbolic_timeout_is_fail():
    v = check_answer("a", "(x+1)^2", "x**2 + 2*x + 1", timeout_s=0.01)
    assert not v.passed and v.flags == ("timeout",)


def test_bad_expected_raises():
    with pytest.raises(AnswerParseError):
        check_answer("a", "1", "import os")
    with pytest.raises(TypeError):
        check_answer("a", "1", 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_answer("a", "1", True)


def test_evidence_hash_deterministic():
    assert check_answer("a", "42", 42) == check_answer("a", "42", 42)
    assert check_answer("a", "42", 42).evidence_hash != check_answer("a", "6*7", 42).evidence_hash


def test_parse_whitelist():
    parse("sqrt(x) + 2*y - 1/3")
    for bad in ("x.y", "x[0]", "lambda: 1", "f'{x}'", "sqrt(x, y, z)", "sqrt(x=1)", "a if b else c"):
        with pytest.raises(AnswerParseError):
            parse(bad)
