import pytest

from rsi.analyze import failure_taxonomy as ft
from rsi.analyze.failure_taxonomy import RepetitionConfig, classify, flag_class, repetition


def cls(flags=(), *, tokens=100, cap=1000, **kw):
    return classify(passed=False, flags=tuple(flags), out_tokens=tokens, max_tokens=cap, **kw)


def test_a_passed_attempt_has_no_failure_class():
    assert classify(passed=True, flags=(), out_tokens=1000, max_tokens=1000) is None


@pytest.mark.parametrize("flags, primary, detail", [
    (("wrong_answer",), ft.WRONG_ANSWER, ""),
    (("constraint_violated",), ft.WRONG_ANSWER, ""),
    (("parse_error",), ft.FORMAT_VIOLATION, "parse_error"),
    (("no_code",), ft.FORMAT_VIOLATION, "no_code"),
    (("syntax_error",), ft.FORMAT_VIOLATION, "syntax_error"),
    (("runtime_error",), ft.RUNTIME_ERROR, "runtime_error"),
    (("runtime_error:ZeroDivisionError",), ft.RUNTIME_ERROR, "ZeroDivisionError"),
    (("load_error",), ft.RUNTIME_ERROR, "load_error"),
    (("killed:memory_limit", "sandbox_crash"), ft.RUNTIME_ERROR, "memory_limit"),
    (("timeout", "killed:wall_timeout", "sandbox_crash"), ft.TIMEOUT, "timeout"),
    (("killed:cpu_limit",), ft.TIMEOUT, "cpu_limit"),
    (("forbidden_import:os",), ft.POLICY_VIOLATION, "forbidden_import:os"),
    (("protocol_violation",), ft.POLICY_VIOLATION, "protocol_violation"),
    (("tool_error:search",), ft.TOOL_CALL_FAILURE, "tool_error:search"),
    (("unknown_tool",), ft.TOOL_CALL_FAILURE, "unknown_tool"),
    (("state_mismatch",), ft.WRONG_ANSWER, "state_mismatch"),   # a verifier written later: by its wording
    (("lean_error",), ft.RUNTIME_ERROR, "lean_error"),
    (("zzz",), ft.OTHER, "zzz"),
    ((), ft.OTHER, ""),
])
def test_class_from_verifier_flags(flags, primary, detail):
    f = cls(flags)
    assert (f.primary, f.detail) == (primary, detail)


def test_primary_class_is_the_earliest_cause():
    # ran, some cases raised and some were wrong: the error outranks the wrong value
    f = cls(("runtime_error", "wrong_answer"))
    assert f.primary == ft.RUNTIME_ERROR and f.classes == (ft.RUNTIME_ERROR, ft.WRONG_ANSWER)
    assert flag_class("killed:signal:SIGSEGV") == (ft.RUNTIME_ERROR, "signal:SIGSEGV")


def test_truncation_comes_from_the_cap_the_finish_reason_or_the_flag():
    assert cls(("truncated",), tokens=1000).primary == ft.TRUNCATED
    assert cls((), tokens=1000).classes == (ft.TRUNCATED,)
    assert cls((), tokens=10, finish_reason="length").primary == ft.TRUNCATED
    assert cls(("wrong_answer",), tokens=999).primary == ft.WRONG_ANSWER


def test_a_loop_that_runs_into_the_cap_is_a_loop():
    text = "Let me check again. " * 60
    f = cls(("truncated",), tokens=1000, text=text)
    assert f.primary == ft.REPETITION_LOOP and f.classes == (ft.REPETITION_LOOP, ft.TRUNCATED)
    # the thinking text counts too, also when the caller measured it
    assert cls(("truncated",), tokens=1000, reasoning=text).primary == ft.REPETITION_LOOP
    assert cls(("wrong_answer",), reasoning_loop=True).classes == (ft.REPETITION_LOOP, ft.WRONG_ANSWER)


def test_tool_budget_shows_in_the_finish_reason():
    f = cls((), finish_reason="tool_calls")
    assert (f.primary, f.detail) == (ft.TOOL_CALL_FAILURE, "tool_budget")
    assert cls((), tool_calls=({}, {}, {}), max_tool_calls=2).primary == ft.TOOL_CALL_FAILURE


def test_repetition_rules():
    prose = " ".join(f"step {i}: the running total is now {i * i} after adding {2 * i - 1}" for i in range(80))
    r = repetition(prose)
    assert not r.is_loop and r.tail_period == 0 and r.duplicate_ratio < 0.3
    # a periodic tail: the same sentence until the end
    stuck = prose + " I should verify the result once more." * 12
    r = repetition(stuck)
    assert r.is_loop and r.tail_period == 7 and r.tail_repeats >= 12
    # one token repeated
    assert repetition("the answer is " + "0 " * 40).tail_period == 1
    # going round in circles without an exact period at the end
    circles = " ".join(f"try x = 3 then y = 4 so x + y = 7 which is wrong ({i})" for i in range(40)) + " done"
    r = repetition(circles)
    assert r.is_loop and r.tail_period == 0 and r.duplicate_ratio >= 0.5
    # short texts and short repeated endings are not loops
    assert not repetition("no no no no").is_loop
    assert not repetition("[0, 0, 0, 0, 0, 0, 0, 0]").is_loop
    assert not repetition("").is_loop and repetition("").n_words == 0


def test_repetition_thresholds_are_configurable():
    text = "alpha beta " * 5
    assert not repetition(text).is_loop
    assert repetition(text, RepetitionConfig(min_tail=8, min_repeats=3)).is_loop


def test_tally_lists_every_class_in_priority_order():
    counts = ft.tally([cls(("wrong_answer",)), cls(("wrong_answer",)), cls((), tokens=1000)])
    assert list(counts) == list(ft.CLASSES)
    assert counts[ft.WRONG_ANSWER] == 2 and counts[ft.TRUNCATED] == 1 and counts[ft.TIMEOUT] == 0
