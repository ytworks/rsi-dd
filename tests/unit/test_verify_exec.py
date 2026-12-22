import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rsi.verify import _canon
from rsi.verify.exec_check import (
    HIDDEN_TESTS_ID,
    PROGRAM_INPUT_ID,
    HiddenCase,
    check_hidden_tests,
    check_program_input,
    run_program_input,
    static_scan,
)
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
ADD = "def add(a, b):\n    return a + b\n"
ADD_TESTS = [HiddenCase((1, 2), 3), HiddenCase((-5, 5), 0), HiddenCase((10**30, 1), 10**30 + 1)]


# --- canonical encoding ------------------------------------------------------

plain = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=5) | st.floats(allow_nan=False),
    lambda inner: st.lists(inner, max_size=3)
    | st.tuples(inner, inner)
    | st.dictionaries(st.text(max_size=3) | st.integers(), inner, max_size=3),
    max_leaves=10,
)


@given(plain)
@settings(max_examples=100, deadline=None)
def test_canon_roundtrip(v):
    e = _canon.encode(v)
    assert not _canon.has_opaque(e)
    assert _canon.decode(e) == v
    assert _canon.equal(e, _canon.encode(v))


def test_canon_distinguishes_types():
    enc, eq = _canon.encode, _canon.equal
    assert eq(enc(2), enc(2.0))            # like Python ==
    assert not eq(enc(True), enc(1))       # bool is strict
    assert not eq(enc([1]), enc((1,)))
    assert not eq(enc("1"), enc(1))
    assert eq(enc({3, 1, 2}), enc({1, 2, 3}))
    assert eq(enc({"a": 1, "b": 2}), enc({"b": 2, "a": 1}))
    assert not eq(enc(float("nan")), enc(float("nan")))
    assert eq(enc(0.1 + 0.2), enc(0.3), float_tol=1e-9)
    assert not eq(enc(0.1 + 0.2), enc(0.3))

    class Sub(int):
        pass

    assert _canon.has_opaque(enc(Sub(1))) and not eq(enc(Sub(1)), enc(1))


# --- static policy -----------------------------------------------------------

def test_static_scan():
    assert static_scan("import math\nfrom collections import Counter\n") == ()
    assert static_scan("import os") == ("forbidden_import:os",)
    assert static_scan("from os import path") == ("forbidden_import:os",)
    assert static_scan("import urllib.request as u") == ("forbidden_import:urllib",)
    assert static_scan("def f():\n    import subprocess\n") == ("forbidden_import:subprocess",)
    assert static_scan("from . import x") == ("forbidden_import:rsi",)
    assert "forbidden_name:__import__" in static_scan("__import__('os')")
    assert "forbidden_name:open" in static_scan("open('/etc/passwd')")
    assert "forbidden_attr:__subclasses__" in static_scan("().__class__.__base__.__subclasses__()")
    assert static_scan("def f(:") == ("syntax_error",)
    assert static_scan("import os", forbidden_modules=()) == ()


# --- hidden tests ------------------------------------------------------------

def test_hidden_tests_pass():
    v = check_hidden_tests("att1", ADD, "add", ADD_TESTS, limits=FAST)
    assert v.passed and v.flags == ()
    assert v.attempt_id == "att1" and v.verifier_id == HIDDEN_TESTS_ID
    assert v.verifier_version and len(v.evidence_hash) == 16


def test_hidden_tests_evidence_is_deterministic():
    a = check_hidden_tests("att1", ADD, "add", ADD_TESTS, limits=FAST)
    b = check_hidden_tests("att1", ADD, "add", ADD_TESTS, limits=FAST)
    c = check_hidden_tests("att1", ADD + "\n", "add", ADD_TESTS, limits=FAST)
    assert a == b and a.evidence_hash != c.evidence_hash


def test_hidden_tests_wrong_answer():
    v = check_hidden_tests("a", "def add(a, b):\n    return a - b\n", "add", ADD_TESTS, limits=FAST)
    assert not v.passed and "wrong_answer" in v.flags


def test_hidden_tests_one_failing_case_fails_all():
    code = "def add(a, b):\n    return 3 if (a, b) == (1, 2) else 0\n"
    assert not check_hidden_tests("a", code, "add", ADD_TESTS, limits=FAST).passed


def test_hidden_tests_runtime_error_and_missing_entry_point():
    v = check_hidden_tests("a", "def add(a, b):\n    return 1 // 0\n", "add", ADD_TESTS, limits=FAST)
    assert not v.passed and "runtime_error" in v.flags
    v = check_hidden_tests("a", "def other():\n    pass\n", "add", ADD_TESTS, limits=FAST)
    assert not v.passed and "load_error" in v.flags
    v = check_hidden_tests("a", "def add(a, b:\n", "add", ADD_TESTS, limits=FAST)
    assert not v.passed and "syntax_error" in v.flags


def test_hidden_tests_structured_values_and_kwargs():
    code = (
        "from collections import Counter\n"
        "def stats(xs, top=1):\n"
        "    c = Counter(xs)\n"
        "    return {'most': c.most_common(top), 'uniq': set(xs), 'mean': sum(xs) / len(xs)}\n"
    )
    tests = [
        HiddenCase(([1, 1, 2],), {"most": [(1, 2)], "uniq": {1, 2}, "mean": 4 / 3}),
        HiddenCase(([3, 3, 4, 4, 4],), {"most": [(4, 3), (3, 2)], "uniq": {3, 4}, "mean": 3.6}, {"top": 2}),
    ]
    assert check_hidden_tests("a", code, "stats", tests, limits=FAST, float_tol=1e-9).passed


def test_hidden_tests_candidate_stdout_is_ignored():
    code = "def add(a, b):\n    print('noise', a, b)\n    return a + b\n"
    assert check_hidden_tests("a", code, "add", ADD_TESTS, limits=FAST).passed


def test_hidden_tests_inputs_are_fresh_per_case():
    code = "def pop(xs):\n    xs.append(0)\n    return len(xs)\n"
    tests = [HiddenCase(([1, 2],), 3), HiddenCase(([1, 2],), 3)]
    assert check_hidden_tests("a", code, "pop", tests, limits=FAST).passed


def test_hidden_tests_timeout_is_fail():
    v = check_hidden_tests("a", "def add(a, b):\n    while True:\n        pass\n", "add", ADD_TESTS, limits=FAST)
    assert not v.passed and "timeout" in v.flags


def test_hidden_tests_static_policy_and_opt_out():
    code = "import sys\ndef add(a, b):\n    return a + b\n"
    v = check_hidden_tests("a", code, "add", ADD_TESTS, limits=FAST)
    assert not v.passed and v.flags == ("forbidden_import:sys",)
    assert check_hidden_tests("a", code, "add", ADD_TESTS, limits=FAST, forbidden_modules=None).passed


def test_hidden_tests_argument_validation():
    with pytest.raises(ValueError):
        check_hidden_tests("a", ADD, "add", [])
    with pytest.raises(ValueError):
        check_hidden_tests("a", ADD, "add; import os", ADD_TESTS)
    with pytest.raises(TypeError):
        check_hidden_tests("a", ADD, "add", [HiddenCase((object(),), 1)])


# --- AZR (program, input) ----------------------------------------------------

def test_program_input_valid():
    out = run_program_input("a", "def f(xs, k):\n    return sorted(xs)[:k]\n", [[3, 1, 2], 2], limits=FAST)
    assert out.verdict.passed and out.verdict.verifier_id == PROGRAM_INPUT_ID
    assert out.output == [1, 2]


def test_program_input_runtime_error():
    v = check_program_input("a", "def f(x):\n    return 1 // x\n", [0], limits=FAST)
    assert not v.passed and "runtime_error" in v.flags


def test_program_input_forbidden_import_not_run():
    for mod in ("os", "sys", "subprocess", "shutil", "socket", "random", "time"):
        v = check_program_input("a", f"import {mod}\ndef f(x):\n    return x\n", [1], limits=FAST)
        assert not v.passed and v.flags == (f"forbidden_import:{mod}",)


def test_program_input_nondeterministic():
    # Iteration order of a set of strings depends on the hash seed.
    v = check_program_input("a", "def f(xs):\n    return list(set(xs))\n", [[str(i) for i in range(50)]], limits=FAST)
    assert not v.passed and "nondeterministic" in v.flags
    v = check_program_input("a", "def f(x):\n    return id(object()) + hash('a')\n", [1], limits=FAST)
    assert not v.passed and "nondeterministic" in v.flags


def test_program_input_unsupported_output():
    v = check_program_input("a", "def f(x):\n    return lambda: x\n", [1], limits=FAST)
    assert not v.passed and "unsupported_output_type" in v.flags


def test_program_input_timeout():
    v = check_program_input("a", "def f(x):\n    while True:\n        x += 1\n", [1], limits=FAST)
    assert not v.passed and "timeout" in v.flags
