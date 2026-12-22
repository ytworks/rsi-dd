"""Wire encoding and the two sandbox harnesses used by the code benchmarks."""
from collections import Counter, OrderedDict, deque, namedtuple

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rsi.eval.benchmarks import _wire
from rsi.eval.benchmarks.sandbox_exec import Phase, run_calls, run_stdin

plain = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=5) | st.floats(allow_nan=False) | st.binary(max_size=4),
    lambda inner: st.lists(inner, max_size=3) | st.tuples(inner, inner)
    | st.dictionaries(st.text(max_size=3) | st.integers(), inner, max_size=3),
    max_leaves=10,
)


@given(plain)
@settings(max_examples=100, deadline=None)
def test_wire_roundtrip_and_digest(v):
    e = _wire.encode(v)
    assert not _wire.has_opaque(e)
    back = _wire.decode(e)
    assert back == v and type(back) is type(v)
    assert _wire.digest(back) == _wire.digest(v) is not None


def test_wire_follows_python_equality_for_subclasses_and_sets():
    Point = namedtuple("Point", "x y")
    dec = lambda v: _wire.decode(_wire.encode(v))  # noqa: E731
    assert dec(Counter("aab")) == {"a": 2, "b": 1} and type(dec(Counter("aab"))) is dict
    assert dec(OrderedDict(b=1, a=2)) == {"a": 2, "b": 1}
    assert dec(Point(1, 2)) == (1, 2) and dec({1, 2}) == {1, 2} and type(dec(frozenset({1}))) is frozenset
    assert dec(10 ** 5000) == 10 ** 5000 and dec(-(2 ** 70)) == -(2 ** 70)
    assert dec(complex(1, -2)) == complex(1, -2) and dec(float("inf")) == float("inf")
    assert dec(True) is True and dec(1) == 1 and type(dec(1)) is int


def test_wire_opaque_and_lazy_values_equal_nothing():
    class Thing:
        def __eq__(self, other):
            return True

    op = _wire.decode(_wire.encode(Thing()))
    assert isinstance(op, _wire.Opaque) and op != op and not (op == 5) and op.type_name == "Thing"
    lazy = _wire.decode(_wire.encode(x * 2 for x in range(3)))
    assert isinstance(lazy, _wire.Lazy) and lazy.items == [0, 2, 4] and lazy != [0, 2, 4] and set(lazy) == {0, 2, 4}
    assert _wire.decode(_wire.encode(deque([1, 2]))).items == [1, 2]
    assert _wire.decode(_wire.encode(range(3))).type_name == "range"
    assert _wire.has_opaque(_wire.encode([1, Thing()])) and _wire.has_opaque(_wire.encode(iter([1])))
    with pytest.raises(ValueError):
        _wire.decode({"__unknown__": 1})


def test_digest_is_equal_exactly_when_values_are():
    d = _wire.digest
    assert d([1, 2.0, True]) == d([1.0, 2, 1]) and d({"a": 1, "b": [2]}) == d({"b": [2.0], "a": True})
    assert d({1, 2, 3}) == d(frozenset({3, 2, 1})) and d(Counter("ab")) == d({"b": 1, "a": 1})
    assert d([1, 2]) != d((1, 2)) and d("1") != d(1) != d(1.5) and d([[1], [2]]) != d([[1, 2]])
    assert d(["ab", "c"]) != d(["a", "bc"]) and d(b"a") != d("a") and d(None) != d(0) != d("")
    assert d(float("nan")) is None and d([object()]) is None and d(_wire.Opaque("x")) is None


def test_encode_or_digest_switches_on_size():
    small = _wire.encode_or_digest([1, 2, 3], 1000)
    assert small == {"v": _wire.encode([1, 2, 3])}
    big = _wire.encode_or_digest(list(range(100_000)), 1000)
    assert big == {"h": _wire.digest([float(i) for i in range(100_000)])}
    assert _wire.encode_or_digest("x" * 5000, 1000) == {"h": _wire.digest("x" * 5000)}
    assert _wire.encode_or_digest(10 ** 5000, 1000) == {"h": _wire.digest(10 ** 5000)}
    assert _wire.encode_or_digest((i for i in range(100_000)), 1000) == {"h": None}  # a lazy value has no digest
    assert _wire.encode_or_digest(list(range(100_000)), None) == {"v": _wire.encode(list(range(100_000)))}


# --- run_calls -----------------------------------------------------------------

CODE = """
import sys
calls = []

def f(x, y=0):
    print("noise on stdout", x)
    calls.append(x)
    if x == "boom":
        raise KeyError(x)
    if x == "spin":
        while True:
            pass
    if x == "exit":
        sys.exit(0)
    if x == "big":
        return list(range(200000))
    return [x, y, len(calls)]

class Solution:
    def twice(self, n):
        return (n, n)
"""


def enc(*args):
    return _wire.encode(list(args))


def test_run_calls_reports_values_errors_and_timeouts():
    run = run_calls(CODE, "f", [enc(1, 2), enc("boom"), enc("spin"), enc("exit"), enc("big"), enc(5)],
                    time_limits=[1, 1, 0.3, 1, 1, 1])
    assert run.flags == () and run.load_error is None
    r = run.results
    assert _wire.decode(r[0]["v"]) == [1, 2, 1] and r[0]["t"] < 1
    assert r[1] == {"i": 1, "ok": False, "err": "KeyError"}
    assert r[2] == {"i": 2, "ok": False, "err": "timeout"}
    assert r[3] == {"i": 3, "ok": False, "err": "SystemExit"}
    assert r[4]["ok"] and r[4]["h"] == _wire.digest(list(range(200000))) and "v" not in r[4]
    assert _wire.decode(r[5]["v"]) == [5, 0, 6]  # one process: module state persists across the calls


def test_run_calls_fail_fast_budget_and_methods():
    run = run_calls(CODE, "f", [enc(1), enc("boom"), enc(2), enc(3)],
                    phases=[Phase(0, 2, 5.0, fail_fast=True), Phase(2, 4, 5.0)])
    assert [r is not None and r["ok"] for r in run.results] == [True, False, False, False]
    assert run.results[2] is None and run.flags == ()  # a failed fail-fast phase ends the run
    run = run_calls(CODE, "f", [enc("spin"), enc("spin"), enc(1)], time_limits=0.3, phases=[Phase(0, 3, 0.2)])
    assert run.results[0]["err"] == "timeout" and run.results[1]["err"] == "budget" and run.results[2] is None
    run = run_calls(CODE, "twice", [enc(4)], cls="Solution")
    assert _wire.decode(run.results[0]["v"]) == (4, 4)
    with pytest.raises(ValueError):
        run_calls(CODE, "not an identifier", [enc(1)])


def test_run_calls_load_errors():
    assert run_calls("def g(:\n", "g", [enc(1)]).load_error == "SyntaxError"
    assert run_calls("x = 1\n", "g", [enc(1)]).load_error == "KeyError"
    run = run_calls("import time\nwhile True:\n    time.sleep(0.01)\n", "g", [enc(1)], load_limit_s=0.3)
    assert run.load_error == "_Timeout" and run.flags == ("load_error",) and run.results == (None,)
    run = run_calls("raise SystemExit(0)\n", "g", [enc(1)])
    assert run.load_error == "SystemExit"


def test_run_calls_has_no_network_and_no_host_files():
    code = ("def probe():\n    import os, socket\n    out = [os.path.exists('/workspace'), os.path.exists('/data'), "
            "sorted(os.listdir('/sandbox'))]\n    try:\n        socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
            "        out.append('net')\n    except OSError:\n        out.append('no net')\n    return out\n")
    run = run_calls(code, "probe", [enc()])
    assert _wire.decode(run.results[0]["v"]) == [False, False, ["candidate.py", "cases.json", "main.py", "spec.json"],
                                                 "no net"]


# --- run_stdin -----------------------------------------------------------------

def test_run_stdin_runs_one_process_per_test():
    program = "import sys\ndata = sys.stdin.read()\nprint(data.upper(), end='')\nprint('err', file=sys.stderr)\n"
    run = run_stdin(program, ["ab\n", "cd\n", ""], time_limit_s=2)
    assert run.flags == () and [r["out"] for r in run.results] == ["AB\n", "CD\n", ""]
    assert all(r["rc"] == 0 and not r["timeout"] and not r["trunc"] for r in run.results)


def test_run_stdin_stops_at_the_first_crash_or_timeout():
    program = ("import sys\nx = sys.stdin.read().strip()\nprint('got', x)\n"
               "if x == 'crash':\n    raise ValueError(x)\nif x == 'hang':\n    while True:\n        pass\n"
               "if x == 'quit':\n    sys.exit(3)\n")
    run = run_stdin(program, ["a", "quit", "crash", "b"], time_limit_s=2)
    assert [r and (r["rc"], r["out"]) for r in run.results] == [(0, "got a\n"), (0, "got quit\n"), (1, "got crash\n"),
                                                                None]  # SystemExit is not an error; a crash is
    run = run_stdin(program, ["hang", "a"], time_limit_s=0.4)
    assert run.results[0]["timeout"] and run.results[1] is None and run.flags == () and run.wall_s < 8


def test_run_stdin_caps_output():
    run = run_stdin("print('x' * 100)\n", ["", ""], time_limit_s=2, out_cap=1000)
    assert [r["out"] for r in run.results] == ["x" * 100 + "\n"] * 2
    flood = run_stdin("import sys\nwhile True:\n    sys.stdout.write('y' * 4096)\n", [""], time_limit_s=2, out_cap=1000)
    r = flood.results[0]
    assert r["trunc"] and len(r["out"]) == 1000 and r["rc"] != 0  # killed by the file-size limit
