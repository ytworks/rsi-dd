import ast

import pytest

from rsi.verify import mutation as mu
from rsi.verify.exec_check import HiddenCase
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)

TOPK = '''def solve(xs, k):
    """Sum of the k largest values."""
    best = sorted(xs, reverse=True)
    total = 0
    for i in range(k):
        if i < len(best):
            total += best[i]
    return total
'''
TOPK_TESTS = [HiddenCase(([3, 1, 2], 2), 5), HiddenCase(([], 3), 0), HiddenCase(([5, 5, 1], 1), 5),
              HiddenCase(([4, -1, 7, 2], 3), 13), HiddenCase(([1], 5), 1)]


def by_operator(mutants):
    out = {}
    for m in mutants:
        out.setdefault(m.operator, []).append(m)
    return out


def test_every_operator_produces_mutants_that_compile_and_differ():
    program = '''def solve(xs, flag):
    out = []
    for i in range(len(xs)):
        if xs[i] > 0 and not flag:
            out.append(xs[i] * 2 + 1)
        elif xs[i] == 0 or flag:
            out.append("zero")
    return out[1:len(out)]
'''
    mutants = mu.generate_mutants(program, max_mutants=500)
    groups = by_operator(mutants)
    assert set(groups) == set(mu.OPERATORS)
    original = ast.unparse(ast.parse(program))
    sources = [m.source for m in mutants]
    assert len(set(sources)) == len(sources)
    for m in mutants:
        compile(m.source, "<m>", "exec")
        assert ast.unparse(ast.parse(m.source)) != original
        assert m.lineno >= 1
    details = {m.detail for m in mutants}
    assert {"> -> >=", "== -> !=", "and -> or", "or -> and", "not x -> x", "* -> //", "+ -> -", "string emptied",
            "range stop -1", "index +1", "slice stop -1", "return deleted", "expr deleted"} <= details


def test_generation_is_deterministic_bounded_and_spread_over_operators():
    a = mu.generate_mutants(TOPK, max_mutants=8, seed=3)
    b = mu.generate_mutants(TOPK, max_mutants=8, seed=3)
    c = mu.generate_mutants(TOPK, max_mutants=8, seed=4)
    assert [m.mutant_id for m in a] == [m.mutant_id for m in b]
    assert len(a) == 8 and len(by_operator(a)) >= 5
    assert {m.mutant_id for m in a} != {m.mutant_id for m in c}
    assert mu.generate_mutants(TOPK, operators=("comparison",), max_mutants=99) and all(
        m.operator == "comparison" for m in mu.generate_mutants(TOPK, operators=("comparison",)))
    with pytest.raises(ValueError):
        mu.generate_mutants(TOPK, operators=("nope",))


def test_docstrings_are_not_mutated_and_unparsable_code_has_no_mutants():
    mutants = mu.generate_mutants('def solve(x):\n    """Doc."""\n    return x\n', max_mutants=99)
    assert all("Doc." in m.source for m in mutants)
    assert mu.generate_mutants("def solve(:") == []
    assert mu.generate_mutants("def solve(x):\n    pass\n") == []  # nothing to edit


def test_good_tests_score_high_and_weak_tests_score_low():
    good = mu.mutation_score(TOPK, TOPK_TESTS, entry_point="solve", limits=FAST)
    assert good.valid and good.score >= 0.9 and good.passes()
    assert good.n_killed == sum(o.killed for o in good.outcomes) and good.n_mutants == len(good.outcomes)
    killed = next(o for o in good.outcomes if o.killed and o.reason == "wrong_answer")
    assert killed.failing and len(killed.results) == len(TOPK_TESTS)

    weak = mu.mutation_score(TOPK, [HiddenCase(([], 0), 0), HiddenCase(([], 1), 0)], entry_point="solve",
                             limits=FAST)
    assert weak.valid and weak.score < mu.DEFAULT_MIN_SCORE and not weak.passes()
    assert any(not o.killed and o.failing == () for o in weak.outcomes)


def test_reference_must_pass_its_own_tests():
    rep = mu.mutation_score(TOPK, [HiddenCase(([3, 1, 2], 2), 6)], entry_point="solve", limits=FAST)
    assert rep.flags == ("reference_fails_tests",) and rep.score == 0.0 and not rep.passes(0.0)
    rep = mu.mutation_score("def solve(x):\n    return x + undefined\n", [HiddenCase((1,), 1)], entry_point="solve",
                            limits=FAST)
    assert rep.flags == ("reference_fails_tests",)
    rep = mu.mutation_score("def other(x):\n    return x + 1\n", [HiddenCase((1,), 2)], entry_point="solve",
                            limits=FAST)
    assert rep.flags == ("reference_load_error",)
    rep = mu.mutation_score("def solve(x):\n    pass\n", [HiddenCase((1,), None)], entry_point="solve", limits=FAST)
    assert rep.flags == ("no_mutants",)


def test_looping_and_crashing_mutants_are_killed_without_taking_the_batch_down():
    loop = "def solve(n):\n    i = 0\n    while i < n:\n        i += 1\n    return i\n"
    rep = mu.mutation_score(loop, [HiddenCase((3,), 3), HiddenCase((0,), 0)], entry_point="solve", limits=FAST,
                            per_program_s=1.0)
    assert rep.valid
    reasons = {o.reason for o in rep.outcomes}
    assert "timeout" in reasons and "wrong_answer" in reasons
    assert all(o.killed for o in rep.outcomes if o.reason == "timeout")


def test_extra_inputs_run_on_the_reference_only_and_do_not_count():
    hang = "def solve(n):\n    steps = 0\n    while n != 1:\n        n = n // 2 if n % 2 == 0 else 3 * n + 1\n" \
           "        steps += 1\n    return steps\n"
    tests = [HiddenCase((6,), 8), HiddenCase((1,), 0), HiddenCase((7,), 16), HiddenCase((2,), 1)]
    rep = mu.mutation_score(hang, tests, entry_point="solve", limits=FAST, per_program_s=1.0, max_mutants=10,
                            extra_inputs=[(3,), (0,), ("x",), (4,)])       # 0 loops forever, "x" raises
    assert rep.valid and len(rep.reference_results) == len(tests)
    assert rep.extra_results == ({"ok": True, "value": {"__i__": "7"}}, None,
                                 {"ok": False, "error": "TypeError"}, {"ok": True, "value": {"__i__": "2"}})
    assert all(len(o.results) in (0, len(tests)) for o in rep.outcomes)
    base = mu.mutation_score(hang, tests, entry_point="solve", limits=FAST, per_program_s=1.0, max_mutants=10)
    assert rep.score == base.score and base.extra_results == ()


def test_nothing_else_runs_when_the_reference_does_not_finish():
    loop = "def solve(n):\n    while True:\n        n += 1\n"
    rep = mu.mutation_score(loop, [HiddenCase((1,), 1)], entry_point="solve", limits=FAST, per_program_s=0.5)
    assert rep.flags == ("reference_timeout",) and rep.outcomes == ()
    batch = mu.run_plan([loop, "def solve(n):\n    return n\n"], "solve", [(1,)], [(0, [0]), (1, [0]), (1, [0])],
                        limits=FAST, per_program_s=0.5, first_must_pass=True)
    assert [r.status for r in batch.runs] == ["timeout", "skipped", "skipped"]
    batch = mu.run_plan([loop, "def solve(n):\n    return n\n"], "solve", [(1,)], [(0, [0]), (1, [0])],
                        limits=FAST, per_program_s=0.5)
    assert [r.status for r in batch.runs] == ["timeout", "ok"]


def test_run_plan_runs_each_entry_separately():
    programs = ["def solve(x):\n    return x + 1\n", "def solve(x):\n    return x * 10\n"]
    batch = mu.run_plan(programs, "solve", [(1,), (2,), (3,)], [(0, [0, 2]), (1, [1]), (0, [])], limits=FAST)
    assert batch.flags == ()
    assert [[r["value"]["__i__"] for r in run.results] for run in batch.runs] == [["2", "4"], ["20"], []]
    with pytest.raises(ValueError):
        mu.run_plan(programs, "solve", [(1,)], [(2, [0])])
    with pytest.raises(ValueError):
        mu.run_plan(programs, "solve", [(1,)], [(0, [1])])
    assert mu.run_plan(programs, "solve", [(1,)], []) == mu.BatchRun(())


def test_run_programs_isolates_each_program():
    programs = [
        "def solve(x):\n    return x * 2\n",
        "def solve(x):\n    while True:\n        pass\n",
        "def solve(x):\n    raise ValueError('no')\n",
        "def nope(x):\n    return x\n",
        "import os\ndef solve(x):\n    os._exit(3)\n",
        "def solve(x):\n    return {1, 2} if x else object()\n",
    ]
    batch = mu.run_programs(programs, "solve", [(1,), (0,)], limits=FAST, per_program_s=1.0)
    assert batch.flags == ()
    ok, loop, err, missing, died, odd = batch.runs
    assert ok.status == "ok" and [r["value"] for r in ok.results] == [{"__i__": "2"}, {"__i__": "0"}]
    assert loop.status == "timeout" and loop.results == ()
    assert err.status == "ok" and err.results[0] == {"ok": False, "error": "ValueError"}
    assert missing.status == "load_error"
    assert died.status == "crash"
    assert odd.status == "ok" and odd.results[1]["value"] == {"__x__": "object"}


def test_run_programs_rejects_bad_arguments():
    with pytest.raises(ValueError):
        mu.run_programs(["x = 1"], "not an identifier", [(1,)])
    with pytest.raises(TypeError):
        mu.run_programs(["x = 1"], "solve", [(object(),)])
    assert mu.run_programs([], "solve", [(1,)]) == mu.BatchRun(())
    with pytest.raises(ValueError):
        mu.mutation_score(TOPK, [], entry_point="solve")
    with pytest.raises(ValueError):
        mu.mutation_score(TOPK, [HiddenCase((1,), 1, {"k": 2})], entry_point="solve")
