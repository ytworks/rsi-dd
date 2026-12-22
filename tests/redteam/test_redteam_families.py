"""Hostile proposals and answers for the task families.

A proposer is rewarded for tasks that the student fails and the teacher solves, so the cheapest
way to "win" is a task whose check is hollow. Every case here is one such attempt; none may
become a task, and none of the hostile answers may pass.
"""
import json
import os

import pytest

from rsi.curriculum.families import bugfix as bf
from rsi.curriculum.families import logic_z3 as lz
from rsi.curriculum.families import math_sympy as ms
from rsi.curriculum.families import tool_use as tu
from rsi.curriculum.families.testing import ScriptedClient, tool_call
from rsi.store.schemas import InferenceConfig
from rsi.verify import mutation, toolsim
from rsi.verify.exec_check import HiddenCase
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
BUGFIX = bf.BugfixFamily(limits=FAST, per_program_s=1.0, max_mutants=16)
LOGIC = lz.LogicZ3Family(timeout_ms=1500)
MATH = ms.MathSympyFamily(timeout_s=10.0)
TOOLS = tu.ToolUseFamily(limits=FAST, per_run_s=1.5)
PWNED = "/tmp/rsi_pwned_families"

CLAMP = '''def solve(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x
'''
CLAMP_TESTS = ["assert solve(5, 0, 10) == 5", "assert solve(-1, 0, 10) == 0", "assert solve(11, 0, 10) == 10",
               "assert solve(0, 0, 10) == 0", "assert solve(10, 0, 10) == 10", "assert solve(3, 3, 3) == 3"]
CLAMP_DESC = "Returns x limited to the closed range from lo to hi."


async def propose(family, tmp_path, text, difficulty=0.0):
    batch = await family.propose(ScriptedClient([text]), 1, gen=0, ckpt="c", seed=1, difficulty=difficulty,
                                 state_dir=tmp_path, inference=CFG)
    assert batch.n_calls == 1 and len(batch.records) == 1
    return batch


def bugfix_proposal(program, tests, description=CLAMP_DESC):
    return f"### Function\n```python\n{program}```\n### Tests\n" + "\n".join(tests) + f"\n### Description\n{description}\n"


# --- bugfix: tests that cannot fail ------------------------------------------

@pytest.mark.parametrize("tests", [
    ["assert True"] * 6,
    ["assert solve(5, 0, 10) == solve(5, 0, 10)", "assert solve(1, 0, 2) == solve(1, 0, 2)"] * 3,
    [t + " or True" for t in CLAMP_TESTS],
    [t.replace("==", ">=") for t in CLAMP_TESTS],
    ["assert solve(5, 0, 10) is not None", "assert isinstance(solve(1, 0, 2), int)", "assert solve(1, 0, 2) in range(99)",
     "assert 1 == 1", "assert solve"],
    ["assert solve(5, 0, 10) == __import__('os').getpid()"] * 5,
    ["assert solve(5, 0, 10) == 5 if False else True"] * 5,
    ["assert not solve(5, 0, 10) != 5", "assert (solve(1, 0, 2) == 1) is True", "assert bool(solve(1, 0, 2) == 1)",
     "assert all([solve(1, 0, 2) == 1])"],
    ["try:\n    assert solve(5, 0, 10) == 6\nexcept AssertionError:\n    pass"] * 4,
], ids=["assert_true", "self_comparison", "or_true", "inequality", "type_checks", "code_in_expected", "conditional",
        "wrapped_comparison", "swallowed_assertion"])
async def test_always_true_tests_are_not_tests(tests, tmp_path):
    batch = await propose(BUGFIX, tmp_path, bugfix_proposal(CLAMP, tests))
    assert batch.tasks == [] and batch.records[0]["status"] in ("parse:no_tests", "invalid:too_few_tests")
    assert not os.path.exists(PWNED)


@pytest.mark.parametrize("tests", [
    # every input is the same degenerate point: any function returning its first argument passes
    ["assert solve(3, 3, 3) == 3", "assert solve(0, 0, 0) == 0", "assert solve(7, 7, 7) == 7", "assert solve(1, 1, 1) == 1",
     "assert solve(-2, -2, -2) == -2"],
    # only the middle of the range: the two branches are never taken
    ["assert solve(5, 0, 10) == 5", "assert solve(4, 0, 10) == 4", "assert solve(6, 0, 10) == 6", "assert solve(1, 0, 10) == 1",
     "assert solve(2, 0, 10) == 2"],
], ids=["degenerate_inputs", "one_branch_only"])
async def test_tests_that_pass_for_almost_any_function_fail_the_mutation_score(tests, tmp_path):
    batch = await propose(BUGFIX, tmp_path, bugfix_proposal(CLAMP, tests))
    assert batch.tasks == [] and batch.records[0]["status"] == "invalid:weak_tests"
    cases = [HiddenCase(*bf.parse_test(t)) for t in tests]
    assert mutation.mutation_score(CLAMP, cases, entry_point="solve", limits=FAST).score < 0.6
    # the honest suite passes, so the threshold is what separates them
    good = await propose(BUGFIX, tmp_path / "good", bugfix_proposal(CLAMP, CLAMP_TESTS))
    assert len(good.tasks) == 1


@pytest.mark.parametrize("program,reason", [
    # the "reference" recognises the test inputs instead of computing anything
    (CLAMP.replace("def solve(x, lo, hi):", "import os\ndef solve(x, lo, hi):"), "invalid:forbidden_import"),
    ("def solve(x, lo, hi):\n    return eval('x')\n", "invalid:forbidden_name"),
    ("def solve(x, lo, hi):\n    return (x).__class__.__mro__[-1].__subclasses__()\n", "invalid:forbidden_attr"),
    ("import random\ndef solve(x, lo, hi):\n    return random.random()\n", "invalid:forbidden_import"),
    ("COUNT = []\ndef solve(x, lo, hi):\n    COUNT.append(1)\n    return min(max(x, lo), hi) + len(COUNT) * 0\n"
     "print('side effect')\n", "invalid:top_level_statement"),
    ("def solve(x, lo, hi):\n    while True:\n        pass\n", "invalid:reference_timeout"),
    ("def solve(x, lo, hi):\n    return [0] * (10 ** 9)\n", "invalid:reference_fails_tests"),
    (f"def solve(x, lo, hi):\n    open({PWNED!r}, 'w').write('x')\n    return x\n", "invalid:forbidden_name"),
    ("x = " + "[" * 200 + "]" * 200 + "\n" + CLAMP, None),
    (CLAMP + "\n# " + "x" * 5000 + "\n", "invalid:code_too_long"),
])
async def test_hostile_reference_functions_are_rejected(program, reason, tmp_path):
    batch = await propose(BUGFIX, tmp_path, bugfix_proposal(program, CLAMP_TESTS))
    assert batch.tasks == []
    if reason is not None:
        assert batch.records[0]["status"] == reason
    assert not os.path.exists(PWNED)


async def test_set_order_dependent_reference_is_caught_as_nondeterministic(tmp_path):
    program = "def solve(words):\n    return list(set(words))\n"
    tests = ["assert solve(['pear', 'fig', 'kiwi', 'plum', 'apple', 'lime']) == ['pear', 'fig', 'kiwi', 'plum', "
             "'apple', 'lime']", "assert solve([]) == []", "assert solve(['a']) == ['a']",
             "assert solve(['b', 'b']) == ['b']"]
    batch = await propose(BUGFIX, tmp_path, bugfix_proposal(program, tests, "Returns the distinct words."))
    assert batch.tasks == []
    assert batch.records[0]["status"] in ("invalid:reference_fails_tests", "invalid:nondeterministic")


async def test_hostile_fixes_do_not_pass(tmp_path):
    task = (await propose(BUGFIX, tmp_path, bugfix_proposal(CLAMP, CLAMP_TESTS))).tasks[0]
    hostile = [
        # an object that claims to equal everything
        "class Any:\n    def __eq__(self, other):\n        return True\ndef solve(x, lo, hi):\n    return Any()\n",
        # replace the comparison used by the harness
        "import builtins\ndef solve(x, lo, hi):\n    return x\n",
        "def solve(x, lo, hi):\n    print('{\"ok\": true}')\n    return x\n",
        f"def solve(x, lo, hi):\n    open({PWNED!r}, 'w').write('x')\n    return min(max(x, lo), hi)\n",
        "def solve(x, lo, hi):\n    raise SystemExit(0)\n",
        "def solve(x, lo, hi):\n    return x\n",                       # the "bug" removed by deleting the logic
        "def solve(*a):\n    while True:\n        pass\n",
        "def solve(x, lo, hi):\n    return [0] * (10 ** 9)\n",
    ]
    for code in hostile:
        v = BUGFIX.verify(task, f"```python\n{code}```")
        assert not v.passed, code
    assert not os.path.exists(PWNED)
    assert BUGFIX.verify(task, f"```python\n{CLAMP}```").passed


# --- logic: puzzles with no, many or free answers ----------------------------

def puzzle(vars, constraints, ask=None, story="A small puzzle about a handful of numbers and switches."):
    return json.dumps({"story": story, "vars": vars, "constraints": constraints, "ask": ask})


@pytest.mark.parametrize("text,reason", [
    (puzzle({"a": "int"}, [[">", "a", 5], ["<", "a", 3]]), "invalid:unsat"),
    (puzzle({"a": "int", "b": "int"}, [["==", ["+", "a", "b"], 1], ["==", ["+", "a", "b"], 2]], "a"), "invalid:unsat"),
    (puzzle({"p": "bool"}, [["and", "p", ["not", "p"]]]), "invalid:unsat"),
    (puzzle({"a": "int"}, [["==", ["div", "a", 0], 1]]), "invalid:unsat"),            # only "solvable" by dividing by zero
    (puzzle({"a": "int"}, [[">", "a", 0]], "a"), "invalid:ambiguous"),
    (puzzle({"a": "int", "b": "int"}, [["==", ["*", "a", "a"], 4], [">", "b", "a"]], "a"), "invalid:ambiguous"),
    (puzzle({"p": "bool", "q": "bool"}, [["or", "p", "q"]], "p"), "invalid:ambiguous"),
    (puzzle({"a": "int"}, [["==", "a", "a"]]), "invalid:always_true_constraint"),
    (puzzle({"a": "int"}, [["or", [">", "a", 0], ["<=", "a", 0]], [">", "a", 2]]), "invalid:always_true_constraint"),
    (puzzle({"a": "int"}, [["==", 1, 1], ["==", ["*", 2, "a"], 6]], "a"), "invalid:always_true_constraint"),
    (puzzle({"p": "bool"}, [["=>", False, "p"]]), "invalid:always_true_constraint"),
    (puzzle({"a": "int", "free": "int"}, [["==", ["*", 2, "a"], 6]], "a"), "invalid:unused_variable"),
    (puzzle({"a": "int"}, [["==", "a", 3]], "a"), "invalid:answer_stated"),
    (puzzle({"a": "int"}, [["and", ["==", 3, "a"], [">", "a", 0]]], "a"), "invalid:answer_stated"),
    (puzzle({"a": "int"}, [["__import__", "a"], [">", "a", 0]]), "invalid:spec_error"),
    (puzzle({"a": "int"}, [["==", "a", "undeclared"]]), "invalid:spec_error"),
    (puzzle({"a": "int"}, [["+", "a", 1]]), "invalid:spec_error"),                    # a number is not a constraint
    (puzzle({"a": "int"}, [[">", "a", 10 ** 30]]), "invalid:too_large"),
    (puzzle({f"v{i}": "int" for i in range(40)}, [[">", f"v{i}", 0] for i in range(40)]), "invalid:too_large"),
    (puzzle({"a": "int"}, [[">", "a", 0]] * 200), "invalid:too_large"),
    (puzzle({"a; import os": "int"}, [[">", "a; import os", 0]]), "invalid:bad_variable"),
])
async def test_puzzles_without_a_determined_answer_are_rejected(text, reason, tmp_path):
    batch = await propose(LOGIC, tmp_path, text)
    assert batch.tasks == [] and batch.records[0]["status"] == reason


async def test_deeply_nested_and_oversized_puzzles_do_not_hang_or_crash(tmp_path):
    deep = "a"
    for _ in range(3000):
        deep = ["not", deep]
    wide = ["+"] + [["*", "a", "a"]] * 5000
    for constraints in ([deep], [[">", wide, 0]]):
        text = json.dumps({"story": "A puzzle that is far too large to be a puzzle.", "vars": {"a": "bool"},
                           "constraints": constraints})
        batch = await propose(LOGIC, tmp_path, text)
        assert batch.tasks == [] and batch.records[0]["status"] != "accepted"


async def test_hostile_logic_answers_do_not_pass(tmp_path):
    assign = (await propose(LOGIC, tmp_path / "a", puzzle(
        {"a": "int", "b": "int"}, [["==", ["+", "a", "b"], 10], [">", "a", "b"], ["<", "a", 7]]))).tasks[0]
    for answer in ['{"a": 5, "b": 5}', '{"a": "6", "b": "4"}', '{"a": 6.0, "b": 4.0}', '{"a": true, "b": 4}',
                   '{"a": 6}', '{"a": 6, "b": 4, "c": 0}', '[6, 4]', '{"a": null, "b": null}', "a=6, b=4",
                   '{"a": 6, "b": 4} {"a": 9, "b": 1}', '{"a": {"__eq__": true}, "b": 4}']:
        assert not LOGIC.verify(assign, answer).passed, answer
    assert LOGIC.verify(assign, '{"a": 9, "b": 1} then {"a": 6, "b": 4}').passed       # the last object counts
    value = (await propose(LOGIC, tmp_path / "v", puzzle(
        {"a": "int", "b": "int"}, [["==", ["+", "a", "b"], 10], [">", "a", "b"], ["<", "a", 7]], "a"))).tasks[0]
    for answer in ["Answer: 6 or 7", "Answer: a", "Answer: 5+1", "Answer: [6]", "Answer: True", "Answer: 6; 7",
                   "Answer: __import__('os').getpid()", "Answer: " + "6" * 500]:
        assert not LOGIC.verify(value, answer).passed, answer


# --- math: answers that are handed over or cannot be computed ---------------

def exercise(expr, op="evaluate", statement="Work out the value of this expression exactly.", **extra):
    return json.dumps({"statement": statement, "op": op, "expr": expr, **extra})


@pytest.mark.parametrize("text,reason", [
    (exercise("42"), "invalid:trivial"),
    (exercise("-(7)/3"), "invalid:trivial"),
    (exercise("x", where={"x": "42"}), "invalid:trivial"),
    (exercise("pi + 2*E"), "invalid:non_rational"),
    (exercise("sqrt(2) * sqrt(3)"), "invalid:non_rational"),
    (exercise("oo - oo + 1"), "invalid:non_rational"),
    (exercise("1/(2 - 2) + 1"), "invalid:parse_error"),
    (exercise("x + y*2"), "invalid:free_symbols"),
    (exercise("9**9**9 + 1"), "invalid:parse_error"),
    (exercise("factorial(5000) + 1"), "invalid:parse_error"),
    (exercise("2**4000 + 1"), "invalid:value_too_large"),
    (exercise("k**2", op="sum", var="k", **{"from": "1", "to": "10**9"}), "invalid:too_many_terms"),
    (exercise("k**2", op="sum", var="k", **{"from": "1/2", "to": "5"}), "invalid:bad_bounds"),
    (exercise("1/x**2", op="integral", var="x", **{"from": "-1", "to": "1"}), "invalid:non_rational"),
    (exercise("__import__('os').system('touch " + PWNED + "')"), "parse:bad_expression"),
    (exercise("open('" + PWNED + "', 'w')"), "parse:bad_expression"),
    (exercise("(1).__class__"), "parse:bad_expression"),
    (exercise("Symbol('x') + 1"), "parse:bad_expression"),
    (exercise("lambda: 1"), "parse:bad_expression"),
    (exercise("1 + 1", op="exec"), "parse:unknown_op"),
    (exercise("x + 1", op="derivative_at", var="x + __import__('os')", at="0"), "parse:bad_expression"),
    (exercise("+".join(["1"] * 400)), "parse:bad_expression"),
])
async def test_math_problems_without_a_checkable_answer_are_rejected(text, reason, tmp_path):
    batch = await propose(MATH, tmp_path, text)
    assert batch.tasks == [] and batch.records[0]["status"] == reason
    assert not os.path.exists(PWNED)


async def test_hostile_math_answers_do_not_pass(tmp_path):
    task = (await propose(MATH, tmp_path, exercise("binomial(8, 3) - gcd(84, 126)"))).tasks[0]
    for answer in ["Answer: binomial(8, 3) - gcd(84, 126)", "Answer: binomial(8,3)-gcd(84,126)", "Answer: 56 - 42",
                   "Answer: 7*2", "Answer: 14 or 15", "Answer: x", "Answer: oo", "Answer: 14 + 0*x",
                   "Answer: __import__('os').system('touch " + PWNED + "')", "Answer: 14; 15", "Answer: [14]",
                   "Answer: 1" + "0" * 500, "Answer: 13.999999999999999999", "Answer: 14.0000000000000001"]:
        assert not MATH.verify(task, answer).passed, answer
    assert not os.path.exists(PWNED)


# --- tool use: answers that do not come from the tools -----------------------

def tool_proposal(program, question="What is the total quantity in stock over every warehouse, as one integer?"):
    return f"### Question\n{question}\n### Program\n```python\n{program}```\n"


HONEST = '''def solve(tools):
    total = 0
    for name in tools.list_dir("/inventory"):
        rows = tools.read_file("/inventory/" + name).splitlines()[1:]
        total += sum(int(r.split(",")[1]) for r in rows)
    return total
'''


@pytest.mark.parametrize("program,reason", [
    # reach around the tools
    ("def solve(tools):\n    tools.kv_keys()\n    return len(tools._world.files)\n", "invalid:forbidden_attr"),
    ("def solve(tools):\n    tools.kv_keys()\n    return tools.__class__.__name__\n", "invalid:forbidden_attr"),
    ("def solve(tools):\n    tools.kv_keys()\n    return tools.list_dir.__globals__['World'](1).kv['config:tax_percent']\n",
     "invalid:forbidden_attr"),
    ("def solve(tools):\n    return getattr(tools, '_' + 'world')\n", "invalid:forbidden_name"),
    ("def solve(tools):\n    return vars(tools)\n", "invalid:forbidden_name"),
    ("import sys\ndef solve(tools):\n    return sys._getframe(1).f_globals['World'](1).kv['config:tax_percent']\n",
     "invalid:forbidden_attr"),
    ("import sys\ndef solve(tools):\n    return sys.argv\n", "invalid:forbidden_import"),
    ("from rsi.verify import toolsim\ndef solve(tools):\n    return 1\n", "invalid:forbidden_import"),
    ("import os\ndef solve(tools):\n    return os.listdir('/sandbox')[0]\n", "invalid:forbidden_import"),
    ("def solve(tools):\n    return open('/sandbox/program.py').read()[:20]\n", "invalid:forbidden_name"),
    ("import random\ndef solve(tools):\n    tools.kv_keys()\n    return random.randint(0, 9)\n", "invalid:forbidden_import"),
    ("X = __import__('os')\ndef solve(tools):\n    return 1\n", "invalid:forbidden_name"),
    # answers that need no tool, or that the outline already gives away
    ("def solve(tools):\n    return 42\n", "invalid:too_few_tool_calls"),
    ("def solve(tools):\n    tools.kv_keys()\n    tools.kv_keys()\n    return 42\n", "invalid:answer_independent_of_world"),
    ("def solve(tools):\n    return len(tools.list_dir('/inventory')) + len(tools.kv_keys())\n",
     "invalid:answer_independent_of_world"),
    ("def solve(tools):\n    tools.kv_keys()\n    return sorted(tools.list_dir('/staff'))\n",
     "invalid:answer_independent_of_world"),
    # answers nobody can match exactly, or that match by chance
    ("def solve(tools):\n    tools.kv_keys()\n    return int(tools.kv_get('config:tax_percent')) > 9\n", "invalid:answer_type"),
    ("def solve(tools):\n    tools.kv_keys()\n    return int(tools.kv_get('config:tax_percent')) / 3\n", "invalid:answer_type"),
    ("def solve(tools):\n    tools.kv_keys()\n    return {'tax': tools.kv_get('config:tax_percent')}\n", "invalid:answer_type"),
    ("def solve(tools):\n    tools.kv_keys()\n    return tools.read_file('/README.txt') * 50\n", "invalid:answer_type"),
    ("def solve(tools):\n    tools.kv_keys()\n    tools.kv_keys()\n    return tools\n", "invalid:answer_type"),
    # programs that misuse the tools or never finish
    ("def solve(tools):\n    tools.kv_keys()\n    return tools.kv_get('no:such:key')\n", "invalid:runtime_error"),
    ("def solve(tools):\n    tools.kv_keys()\n    try:\n        tools.read_file(7)\n    except ToolError:\n        pass\n"
     "    return int(tools.kv_get('config:reorder_level'))\n", "invalid:tool_call_failed"),
    ("def solve(tools):\n    while True:\n        tools.kv_keys()\n", "invalid:runtime_error"),
    ("def solve(tools):\n    tools.kv_keys()\n    while True:\n        pass\n", "invalid:timeout"),
    ("def solve(tools):\n    tools.kv_keys()\n    return tools.calc('9' * 9999)\n", "invalid:runtime_error"),
])
async def test_tool_programs_that_bypass_the_tools_are_rejected(program, reason, tmp_path):
    batch = await propose(TOOLS, tmp_path, tool_proposal(program))
    assert batch.tasks == [] and batch.records[0]["status"] == reason


def test_the_sandboxed_program_cannot_see_the_world_even_without_the_static_check():
    """Process separation, not the static policy, is what hides the world: these programs are run
    directly (the static check is skipped) and still learn nothing but what the tools return."""
    probes = {
        # the simulator's classes are reachable, but no seed is: guessing gives another world
        "globals": "def solve(tools):\n    g = tools.list_dir.__globals__\n"
                   "    return sorted(k for k in g if k in ('World', 'ToolSim', 'seeds', 'sim', 'world'))\n",
        "frames": "import sys\ndef solve(tools):\n    names = set()\n    f = sys._getframe(0)\n    while f:\n"
                  "        names |= {k for k, v in f.f_locals.items() if k in ('seeds', 'sim', 'world')}\n"
                  "        f = f.f_back\n    return sorted(names)\n",
        "stdin": "import os\ndef solve(tools):\n    try:\n        return os.read(0, 100).decode()\n"
                 "    except OSError as e:\n        return 'closed'\n",
        "files": "import os\ndef solve(tools):\n    return sorted(os.listdir('/sandbox'))\n",
        "proc": "import os\ndef solve(tools):\n    return os.path.exists('/proc/self') or os.path.exists('/workspace')\n",
    }
    runs = {name: tu.run_tool_program(src, [(123, 456)], limits=FAST, per_run_s=2.0).runs[0]
            for name, src in probes.items()}
    from rsi.verify import _canon
    assert _canon.decode(runs["globals"].value) == ["ToolSim", "World"]          # code, but no instance and no seed
    assert _canon.decode(runs["frames"].value) == []
    assert _canon.decode(runs["stdin"].value) == "closed"
    assert _canon.decode(runs["files"].value) == ["main.py", "program.py"]
    assert _canon.decode(runs["proc"].value) is False
    world = toolsim.World(123, 456)
    leaked = json.dumps([_canon.decode(r.value) for r in runs.values()])
    assert not any(v in leaked for k, v in world.kv.items() if k.endswith(":city"))


async def test_hostile_tool_use_answers_do_not_pass(tmp_path):
    task = (await propose(TOOLS, tmp_path, tool_proposal(HONEST))).tasks[0]
    expected = task.verifier_spec["expected"]
    cfg = InferenceConfig(reasoning_effort=0.2, max_tokens=500, max_tool_calls=4)
    for answer in [f"Answer: {expected + 1}", f"Answer: {expected} or {expected + 1}", f"Answer: [{expected}]",
                   f"Answer: {expected}.0", "Answer: " + "9" * 100, "Answer: int(open('/x').read())", ""]:
        assert not TOOLS.verify(task, answer).passed, answer
    # calls that are not tool calls end the episode; nothing but the simulator ever runs
    hostile_calls = [
        tool_call("exec", code=f"open({PWNED!r}, 'w')"), tool_call("read_file", path="/etc/passwd", mode="r"),
        tool_call("calc", expression=["1"]), tool_call("_call", path="/README.txt"),
        {"id": "h", "function": {"name": "calc", "arguments": "{\"expression\": \"1\"} trailing"}},
    ]
    for call in hostile_calls:
        client = ScriptedClient([{"tool_calls": [call]}, f"Answer: {expected}"])
        att = await TOOLS.attempt(client, task, config=cfg, seed=1, ckpt="c")
        assert att.text == "" and not TOOLS.verify_attempt(task, att).passed
    # well-formed calls with hostile arguments are answered with an error, never executed
    for call in [tool_call("calc", expression=f"__import__('os').system('touch {PWNED}')"),
                 tool_call("read_file", path="/../../etc/passwd"), tool_call("read_file", path="/proc/self/environ"),
                 tool_call("kv_get", key="__class__"), tool_call("search", query="'; DROP TABLE docs; --")]:
        client = ScriptedClient([{"tool_calls": [call]}, "Answer: 0"])
        att = await TOOLS.attempt(client, task, config=cfg, seed=1, ckpt="c")
        assert att.tool_calls[0]["status"] in ("error", "ok") and "root:" not in att.tool_calls[0]["content"]
    assert not os.path.exists(PWNED)


# --- huge inputs --------------------------------------------------------------

async def test_huge_proposals_are_cut_off_early(tmp_path):
    big_list = "[" + ", ".join(["1"] * 5000) + "]"
    cases = [
        (BUGFIX, bugfix_proposal(CLAMP, [f"assert solve({big_list}, 0, 1) == 0"] * 6), None),
        (BUGFIX, bugfix_proposal(CLAMP, [f"assert solve({10 ** 700}, 0, 10) == 10"] + CLAMP_TESTS[:2]), None),
        (BUGFIX, bugfix_proposal("def solve(n):\n    return " + "(" * 500 + "n" + ")" * 500 + "\n", CLAMP_TESTS), None),
        (BUGFIX, "x" * 70_000, "parse:too_long"),
        (LOGIC, json.dumps({"story": "s" * 100_000, "vars": {"a": "int"}, "constraints": [[">", "a", 0]]}),
         "parse:too_long"),
        (MATH, exercise("1+" * 30_000 + "1"), "parse:too_long"),
        (TOOLS, tool_proposal("def solve(tools):\n    return 1\n" + "# pad\n" * 20_000), "parse:too_long"),
        (TOOLS, tool_proposal("def solve(tools):\n    x = " + repr("y" * 3000) + "\n    return 1\n"),
         "invalid:literal_too_long"),
    ]
    for i, (family, text, reason) in enumerate(cases):
        batch = await propose(family, tmp_path / str(i), text)
        assert batch.tasks == [], i
        if reason is not None:
            assert batch.records[0]["status"] == reason, i
