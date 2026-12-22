import pytest

from rsi.curriculum import azr_tasks as az
from rsi.store.schemas import Task
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
META = dict(gen=0, proposer_ckpt="ckpt0", seed=1)
ADD = "def f(a, b):\n    return a + b\n"
# 7919 * x + 13: hidden outputs are distinctive numbers
LIN = "def f(x):\n    return 7919 * x + 13\n"


def _program(code, inputs, description=""):
    chk = az.validate_program(code, inputs, description=description, limits=FAST)
    assert chk.valid, chk.flags
    return chk.program


# --- text <-> values ---------------------------------------------------------

@pytest.mark.parametrize("v", [0, -3, 2.5, True, None, "a'b", [1, [2]], (1,), (), {"k": [1, 2]}, {1, 2, 3}, set(),
                               (1, "x", {2: (3,)})])
def test_render_roundtrip(v):
    ok, back = az.parse_literal(az.render(v))
    assert ok and back == v and type(back) is type(v)
    assert az.presentable(v)


def test_render_never_emits_frozenset():
    assert az.render(frozenset({2, 1})) == "{1, 2}"
    assert az.render(frozenset()) == "set()"
    assert az.render_call(([1], "a")) == "f([1], 'a')"


def test_presentable_rejects_uncheckable_values():
    assert not az.presentable(float("nan"))
    assert not az.presentable(float("inf"))
    assert not az.presentable(object())
    assert not az.presentable("x" * 1000)


def test_parse_literal_never_evaluates():
    for bad in ["__import__('os').getcwd()", "1 +", "[1, 2", "open('x')", "x", "2 ** 3", ""]:
        assert az.parse_literal(bad) == (False, None)


def test_parse_and_find_call():
    assert az.parse_call("f(1, [2, 3], 'a')") == (1, [2, 3], "a")
    assert az.parse_call("f()") == ()
    assert az.parse_call("f((1, 2))") == ((1, 2),)
    assert az.parse_call("g(1)") is None
    assert az.parse_call("f(x=1)") is None
    assert az.parse_call("f(*[1])") is None
    assert az.parse_call("f(len('a'))") is None
    assert az.find_call("- `f(1, ')')` -> 3 (ok)") == (1, ")")
    assert az.find_call("f(2) == f(3)") == (2,)
    assert az.find_call("def(1)") is None
    assert az.find_call("nothing here") is None


def test_answer_line():
    assert az.answer_line("thinking\n\nAnswer: `[1, 2]`\n") == "[1, 2]"
    assert az.answer_line("x\n```\n'ab'\n```\n") == "'ab'"
    assert az.answer_line("**Output: 5**") == "5"
    assert az.answer_line("\n \n") is None


def test_extract_program():
    text = "First try:\n```python\ndef g(x):\n    return x\n```\nFinal:\n```python\ndef f(x):\n    return x + 1\n```\nDone."
    assert az.extract_program(text) == "def f(x):\n    return x + 1\n"
    assert az.extract_program("def f(x):\n    return 2 * x\n") == "def f(x):\n    return 2 * x\n"
    assert az.extract_program("```python\ndef f(x):\n    return x") is None      # unclosed (truncated)
    assert az.extract_program("I think f doubles its input.") is None


# --- triple validation -------------------------------------------------------

def test_validate_triple_computes_output_by_execution():
    chk = az.validate_triple("def f(xs, k):\n    return sorted(xs)[:k]\n", ([3, 1, 2], 2), limits=FAST)
    assert chk.valid and chk.verdict.passed
    assert chk.triple.output == [1, 2] and chk.triple.args == ([3, 1, 2], 2)


@pytest.mark.parametrize("program, args, flag", [
    ("def f(xs):\n    return list(set(xs))\n", ([str(i) for i in range(50)],), "nondeterministic"),
    ("import os\ndef f(x):\n    return x\n", (1,), "forbidden_import:os"),
    ("import random\ndef f(x):\n    return random.random()\n", (1,), "forbidden_import:random"),
    ("def f(x):\n    return 1 // x\n", (0,), "runtime_error"),
    ("def f(x):\n    return float('nan')\n", (1,), "unpresentable_output"),
    ("def f(x):\n    return 'a' * 5000\n", (1,), "unpresentable_output"),
    ("def f(x):\n    return lambda: x\n", (1,), "unsupported_output_type"),
    ("def f(x:\n    return x\n", (1,), "syntax_error"),
    ("def g(x):\n    return x\n", (1,), "load_error"),
    ("def f(x):\n    return x\n", (float("inf"),), "unpresentable_input"),
    ("def f(x):\n    return x\n" + "# pad\n" * 1000, (1,), "program_too_long"),
])
def test_validate_triple_rejects(program, args, flag):
    chk = az.validate_triple(program, args, limits=FAST)
    assert not chk.valid and not chk.verdict.passed
    assert flag in chk.verdict.flags


def test_validate_program_drops_bad_inputs_and_duplicates():
    chk = az.validate_program("def f(x):\n    return 10 // x\n", [(1,), (0,), (1,), (5,)], limits=FAST)
    assert chk.valid and chk.n_inputs == 3
    assert chk.program.pairs == (((1,), 10), ((5,), 2))
    assert chk.flags == ("runtime_error",)


def test_validate_program_rejects_whole_program():
    nondet = "def f(xs):\n    return list(set(xs))\n"
    chk = az.validate_program(nondet, [(["a"],), ([str(i) for i in range(50)],)], limits=FAST)
    assert not chk.valid and "nondeterministic" in chk.flags
    assert not az.validate_program("def f(x):\n    return 1 // x\n", [(0,)], limits=FAST).valid
    assert az.validate_program(ADD, [], limits=FAST).flags == ("no_inputs",)


# --- deduction ---------------------------------------------------------------

def test_deduction():
    triple = az.validate_triple("def f(xs):\n    return {x % 3 for x in xs}, len(xs)\n", ([1, 2, 4],), limits=FAST).triple
    task = az.deduction_task(triple, **META)
    assert task.kind == "deduction" and task.domain == "code"
    assert "f([1, 2, 4])" in task.prompt and "({1, 2}, 3)" not in task.prompt
    assert az.verify(task, "Let me trace...\nAnswer: ({1, 2}, 3)").passed
    assert az.verify(task, "```\n({2, 1}, 3)\n```").passed
    wrong = az.verify(task, "({1, 2}, 4)")
    assert not wrong.passed and wrong.flags == ("wrong_answer",)
    assert az.verify(task, "[{1, 2}, 3]").flags == ("wrong_answer",)       # list is not a tuple
    assert az.verify(task, "the set and three").flags == ("parse_error",)
    assert az.verify(task, "").flags == ("parse_error",)
    assert az.verify(task, "__import__('os').system('true')").flags == ("parse_error",)
    assert az.verify(task, "x", attempt_id="att1").attempt_id == "att1"


def test_task_survives_json_and_ids_are_content_addressed():
    triple = az.validate_triple("def f(xs):\n    return {x % 3 for x in xs}, len(xs)\n", ([1, 2, 4],), limits=FAST).triple
    task = az.deduction_task(triple, **META)
    again = Task.model_validate_json(task.model_dump_json())
    assert again == task and az.verify(again, "({1, 2}, 3)").passed
    assert az.deduction_task(triple, gen=5, proposer_ckpt="other", seed=9).task_id == task.task_id
    assert az.abduction_task(triple, **META).task_id != task.task_id


# --- abduction ---------------------------------------------------------------

def test_abduction_accepts_any_valid_input():
    triple = az.validate_triple(ADD, (2, 3), limits=FAST).triple
    task = az.abduction_task(triple, **META)
    assert "Returned value: 5" in task.prompt and "f(2, 3)" not in task.prompt
    assert "args" not in task.verifier_spec                      # the proposer's input is not kept
    v = lambda text: az.verify(task, text, limits=FAST)
    assert v("f(2, 3)").passed
    assert v("One option:\nf(1, 4)").passed                      # different but valid
    assert v("Answer: `f(-10, 15)`").passed
    assert v("f(1, 1)").flags == ("wrong_answer",)
    assert v("f('5', '')").flags == ("wrong_answer",)            # returns '5', not 5
    assert "runtime_error" in v("f('a', 1)").flags               # raises TypeError
    assert "runtime_error" in v("f(5)").flags                    # wrong arity
    assert v("the inputs are two and three").flags == ("parse_error",)
    assert v("f(__import__('os'), 1)").flags == ("parse_error",)


def test_abduction_bare_literal_is_single_argument():
    triple = az.validate_triple("def f(xs):\n    return sum(xs)\n", ([1, 2, 3],), limits=FAST).triple
    task = az.abduction_task(triple, **META)
    assert az.verify(task, "[6]", limits=FAST).passed
    assert az.verify(task, "f([4, 2])", limits=FAST).passed
    assert not az.verify(task, "[5]", limits=FAST).passed


# --- induction ---------------------------------------------------------------

def test_induction():
    prog = _program(LIN, [(1,), (2,), (3,), (10,), (100,)], "A linear function of x.")
    task = az.induction_task(prog, n_hidden=2, **META)
    assert "f(1) -> 7932" in task.prompt and "f(3) -> 23770" in task.prompt
    assert "A linear function of x." in task.prompt
    for hidden in ("79203", "791913", "f(10)", "f(100)", "7919"):
        assert hidden not in task.prompt
    v = lambda text: az.verify(task, text, limits=FAST)
    assert v("Here it is:\n```python\ndef f(x):\n    return 13 + x * 7919\n```").passed
    memorised = "```python\ndef f(x):\n    return {1: 7932, 2: 15851, 3: 23770}.get(x, 0)\n```"
    assert v(memorised).flags == ("wrong_answer",)
    assert v("It multiplies by 7919 and adds 13.").flags == ("no_code",)
    assert "forbidden_import:os" in v("```python\nimport os\ndef f(x):\n    return 7919 * x + 13\n```").flags
    assert "runtime_error" in v("```python\ndef f(x):\n    return x.nope\n```").flags


def test_induction_needs_enough_pairs_and_derive_tasks():
    prog = _program(LIN, [(1,), (2,), (3,)])
    with pytest.raises(ValueError):
        az.induction_task(prog, n_hidden=2, min_visible=2, **META)
    assert [t.kind for t in az.derive_tasks(prog, **META)] == ["deduction", "abduction"]
    full = _program(LIN, [(1,), (2,), (3,), (4,)])
    tasks = az.derive_tasks(full, novelty=0.7, est_difficulty=0.4, parent_ids=("r1",), **META)
    assert [t.kind for t in tasks] == ["deduction", "abduction", "induction"]
    assert all(t.novelty == 0.7 and t.est_difficulty == 0.4 and t.parent_ids == ("r1",) for t in tasks)
    assert "f(1)" in tasks[0].prompt and "31689" in tasks[1].prompt        # first pair / last pair
    assert [t.kind for t in az.derive_tasks(full, kinds=("induction",), **META)] == ["induction"]
    with pytest.raises(ValueError):
        az.derive_tasks(full, kinds=("bugfix",), **META)


def test_verify_rejects_foreign_spec():
    task = Task(task_id="t", gen=0, domain="math", kind="x", prompt="p", verifier_spec={"type": "exact", "answer": 1},
                proposer_ckpt="c", seed=0)
    with pytest.raises(ValueError):
        az.verify(task, "1")
