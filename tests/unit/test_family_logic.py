import json

import pytest

from rsi.curriculum import registry
from rsi.curriculum.families import logic_z3 as lz
from rsi.curriculum.families.testing import ScriptedClient
from rsi.store.schemas import InferenceConfig

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
FAM = lz.LogicZ3Family()

STORY = "Two friends share ten apples; Ann has more than Bob but fewer than seven."
VARS = {"a": "int", "b": "int"}
CONS = [["==", ["+", "a", "b"], 10], [">", "a", "b"], ["<", "a", 7]]


def puzzle(vars=VARS, constraints=CONS, ask="a", story=STORY, **extra):
    return json.dumps({"story": story, "vars": vars, "constraints": constraints, "ask": ask, **extra})


async def propose(tmp_path, script, *, gen=0, seed=1, difficulty=0.3):
    client = ScriptedClient(script)
    batch = await FAM.propose(client, len(script), gen=gen, ckpt="ck0", seed=seed, difficulty=difficulty,
                              state_dir=tmp_path, inference=CFG)
    return batch, client


# --- parsing and rendering ---------------------------------------------------

def test_parse_proposal_finds_the_object_and_reports_what_is_wrong():
    p = lz.parse_proposal("Here it is:\n```json\n" + puzzle() + "\n```\nHope it helps {not json}.")
    assert p.spec == {"vars": VARS, "constraints": CONS} and p.ask == "a" and p.story == STORY
    assert lz.parse_proposal(puzzle(ask=None)).ask is None
    assert lz.parse_proposal(json.dumps({"story": STORY, "vars": VARS, "constraints": CONS, "query": "b"})).ask == "b"
    assert lz.parse_proposal("no json") == "no_json"
    assert lz.parse_proposal('{"vars": {"a": "int"}}') == "no_json"
    assert lz.parse_proposal(puzzle(story="short")) == "no_story"
    assert lz.parse_proposal(puzzle(ask="zz")) == "bad_ask"
    assert lz.parse_proposal(puzzle(vars=[], constraints=CONS)) == "bad_spec"
    assert lz.parse_proposal(puzzle(constraints=[])) == "bad_spec"
    assert lz.parse_proposal("{" * 100_000) == "no_json"


def test_render_covers_every_operator():
    cases = [
        (["+", "a", 2, "b"], "a + 2 + b"), (["-", "a"], "-a"), (["-", "a", 1], "a - 1"),
        (["*", 2, ["+", "a", 1]], "2 * (a + 1)"), (["/", "r", 3], "r / 3"), (["div", "a", 2], "a div 2"),
        (["mod", "a", 2], "a mod 2"), (["abs", ["-", "a", "b"]], "abs(a - b)"), (["!=", "a", -3], "a != (-3)"),
        (["distinct", "a", "b", 1], "distinct(a, b, 1)"), (["and", "p", ["not", "q"]], "p and (not q)"),
        (["or", "p"], "p"), (["xor", "p", "q"], "p xor q"), (["=>", "p", ["<=", "a", 1]], "p implies (a <= 1)"),
        (["ite", "p", "a", ["+", "b", 1]], "(if p then a else b + 1)"),
        ([">=", "r", {"real": "3/4"}], "r >= (3/4)"), (["==", "p", True], "p == true"),
    ]
    for expr, text in cases:
        assert lz.render_expr(expr) == text
    with pytest.raises(ValueError):
        lz.render_expr(["nope", 1])
    statement = lz.formal_statement({"vars": {"a": "int", "p": "bool", "b": "int", "r": "real"}, "constraints": CONS})
    assert "- a, b: integer" in statement and "- p: boolean" in statement and "1. (a + b) == 10" in statement


def test_normalized_spec_ignores_variable_names():
    renamed = {"vars": {"x": "int", "y": "int"},
               "constraints": [["==", ["+", "x", "y"], 10], [">", "x", "y"], ["<", "x", 7]]}
    base = {"vars": VARS, "constraints": CONS}
    assert lz.normalized_spec(base, "a") == lz.normalized_spec(renamed, "x")
    assert lz.normalized_spec(base, "a") != lz.normalized_spec(base, "b") != lz.normalized_spec(base, None)


def test_shape_checks_and_stated_answers():
    ok = {"vars": VARS, "constraints": CONS}
    assert lz.shape_error(ok) is None
    assert lz.shape_error({"vars": {**VARS, "c": "int"}, "constraints": CONS}) == "unused_variable"
    assert lz.shape_error({"vars": {"a b": "int"}, "constraints": CONS}) == "bad_variable"
    assert lz.shape_error({"vars": {"a": "str"}, "constraints": CONS}) == "bad_variable"
    assert lz.shape_error({"vars": {"a": "int"}, "constraints": [[">", "a", 10 ** 12]]}) == "too_large"
    assert lz.shape_error({"vars": {"a": "int"}, "constraints": [[">", "a", 1]] * 49}) == "too_large"
    assert lz.shape_error({"vars": {"a": "real"}, "constraints": [[">", "a", 0.5]]}) == "bad_literal"
    assert lz.shape_error({"vars": {"a": "real"}, "constraints": [[">", "a", {"real": 5}]]}) == "bad_literal"
    assert lz.states_answer({"vars": VARS, "constraints": [["==", "a", 6], [">", "b", 0]]}, "a")
    assert lz.states_answer({"vars": VARS, "constraints": [["and", [">", "b", 0], ["==", 6, "a"]]]}, "a")
    assert lz.states_answer({"vars": {"p": "bool"}, "constraints": [["not", "p"]]}, "p")
    assert lz.states_answer({"vars": {"p": "bool"}, "constraints": ["p"]}, "p")
    assert not lz.states_answer(ok, "a")
    assert not lz.states_answer({"vars": VARS, "constraints": [["==", "a", "b"]]}, "a")


# --- proposing ---------------------------------------------------------------

async def test_value_and_assignment_puzzles_become_tasks(tmp_path):
    batch, client = await propose(tmp_path, [puzzle(), puzzle(
        vars={"p": "bool", "q": "bool", "n": "int"}, ask=None,
        constraints=[["xor", "p", "q"], ["=>", "p", [">", "n", 5]], ["<", "n", 3], [">=", "n", 0]],
        story="Exactly one of two switches is on, and the first one needs a count above five.")])
    assert [r["status"] for r in batch.records] == ["accepted", "accepted"] and batch.rejections == {}
    value, assign = batch.tasks
    assert (value.kind, value.domain) == ("logic_value", "logic") and assign.kind == "logic_assignment"
    assert registry.family_for(value).name == registry.family_for(assign).name == "logic_z3"
    assert value.verifier_spec["expected"] == 6 and value.verifier_spec["ask"] == "a"
    for task in batch.tasks:                       # the formal statement is in the prompt and declared decisive
        assert "formal statement is what counts" in task.prompt and "Constraints (all must hold):" in task.prompt
    assert STORY in value.prompt and "`a` has the same value" in value.prompt and "Answer: <value>" in value.prompt
    assert "JSON object" in assign.prompt and '"p": true' in assign.prompt
    assert "6" not in value.prompt.replace("10", "").split("Notation")[0].split("Constraints")[1]
    assert client.calls[0]["task_id"] == "propose-logic_z3-g0-s1-0"
    assert '"ask"' in client.calls[0]["prompt"] and "Target difficulty: 0.30" in client.calls[0]["prompt"]

    assert FAM.verify(value, "Ann must have 6.\nAnswer: 6", attempt_id="x").passed
    assert FAM.verify(value, "a = 6").passed
    assert FAM.verify(value, "**Answer:** `6`").passed
    assert FAM.verify(value, "Answer: 5").flags == ("wrong_answer",)
    assert FAM.verify(value, "Answer: six").flags == ("parse_error",)
    assert FAM.verify(value, "Answer: 6.0").flags == ("parse_error",)       # an integer is asked for
    assert FAM.verify(value, "").flags == ("parse_error",)

    good = FAM.verify(assign, 'Take q on.\n{"p": false, "q": true, "n": 2}', attempt_id="y")
    assert good.passed and good.attempt_id == "y"
    assert FAM.verify(assign, '```json\n{"p": false, "q": true, "n": 0}\n```').passed      # any solution is accepted
    assert "constraint_violated" in FAM.verify(assign, '{"p": true, "q": false, "n": 2}').flags
    assert FAM.verify(assign, '{"p": false, "q": true}').flags == ("missing_variable",)
    assert FAM.verify(assign, '{"p": false, "q": true, "n": 2.0}').flags == ("type_error",)
    assert FAM.verify(assign, "p is false").flags == ("parse_error",)
    text = FAM.feedback(FAM.verify(assign, '{"p": true, "q": false, "n": 2}'))
    assert "violates at least one constraint" in text


async def test_real_and_boolean_values(tmp_path):
    batch, _ = await propose(tmp_path, [
        puzzle(vars={"r": "real"}, constraints=[["==", ["*", 4, "r"], 3]], ask="r",
               story="Four equal shares of a quantity make three in total; how big is one share?"),
        puzzle(vars={"p": "bool", "n": "int"}, constraints=[["=>", "p", ["<", "n", 0]], ["==", ["*", "n", "n"], 49],
                                                            [">", "n", 0]], ask="p",
               story="A lamp may only be lit when a certain positive number is negative; is it lit?"),
    ])
    real, boolean = batch.tasks
    assert real.verifier_spec["expected"] == "3/4" and boolean.verifier_spec["expected"] is False
    for answer in ("Answer: 3/4", "Answer: 0.75", "r = 6/8"):
        assert FAM.verify(real, answer).passed, answer
    assert FAM.verify(real, "Answer: 0.7").flags == ("wrong_answer",)
    assert FAM.verify(real, "Answer: 3/0").flags == ("parse_error",)
    assert FAM.verify(boolean, "Answer: False").passed and FAM.verify(boolean, "Answer: true").flags == ("wrong_answer",)
    assert FAM.verify(boolean, "Answer: 0").flags == ("parse_error",)


async def test_unsolvable_ambiguous_and_degenerate_puzzles_are_rejected(tmp_path):
    script = [
        puzzle(constraints=[[">", "a", 3], ["<", "a", 2], ["==", "b", "a"]]),                # 0 no solution
        puzzle(constraints=[["==", ["+", "a", "b"], 10], [">", "a", "b"]]),                  # 1 a is not determined
        puzzle(constraints=CONS + [["==", ["+", "a", 1], ["+", 1, "a"]]]),                   # 2 always-true constraint
        puzzle(vars={**VARS, "c": "int"}),                                                   # 3 unused variable
        puzzle(constraints=[["==", "a", 6], ["==", ["+", "a", "b"], 10]]),                   # 4 the answer is stated
        puzzle(constraints=[["pow", "a", 2], [">", "b", 0]]),                                # 5 unknown operator
        puzzle(constraints=[[">", "a", 10 ** 15], [">", "b", 0]]),                           # 6 huge literal
        puzzle(vars={"x": "int", "y": "int"}, ask="x",                                       # 7 accepted
               constraints=[["==", ["+", "x", "y"], 10], [">", "x", "y"], ["<", "x", 7]]),
        puzzle(),                                                                            # 8 same puzzle, renamed
        puzzle(vars={"a": "int"}, constraints=[["==", ["div", 7, "a"], 3], [">", "a", 0]], ask="a",
               story="Seven sweets are packed into bags of equal size and three bags get full."),   # 9 accepted (a = 2)
        puzzle(vars={"r": "real"}, constraints=[["==", ["*", "r", "r"], 2], [">", "r", 0]], ask=None,
               story="A square has area two; how long is its side exactly?"),                # 10 irrational solution
    ]
    batch, _ = await propose(tmp_path, script)
    assert [r["status"] for r in batch.records] == [
        "invalid:unsat", "invalid:ambiguous", "invalid:always_true_constraint", "invalid:unused_variable",
        "invalid:answer_stated", "invalid:spec_error", "invalid:too_large", "accepted", "duplicate", "accepted",
        "invalid:unrepresentable_model"]
    assert len(batch.tasks) == 2 and batch.tasks[1].verifier_spec["expected"] == 2
    assert batch.n_calls == 11 and sum(batch.rejections.values()) == 9


async def test_puzzles_z3_cannot_decide_in_time_are_rejected(tmp_path):
    fam = lz.LogicZ3Family(timeout_ms=1, hard_timeout_s=10.0)
    hard = puzzle(vars={"x": "int", "y": "int", "z": "int"}, ask=None,
                  constraints=[["==", ["+", ["*", "x", "x", "x"], ["*", "y", "y", "y"], ["*", "z", "z", "z"]], 114],
                               ["!=", "x", 0], ["!=", "y", 0], ["!=", "z", 0]],
                  story="Find three non-zero whole numbers whose cubes add up to one hundred and fourteen.")
    batch = await fam.propose(ScriptedClient([hard]), 1, gen=0, ckpt="c", seed=1, difficulty=0.9, state_dir=tmp_path,
                              inference=CFG)
    assert batch.tasks == [] and batch.records[0]["status"] in ("invalid:unknown", "invalid:timeout")


def test_parse_value():
    assert lz.parse_value(" x = -12 ", "int") == (True, -12)
    assert lz.parse_value("12.", "int") == (True, 12)
    assert lz.parse_value("1e3", "int") == (False, None)
    assert lz.parse_value("TRUE", "bool") == (True, True) and lz.parse_value("yes", "bool") == (False, None)
    assert lz.parse_value("-3 / 4", "real")[1] == lz.Fraction(-3, 4)
    assert lz.parse_value("1/0", "real") == (False, None) and lz.parse_value("pi", "real") == (False, None)
