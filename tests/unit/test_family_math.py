import json

from rsi.curriculum import registry
from rsi.curriculum.families import math_sympy as ms
from rsi.curriculum.families.testing import ScriptedClient
from rsi.store.schemas import InferenceConfig

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
FAM = ms.MathSympyFamily()
STATEMENT = "A committee of three is chosen from eight people; subtract the greatest common divisor of 84 and 126."


def problem(expr="binomial(8, 3) - gcd(84, 126)", op="evaluate", statement=STATEMENT, **extra):
    return json.dumps({"statement": statement, "op": op, "expr": expr, **extra})


async def propose(tmp_path, script, *, gen=0, seed=1, difficulty=0.3):
    client = ScriptedClient(script)
    batch = await FAM.propose(client, len(script), gen=gen, ckpt="ck0", seed=seed, difficulty=difficulty,
                              state_dir=tmp_path, inference=CFG)
    return batch, client


def test_parse_proposal_normalises_and_reports_what_is_wrong():
    p = ms.parse_proposal("```json\n" + problem("2x^2 + \\frac{1}{2}", where={"x": 3}) + "\n```")
    assert p.request == {"op": "evaluate", "expr": "2*x**2+((1)/(2))", "where": {"x": "3"}} and p.n_ops == 4
    d = ms.parse_proposal(problem("x**3 * exp(2*x)", op="derivative_at", var="x", at=0))
    assert d.request == {"op": "derivative_at", "expr": "x**3*exp(2*x)", "var": "x", "at": "0"}
    s = ms.parse_proposal(problem("k*(k+1)", op="sum", var="k", **{"from": "1", "to": "20"}))
    assert s.request["from"] == "1" and s.request["to"] == "20"
    assert ms.parse_proposal("nothing") == "no_json"
    assert ms.parse_proposal(problem(op="solve")) == "unknown_op"
    assert ms.parse_proposal(problem(statement="?")) == "no_statement"
    assert ms.parse_proposal(problem("__import__('os').system('id')")) == "bad_expression"
    assert ms.parse_proposal(problem("x.real + 1")) == "bad_expression"
    assert ms.parse_proposal(problem("[1, 2][0] + 1")) == "bad_expression"
    assert ms.parse_proposal(problem("1 + " * 300 + "1")) == "bad_expression"           # over the size limits
    assert ms.parse_proposal(problem("x + 1", op="sum", var="2", **{"from": "1", "to": "3"})) == "bad_variable"
    assert ms.parse_proposal(problem("x + 1", op="sum", var="x", **{"from": "1"})) == "bad_expression"
    assert ms.parse_proposal(problem("x + 1", where={"pi": "3"})) == "bad_where"
    assert ms.parse_proposal(problem("x + 1", where=["x"])) == "bad_where"


def test_formal_definition_is_rendered_for_every_operation():
    assert "the value of\n    x+1\nwhere x = 3" in ms.formal_definition(
        {"op": "evaluate", "expr": "x+1", "where": {"x": "3"}})
    assert "derivative with respect to x" in ms.formal_definition(
        {"op": "derivative_at", "expr": "x**2", "var": "x", "at": "3"})
    assert "every integer k from 1 to 20 (both included)" in ms.formal_definition(
        {"op": "sum", "expr": "k", "var": "k", "from": "1", "to": "20"})
    assert "definite integral, for x from 0 to 2" in ms.formal_definition(
        {"op": "integral", "expr": "x", "var": "x", "from": "0", "to": "2"})


def test_plain_number():
    for good in ("14", "-7/3", "+3", "0.25", "$\\frac{7}{3}$", "\\boxed{14}", "x = 14", "14."):
        assert ms.plain_number(good), good
    for bad in ("binomial(8,3)-42", "2**5", "7/3 + 1", "sqrt(4)", "pi", "x", "", "fourteen", "(1+1)/2"):
        assert not ms.plain_number(bad), bad


async def test_every_operation_gives_a_task_whose_answer_is_computed(tmp_path):
    batch, client = await propose(tmp_path, [
        problem(),
        problem("x**3 * exp(2*x) + 5*x", op="derivative_at", var="x", at="0",
                statement="How fast does this quantity change at the origin?"),
        problem("k*(k+1)", op="sum", var="k", statement="Add up the first twenty pronic numbers.",
                **{"from": 1, "to": 20}),
        problem("3*x**2 - x", op="integral", var="x", statement="Find the signed area under the curve on [0, 2].",
                **{"from": "0", "to": "2"}),
        problem("x**2 + y/2", where={"x": "3", "y": "5"}, statement="Square the first number and add half the second."),
    ])
    assert [r["status"] for r in batch.records] == ["accepted"] * 5
    assert [t.verifier_spec["expected"] for t in batch.tasks] == ["14", "5", "3080", "6", "23/2"]
    task = batch.tasks[0]
    assert (task.kind, task.domain) == ("math_value", "math") and registry.family_for(task).name == "math_sympy"
    assert STATEMENT in task.prompt and "binomial(8,3)-gcd(84,126)" in task.prompt
    assert "this definition is what counts" in task.prompt and "Answer: <number>" in task.prompt
    assert "where x = 3, y = 5" in batch.tasks[4].prompt
    assert client.calls[0]["task_id"] == "propose-math_sympy-g0-s1-0" and '"op"' in client.calls[0]["prompt"]

    for answer in ("Answer: 14", "so we get\n14", "$$\\boxed{14}$$", "Answer: 28/2", "**Answer:** 14.0"):
        assert FAM.verify(task, answer, attempt_id="a").passed, answer
    assert FAM.verify(task, "Answer: 15").flags == ("wrong_answer",)
    assert FAM.verify(task, "Answer: binomial(8, 3) - gcd(84, 126)").flags == ("not_a_number",)   # echo is not an answer
    assert FAM.verify(task, "Answer: 56 - 42").flags == ("not_a_number",)
    assert FAM.verify(task, "Answer: fourteen apples").flags == ("parse_error",)
    assert FAM.verify(task, "").flags == ("no_answer",)
    half = batch.tasks[4]
    assert FAM.verify(half, "Answer: 23/2").passed and FAM.verify(half, "Answer: 11.5").passed
    assert FAM.verify(half, "Answer: 11").flags == ("wrong_answer",)
    assert "single number" in FAM.feedback(FAM.verify(task, "Answer: 56 - 42"))
    assert "14" not in FAM.feedback(FAM.verify(task, "Answer: 15"))


async def test_problems_without_a_computable_rational_answer_are_rejected(tmp_path):
    batch, _ = await propose(tmp_path, [
        problem("sqrt(2) + 1"),                                                   # 0 irrational
        problem("42"),                                                            # 1 the answer itself
        problem("-7/3"),                                                          # 2 the answer itself
        problem("x**2 + y"),                                                      # 3 free symbols
        problem("1/(3 - 3)"),                                                     # 4 undefined
        problem("k*k + 1", op="sum", var="k", **{"from": "1", "to": "100000"}),   # 5 too many terms
        problem("factorial(40)**2 + 1"),                                          # 6 huge value
        problem(),                                                                # 7 accepted
        problem("binomial(8,3)  -  gcd(84,126)"),                                 # 8 duplicate (spacing)
        problem("1/x", op="integral", var="x", **{"from": "0", "to": "1"}),       # 9 divergent
    ])
    assert [r["status"] for r in batch.records] == [
        "invalid:non_rational", "invalid:trivial", "invalid:trivial", "invalid:free_symbols", "invalid:parse_error",
        "invalid:too_many_terms", "invalid:value_too_large", "accepted", "duplicate", "invalid:non_rational"]
    assert len(batch.tasks) == 1


def test_a_computation_that_does_not_finish_is_a_rejection():
    slow = {"op": "integral", "expr": "exp(sin(x)**3)*cos(x**5)/(1+x**7)", "var": "x", "from": "0", "to": "1"}
    assert ms.compute_value(slow, timeout_s=1.5)["status"] in ("timeout", "non_rational", "computation_failed")
    assert ms.compute_value({"op": "evaluate", "expr": "2+2"}) == {"status": "ok", "value": "4"}
    assert ms.compute_value({"op": "nope", "expr": "2+2"})["status"] == "unknown_op"
