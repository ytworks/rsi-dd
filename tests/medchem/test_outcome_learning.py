"""Only native, complete, verifiably different outcomes can drive preferences."""

from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
from test_turns import PROC

from rsi.medchem import blind, outcome_learning, session, train
from rsi.medchem.common import digest, dumps
from rsi.medchem.tasks import MedChemFamily

CFG = {"effort": "low"}
CASE = {
    "group": "one",
    "compounds": [
        {"smiles": "O", "value": 1},
        {"smiles": "C", "value": 2},
        {"smiles": "N", "value": 3},
    ],
    "endpoint": "Solubility",
    "unit": "nM",
}


def native_example(
    a=5, b=2, *, left="仮説α $x^2$ 5-membered ring", right="OK! OK.", confirmed=True
):
    task = MedChemFamily().make(CASE, "prediction", 12, target_smiles="C")
    teacher = digest("best")
    trials = []
    for i, (x, r) in enumerate(((a, left), (b, right))):
        answer = x if type(x) is str else dumps({"value": x, "unit": "nM"})
        ids = [256, 257, *r.encode(), 259, 256, 258, *answer.encode(), 259]
        row = {"answer": answer, "reasoning": r, "ids": ids, "tokens": len(ids)}
        if i and confirmed:
            row["confirmed_specialist"] = teacher
        trials.append(
            blind.sample(
                task,
                teacher if i else "M0",
                "specialist" if i else "student",
                i,
                row,
                CFG,
            )
        )
    return train.Example(
        task,
        dumps(task.verifier_spec["expected"]),
        native={"trials": trials, "teacher": teacher if confirmed else None},
    )


@pytest.mark.parametrize(
    "left",
    [
        "OK! OK.",
        "5-membered ring",
        "日本語で構造を推論する",
        "wrong unit mg/kg",
        "\\boxed{4}",
    ],
)
def test_prose_and_fact_counts_never_break_an_outcome_tie(left):
    ex = native_example(2, 2, left=left, right="Long " * 100)
    plan = outcome_learning.plan(PROC, ex)
    assert plan.winner is plan.loser is None
    assert plan.teacher and plan.rollout["role"] == "student"
    assert plan.rollout["reasoning"] == left
    assert plan.rollout["sampled_ids"] == ex.native["trials"][0]["sampled_ids"]


@pytest.mark.parametrize(
    "a,b,role,kd",
    [
        (2, 5, "student", False),
        (5, 2, "specialist", True),
        (3, 4, "student", False),
        (7, 4, "specialist", False),
    ],
)
def test_outcome_gap_with_no_guessed_label(a, b, role, kd):
    ex = native_example(a, b)
    plan = outcome_learning.plan(PROC, ex)
    assert plan.winner["role"] == role
    assert plan.winner["credit"] > plan.loser["credit"]
    assert bool(plan.teacher) == kd
    assert not outcome_learning.plan(
        PROC, native_example(a, b, confirmed=False)
    ).teacher
    assert session._target(ex).answer == dumps(ex.task.verifier_spec["expected"])
    with pytest.raises(ValueError, match="unverified"):
        session._target(replace(ex, answer=plan.loser["answer"]))


@pytest.mark.parametrize(
    "invalid",
    ["{}", '{"value":2,"unit":"nM","unit":"nM"}', '{"value":true,"unit":"nM"}'],
)
def test_format_failures_never_rank_reasoning(invalid):
    assert outcome_learning.plan(PROC, native_example(invalid, 2)).winner is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 1),
        ("credit", 1),
        ("answer", "{}"),
        ("sampled_ids", [0]),
        ("reasoning", "replacement"),
        ("finish_reason", "length"),
        ("question_id", "other"),
        ("inference_config_hash", "other"),
    ],
)
def test_replayed_provenance_and_sampled_id_tampering(field, value):
    ex = native_example()
    ex.native["trials"][0][field] = value
    assert outcome_learning.plan(PROC, ex).winner is None
