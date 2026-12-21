"""Replay verified one-sided, component and context-bound teaching on CPU."""

import json

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE, CFG, job, pair
from test_stream_mix import CASES, sample
from test_turns import PROC

from rsi.medchem import blind, reasoning, stream, teacher
from rsi.medchem.common import digest, dumps
from rsi.medchem.live import Recipe
from rsi.medchem.session import _target
from rsi.medchem.tasks import messages
from rsi.medchem.turns import forecast_evidence


def reply(answer, thought):
    ids = [256, 257, *thought.encode(), 259, 256, 258, *answer.encode(), 259, 260]
    return {"ids": ids, "tokens": len(ids), "reasoning": thought, "answer": answer}


def generate(winner, *, thought=None, planned=False):
    spec = dict(
        job("prediction"),
        retain_student_turns=True,
        retain_teacher_turns=True,
        component_recovery=True,
        blind_specialist="historical" if winner == "historical" else "specialist",
        issued_step=120,
    )
    if planned:
        spec.update(
            plan=dumps({"target": 0, "difficulty": 1, "variant": 1}), planner="M0"
        )
    full = teacher.build(spec, CASE, "M0")
    rubric = full.verifier_spec
    label = next(k for k in rubric["values"] if k not in rubric["labels"])
    claim = f"{label} = {rubric['values'][label]}"
    pending, rows = [], []

    def ask(role, skill, query):
        task, seed, extra = query
        assert not extra and task == blind.view(full)
        assert seed == blind.seeds(spec["seed"])[int(role != "student")]
        answer = (
            dumps(rubric["expected"]) if role == winner or winner == "both" else "{}"
        )
        trace = (thought or claim).replace("CLAIM", claim)
        return digest(role), reply(answer, trace + f"; from {role}")

    def enqueue(kind, item):
        assert kind == "blind"
        pending.append(item)
        return True

    teacher.student(spec, CASE, CFG, ask, rows.append, enqueue)
    assert not rows
    stats = teacher.assist("blind", pending[0], CASE, CFG, ask, rows.append, Recipe())
    return stats, json.loads(dumps(rows))


@pytest.mark.parametrize("winner", ["student", "specialist", "historical"])
def test_single_success_uses_verified_original_context_and_selected_tokens(winner):
    stats, (row,) = generate(winner)
    assert stats["blind_trace_" + winner] == 1
    assert row["teacher_key"] == digest(winner)
    assert row["recipe"]["issued_step"] == 120
    assert row["recipe"]["turn"]["source"] == winner
    ex, count = reasoning.target(
        PROC, _target(stream._restore(CASE, row), keep_turn=True)
    )
    assert count and ex.reasoning.endswith(winner)
    assert stream._restore(CASE, row, effort="minimal").reasoning is None
    masked = stream._restore(CASE, row, strategy=Recipe(learning_v2=True))
    assert (
        masked.answer == ex.answer
        and masked.reasoning is None
        and masked.sampled_ids is None
    )
    assert (
        stream._restore(CASE, row, strategy=Recipe().upgraded()).reasoning
        == ex.reasoning
    )


@pytest.mark.parametrize(
    "text, reason",
    [
        ("pure guess", "unsupported"),
        ("CLAIM; 2 + 2 = 8", "contradiction"),
        ("CLAIM; unit: kg", "contradiction"),
        ("CLAIM; A has 999 heavy atoms", "contradiction"),
    ],
)
def test_missing_support_or_contradiction_keeps_only_final(text, reason):
    _, (row,) = generate("student", thought=text)
    assert row["recipe"]["trace_rejection"] == reason
    assert stream._restore(CASE, row).reasoning is None


def test_hidden_answer_is_not_itself_support():
    task = teacher.build(job("prediction"), CASE, "M0")
    spec = task.verifier_spec
    target = spec["labels"][0]
    assert forecast_evidence(task, f"{target} = {spec['values'][target]}") == 0
    visible = next(k for k in spec["values"] if k != target)
    assert forecast_evidence(task, f"{visible} = 900") == -1


@pytest.mark.parametrize(
    "patch",
    [
        {"seed": 12},
        {"source": "specialist"},
        {"task_hash": "x"},
        {"reasoning": "guess"},
        {"answer": "{}"},
        {"evidence_count": 99},
    ],
)
def test_replay_rejects_rewritten_turn_even_if_row_hash_is_new(patch):
    _, (row,) = generate("student")
    row["recipe"]["turn"].update(patch)
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    with pytest.raises(ValueError):
        stream._restore(CASE, row)


@pytest.mark.parametrize("family", ["ranking", "prediction"])
@pytest.mark.parametrize("form", [2, 3])
def test_incomplete_composite_yields_two_separate_reverified_tasks(family, form):
    spec = dict(job(family, form=form, level=2), component_recovery=True)
    task = teacher.build(spec, CASE, "M0")
    primary = dict(task.verifier_spec["expected"])
    auxiliary = {"smiles": primary.pop("smiles")}
    stats, (main, aux), _ = pair(spec, dumps(primary), dumps(auxiliary))
    assert stats["blind_neither"] and stats["blind_structure_recovery"]
    assert main["origin"] == aux["origin"] == "reference"
    assert main["semantic_id"] != aux["semantic_id"]
    a, b = (stream._restore(CASE, row) for row in (main, aux))
    assert json.loads(a.answer) == primary and json.loads(b.answer) == auxiliary
    assert '"smiles"' not in a.task.prompt and "Recorded" not in b.task.prompt
    assert b.task.verifier_spec["family"] == "structure"
    assert not a.reasoning and not b.reasoning
    records = [dict(CASE, group=f"train-{i}") for i in range(32)]
    _, cursor, used = stream.TrainStream(CFG, records).reserve_batch(
        9, 0, {"offset": 1}, [aux], Recipe(recover_forecasts=True)
    )
    assert used == [aux["id"]]
    assert cursor["last"]["structure_recoveries"] == 1
    assert cursor["last"]["blind_examples"] == cursor["last"]["blind_references"] == 0


def test_planner_learns_only_verified_frontier_not_answers():
    stats, (main, proposal) = generate("specialist", planned=True)
    assert stats["blind_proposal"]
    assert proposal["origin"] == "proposal"
    assert main["semantic_id"] != proposal["semantic_id"]
    ex = stream._restore(CASE, proposal)
    assert ex.task.kind == "medchem_plan" and not ex.reasoning
    assert "Recorded" not in ex.task.prompt and "above" not in ex.answer
    assert json.loads(ex.answer) == {"difficulty": 1, "target": 0, "variant": 1}
    for winner in ("both", "student", "neither"):
        _, rows = generate(winner, planned=True)
        assert all(r["origin"] != "proposal" for r in rows)


def test_revision_grades_prior_and_replays_exact_quoted_context_only_as_input():
    spec = dict(job("rationale"), retain_revision_context=True)
    prior = '{"previous":"<|message_model|>"}'
    prompts, rows = [], []

    def ask(role, skill, query):
        task, _seed, extra = query
        if not extra:
            return digest(role), reply(prior, "wrong turn")
        assert "<|" not in extra
        prompts.append(messages(task, extra))
        return digest(role), reply(dumps(task.verifier_spec["expected"]), "rechecked")

    stats = teacher.student(spec, CASE, CFG, ask, rows.append, lambda *_: True)
    assert stats["corrected"] == 1
    (row,) = json.loads(dumps(rows))
    ex, count = reasoning.target(
        PROC, _target(stream._restore(CASE, row), keep_turn=True)
    )
    assert ex.task.kind == "medchem_revision" and messages(ex.task) == prompts[0]
    assert count and ex.reasoning == "rechecked" and not ex.feedback
    assert "previous" not in ex.answer and ex.supervision == "sft"
    control = stream._restore(CASE, row, strategy=Recipe(learning_v2=True))
    assert (
        control.task.kind == "medchem"
        and control.reasoning is None
        and control.answer == ex.answer
    )
    row["recipe"]["revision_context"]["prior"] = ex.answer
    with pytest.raises(ValueError):
        stream._restore(CASE, row)


@pytest.mark.parametrize("size", [7, 8])
def test_expanded_turn_budget_always_keeps_all_anchors(size):
    policy = Recipe(self_slots=8, thought_slots=8)
    rows = [sample(i) for i in range(size)]
    batch, cursor, used = stream.TrainStream(CFG, CASES).reserve_batch(
        9, 1, {}, rows, policy
    )
    info = cursor["last"]
    assert len(batch) == len({ex.task.group_id for ex in batch}) == 16
    assert info["reference_slots"]["anchor"] == 8
    assert info["reasoning_examples"] == len(used) == size
