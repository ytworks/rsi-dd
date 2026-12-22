"""Effects come only from independent, matched skill development sources."""

import pytest

pytest.importorskip("rdkit")
from test_all_failed_exploration import CASES, CFG, POLICY, PROC, collection
from test_online import system  # noqa: F401

from rsi.medchem import (
    experience_selection,
    learning_value,
    live,
    outcome_learning,
    session,
    stream,
)
from rsi.medchem.common import digest
from rsi.medchem.development_split import CONFIRMATION, SCREENING, VERSION


def test_effect_and_cost_never_take_assessment_sources_or_style_signals():
    control = {
        "parent": "M0",
        "train_seed": 417,
        "eval_seed": 53,
        "updates": 32,
        "split": SCREENING,
        "group": "estimation",
        "scores": {"a": 0.1, "b": 0.2},
    }
    challenger = dict(control, scores={"a": 0.3, "b": 0.4})
    _, gain = learning_value.effect(control, challenger)
    assert gain == pytest.approx(0.2)
    for changed in (
        {"split": "gate"},
        {"split": VERSION},
        {"split": CONFIRMATION},
        {"parent": "other"},
        {"scores": {"a": 0.5}},
        {"train_seed": 733},
    ):
        with pytest.raises(ValueError):
            learning_value.effect(control, dict(challenger, **changed))
    assert learning_value.utility(0.5, 0.1, 0.2, gain, 1) > learning_value.utility(
        0.5, 0.1, 0.2, gain, 3
    )
    assert experience_selection.cost(
        {"attempts": 2, "origin": "self", "tokens": 10}
    ) == experience_selection.cost({"attempts": 2, "origin": "self", "tokens": 10000})


def test_collection_to_reservation_to_training_has_a_valid_pair():
    _, task, row, _ = collection(0)
    provider = stream.TrainStream(CFG, CASES, proc=PROC)
    batch, cur, used = provider.reserve_batch(2, 1, {"applied_steps": 1}, [row], POLICY)
    assert used == [row["id"]] and cur["last"]["reasoning_examples"] == 1
    [example] = [live.load_example(live.dump_example(ex)) for ex in batch if ex.native]
    assert (
        session._target(example).answer == example.answer
        and example.task.prompt == task.prompt
    )
    plan = outcome_learning.plan(PROC, example)
    assert plan.winner["role"] == "specialist" and plan.loser["role"] == "student"
    assert (
        plan.winner["reasoning"] == "原文\n  C=O"
        and plan.loser["reasoning"] == "OK! OK."
    )
    assert plan.teacher is None
    assert (
        plan.winner["sampled_ids"]
        == row["recipe"]["native"]["trials"][1]["sampled_ids"]
    )
    assert plan.winner["question_id"] == plan.loser["question_id"]


@pytest.mark.parametrize(
    "field",
    [
        "seed",
        "response_hash",
        "inference_config_hash",
        "answer",
        "sampled_ids",
        "credit",
        "finish_reason",
    ],
)
def test_forged_digests_do_not_bypass_native_replay(field):
    _, _, row, _ = collection(0)
    row["recipe"]["native"]["trials"][0][field] = {
        "seed": 7,
        "answer": "{}",
        "credit": 1,
        "sampled_ids": [0],
    }.get(field, "replaced")
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    with pytest.raises(ValueError):
        stream._restore(CASES[0], row, strategy=POLICY)


@pytest.mark.parametrize("confirmed", [False, True])
def test_engine_native_pair_admits_only_a_registered_specialist(
    request, monkeypatch, confirmed
):
    from dataclasses import asdict

    from test_online_teacher import job
    from test_verified_experience import reply

    from rsi.medchem import blind, teacher
    from rsi.medchem.common import dumps, read, write

    engine = request.getfixturevalue("system")
    _, specialist, student, *_ = engine.workers
    case = engine.records[0]
    key = digest("same winner or implicit general fallback")
    write(live.STATE / "current.json", {"recipe": asdict(POLICY)})
    write(
        student.registry / "registry.json",
        {
            "general": key,
            "specialists": {"prediction": key} if confirmed else {},
        },
    )
    spec = dict(
        job("prediction"), learning_v3=True, native_learning=True, exploration=1
    )
    original = teacher.build(spec, case, "M0")
    truth = original.verifier_spec["expected"]
    calls = []

    def infer(selector, query, *, follow_latest):
        model = selector()
        task, seed, extra = query
        assert task == blind.view(original) and not extra
        calls.append((model, seed))
        target = dict(truth, value=999) if follow_latest else truth
        result = reply(dumps(target), "student" if follow_latest else "specialist")
        # Inference responses themselves have no authority to confirm teachers.
        return model, dict(result, confirmed_specialist=model)

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    with pytest.raises(ValueError, match="retired"):
        student.solve("question", job("prediction"))
    assert not calls
    assert student.solve("question", spec)["blind_requested"] == 1
    handle, queued = specialist.work.take("blind")
    assert specialist.solve("blind", queued, handle)["blind_recovered"] == 1
    assert len(calls) == 2 and calls[0][1] != calls[1][1]
    [row] = [read(p) for p in specialist.ready.glob("*.json")]
    ex = stream._restore(case, row, strategy=POLICY)
    plan = outcome_learning.plan(PROC, ex)
    assert plan.winner["role"] == "specialist" and plan.loser["role"] == "student"
    assert plan.winner["confirmed"] == confirmed
    assert (plan.teacher is not None) == confirmed
    if not confirmed:
        row["recipe"]["native"]["teacher"] = key
        row["id"] = digest({k: row[k] for k in stream._FIELDS})
        with pytest.raises(ValueError, match="ineligible distillation"):
            stream._restore(case, row, strategy=POLICY)
