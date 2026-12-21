"""Production-shaped queue interactions with local, verified fixtures only."""

import json
from collections import Counter
from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE, CFG, job
from test_stream_mix import CASES, sample
from test_verified_experience import generate, reply

from rsi.medchem import balanced_stream as balance
from rsi.medchem import stream, teacher
from rsi.medchem.common import SKILLS, digest, dumps
from rsi.medchem.live import Recipe


def check_mix(cursor, targets=None):
    items = cursor["last"]["admissions"]
    assert len({item["source_id"] for item in items}) == len(items) == 16
    assert Counter(balance.bucket(item["topic"]) for item in items) == (
        targets or balance.TARGET
    )
    assert not cursor["last"]["errors"]


def test_v3_same_topic_cannot_crowd_out_measured_skills():
    trainer = stream.TrainStream(CFG, CASES)
    policy = Recipe().v3_policy()
    _, cursor, _ = trainer.reserve_batch(1, 0, {}, [], policy)
    ready = [sample(i, "rationale") for i in range(10)]
    _, after, used = trainer.reserve_batch(9, 1, cursor, ready, policy)
    check_mix(after)
    assert len(used) == after["last"]["origins"]["self"] == 2
    assert not after["last"]["retired_ids"]
    assert after["last"]["queue_reasons"]["skill_quota"] == 8


@pytest.mark.parametrize("previous", [127, 128])
def test_adaptive_budget_is_frozen_before_any_admission(previous):
    trainer = stream.TrainStream(CFG, CASES)
    weak = dict.fromkeys(SKILLS, 0.5)
    weak["families"] = {"rationale": 0.99, "structure": 0.05}
    cursor = {
        "exposure": {"counts": {"observation": previous}},
        "steer_best": {"structure": 1.0},
    }
    ready = [sample(i, "rationale") for i in range(10)]
    _, after, used = trainer.reserve_batch(
        9, 12, cursor, ready, Recipe().v3_policy(), weak=weak
    )
    targets = balance.TARGET.copy()
    if previous == 128:
        targets.update(structure=4, rationale=1)
    assert len(used) == targets["rationale"]
    check_mix(after, targets)


def test_v3_admissions_share_slots_with_panel_replay_and_references():
    trainer = stream.TrainStream(CFG, CASES)
    policy = Recipe().v3_policy()
    cursor = {}
    ready = [sample(i, "prediction") for i in range(10)] + [
        sample(10, "prediction", "historical"),
        sample(11, "prediction", repair=True),
        sample(12, "rationale", repair=True),
        sample(13, "rationale", "historical"),
        *[sample(i, "structure") for i in range(14, 24)],
    ]
    for step, view in enumerate(("full", "prediction", "structure", "reverse")):
        _, cursor, used = trainer.reserve_batch(9, step, cursor, ready, policy)
        check_mix(cursor)
        info = cursor["last"]
        assert [x["panel_view"] for x in info["admissions"] if "panel_view" in x] == [
            view
        ]
        if not step:
            assert info["historical_blind"] and info["historical_reviews"]
            assert info["origins"]["revision"] and info["origins"]["self"]
        ready = [r for r in ready if r["id"] not in used]


def test_planner_charges_actual_input_slot_without_advancing_curriculum():
    _, (_, proposal) = generate("specialist", planned=True)
    trainer = stream.TrainStream(CFG, [CASE, *CASES])
    assert proposal["topic"] == "classification"
    _, cursor, used = trainer.reserve_batch(9, 1, {}, [proposal], Recipe().v3_policy())
    assert used == [proposal["id"]]
    check_mix(cursor)
    (planner,) = [x for x in cursor["last"]["admissions"] if x["origin"] == "proposal"]
    assert planner["topic"] == "estimation"
    assert cursor["curriculum_steps"]["numeric_curriculum"] == 2


def missed_pair(case):
    spec = dict(
        job("prediction"),
        source=case["group"],
        learning_v3=True,
        partial_evidence=True,
        retain_student_turns=True,
        retain_teacher_turns=True,
        component_recovery=True,
    )
    pending, ready = [], []

    def ask(role, *_):
        return digest(role), reply("{}", "B = 2")

    def enqueue(kind, item):
        assert kind == "blind"
        pending.append(item)
        return True

    teacher.student(spec, case, CFG, ask, ready.append, enqueue)
    teacher.assist(
        "blind", pending[0], case, CFG, ask, ready.append, Recipe().v3_policy()
    )
    assert [r["recipe"].get("projection") for r in ready] == [None, "visible_steps"]
    return ready


def test_visible_steps_get_a_turn_under_continuous_reference_pressure():
    cases = [dict(CASE, group=f"group-{i}") for i in range(32)]
    trainer = stream.TrainStream(CFG, cases)
    policy = Recipe().v3_policy()
    cursor, ready = {}, []
    for step in range(1, 4):
        for i in range(4):
            ready.extend(missed_pair(cases[4 * step + i]))
        _, cursor, used = trainer.reserve_batch(9, step, cursor, ready, policy)
        check_mix(cursor)
        info = cursor["last"]
        assert info["visible_steps"] == info["blind_references"] == 1
        assert len(used) == 2
        assert cursor["curriculum_steps"]["numeric_curriculum"] == step * 2
        ready = [r for r in ready if r["id"] not in used + info["retired_ids"]]


def test_single_pair_alternates_across_restart_and_generation():
    fresh = dict(CASE, group="additional")
    trainer = stream.TrainStream(CFG, [CASE, fresh, *CASES])
    original, partial = missed_pair(CASE)
    policy = Recipe().v3_policy()
    _, cursor, used = trainer.reserve_batch(9, 1, {}, [original, partial], policy)
    assert used == [partial["id"]]
    check_mix(cursor)
    assert not cursor["last"]["retired_ids"]
    restored = json.loads(dumps(cursor))
    # A new partial example cannot starve the full reference from the last draw.
    ready = [original, *missed_pair(fresh)]
    _, after, used = trainer.reserve_batch(10, 2, restored, ready, policy)
    assert used == [original["id"], ready[-1]["id"]]
    assert not after["last"]["rejected_ids"]
    check_mix(after)


def test_pending_observation_uses_shared_budget_even_with_busy_blind_queue():
    trainer = stream.TrainStream(CFG, [CASE, *CASES])
    original, partial = missed_pair(CASE)
    ready = [sample(i, "prediction") for i in range(8)] + [original, partial]
    _, after, used = trainer.reserve_batch(9, 2, {}, ready, Recipe().v3_policy())
    assert partial["id"] in used
    assert after["last"]["blind_examples"] == 2
    assert after["last"]["visible_steps"] == 1
    check_mix(after)


@pytest.mark.parametrize("legacy_in_cursor", [True, False])
@pytest.mark.parametrize("reference", [True, False])
def test_v2_resumption_checks_both_forecast_key_versions(legacy_in_cursor, reference):
    row = sample(0, "prediction", repair=reference)
    restored = stream._restore(CASES[0], row)
    old = stream._identity(restored.task, row["origin"], row["recipe"], legacy=True)
    new = row["semantic_id"]
    assert old != new
    if not legacy_in_cursor:
        row["semantic_id"] = old
        row["id"] = digest({k: row[k] for k in stream._FIELDS})
    trainer = stream.TrainStream(CFG, CASES)
    cursor = {"gen": 9, "block": 0, "recent": [old if legacy_in_cursor else new]}
    policy = replace(Recipe().main_policy(), stagger_anchors=False)
    _, after, used = trainer.reserve_batch(9, 0, cursor, [row], policy)
    assert not used
    assert after["last"]["queue_reasons"] == {"duplicate": 1}
    assert after["last"]["rejected_ids"] == [row["id"]]
