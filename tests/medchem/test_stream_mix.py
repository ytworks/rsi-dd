"""Exercise the production mix with real task reconstruction and mock draws."""

import json
from collections import Counter
from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import blind, stream, teacher
from rsi.medchem import syllabus as sy
from rsi.medchem.common import SKILLS, config, digest, dumps
from rsi.medchem.live import Recipe

CFG = config()
CASES = [
    {
        "group": f"training-{i}",
        "endpoint": "LogD",
        "unit": "log10",
        "compounds": [
            {"smiles": "C" * n + "c1ccccc1", "value": n} for n in range(2, 8)
        ],
    }
    for i in range(48)
]


def sample(i, family="evidence", role="student", *, repair=False, form=0):
    case = CASES[i]
    job = {
        "source": case["group"],
        "gen": 9,
        "slot": asdict(sy.Slot(family, form, "anchor", sy.FORMS[family][form])),
        "seed": i,
        "mode": "anchor",
        "level": 1 + form // 2,
        "role": role,
    }
    rows = []
    task = teacher.build(job, case, digest(role))
    answer = dumps(task.verifier_spec["expected"])
    reply = {"answer": answer, "tokens": 5, "reasoning": "work", "ids": [1, 2, 3]}
    if role == "historical" and family != "prediction":
        teacher.historical(
            job, case, CFG, lambda *_: (digest(role), reply), rows.append
        )
    elif family == "prediction":
        extra = {
            "blind_policy": blind.POLICY,
            "blind_first": "{}" if repair else answer,
            "blind_tokens": 2,
            "student": digest("student"),
            "blind_specialist": "historical" if role == "historical" else "specialist",
        }
        other = dict(reply, answer="{}") if repair else reply
        blind.finish(
            task,
            dict(job, **extra),
            CFG,
            lambda *_: (digest(extra["blind_specialist"]), other),
            rows.append,
            dict(job, student=extra["student"]),
        )
    else:
        first = stream._SCORER.score(task.verifier_spec, "{}" if repair else answer)
        teacher.publish_answer(
            job,
            case,
            digest(role),
            reply,
            first,
            1,
            5,
            "low",
            rows.append,
            revision=repair,
        )
    (row,) = rows
    return row


@pytest.mark.parametrize("schedule", ["adaptive", "uniform"])
@pytest.mark.parametrize("cap", [2, 4, 6])
def test_full_inbox_keeps_transfer_visual_coverage_and_selected_turn_budget(
    cap, schedule
):
    rows = [sample(i) for i in range(8)]
    policy = Recipe(schedule=schedule, self_slots=6, thought_slots=cap)
    trainer = stream.TrainStream(CFG, CASES)
    for block in range(4):
        cursor = {"gen": 9, "block": block}
        batch, after, used = trainer.reserve_batch(9, block, cursor, rows, policy)
        info = after["last"]
        assert info["reference_slots"]["anchor"] == 8
        assert info["reference_slots"]["transfer"] == 1
        (application,) = info["transfer_topics"]
        assert sy.PREREQUISITES[application]
        assert info["reasoning_examples"] == len(used) == cap
        assert info["origins"] == {"reference": 16 - cap, "self": cap}
        assert len({ex.task.group_id for ex in batch}) == 16
        assert {ex.task.verifier_spec["family"] for ex in batch} == set(sy.FAMILIES)
        assert {"transcription", "reassembly"} <= set(info["trained_topics"])
        assert not info["retired_ids"] and not info["rejected_ids"]


def test_mixed_channels_and_blind_reference_are_counted_once_and_replayable():
    rows = [sample(i) for i in range(10)] + [
        sample(10, "prediction"),
        sample(11, "structure", "historical"),
        sample(12, "rationale", repair=True),
        sample(13, "prediction", repair=True),
        sample(14, "physchem"),
    ]
    trainer = stream.TrainStream(CFG, CASES)
    args = (9, 4, {"gen": 9, "block": 4}, rows, Recipe())
    batch, after, used = trainer.reserve_batch(*args)
    assert (batch, after, used) == trainer.reserve_batch(*args)
    info = after["last"]
    assert (
        info["historical_reviews"]
        == info["blind_references"]
        == info["blind_examples"]
        == 1
    )
    assert info["origins"] == {"reference": 11, "self": 3, "review": 1, "revision": 1}
    assert sum(info["reference_slots"].values()) == info["origins"]["reference"]
    assert info["reasoning_examples"] == 4
    assert {row["id"] for row in rows[-5:]} <= set(used)
    assert len({ex.task.group_id for ex in batch}) == 16
    reference = next(x for x in batch if x.task.group_id == CASES[13]["group"])
    assert reference.reasoning is None
    assert json.loads(reference.answer) == reference.task.verifier_spec["expected"]
    resumed, following, new = trainer.reserve_batch(
        9, 5, json.loads(dumps(after)), [], Recipe()
    )
    assert len(resumed) == 16 and not new
    assert following["last"]["origins"] == {"reference": 16}


def test_measured_queue_does_not_displace_classification_or_bypass_reverification():
    rows = [sample(i, "prediction", repair=True) for i in range(10)]
    trainer = stream.TrainStream(CFG, CASES)
    _, after, used = trainer.reserve_batch(9, 3, {"gen": 9, "block": 3}, rows, Recipe())
    assert not used and after["last"]["trained_topics"]["classification"]
    assert after["last"]["retired_ids"] == [row["id"] for row in rows[:2]]
    bad = rows[2]
    bad["recipe"]["blind"]["student_answer"] = bad["answer"]
    bad["id"] = digest({k: bad[k] for k in stream._FIELDS})
    _, end, used = trainer.reserve_batch(9, 4, after, rows[2:], Recipe())
    assert used == [rows[3]["id"]]
    assert end["last"]["rejected_ids"] == [bad["id"]]
    assert end["last"]["origins"] == {"reference": 16}


def test_steer_deficit_survives_repeated_observation_windows_and_disappears_on_recovery():
    weak = dict.fromkeys(SKILLS, 0.5)
    weak["families"] = {"analogue": 0.9}
    trainer = stream.TrainStream(CFG, CASES)
    _, cursor, _ = trainer.reserve_batch(9, 1, {"gen": 9}, [], Recipe(), weak=weak)
    weak["families"]["analogue"] = 0.5
    _, after, _ = trainer.reserve_batch(10, 1, cursor, [], Recipe(), weak=weak)
    assert after["steer_best"] == {"analogue": 0.9}
    metrics = sy.signals(weak, [], best=after["steer_best"])
    assert metrics["identity"]["review"] == pytest.approx(0.2)
    assert metrics["transcription"]["review"] == 0
    weak["families"]["analogue"] = 0.95
    assert sy.signals(weak, [], best=after["steer_best"])["identity"]["review"] == 0


def test_matched_quota_prefers_distinct_families_without_waiting():
    rows = [sample(i) for i in range(8)] + [
        sample(8, "rationale"),
        sample(9, "physchem"),
    ]
    trainer = stream.TrainStream(CFG, CASES)
    _, _, used = trainer.reserve_batch(9, 1, {"gen": 9}, rows, Recipe())
    chosen = Counter(r["family"] for r in rows if r["id"] in used)
    assert chosen == {"evidence": 2, "physchem": 1, "rationale": 1}


@pytest.mark.parametrize("schedule", ["adaptive", "uniform"])
def test_exact_sixteen_sources_resume_through_generation_boundary(schedule):
    rows = [sample(i) for i in range(7)] + [
        sample(7, "prediction", repair=True),
        sample(8, "prediction", repair=True, form=2),
    ]
    # Old state and turn format, no family-best record or new fields.
    cursor = {"gen": 9, "block": 127, "offset": 53, "counts": {"observation": 8}}
    policy = Recipe(schedule=schedule, self_slots=6, thought_slots=6)
    for gen, step, expected in [
        (9, 127, None),
        (10, 0, None),
        (10, 1, 8),
        (10, 2, None),
        (10, 3, 7),
    ]:
        trainer = stream.TrainStream(CFG, CASES[:16])
        batch, cursor, used = trainer.reserve_batch(
            gen, step, json.loads(dumps(cursor)), json.loads(dumps(rows)), policy
        )
        assert len(batch) == len({ex.task.group_id for ex in batch}) == 16
        info = cursor["last"]
        assert info["reference_slots"]["transfer"] == 1
        assert info["reference_slots"]["anchor"] == 8
        assert info["blind_references"] == int(expected is not None)
        if expected is not None:
            chosen = next(r for r in rows if r["source_id"] == CASES[expected]["group"])
            assert chosen["id"] in used
        assert not info["retired_ids"] and not info["rejected_ids"]
        rows = [r for r in rows if r["id"] not in used]
    assert not rows


def test_disabled_self_or_repair_preserves_historical_review_and_deduplicates_roles():
    student = sample(0)
    repair = sample(1, repair=True)
    old = sample(2, "structure", "historical")
    historical_blind = sample(3, "prediction", "historical")
    trainer = stream.TrainStream(CFG, CASES[:16])
    _, cursor, used = trainer.reserve_batch(
        9,
        4,
        {"gen": 9, "block": 4},
        [student, old, repair, historical_blind],
        Recipe(self_slots=0, repair_slots=0),
    )
    info = cursor["last"]
    assert info["origins"] == {"reference": 14, "review": 2}
    assert info["historical_reviews"] == info["reasoning_examples"] == 2
    assert info["historical_blind"] == info["blind_examples"] == 1
    assert set(used) == {old["id"], historical_blind["id"]}
    assert set(info["retired_ids"]) == {student["id"], repair["id"]}
    assert info["retired_disabled"] == 2 and not info["retired_reference_overflow"]


def test_protected_pair_survives_full_inbox_and_competing_sources():
    trainer = stream.TrainStream(CFG, CASES)
    # Repair rows have the same sources as specialist work. Even a high
    # priority repair must not crowd out either independently verified answer.
    repair = [sample(i, repair=True) for i in range(2)]
    history = sample(0, "structure", "historical")
    forecast = sample(1, "prediction")
    for row in (history, forecast):
        row["recipe"].pop("turn")
        row["id"] = digest({k: row[k] for k in stream._FIELDS})
    ready = repair + [sample(i) for i in range(2, 15)] + [history, forecast]
    policy = Recipe(thought_slots=2, self_slots=2, focus="rationale")
    # Normal answers also qualify for the two review slots via the deficit.
    before = {"gen": 9, "steer_best": {"evidence": 1.0}}
    batch, cursor, used = trainer.reserve_batch(9, 1, before, ready, policy)
    info = cursor["last"]
    assert set(used[:2]) == {history["id"], forecast["id"]}
    assert not set(used).intersection(row["id"] for row in repair)
    assert len({ex.task.group_id for ex in batch}) == 16
    assert info["historical_reviews"] == info["blind_examples"] == 1
    assert info["historical_blind"] == 0
    assert info["origins"] == {"review": 2, "self": 2, "reference": 12}
    assert info["reference_slots"]["anchor"] == 8
    assert info["reference_slots"]["transfer"] == 1
    assert info["reasoning_examples"] == 2


def test_no_ordinary_draws_keeps_one_forecast_per_update_and_rechecks_replay():
    trainer = stream.TrainStream(CFG, CASES)
    policy = Recipe(self_slots=0, thought_slots=2)
    bad = sample(0, "prediction")
    bad["recipe"]["blind"]["specialist_answer"] = "{}"
    bad["id"] = digest({k: bad[k] for k in stream._FIELDS})
    forecasts = [sample(i, "prediction") for i in (1, 2)]
    history = [sample(i, "structure", "historical") for i in (3, 4)]
    ordinary = sample(5)
    ready = [bad, *forecasts, *history, ordinary]
    cursor = {"gen": 9}
    for step in range(2):
        batch, cursor, used = trainer.reserve_batch(9, step, cursor, ready, policy)
        info = cursor["last"]
        assert len({ex.task.group_id for ex in batch}) == 16
        assert info["origins"] == {"review": 1, "self": 1, "reference": 14}
        assert info["historical_reviews"] == info["blind_examples"] == 1
        assert info["reasoning_examples"] == 2
        assert info["rejected_ids"] == ([bad["id"]] if step == 0 else [])
        assert info["retired_ids"] == ([ordinary["id"]] if step == 0 else [])
        removed = set(used + info["retired_ids"] + info["rejected_ids"])
        ready = [row for row in ready if row["id"] not in removed]
        cursor = json.loads(dumps(cursor))
    assert ready == []
    batch, after, used = trainer.reserve_batch(9, 2, cursor, [], policy)
    assert len(batch) == 16 and not used
    assert after["last"]["origins"] == {"reference": 16}
