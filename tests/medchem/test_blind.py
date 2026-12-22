"""Paired one-shot live forecasts and regression-triggered practice."""

import json
from contextlib import nullcontext
from dataclasses import asdict

import httpx
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import blind, stream, syllabus, teacher
from rsi.medchem.adapter_pool import AdapterPool
from rsi.medchem.common import config, digest, dumps
from rsi.medchem.live import Recipe
from rsi.medchem.tasks import messages

CFG = config()
CASE = {
    "group": "train-0",
    "endpoint": "LogD",
    "unit": "log10",
    "compounds": [{"smiles": "C" * n + "O", "value": n} for n in range(1, 7)],
}


def job(family, form=0, level=1):
    slot = syllabus.Slot(family, form, "anchor", syllabus.FORMS[family][form])
    return {
        "source": CASE["group"],
        "gen": 9,
        "slot": asdict(slot),
        "mode": "transfer",
        "seed": 1023,
        "score": 0.6,
        "level": level,
        "planned": False,
        "blind_policy": blind.POLICY,
    }


def draw(answer):
    return {
        "answer": answer,
        "reasoning": "private computation",
        "ids": [1, 2, 3],
        "tokens": 3,
    }


def pair(spec, first, second, case=CASE, available=True):
    calls, pending, rows = [], [], []
    full = teacher.build(spec, case, "M0")
    exact = dumps(full.verifier_spec["expected"])

    def ask(role, skill, query):
        public, seed, extra = query
        assert extra == ""
        assert public.verifier_spec.keys() == {"draw", "style"}
        assert messages(public) == messages(full)
        assert skill == full.verifier_spec["family"]
        calls.append((role, seed, public))
        response = first if role == "student" else second
        return digest(role), draw(exact if response is True else response)

    def enqueue(kind, item):
        assert kind == "blind" and "failed" not in item
        assert "first_credit" not in item and "verdict" not in item
        if available:
            pending.append(item)
        return available

    if spec.get("component_recovery"):
        import archive_forecast

        return archive_forecast.collect(spec, case, CFG, ask, rows.append), rows, calls
    stats = teacher.student(spec, case, CFG, ask, rows.append, enqueue)
    if available:
        assert not rows and stats["blind_requested"] == 1
        (item,) = pending
        stats.update(
            teacher.assist("blind", item, case, CFG, ask, rows.append, Recipe())
        )
        assert [x[0] for x in calls] == [
            "student",
            spec.get("blind_specialist", "specialist"),
        ]
        assert calls[0][1] != calls[1][1] and calls[0][2] == calls[1][2]
    else:
        assert stats["blind_skipped"] == 1 and len(calls) == 1
    return stats, json.loads(dumps(rows)), calls


@pytest.mark.parametrize("family", ["ranking", "prediction"])
@pytest.mark.parametrize("form", [0, 1])
def test_double_pass_retains_only_original_specialist_turn(family, form):
    stats, (row,), _ = pair(job(family, form), True, True)
    assert (
        stats["first_correct"] == stats["blind_passed"] == stats["blind_agreement"] == 1
    )
    assert row["origin"] == "self" and row["teacher_key"] == digest("specialist")
    restored = stream._restore(CASE, row)
    assert (
        restored.sampled_ids == [1, 2, 3]
        and restored.reasoning == "private computation"
    )
    assert (
        restored.supervision == "sft"
        and not restored.feedback
        and not restored.privileged
    )
    assert stream._restore(CASE, row, effort="minimal").reasoning is None


def test_hidden_value_never_changes_requests_or_scheduling():
    spec = job("prediction")
    task = teacher.build(spec, CASE, "M0")
    truth = task.verifier_spec["expected"]
    altered = json.loads(dumps(CASE))
    for record in altered["compounds"]:
        if record["value"] == truth["value"]:
            record["value"] += 100
    answer = dumps(truth)
    original, _, a = pair(spec, answer, answer)
    changed, (row,), b = pair(spec, answer, answer, altered)
    assert a == b and original["blind_passed"] and not changed["blind_passed"]
    assert row["origin"] == "reference" and row["answer"] != answer
    restored = stream._restore(altered, row)
    assert restored.reasoning is None and restored.sampled_ids is None
    assert restored.answer == dumps(restored.task.verifier_spec["expected"])


def test_live_adapter_serializes_only_the_same_visible_images_and_prompt(
    tmp_path, monkeypatch
):
    spec = job("prediction")
    full = teacher.build(spec, CASE, "M0")
    requests = []

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "{}"},
                        "finish_reason": "stop",
                        "token_ids": [1],
                    }
                ],
                "usage": {"completion_tokens": 1},
            },
        )

    client = httpx.AsyncClient

    def intercepted(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", intercepted)
    pool = AdapterPool(CFG, tmp_path, "http://local:8000/v1", nullcontext)
    try:
        for seed in blind.seeds(spec["seed"]):
            pool.ask_one("M0", (blind.view(full), seed, ""))
    finally:
        pool.close()
    assert [r.pop("seed") for r in requests] == blind.seeds(spec["seed"])
    assert requests[0] == requests[1]
    assert requests[0]["messages"] == messages(full)
    assert (
        not {"verifier_spec", "expected", "values", "answer", "feedback"}
        & requests[0].keys()
    )


def test_single_correct_draw_is_verified_without_lucky_reasoning():
    stats, (row,), specialist = pair(job("ranking"), "{}", True)
    assert stats["blind_recovered"] and row["recipe"]["role"] == "specialist"
    assert stream._restore(CASE, row).reasoning is None
    stats, (row,), student = pair(job("ranking"), True, "{}")
    assert not stats["blind_recovered"] and row["recipe"]["role"] == "student"
    assert stream._restore(CASE, row).reasoning is None
    _, rows, missed = pair(job("ranking"), "{}", "{}")
    assert not rows and specialist == student == missed


def test_full_queue_never_blocks_or_discards_a_valid_first_draw():
    _, (row,), _ = pair(job("prediction"), True, None, available=False)
    assert stream._restore(CASE, row).reasoning is None


def test_no_dev_source_can_schedule_a_forecast():
    for patch in ({"role": "gate"}, {"split": "train_dev"}, {"group": "another"}):
        case = dict(CASE, **patch)
        with pytest.raises(ValueError):
            teacher.student(job("prediction"), case, CFG, None, None, None)
        with pytest.raises(ValueError):
            teacher.prepare(dict(job("prediction"), planned=True), case, None)


def test_double_miss_replaces_one_measured_anchor_and_does_not_count_as_success():
    stats, (row,), _ = pair(job("prediction"), "{}", "{}")
    assert stats["blind_reference"] and not stats["blind_passed"]
    records = [dict(CASE, group=f"train-{i}") for i in range(32)]
    batch, cursor, used = stream.TrainStream(CFG, records).reserve_batch(
        9, 0, {"offset": 1}, [row], Recipe()
    )
    assert len(batch) == 16 and used == [row["id"]]
    assert cursor["last"]["origins"] == {"reference": 16}
    assert cursor["last"]["blind_references"] == 1
    assert cursor["last"]["blind_examples"] == 0
    measured = next(ex for ex in batch if ex.task.group_id == CASE["group"])
    assert measured.task.task_id == row["task_id"] and measured.reasoning is None


def test_historical_blind_specialist_uses_one_draw_and_one_review_slot():
    spec = dict(job("prediction", form=1), blind_specialist="historical")
    stats, (row,), calls = pair(spec, True, True)
    assert len(calls) == 2 and stats["blind_historical_passed"] == 1
    assert stats["blind_attempted"] == 1 and not stats.get("historical_attempted")
    assert row["teacher_key"] == digest("historical")
    assert row["recipe"]["role"] == "historical"
    assert stream._restore(CASE, row).reasoning
    records = [dict(CASE, group=f"train-{i}") for i in range(32)]
    _, cursor, used = stream.TrainStream(CFG, records).reserve_batch(
        9, 0, {"offset": 1}, [row], Recipe()
    )
    assert used == [row["id"]]
    assert cursor["last"]["origins"] == {"reference": 15, "review": 1}


@pytest.mark.parametrize(
    "field,patch",
    [
        ("blind", {"student_answer": "{}"}),
        ("blind", {"specialist_answer": "{}"}),
        ("blind", {"seeds": [1, 1]}),
        ("blind", {"reference": True}),
        ("turn", {"answer": "{}"}),
        ("turn", {"task_hash": "wrong"}),
        ("turn", {"finish_reason": "length"}),
        ("turn", {"seed": 99}),
    ],
)
def test_recomputed_queue_digest_cannot_admit_unverified_pairs(field, patch):
    _, (row,), _ = pair(job("ranking"), True, True)
    row["recipe"][field].update(patch)
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    with pytest.raises(ValueError):
        stream._restore(CASE, row)


def test_planner_sees_only_drawings_for_hidden_tasks():
    def ask(role, skill, query):
        assert role == "curriculum" and skill == "prediction"
        assert query[0].verifier_spec.keys() == {"draw", "style"}
        assert "Recorded" not in query[0].prompt
        return "M0", draw('{"target":0,"difficulty":1,"variant":1}')

    proposed = teacher.prepare(dict(job("prediction"), planned=True), CASE, ask)
    assert "plan" in proposed
    _, (row,), _ = pair(proposed, True, True)
    assert stream._restore(CASE, row).task.verifier_spec["topic"] == "classification"


def test_historical_replay_only_uses_fresh_verifiable_train_examples():
    spec = job("structure")
    task = teacher.build(spec, CASE, "M0")
    rows = []

    def ask(role, skill, query):
        assert role == "historical" and skill == "structure"
        assert not query[2] and messages(query[0]) == messages(task)
        assert "expected" not in query[0].verifier_spec
        return digest(role), draw(dumps(task.verifier_spec["expected"]))

    result = teacher.historical(spec, CASE, CFG, ask, rows.append)
    assert result == {"historical_attempted": 1, "historical_passed": 1}
    (row,) = rows
    assert row["recipe"]["role"] == "historical" and "student" not in row["recipe"]
    restored = stream._restore(CASE, row)
    assert restored.task.proposer_ckpt == digest("historical") and restored.reasoning
    assert teacher.historical(job("prediction"), CASE, CFG, None, None)[
        "historical_skipped"
    ]
    with pytest.raises(ValueError):
        teacher.historical(spec, dict(CASE, split="train_dev"), CFG, None, None)
    failed = teacher.historical(spec, CASE, CFG, lambda *_: ("M0", draw("{}")), None)
    assert failed == {"historical_attempted": 1, "historical_passed": 0}
