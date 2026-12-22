"""No saved targets, private evaluation rows, or unverified traces in replay."""

import json
from dataclasses import asdict

import archive_forecast
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import blind, stream, structured_evidence, syllabus, teacher
from rsi.medchem import retention_control as control
from rsi.medchem.common import config, digest, dumps

CASE = {
    "group": digest("train source"),
    "split": "train",
    "endpoint": "LogD",
    "unit": "log10",
    "compounds": [{"smiles": "C" * n + "O", "value": n} for n in range(1, 7)],
}


def sample(family, *, planned=False, short=False, structured=False):
    slot = syllabus.Slot(family, 0, "anchor", syllabus.FORMS[family][0])
    job = {
        "source": CASE["group"],
        "gen": 9,
        "slot": asdict(slot),
        "mode": "weak",
        "seed": 1023,
        "score": 0.6,
        "level": 1,
        "short_series": short,
        "blind_policy": blind.POLICY,
    }
    if planned:
        job["plan"] = dumps({"difficulty": 2, "variant": 1, "target": 0})
        job["planner"] = digest("planner")
    if structured:
        job.update(
            evidence_format=structured_evidence.FORMAT, retain_teacher_turns=True
        )
    key = digest("past-teacher")
    task = (archive_forecast.build if structured else teacher.build)(job, CASE, key)
    answer = dumps(task.verifier_spec["expected"])
    reply = {
        "answer": answer,
        "reasoning": "private reasoning",
        "tokens": 3,
        "ids": [3, 4, 5],
    }
    if structured:
        table = structured_evidence.visible_table(task)
        tag, label = next(iter(table.rows.items()))
        payload = {
            "unit": table.unit,
            "facts": {f"reading.{tag}.{label}": table.observed[label]},
        }
        reply["reasoning"] += "\n" + structured_evidence.PREFIX + dumps(payload)
    rows = []
    if stream._hidden(task):
        job.update(student=digest("old-student"), blind_first=answer, blind_tokens=5)
        make_receipt = archive_forecast.finish if structured else blind.finish
        make_receipt(
            task,
            job,
            config(),
            lambda *_: (key, reply),
            rows.append,
            {
                **teacher._recipe(job),
                **({"evidence_format": job["evidence_format"]} if structured else {}),
            },
        )
    else:
        first = stream._SCORER.score(task.verifier_spec, answer)
        teacher.publish_answer(
            dict(job, role="historical"),
            CASE,
            key,
            reply,
            first,
            1,
            3,
            "low",
            rows.append,
        )
    return rows[0], task


@pytest.mark.parametrize(
    "family,planned,short",
    [
        ("structure", False, False),
        ("analogue", True, False),
        ("ranking", False, True),
        ("prediction", True, False),
    ],
)
def test_receipt_reconstructs_only_the_verified_final_answer(family, planned, short):
    row, task = sample(family, planned=planned, short=short)
    receipt = control.capture(CASE, row)
    assert receipt["row_id"] == row["id"]
    assert "turn" in row["recipe"]
    text = dumps(receipt)
    assert all(
        x not in text
        for x in ("private reasoning", task.prompt, row["answer"], "verifier_spec")
    )
    ex = control.replay(CASE, json.loads(text), generation=10)
    assert ex.task.digest() == task.digest()
    assert ex.answer == row["answer"] and ex.reasoning is ex.sampled_ids is None
    assert ex.supervision == "sft"


@pytest.mark.parametrize("family,planned", [("prediction", False), ("ranking", True)])
def test_receipt_for_structured_turn_replays_the_original_answer_only(family, planned):
    row, requested = sample(family, planned=planned, structured=True)
    before = dumps(row)
    assert structured_evidence.PREFIX in row["recipe"]["turn"]["reasoning"]
    assert stream._restore(CASE, row, effort=None).task == requested
    receipt = control.capture(CASE, row)
    replay = control.replay(CASE, receipt, generation=10)
    _, original = sample(family, planned=planned)
    assert replay.task == original
    assert replay.answer == row["answer"]
    assert replay.reasoning is replay.sampled_ids is None
    assert receipt["row_id"] == row["id"] and dumps(row) == before


def test_reject_future_private_or_altered_training_receipts():
    row, _ = sample("ranking")
    receipt = control.capture(CASE, row)
    for source in (
        dict(CASE, role="gate"),
        dict(CASE, split="train_dev"),
        dict(CASE, max_public_similarity=0.1),
        dict(CASE, group="other"),
    ):
        with pytest.raises(ValueError):
            control.replay(source, receipt, generation=10)
        with pytest.raises(ValueError):
            control.capture(source, row)
    for generation in (8, 9):
        with pytest.raises(ValueError):
            control.replay(CASE, receipt, generation=generation)
    for extra in (
        {"answer_hash": digest("altered")},
        {"seed": 2},
        {"reasoning": "leak"},
    ):
        body = dict(receipt, **extra)
        del body["checksum"]
        with pytest.raises(ValueError):
            control.replay(CASE, dict(body, checksum=digest(body)), generation=10)
    with pytest.raises(ValueError):
        control.capture(CASE, dict(row, answer="{}"))


def test_valid_but_noncanonical_past_answer_not_replaced_by_reference():
    row, task = sample("structure")
    answer = dumps({"smiles": task.verifier_spec["expected"]["smiles"][::-1]})
    assert (
        stream._SCORER.score(task.verifier_spec, answer).passed
        and answer != row["answer"]
    )
    row.update(answer=answer, answer_hash=digest(answer))
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    assert control.capture(CASE, row) is None


def test_paired_rehearsal_asks_retained_teacher_once_without_the_answer():
    row, task = sample("prediction")
    record = control.capture(CASE, row)
    retained = digest("teacher")
    seed = next(
        i
        for i in range(50)
        if stream._identity(control._build(CASE, record, 10, retained, i), "self")
        != row["semantic_id"]
    )
    fresh = control._build(CASE, record, 10, retained, seed)
    calls = []

    def ask(key, request):
        view, draw, extra = request
        calls.append(draw)
        assert key == retained and extra == ""
        assert (
            set(view.verifier_spec) == {"draw", "style"} and view.prompt == fresh.prompt
        )
        return {
            "answer": dumps(fresh.verifier_spec["expected"]),
            "reasoning": "do not retain",
        }

    result = control.paired(
        CASE, record, generation=10, teacher_key=retained, seed=seed, ask=ask
    )
    assert len(calls) == 1
    assert result["past_verified"].task == task
    assert result["historical_teacher"].task == fresh
    assert all(ex.reasoning is None for ex in result.values())
    for invalid in (
        {"answer": "{}"},
        {"truncated": True, "answer": dumps(fresh.verifier_spec["expected"])},
    ):
        assert (
            control.paired(
                CASE,
                record,
                generation=10,
                teacher_key=retained,
                seed=seed,
                ask=lambda *_, reply=invalid: reply,
            )
            is None
        )


def test_native_short_receipt_preserves_panel_even_on_ordinary_full_length_seed():
    from test_online_teacher import job
    from test_verified_experience import reply

    for seed in range(100):
        spec = dict(job("prediction", seed), source=CASE["group"], short_series=True)
        if len(teacher.build(spec, CASE, "M0").image_refs) > 3:
            break
    else:
        pytest.fail("missing full-length control")
    spec.update(native_learning=True, learning_v3=True, exploration=1)
    task = teacher.build(spec, CASE, "M0")
    assert len(task.image_refs) == 3
    rows = []
    answer = dumps(task.verifier_spec["expected"])
    teacher.student(
        spec,
        CASE,
        config(),
        lambda *_: ("M0", reply(answer, "sample")),
        rows.append,
        lambda *_: False,
    )
    receipt = control.capture(CASE, rows[0])
    assert receipt["format"] == control.SHORT_FORMAT
    original = stream._restore(CASE, rows[0])
    with pytest.raises(ValueError, match="committed draw"):
        control.replay(CASE, receipt, generation=10)
    assert control.replay(CASE, receipt, generation=10, original=original).task == task
