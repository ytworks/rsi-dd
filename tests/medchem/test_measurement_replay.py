"""Audit historical receipts without reintroducing them into native reasoning loss."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

import test_structured_supervision as structured_cases
import test_verified_experience as experience
from test_blind import CASE, CFG
from test_online_teacher import CASES
from test_teacher_v3 import make_pair, policy
from test_turns import PROC

from rsi.medchem import live, reasoning, stream, structured_evidence, turns
from rsi.medchem.common import digest, dumps
from rsi.medchem.session import _target

_V4_MIXED = r"B is \right2 nM; \textcolor{green}{D} = 5 nM; E = 6 nM; from student"
_V4_ORDER = _V4_MIXED.replace("E = 6", r"\colorbox{green}{D} > C; E = 6")


@pytest.fixture
def regraded_v7(monkeypatch):
    case, trace = structured_cases.ASSAY, structured_cases.TRACE
    _, answer, (row,) = structured_cases._collect(structured_cases.JOB, case, trace)
    reserved = structured_cases._reserve(case, row)
    task = reserved.task
    assert row["recipe"]["turn"]["evidence_version"] == 7
    # The v1 prompt is part of the serialized task digest from b21e88c.
    assert task.digest() == row["recipe"]["turn"]["task_hash"] == "1518c10193ead2b5"
    assert reserved.reasoning == trace
    split = structured_evidence.split_turn

    def stricter(*args, **kwargs):
        split(*args, **kwargs)
        raise structured_evidence.InvalidNarrative("new narrative rule")

    monkeypatch.setattr(structured_evidence, "split_turn", stricter)
    assert turns.forecast_verdict(task, trace) == (-1, "narrative_format")
    return task, answer, row, live.dump_example(reserved)


def test_retired_assisted_question_remains_auditable_and_cannot_be_supervised(
    regraded_v7,
):
    task, answer, row, pending = regraded_v7
    before = dumps([row, pending])
    queued = structured_cases._reserve(structured_cases.ASSAY, row)
    assert queued.reasoning is None and queued.sampled_ids is None
    for source in (queued, live.load_example(pending)):
        assert json.loads(source.answer) == json.loads(answer)
        assert source.task == task
        with pytest.raises(ValueError, match="assisted"):
            _target(source, keep_turn=True)
    assert dumps([row, pending]) == before


@pytest.mark.parametrize(
    "change",
    [
        # Incorrect derived facts leave the support count unchanged.
        {
            "reasoning": structured_cases.TRACE.replace(
                '"difference.D.C":4', '"difference.D.C":-4'
            )
        },
        {"reasoning": structured_cases.TRACE.replace("nM", "mM")},
        {"reasoning": structured_cases.TRACE.replace("E3.D", "E1.D")},
        {"reasoning": structured_cases.TRACE + "\n" + structured_cases.TRACE},
        {"reasoning": structured_cases.TRACE.replace(structured_cases.MARK, "")},
        {"evidence_count": 4},
        {"evidence_version": 6},
        {"task_hash": digest("different task")},
    ],
)
def test_v7_proof_and_metadata_stay_strict_after_narrative_rejection(
    regraded_v7, change
):
    _, _, row, _ = regraded_v7
    turn = row["recipe"]["turn"]
    turn.update(change)
    turn.update(experience.reply(turn["answer"], turn["reasoning"]))
    row["id"] = digest({k: row[k] for k in stream._FIELDS})

    with pytest.raises(ValueError, match="unverified forecast reasoning"):
        stream._restore(structured_cases.ASSAY, row)


def _stored_forecast(monkeypatch, trace, version, tally):
    case = dict(CASE, endpoint="IC50", unit="nM")
    monkeypatch.setattr(experience, "CASE", case)
    _, (row,) = experience.generate("student")
    turn = row["recipe"]["turn"]
    turn.update(experience.reply(turn["answer"], trace), evidence_count=tally)
    if version is None:
        del turn["evidence_version"]
    else:
        turn["evidence_version"] = version
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    return case, row


@pytest.mark.parametrize("version", [None, 3, 4, 5, 6, turns.EVIDENCE_VERSION])
@pytest.mark.parametrize(
    "suffix,keep",
    [
        (", the units are mg/kg", False),
        (", which is in mg/kg", False),
        (" nM or mg/kg", False),
        (" nM", True),
    ],
)
def test_full_turn_is_rechecked_in_queue_and_existing_reservation(
    monkeypatch, version, suffix, keep
):
    trace = f"B = 2{suffix}"
    case, row = _stored_forecast(monkeypatch, trace, version, 1)
    turn = row["recipe"]["turn"]
    before = dumps(row)

    restored = stream._restore(case, row)
    assert restored.reasoning == (trace if keep else None)
    # A pre-upgrade reservation stores the raw example and skips queue replay.
    pending = replace(restored, reasoning=trace, sampled_ids=turn["ids"])
    for ex in (restored, live.load_example(live.dump_example(pending))):
        target, count = reasoning.target(PROC, _target(ex, keep_turn=True))
        assert json.loads(target.answer) == {"value": 3, "unit": "nM"}
        assert count == 0 and target.reasoning is None and target.sampled_ids is None
    assert restored.sampled_ids == (turn["ids"] if keep else None)
    assert pending.reasoning == trace and pending.sampled_ids == turn["ids"]
    assert dumps(row) == before


@pytest.mark.parametrize(
    "version,trace,tally,keep",
    [
        # 2025803 and 1a15175 both wrote version 3. The latter stripped
        # emphasis on labels, but both counted orders and atoms in raw text.
        (3, "B = 2 nM; **D** = 5 nM; from student", 1, True),
        (3, "B = 2 nM; **D** = 5 nM; from student", 2, True),
        (3, "B = 2 nM; **D** = 5 mM; from student", 1, False),
        (3, "B = 2 nM; **D** = 5 mM; from student", 2, False),
        (3, r"B = 2; D \approx 5; E \simeq 6", 2, True),
        (3, r"B = 2; D \approx 5; E \simeq 6", 3, True),
        # e760a6f and 8ba59ee shared v4, but the former did not unbox color.
        (4, r"B = 2 nM; \textcolor{green}{D} = 5 nM; from student", 1, True),
        (4, r"B = 2 nM; \textcolor{green}{D} = 5 nM; from student", 2, True),
        (4, r"B = 2 nM; \textcolor{green}{D} = 5 mM; from student", 1, False),
        (4, r"B = 2 nM; \colorbox{green}{D} > C; from student", 1, True),
        (4, r"B = 2 nM; \colorbox{green}{D} > C; from student", 2, True),
        # Color support arrived before \right followed by a digit was stripped.
        (4, _V4_MIXED, 1, True),  # e760a6f
        (4, _V4_MIXED, 2, True),  # 8ba59ee through 84ff90f
        (4, _V4_MIXED, 3, True),  # 085aa9b onward
        (4, _V4_MIXED.replace("6 nM", "6 mg/kg"), 2, False),
        (4, _V4_ORDER, 3, True),
        # 33ca259 grouped the signed fragment, leaving E a separate label.
        (
            4,
            r"\textcolor{green}{D} = 5 nM; \text{-1}E = 6 nM; B = 2 nM; from student",
            3,
            False,
        ),
        # c35d8e3 did not recognize "had" directly followed by a number.
        (6, "D had 5 nM. B = 2 nM; from student", 1, True),
    ],
)
def test_historical_renderers_keep_the_same_final_as_pending_reservations(
    monkeypatch, version, trace, tally, keep
):
    case, row = _stored_forecast(monkeypatch, trace, version, tally)
    original = dumps(row)
    restored = stream._restore(case, row)
    ids = row["recipe"]["turn"]["ids"]
    pending = replace(restored, reasoning=trace, sampled_ids=ids)
    assert restored.reasoning == (trace if keep else None)
    for source in (restored, live.load_example(live.dump_example(pending))):
        target, count = reasoning.target(PROC, _target(source, keep_turn=True))
        assert json.loads(target.answer) == {"value": 3, "unit": "nM"}
        assert count == 0 and target.reasoning is None and target.sampled_ids is None
    assert restored.sampled_ids == (ids if keep else None)
    assert pending.reasoning == trace and pending.sampled_ids == ids
    assert dumps(row) == original


@pytest.mark.parametrize(
    "version,trace,tally",
    [
        # Actual v3 totals were 4 and 6. Never mix the two renderers.
        (3, "B = 2 nM; **D** = 5 nM; __E__ = 6 nM; E > D > C; B has 3 heavy atoms", 5),
        (3, "B = 2 nM; **D** = 5 mM", 3),
        (4, "B = 2 nM; **D** = 5 nM", 1),
        # Color exposed the order and the reading together (totals 1, 3, 4).
        (4, _V4_ORDER, 2),
        (3, _V4_MIXED, 2),
        (5, _V4_MIXED, 2),
        (6, _V4_MIXED, 2),
        (5, r"B = 2 nM; \textcolor{green}{D} = 5 nM", 1),
        (6, "D had 5 nM. B = 2 nM; from student", 2),
        (True, "B = 2 nM; **D** = 5 nM", 1),
        (3.0, "B = 2 nM; **D** = 5 nM", 1),
    ],
)
def test_historical_tally_must_match_one_complete_renderer_of_the_stamped_version(
    monkeypatch, version, trace, tally
):
    case, row = _stored_forecast(monkeypatch, trace, version, tally)
    with pytest.raises(ValueError, match="unverified forecast reasoning"):
        stream._restore(case, row)


@pytest.mark.parametrize("unit,keep", [("nM", True), ("mM", False)])
def test_v5_tally_excludes_verbs_but_live_verifier_checks_them(monkeypatch, unit, keep):
    trace = f"D was 5 {unit}. B = 2 nM; from student"
    case, row = _stored_forecast(monkeypatch, trace, 5, 1)
    restored = stream._restore(case, row)
    assert turns.forecast_evidence(restored.task, trace) == (2 if keep else -1)
    assert restored.reasoning == (trace if keep else None)
    assert json.loads(restored.answer) == {"value": 3, "unit": "nM"}


@pytest.mark.parametrize("version", [None, 3, 4])
@pytest.mark.parametrize("reading", [False, True])
def test_pre_v5_difference_tally_does_not_decide_supervision(
    monkeypatch, version, reading
):
    # B=2, C=1, D=5. Earlier versions counted the RHS of the difference
    # as a reading of C. Only D identifies an independent observation.
    trace = "B - C = 1 nM" + ("; D = 5 nM" if reading else "") + "; from student"
    case, row = _stored_forecast(monkeypatch, trace, version, 1 + int(reading))
    before = dumps(row)
    restored = stream._restore(case, row)
    assert turns.forecast_evidence(restored.task, trace) == int(reading)
    assert restored.reasoning == (trace if reading else None)
    ids = row["recipe"]["turn"]["ids"]
    pending = replace(restored, reasoning=trace, sampled_ids=ids)
    raw = live.dump_example(pending)
    for source in (restored, live.load_example(raw)):
        target, count = reasoning.target(PROC, _target(source, keep_turn=True))
        assert json.loads(target.answer) == {"value": 3, "unit": "nM"}
        assert count == 0 and target.reasoning is None and target.sampled_ids is None
    assert restored.sampled_ids == (ids if reading else None)
    assert pending.reasoning == trace and pending.sampled_ids == ids
    assert live.dump_example(pending) == raw
    assert dumps(row) == before


@pytest.mark.parametrize("version", [5, turns.EVIDENCE_VERSION])
def test_difference_no_longer_inflates_the_tally(monkeypatch, version):
    trace = "B - C = 1 nM; D = 5 nM; from student"
    case, row = _stored_forecast(monkeypatch, trace, version, 1)
    assert stream._restore(case, row).reasoning == trace
    row["recipe"]["turn"]["evidence_count"] = 2
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    with pytest.raises(ValueError, match="unverified forecast reasoning"):
        stream._restore(case, row)


@pytest.mark.parametrize("version", [None, 3, 4])
def test_a_current_tally_cannot_authenticate_a_rewritten_legacy_row(
    monkeypatch, version
):
    trace = "B - C = 1 nM; D = 5 nM; from student"
    case, row = _stored_forecast(monkeypatch, trace, version, 1)
    with pytest.raises(ValueError, match="unverified forecast reasoning"):
        stream._restore(case, row)


@pytest.mark.parametrize(
    "version,tally", [(3, 99), (4, 99), (5, 99), (turns.EVIDENCE_VERSION, 99), (999, 1)]
)
def test_contradiction_does_not_bypass_version_and_tally_checks(
    monkeypatch, version, tally
):
    case, row = _stored_forecast(monkeypatch, "D = 5 nM or mg/kg", version, tally)
    with pytest.raises(ValueError, match="unverified forecast reasoning"):
        stream._restore(case, row)


def _legacy_projection(partial, extra_tokens=0, *, version=2):
    old = dict(
        partial,
        recipe=dict(partial["recipe"], step_verifier=f"visible-claims-v{version}"),
        tokens=partial["tokens"] + extra_tokens,
    )
    old["id"] = digest({k: old[k] for k in stream._FIELDS})
    return old


@pytest.mark.parametrize("version", [2, 3, 4])
def test_late_legacy_rows_cannot_evict_a_verified_projection_from_the_last_eight(
    version,
):
    _, partial = make_pair()
    stale = [_legacy_projection(partial, n, version=version) for n in range(8)]
    trainer = stream.TrainStream(CFG, [CASE, *CASES[1:]])
    recipe = replace(policy(), balanced_mix=True)
    _, cursor, used = trainer.reserve_batch(9, 1, {}, [partial, *stale], recipe)
    assert used == [partial["id"]]
    assert cursor["last"]["rejected_ids"] == [row["id"] for row in stale]
    assert cursor["last"]["retired_reference_overflow"] == 0


@pytest.mark.parametrize("version", [2, 3, 4])
def test_legacy_selectors_do_not_displace_the_full_reference(version):
    full, partial = make_pair()
    old = _legacy_projection(partial, version=version)
    trainer = stream.TrainStream(CFG, [CASE, *CASES[1:]])
    recipe = replace(policy(), balanced_mix=True)
    batch, cursor, used = trainer.reserve_batch(9, 1, {}, [old, full], recipe)
    assert used == [full["id"]]
    assert old["id"] in cursor["last"]["rejected_ids"]
    assert cursor["last"]["visible_steps"] == 0
    assert cursor["last"]["blind_references"] == 1
    assert any(
        ex.key() == stream._restore(CASE, full, strategy=recipe).key() for ex in batch
    )

    batch, _, used = trainer.reserve_batch(9, 1, {}, [partial], recipe)
    assert used == [partial["id"]]
    (projected,) = [ex for ex in batch if ex.task.verifier_spec.get("visible_steps")]
    raw = live.dump_example(projected)
    assert _target(live.load_example(raw)) == projected
    # v2 carried the stamp on its queue row only, not the serialized task.
    if version == 2:
        del raw["task"]["verifier_spec"]["step_verifier"]
    else:
        raw["task"]["verifier_spec"]["step_verifier"] = f"visible-claims-v{version}"
    with pytest.raises(ValueError, match="unverified visible evidence"):
        _target(live.load_example(raw))
