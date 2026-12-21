"""CPU replay of competing, independently graded forecast turns."""

from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_stream_admissions import check_mix
from test_stream_mix import CASES, CFG, sample
from test_structured_supervision import ASSAY, JOB, POLICY, _collect

from rsi.medchem import stream, structured_evidence
from rsi.medchem.common import SKILLS, digest, dumps

SOURCES = [dict(ASSAY, group=f"forecast-{i}") for i in range(5)]
TRANSFER = {"delta.heavy_atoms.A.B": 1}
STRUCTURE = {"heavy_atoms.B": 3}
CONTRAST = {"difference.D.B": 3}
READINGS = {"reading.E1.E": 6, "reading.E2.C": 1, "reading.E3.D": 5}


def _row(index, facts, *, verbose=False):
    case = SOURCES[index]
    fmt, mark = (
        ("assay-json-v2", "MEDCHEM_EVIDENCE_V2 ")
        if "delta.heavy_atoms.A.B" in facts
        else ("assay-json-v1", "MEDCHEM_EVIDENCE_V1 ")
    )
    spec = dict(JOB, source=case["group"], evidence_format=fmt)
    text = "I compared the visible drawings. " * (12 if verbose else 1)
    trace = (
        text
        + "\n"
        + mark
        + dumps({"unit": "nM", "facts": {"reading.E4.B": 2, **facts}})
    )
    _, _, (row,) = _collect(spec, case, trace)
    assert "turn" in row["recipe"]
    return row


def _select(rows, policy=POLICY, **kwargs):
    trainer = stream.TrainStream(CFG, [*SOURCES, *CASES])
    batch, cursor, used = trainer.reserve_batch(9, 1, {}, rows, policy, **kwargs)
    check_mix(cursor)
    return batch, cursor["last"], used


@pytest.mark.parametrize("select", ["frontier", "balanced"])
def test_verified_operations_outrank_short_or_numerous_readings(select):
    copy = _row(0, READINGS)
    copy["recipe"]["reasoning_skills"] = ["transfer"]
    copy["id"] = digest({k: copy[k] for k in stream._FIELDS})
    combined = _row(1, {**STRUCTURE, **CONTRAST})
    transfer = _row(2, TRANSFER, verbose=True)
    rows = [copy, combined, transfer]
    policy = replace(POLICY, select=select, prefer_short=True, self_slots=1)
    batch, info, used = _select(rows, policy)
    assert used == [transfer["id"]]
    chosen = next(e for e in batch if e.reasoning)
    assert chosen.sampled_ids == transfer["recipe"]["turn"]["ids"]
    assert [a["reasoning_skills"] for a in info["admissions"] if a["row_id"]] == [
        ["anchor", "structure", "transfer"]
    ]
    assert _select(rows[:2], policy)[2] == [combined["id"]]
    direct, info, matched = _select(rows, replace(policy, direct_only=True))
    assert matched == used and not any(e.reasoning for e in direct)
    assert not any("reasoning_skills" in a for a in info["admissions"])


def test_only_successful_admissions_consume_coverage(monkeypatch):
    rows = [_row(i, TRANSFER) for i in range(4)] + [_row(4, CONTRAST)]
    rows[0]["recipe"]["turn"]["evidence_count"] = 99
    rows[0]["id"] = digest({k: rows[0][k] for k in stream._FIELDS})
    calls = []
    original = structured_evidence.learning_signals

    def checked(task, reasoning):
        calls.append(task.group_id)
        return original(task, reasoning)

    monkeypatch.setattr(structured_evidence, "learning_signals", checked)
    _, info, used = _select(
        rows, replace(POLICY, self_slots=2), exclude=[rows[1]["task_id"]]
    )
    assert used == [rows[2]["id"], rows[4]["id"]]
    assert set(info["rejected_ids"]) == {r["id"] for r in rows[:2]}
    assert len(calls) == len(set(calls)) == 4


def test_adaptive_schedule_resolves_comparable_operations_using_weak_skills():
    rows = [_row(0, STRUCTURE), _row(1, CONTRAST)]
    policy = replace(POLICY, self_slots=1)
    weak = dict.fromkeys(SKILLS, 0.9)
    weak["rationale"] = 0.1
    assert _select(rows, policy, weak=weak)[2] == [rows[1]["id"]]
    uniform = replace(policy, schedule="uniform")
    assert _select(rows, uniform, weak=weak)[2] == [rows[0]["id"]]
    weak.update(structure=0.1, rationale=0.9)
    assert _select(rows[::-1], policy, weak=weak)[2] == [rows[0]["id"]]


def test_v3_never_breaks_ties_by_length_even_for_old_jobs():
    policy = replace(POLICY, self_slots=1, prefer_short=True)
    rows = [_row(0, CONTRAST, verbose=True), _row(1, CONTRAST)]
    for order in (rows, rows[::-1]):
        assert _select(order, policy)[2] == [order[0]["id"]]
    rows = [sample(0), sample(1)]
    rows[0]["recipe"]["turn"]["tokens"] = 5000
    rows[0]["id"] = digest({k: rows[0][k] for k in stream._FIELDS})
    assert _select(rows, policy)[2] == [rows[0]["id"]]
