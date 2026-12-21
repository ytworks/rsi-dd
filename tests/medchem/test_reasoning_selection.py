"""CPU replay of competing, independently graded forecast turns."""

from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_stream_admissions import check_mix
from test_stream_mix import CASES, CFG, sample
from test_structured_supervision import ASSAY, JOB, POLICY, _collect

from rsi.medchem import stream, structured_evidence
from rsi.medchem.common import digest, dumps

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
def test_legacy_evidence_cannot_consume_a_live_reasoning_slot(select, monkeypatch):
    rows = [
        _row(0, READINGS),
        _row(1, {**STRUCTURE, **CONTRAST}),
        _row(2, TRANSFER, verbose=True),
    ]
    rows[0]["recipe"]["reasoning_skills"] = ["transfer"]
    rows[0]["id"] = digest({k: rows[0][k] for k in stream._FIELDS})

    def forbidden(*_):
        pytest.fail("a retired evidence verifier influenced the queue")

    monkeypatch.setattr(structured_evidence, "split_turn", forbidden)
    for policy in (POLICY, POLICY.v4_policy()):
        batch, info, used = _select(rows, replace(policy, select=select, self_slots=2))
        assert not used
        assert not any(ex.reasoning or ex.native for ex in batch)
        assert set(info["rejected_ids"]) == {r["id"] for r in rows}


def test_v3_never_breaks_ties_by_length_even_for_old_jobs():
    policy = replace(POLICY, self_slots=1, prefer_short=True)
    rows = [sample(0), sample(1)]
    rows[0]["recipe"]["turn"]["tokens"] = 5000
    rows[0]["id"] = digest({k: rows[0][k] for k in stream._FIELDS})
    for order in (rows, rows[::-1]):
        assert _select(order, policy)[2] == [order[0]["id"]]
