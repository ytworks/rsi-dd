"""Exercise complete and partial forecast supervision with mock inference only."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE, CFG, job
from test_online_teacher import CASES
from test_teacher_v3 import policy
from test_turns import PROC
from test_verified_experience import reply

from rsi.medchem import live, reasoning, stream, teacher
from rsi.medchem.common import digest, dumps
from rsi.medchem.partial_evidence import STEP_VERIFIER
from rsi.medchem.session import _target
from rsi.medchem.turns import EVIDENCE_VERSION

_FINAL = {"value": 3, "unit": "nM"}
_POLICY = replace(policy(), balanced_mix=True)


def _pair(measurement, trace, *, solved):
    # Keep the original ranking E > D > C or tie E and D for the E - C example.
    case = dict(
        CASE,
        endpoint="IC50",
        unit="nM",
        compounds=[
            dict(c, value=measurement if c["value"] == 6 else c["value"])
            for c in CASE["compounds"]
        ],
    )
    spec = dict(
        job("prediction"),
        learning_v3=True,
        retain_student_turns=True,
        retain_teacher_turns=True,
        component_recovery=True,
        partial_evidence=True,
    )
    pending, rows = [], []

    def ask(role, skill, query):
        assert set(query[0].verifier_spec) == {"draw", "style"}
        assert f"E1 E = {measurement}" in query[0].prompt
        student = role == "student"
        answer = _FINAL if student and solved else {"value": 999, "unit": "nM"}
        return digest(role), reply(dumps(answer), trace if student else "No evidence.")

    def enqueue(kind, item):
        assert kind == "blind"
        pending.append(item)
        return True

    teacher.student(spec, case, CFG, ask, rows.append, enqueue)
    stats = teacher.assist("blind", pending[0], case, CFG, ask, rows.append, _POLICY)
    assert stats["blind_student_only" if solved else "blind_neither"] == 1
    return case, json.loads(dumps(rows))


def _reserve_target(case, row):
    trainer = stream.TrainStream(CFG, [case, *CASES[1:]])
    batch, _, used = trainer.reserve_batch(9, 1, {}, [row], _POLICY)
    assert used == [row["id"]]
    (example,) = [ex for ex in batch if ex.task.group_id == case["group"]]
    reserved = live.load_example(live.dump_example(example))
    return reasoning.target(PROC, _target(reserved, keep_turn=True))


_CASES = [
    pytest.param(
        5,
        "E1 E = 5 nM. E - C = 4 nM. B has 3 heavy atoms. IC50: mg/kg.",
        False,
        {"heavy_atoms.B": 3},
        id="late-header",
    ),
    pytest.param(
        6,
        "E > D > C. B has 3 heavy atoms. IC50: mg/kg.",
        False,
        {"heavy_atoms.B": 3},
        id="late-header-after-order",
    ),
    pytest.param(6, "D had 5 mg. D = 5 nM.", False, {}, id="bare-mass"),
    pytest.param(6, "D had 9 nM. D = 5 nM.", False, {}, id="bare-value"),
    pytest.param(
        6,
        "D had a concentration of 5 mg. D = 5 nM.",
        False,
        {},
        id="concentration",
    ),
    pytest.param(
        6,
        "D = 5, which is expressed in mg/kg. C = 1 nM. E > C.",
        False,
        {"reading.C": 1, "higher.C.E": "E"},
        id="preserve-independent-facts",
    ),
    pytest.param(
        6, "E3 D = 5 nM, as shown in E3.", True, {"reading.D": 5}, id="row-source"
    ),
    pytest.param(6, "E3 D = 5 nM, as shown in E2.", False, {}, id="wrong-row"),
    pytest.param(
        6, "E3 D = 5 nM. My estimate is 3 nM.", True, {"reading.D": 5}, id="estimate"
    ),
    pytest.param(
        6,
        "E3 D = 5 nM. My estimate is 8 nM.",
        False,
        {"reading.D": 5},
        id="wrong-estimate",
    ),
    pytest.param(
        5,
        "E1 E = 5 nM. E - C = 4 nM. B has 3 heavy atoms. IC50 is reported in mg/kg.",
        False,
        {"heavy_atoms.B": 3},
        id="late-assay-conflict",
    ),
    pytest.param(6, "D was 5 mM. D = 5 nM", False, {}, id="conflicting-past-value"),
    pytest.param(
        5, "All readings use micromolar. E1 E = 5", False, {}, id="assay-prefix"
    ),
    pytest.param(
        5, "E1 E = 5 nM. The table uses micromolar.", False, {}, id="assay-suffix"
    ),
    pytest.param(6, "E > D > C in mg/kg", False, {}, id="chain-suffix"),
    pytest.param(6, "In mg/kg, E > D", False, {}, id="order-prefix"),
    pytest.param(
        6,
        "E3 D = 5, the units are mg/kg. B has 3 heavy atoms. D > C.",
        False,
        {"heavy_atoms.B": 3, "higher.C.D": "D"},
        id="independent-unqualified-order",
    ),
    pytest.param(
        5,
        "E1 E = 5 nM, based on the recorded table.",
        True,
        {"reading.E": 5},
        id="provenance",
    ),
    pytest.param(
        5,
        "E1 E = 5 nM. A is likely closer to C than E.",
        True,
        {"reading.E": 5},
        id="qualitative-prediction",
    ),
    pytest.param(
        6,
        "E > D > C in nM",
        True,
        {"higher.C.D": "D", "higher.D.E": "E"},
        id="valid-chain",
    ),
]


@pytest.mark.parametrize("measurement,trace,keep,observations", _CASES)
def test_verified_final_survives_trace_selection(
    measurement, trace, keep, observations
):
    case, (row,) = _pair(measurement, trace, solved=True)
    target, count = _reserve_target(case, row)
    assert json.loads(target.answer) == _FINAL
    assert target.reasoning == (trace if keep else None)
    assert count == (len(trace.encode()) if keep else 0)
    if keep:
        assert row["recipe"]["turn"]["evidence_version"] == EVIDENCE_VERSION
        assert target.sampled_ids == reply(target.answer, trace)["ids"]
    else:
        assert "turn" not in row["recipe"]
        assert row["recipe"]["trace_rejection"] == "contradiction"
        assert target.sampled_ids is None


@pytest.mark.parametrize("measurement,trace,keep,observations", _CASES)
def test_missed_forecast_keeps_only_independent_facts(
    measurement, trace, keep, observations
):
    case, (reference, *projected) = _pair(measurement, trace, solved=False)
    assert reference["origin"] == "reference"
    assert json.loads(_target(stream._restore(case, reference)).answer) == _FINAL
    if not observations:
        assert not projected
        return
    (row,) = projected
    assert row["recipe"]["step_verifier"] == STEP_VERIFIER
    assert row["recipe"]["step_keys"] == sorted(observations)
    target, count = _reserve_target(case, row)
    assert json.loads(target.answer) == {"observations": observations}
    assert not count and target.reasoning is None and target.sampled_ids is None
