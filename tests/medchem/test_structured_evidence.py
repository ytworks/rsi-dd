"""Full turns and standalone observations have different trust boundaries."""

import json

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_structured_supervision import (
    ASSAY,
    JOB,
    MARK,
    TRACE,
    _collect,
    _reserve,
    _supervise,
)

from rsi.medchem import live, partial_evidence, reasoning, stream, teacher, turns
from rsi.medchem import structured_evidence as structured
from rsi.medchem.common import digest
from rsi.medchem.session import _target


@pytest.fixture
def task():
    return teacher.build(JOB, ASSAY, "M0")


def test_no_legacy_parser_and_no_prose_credit(task, monkeypatch):
    def legacy(*_):
        pytest.fail("structured evidence must not invoke a prose parser")

    for name in ("assay_claims", "_forecast_text", "_recorded_assay", "_claim_text"):
        monkeypatch.setattr(turns, name, legacy)
    monkeypatch.setattr(partial_evidence, "_legacy_steps", legacy)
    for body in (
        "E1 E = 6 nM. I compare it with E3 D.",
        "I would compare the CF3 substituent and sp2 hybridization.",
        "I checked the H-bond donors/acceptors for IC50.",
    ):
        text = body + "\n" + TRACE
        assert turns.forecast_evidence(task, text) == 3
        assert {s.key for s in partial_evidence.extract_verified_steps(task, text)} == {
            "reading.D",
            "difference.D.C",
            "higher.C.D",
            "heavy_atoms.B",
        }
    for text in (
        "E3 D = 5 nM",
        TRACE + "\n" + TRACE,
        TRACE + " trailing",
        TRACE + "\nD = 5",
    ):
        assert turns.forecast_evidence(task, text) == -1
        assert not partial_evidence.extract_verified_steps(task, text)


@pytest.mark.parametrize(
    "facts",
    [
        '"reading.E3.D":true',
        '"reading.E3.D":NaN',
        '"reading.E3.D":Infinity',
        '"reading.E3.D":"5"',
        '"reading.E3.D":5.000000000000000000000001',
        '"reading.E3.D":5,"reading.E3.D":5',
        '"reading.E3.A":3',
        '"reading.E4.D":5',
        '"reading.E3.D":5,"higher.C.D":"D","higher.D.C":"D"',
        '"reading.E3.D":5,"difference.D.A":2',
        '"reading.E3.D":5,"answer":3',
        '"reading.E3.D":5,"higher.C.C":"equal"',
        '"heavy_atoms.B":3',
    ],
)
def test_reject_unbound_or_ambiguous_facts(task, facts):
    text = "Reasoning.\n" + MARK + '{"unit":"nM","facts":{' + facts + "}}"
    assert turns.forecast_verdict(task, text) == (-1, "invalid_evidence")
    assert not partial_evidence.extract_verified_steps(task, text)


@pytest.mark.parametrize(
    "payload",
    [
        '{"unit":"nM","unit":"nM","facts":{"reading.E3.D":5}}',
        '{"unit":"mg/kg","facts":{"reading.E3.D":5}}',
        '{"unit":"nM","facts":{"reading.E3.D":5},"above":true}',
        '{"unit":"nM","facts":{"reading.E3.D":5}} {}',
    ],
)
def test_reject_whole_ambiguous_envelope(task, payload):
    text = "Visible data.\n" + MARK + payload
    assert turns.forecast_evidence(task, text) == -1
    assert not partial_evidence.extract_verified_steps(task, text)


@pytest.mark.parametrize(
    "body",
    [
        ".",
        "I compared E3 C.",
        "E3 D = 9 nM.",
        "I compared E99.",
        "D had 5 mg.",
        "D was 5 mM.",
        "D had **9**.",
        "My estimate is **100**.",
        "IC50 is in **mg/kg**.",
        "E3 D = 5 nM, as shown in E1.",
        "D is lower than C.",
        "IC50: mg/kg.",
        '"above": true',
        '"order": ["D", "C"]',
    ],
)
def test_free_text_never_becomes_a_hard_label_and_independent_facts_survive(task, body):
    text = body + "\n" + MARK + '{"unit":"nM","facts":{"reading.E3.D":5}}'
    from test_turns import PROC

    from rsi.medchem import trace_objective

    # Only the typed observation earns credit. A free-form claim is a
    # sampled history for KL, never a reference answer or a hard target.
    assert turns.forecast_verdict(task, text) == (1, None)
    _, _, (row,) = _collect(JOB, ASSAY, text)
    sample = stream._restore(ASSAY, row)
    target, n = _supervise(sample)
    layout = trace_objective.layout(PROC, target, n)
    assert layout.tags[: len(body.encode())] == ("prose",) * len(body.encode())
    assert (body + "\n" + MARK) not in layout.hint
    assert layout.hint.endswith('{"unit":"nM","facts":{"reading.E3.D":5}}')
    assert json.loads(target.answer)["value"] == 3
    final = _target(sample)
    assert final.task.prompt == structured.original(task).prompt
    assert not final.reasoning and not final.sampled_ids
    _, _, (_, partial) = _collect(JOB, ASSAY, text, winner=None)
    assert partial["recipe"]["step_keys"] == ["reading.D"]
    assert "turn" not in partial["recipe"]


def test_bad_facts_are_not_in_the_proof_or_supervision(task):
    mixed = (
        TRACE.replace('":5,', '":5.00,')
        .replace('":4,', '":-4,')
        .replace('":3}', '":99}')
    )
    assert turns.forecast_evidence(task, mixed) == -1
    _, _, (reference, partial) = _collect(JOB, ASSAY, mixed, winner=None)
    assert _target(stream._restore(ASSAY, reference)).answer
    assert json.loads(partial["recipe"]["step_proof"]) == {
        "unit": "nM",
        "facts": {"reading.E3.D": 5, "higher.C.D": "D"},
    }
    target, n = _supervise(_reserve(ASSAY, partial))
    assert n == 0
    assert json.loads(target.answer)["observations"] == {
        "reading.D": 5,
        "higher.C.D": "D",
    }


@pytest.mark.parametrize("tamper", ["erase", "change", "subset"])
def test_proof_is_rechecked_in_queue_and_pending_reservation(tamper):
    _, _, (reference, partial) = _collect(JOB, ASSAY, TRACE, winner=None)
    pending = live.dump_example(stream._restore(ASSAY, partial))
    for obj in (partial["recipe"], pending["task"]["verifier_spec"]):
        if tamper == "erase":
            del obj["step_proof"]
        elif tamper == "change":
            obj["step_proof"] = obj["step_proof"].replace("nM", "mg/kg")
        else:
            obj["step_proof"] = '{"unit":"nM","facts":{"reading.E3.D":5}}'
    partial["id"] = digest({k: partial[k] for k in stream._FIELDS})
    with pytest.raises(ValueError):
        stream._restore(ASSAY, partial)
    with pytest.raises(ValueError, match="unverified visible evidence"):
        _target(live.load_example(pending))
    assert json.loads(_target(stream._restore(ASSAY, reference)).answer)["value"] == 3


def test_original_explanation_receives_nonzero_weight_alongside_evidence():
    pytest.importorskip("torch")
    _, _, (row,) = _collect(JOB, ASSAY, TRACE)
    sample, count = _supervise(_reserve(ASSAY, row))
    weights = reasoning.partition(len(sample.sampled_ids), count)
    cut = 2 + TRACE.index(MARK)
    assert (weights[2:cut] > 0).all()
    assert (weights[cut : 2 + count] > 0).all()
    assert weights[2 : 3 + count].sum().item() == pytest.approx(reasoning.TRACE)
    assert _target(sample).task == structured.original(sample.task)
