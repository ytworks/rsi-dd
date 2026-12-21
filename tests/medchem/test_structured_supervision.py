"""CPU-only replay of the live paired forecast path with sampled byte tokens."""

import json
import re
from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE, CFG, job
from test_online_teacher import BASE, CASES, WEAK
from test_turns import PROC
from test_verified_experience import reply

from rsi.medchem import blind, live, reasoning, stream, structured_evidence, teacher
from rsi.medchem.common import digest, dumps
from rsi.medchem.partial_evidence import STEP_VERIFIER
from rsi.medchem.session import _target
from rsi.medchem.turns import EVIDENCE_VERSION

FORMAT = "assay-json-v1"
MARK = "MEDCHEM_EVIDENCE_V1 "
ASSAY = dict(CASE, endpoint="IC50", unit="nM")
POLICY = live.Recipe().v3_policy()
JOB = dict(
    job("prediction"),
    learning_v3=True,
    retain_student_turns=True,
    retain_teacher_turns=True,
    component_recovery=True,
    partial_evidence=True,
    evidence_format=FORMAT,
)
TRACE = (
    "The visible observations support the estimate.\n"
    + MARK
    + '{"unit":"nM","facts":{"reading.E3.D":5,"difference.D.C":4,'
    '"higher.C.D":"D","heavy_atoms.B":3}}'
)


def _collect(spec, case, thought, winner="student"):
    original = teacher.build(spec, case, "M0")
    # Spaces in the answer make re-encoding the canonical JSON detectable.
    answer = json.dumps(original.verifier_spec["expected"])
    requests, pending, rows = [], [], []

    def ask(role, skill, query):
        public, seed, extra = query
        assert not extra and public == blind.view(original)
        assert set(public.verifier_spec) == {"draw", "style"}
        requests.append((role, seed))
        correct = role == winner
        return digest(role), reply(
            answer if correct else "{}",
            thought
            if correct or (not winner and role == "student")
            else "No evidence.",
        )

    def enqueue(kind, item):
        assert kind == "blind"
        pending.append(json.loads(dumps(item)))
        return True

    teacher.student(spec, case, CFG, ask, rows.append, enqueue)
    assert not rows
    teacher.assist("blind", pending[0], case, CFG, ask, rows.append, POLICY)
    assert requests == list(
        zip(
            ("student", spec.get("blind_specialist", "specialist")),
            blind.seeds(spec["seed"]),
            strict=True,
        )
    )
    return original, answer, json.loads(dumps(rows))


def _reserve(case, row):
    source = [case, *(c for c in CASES if c["group"] != case["group"])]
    trainer = stream.TrainStream(CFG, source)
    batch, _, used = trainer.reserve_batch(row["generation"], 1, {}, [row], POLICY)
    assert used == [row["id"]]
    (sample,) = [ex for ex in batch if ex.task.group_id == case["group"]]
    return live.load_example(json.loads(dumps(live.dump_example(sample))))


def _supervise(sample):
    return reasoning.target(PROC, _target(sample, keep_turn=True))


@pytest.mark.parametrize("family", ["prediction", "ranking"])
def test_live_assignments_replay_the_exact_prompt_and_sampled_turn(family):
    jobs = teacher.assignments(CASES, CFG, BASE, POLICY, WEAK, 0)
    spec = next(j for j in jobs if j["slot"]["family"] == family and not j["planned"])
    assert spec["evidence_format"] == structured_evidence.CURRENT
    case = next(c for c in CASES if c["group"] == spec["source"])
    task = teacher.build(spec, case, "M0")
    assert (
        structured_evidence.CURRENT_PREFIX in task.prompt
        and task.verifier_spec["evidence_format"] == structured_evidence.CURRENT
    )
    tag, label, value = re.search(r"(E\d+) ([A-H]) = (\d+)", task.prompt).groups()
    trace = (
        "I compared the visible drawings.\n"
        + structured_evidence.CURRENT_PREFIX
        + dumps({"unit": case["unit"], "facts": {f"reading.{tag}.{label}": int(value)}})
    )
    _, answer, (row,) = _collect(spec, case, trace, "specialist")
    assert row["recipe"]["evidence_format"] == structured_evidence.CURRENT
    assert row["recipe"]["turn"]["evidence_version"] == EVIDENCE_VERSION
    supervised, count = _supervise(_reserve(case, row))
    assert supervised.task.prompt == task.prompt
    assert supervised.task.image_refs == task.image_refs
    assert (
        supervised.task.verifier_spec["evidence_format"] == structured_evidence.CURRENT
    )
    assert supervised.answer == answer
    assert supervised.reasoning == trace and count == len(trace.encode())
    assert supervised.sampled_ids == reply(answer, trace)["ids"]


@pytest.mark.parametrize("family,form,level", [("prediction", 1, 2), ("ranking", 0, 1)])
def test_historical_teacher_preserves_composite_classification_and_order(
    family, form, level
):
    spec = {**JOB, **job(family, form, level), "blind_specialist": "historical"}
    trace = (
        "I compared the series.\n" + MARK + '{"unit":"nM","facts":{"reading.E1.E":6}}'
    )
    task, answer, (row,) = _collect(spec, ASSAY, trace, "historical")
    assert set(json.loads(answer)) == ({"smiles", "above"} if level == 2 else {"order"})
    assert row["recipe"]["turn"]["source"] == "historical"
    target, count = _supervise(_reserve(ASSAY, row))
    assert target.task.prompt == task.prompt
    assert count == len(trace.encode())
    assert target.sampled_ids == reply(answer, trace)["ids"]


def test_observable_ranking_uses_its_original_prompt():
    original = job("ranking", level=0)
    assert teacher.build({**JOB, **original}, ASSAY, "M0") == teacher.build(
        original, ASSAY, "M0"
    )


def test_hidden_value_does_not_enter_the_prompt_and_old_jobs_still_replay():
    task, answer, (row,) = _collect(JOB, ASSAY, TRACE)
    changed = dict(
        ASSAY,
        compounds=[
            dict(c, value=12345 if c["value"] == 3 else c["value"])
            for c in ASSAY["compounds"]
        ],
    )
    assert blind.view(teacher.build(JOB, changed, "M0")) == blind.view(task)
    accepted, count = _supervise(_reserve(ASSAY, row))
    assert count == len(TRACE.encode())
    assert accepted.sampled_ids == reply(answer, TRACE)["ids"]
    legacy = dict(JOB)
    del legacy["evidence_format"]
    plain = "E3 D = 5 nM"
    old, _, (historical,) = _collect(legacy, ASSAY, plain)
    assert MARK not in old.prompt
    assert old.task_id != task.task_id
    assert row["semantic_id"] == historical["semantic_id"]
    replayed, _ = _supervise(_reserve(ASSAY, historical))
    assert replayed.task.prompt == old.prompt and replayed.reasoning == plain


@pytest.mark.parametrize(
    "bad",
    [
        "E3 D = 5 nM",
        "E3 D = 5 nM\n" + MARK + "{",
        TRACE.replace("nM", "mM"),
        TRACE.replace("reading.E3.D", "reading.E3.A"),
        TRACE.replace('"unit":"nM"', '"unit":"mg/kg"'),
    ],
)
def test_invalid_evidence_loses_only_the_trace_even_if_already_reserved(bad):
    _, answer, (row,) = _collect(JOB, ASSAY, bad)
    assert "turn" not in row["recipe"]
    raw = _reserve(ASSAY, row)
    pending = replace(
        raw, reasoning=bad, answer=answer, sampled_ids=reply(answer, bad)["ids"]
    )
    for sample in (raw, live.load_example(live.dump_example(pending))):
        supervised, count = _supervise(sample)
        assert json.loads(supervised.answer) == {"value": 3, "unit": "nM"}
        assert count == 0 and supervised.reasoning is None
        assert supervised.sampled_ids is None


def test_missed_forecast_projects_only_explicit_facts_and_keeps_the_reference():
    text = "E1 E = 6 nM.\n" + TRACE
    _, answer, (reference, partial) = _collect(JOB, ASSAY, text, winner=None)
    assert json.loads(_target(stream._restore(ASSAY, reference)).answer) == json.loads(
        answer
    )
    assert partial["recipe"]["step_verifier"] == STEP_VERIFIER
    assert partial["recipe"]["step_source"] == "student"
    target, count = _supervise(_reserve(ASSAY, partial))
    assert json.loads(target.answer) == {
        "observations": {
            "reading.D": 5,
            "difference.D.C": 4,
            "higher.C.D": "D",
            "heavy_atoms.B": 3,
        }
    }
    assert MARK not in target.task.prompt
    assert not count and target.reasoning is None and target.sampled_ids is None
    _, _, (reference,) = _collect(JOB, ASSAY, "E3 D = 5 nM", winner=None)
    assert reference["origin"] == "reference"
