"""CPU-only checks of routing, independent recovery, and masked subset tasks."""

import json
from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_all_failed_exploration import POLICY
from test_online import system  # noqa: F401
from test_online_teacher import job
from test_turns import PROC
from test_verified_experience import reply

from rsi.medchem import (
    blind,
    live,
    online,
    outcome_learning,
    stream,
    teacher,
    teacher_effect,
)
from rsi.medchem.common import digest, dumps, read, write
from rsi.medchem.tasks import MedChemFamily


@pytest.fixture
def engine(request):
    workers = request.getfixturevalue("system")
    write(live.STATE / "current.json", {"recipe": asdict(POLICY)})
    return workers


def _event(worker, spec):
    path = worker.directory / f"attempts-{spec['gen']:09}.jsonl"
    return json.loads(path.read_text())


@pytest.mark.parametrize("registered", [False, True])
def test_full_rescue_queue_routes_by_the_rendered_structure_topic(
    engine, monkeypatch, registered
):
    student = engine.workers[2]
    case = engine.records[0]
    case["compounds"] = [{"smiles": s, "value": 1} for s in ("C", "N", "O")]
    spec = dict(job("structure"), learning_v3=True, native_learning=True, exploration=1)
    spec["slot"].update(form=1, topic="reassembly")
    task = teacher.build(spec, case, "M0")
    assert task.verifier_spec["topic"] == "transcription"
    fallback, actual = digest("general"), digest("transcription")
    teachers = {"reassembly": digest("reassembly")}
    if registered:
        teachers["transcription"] = actual
    write(
        student.registry / "registry.json",
        {"general": fallback, "family_teachers": teachers, "learning_v3": True},
    )
    monkeypatch.setattr(online, "WORK_LIMIT", 0)

    def infer(selector, query, *, follow_latest):
        assert query[0] == blind.view(task) and not query[2]
        key = selector()
        target = {"smiles": "CCO"} if follow_latest else task.verifier_spec["expected"]
        row = reply(dumps(target), "student" if follow_latest else "specialist")
        return key, dict(row, confirmed_specialist=key)

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    stats = student.solve("question", spec)
    assert stats["teacher_requested"] == 0 and stats["teacher_attempted"] == 1
    event = _event(student, spec)
    assert event["planned"] == "reassembly" and event["actual"] == "transcription"
    assert event["calls"][1]["topic"] == "transcription"
    [row] = [read(p) for p in student.ready.glob("*.json")]
    example = stream._restore(case, row, strategy=POLICY)
    plan = outcome_learning.plan(PROC, example)
    assert plan.winner["checkpoint"] == (actual if registered else fallback)
    assert plan.winner["confirmed"] is registered
    assert (plan.teacher is not None) is registered


@pytest.mark.parametrize("inline", [True, False])
@pytest.mark.parametrize("success", [3, 4])
def test_hidden_recovery_counts_late_success_once_by_role(
    engine, monkeypatch, inline, success
):
    _, specialist, student, *_ = engine.workers
    spec = dict(
        job("prediction"), native_learning=True, learning_v3=True, exploration=3
    )
    task = teacher.build(spec, engine.records[0], "M0")
    truth = task.verifier_spec["expected"]
    calls = []

    def infer(selector, query, *, follow_latest):
        assert query[0] == blind.view(task) and not query[2]
        calls.append((follow_latest, query[1]))
        target = truth if len(calls) == success else dict(truth, value=999)
        return selector(), reply(dumps(target), f"draw {len(calls)}")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    if inline:
        monkeypatch.setattr(student.work, "put", lambda *args: False)
    student.solve("question", spec)
    question = _event(student, spec)
    assistance = []
    if not inline:
        assert teacher_effect.estimate_recovery_gain(question) is None
        handle, queued = specialist.work.take("blind")
        specialist.solve("blind", queued, handle)
        assistance.append(_event(specialist, spec))
    gain = teacher_effect.estimate_recovery_gain(question, assistance)
    assert [follow_latest for follow_latest, _ in calls] == [True, False, True, False]
    assert len({seed for _, seed in calls}) == gain["calls"] == 4
    assert gain["recovered"] == 1
    assert gain["teacher_recovered"] == int(success == 4)
    assert gain["blind_attempted"] == gain["teacher_attempted"] == 1
    assert gain["blind_recovered"] == gain["paired_gain"] == 0


@pytest.mark.parametrize("seed", [0, 6])
def test_three_image_subset_uses_size_contrast_without_hidden_measurements(seed):
    # Seed 6 initially pairs two same-size compounds. Both measurements pass
    # the threshold, so the size limit must independently exclude one.
    case = {
        "group": "train-0",
        "endpoint": "LogD",
        "unit": "log10",
        "compounds": [{"smiles": s, "value": 10} for s in ("C", "N", "CCC")],
    }
    spec = dict(job("ranking", seed), gen=1, native_learning=True)
    spec["slot"].update(form=1, topic="subset")
    task = teacher.build(spec, case, "M0")
    rubric = task.verifier_spec
    drawings = dict(zip("ABC", rubric["draw"], strict=True))
    assert len(task.image_refs) == 3 and len(rubric["labels"]) == 2
    assert [drawings[k] for k in rubric["labels"]] == ["C", "CCC"]
    assert "at most 1 non-hydrogen atom" in task.prompt
    assert rubric["expected"]["selected"] == rubric["labels"][:1]
    changed = dict(
        case,
        compounds=[
            dict(c, value={"C": 0, "N": 10, "CCC": 20}[c["smiles"]])
            for c in case["compounds"]
        ],
    )
    other = teacher.build(spec, changed, "M0")
    assert blind.view(other) == blind.view(task)
    assert other.verifier_spec["expected"]["selected"] == []

    family = MedChemFamily()
    for role in ("train", "sealed", "l2_holdout"):
        legacy = family.make(case, "ranking", seed, role=role, variant=1)
        old = legacy.verifier_spec
        assert len(old["labels"]) == 2 and old["expected"]["selected"] == old["labels"]
        if role != "train":
            with pytest.raises(ValueError, match="evaluation source"):
                family.make(
                    case, "ranking", seed, role=role, variant=1, native_training=True
                )
