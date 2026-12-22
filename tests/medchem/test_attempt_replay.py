"""Accounting-only recovery of complete legacy events after torn writes."""

from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_online import system  # noqa: F401
from test_rollout_history import _native, engine  # noqa: F401
from test_verified_experience import reply

from rsi.medchem import blind, live, teacher, teacher_effect
from rsi.medchem.common import digest, dumps, read, write
from scripts.continuous_audit import _attempts

_TORN = b'{"actual":"interrupted\xe6'


def _replay(spec, monkeypatch, path):
    """A v1 boundary pass skipped the damaged row, advancing past its bytes."""
    (live.QUEUE.parent / "incoming").symlink_to(live.QUEUE, target_is_directory=True)
    index = {}

    def collect():
        updates = {}
        blocks = teacher_effect.observations_since(
            live.QUEUE,
            [],
            spec["gen"],
            ledger=SimpleNamespace(observation=index.get),
            updates=updates,
        )
        index.update(updates)
        return [item for b in blocks for item in b["by_topic"].values()]

    with monkeypatch.context() as m:

        def old(line, *args, **kwargs):
            import json

            return json.loads(line), False

        m.setattr(teacher_effect, "read_attempt", old)
        original = collect()
    location = "file:" + str(path.relative_to(live.QUEUE))
    assert index[location] == path.stat().st_size
    for key in index:
        if key.startswith("boundary-v1:"):
            index[key] = True
    raw = path.read_bytes()
    imported = collect()
    assert not collect() and path.read_bytes() == raw
    assert index[location] == len(raw)
    errors = Counter()
    attempts = list(_attempts(live.QUEUE.parent, spec["gen"], errors))
    return original, imported, attempts, errors


@pytest.mark.parametrize("kind", ["plan", "single"])
@pytest.mark.parametrize("damage", [None, "cost", "identity"])
def test_journal_without_delivery_for_this_operation(
    engine,  # noqa: F811
    monkeypatch,
    kind,
    damage,
):
    planner, helper, student, *_ = engine.workers
    spec = (
        _native(seed=102, planned=True, mode="planner")
        if kind == "plan"
        else dict(_native(), score=0.9)
    )
    task = teacher.build(spec, engine.records[0], "M0")

    def infer(select, query, *, follow_latest):
        assert not query[2] and set(query[0].verifier_spec) == {"draw", "style"}
        answer = (
            '{"target":0,"variant":1,"difficulty":1}'
            if query[0].kind == "medchem_plan"
            else dumps(task.verifier_spec["expected"])
            if kind == "single"
            else "{}"
        )
        return select(), reply(answer, "original")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    if kind == "plan":
        planner.solve("plan", spec)
        handle, queued = student.work.take("question")
        student.solve("question", queued, handle)
        handle, queued = helper.work.take("blind")
        helper.solve("blind", queued, handle)
        path = planner.directory
    else:
        student.solve("question", spec)
        path = student.directory
    path = path / f"attempts-{spec['gen']:09}.jsonl"
    event = read(path)
    if damage == "cost":
        event["calls"][0]["tokens"] += 1
        event["stats"]["tokens"] += 1
    if damage == "identity":
        event["first_hash"] = digest("another draw")
    path.write_bytes(_TORN + (dumps(event) + "\n").encode())

    original, imported, audit, errors = _replay(spec, monkeypatch, path)
    if damage:
        assert not imported and errors == {"incomplete_attempt": 1}
        return
    assert errors == {"recovered_after_incomplete_attempt": 1}
    [item] = imported
    assert item["calls"] == 1 and item["tokens"] == event["stats"]["tokens"]
    if kind == "plan":
        assert original[0]["n"] == 1 and item["n"] == 0
        assert item["late_tokens"] == item["tokens"]
        assert item["routing"][0]["role"] == "curriculum"
        assert len(audit) == 3
    else:
        assert not original and len(audit) == 1
        assert item["n"] == item["first_primary"] == 1
        assert item["teacher_attempted"] == 0


@pytest.mark.parametrize("damaged", ["question", "blind", "both"])
@pytest.mark.parametrize(
    "mismatch", [None, "student", "task", "seed", "credit", "conflict"]
)
def test_pre_journal_pair_requires_matching_jobs(
    engine,  # noqa: F811
    monkeypatch,
    damaged,
    mismatch,
):
    _, helper, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    truth = dumps(task.verifier_spec["expected"])
    winning = blind.draw_seed(spec["seed"], 1)

    def infer(select, query, *, follow_latest):
        return select(), reply(truth if query[1] == winning else "{}", "original")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    student.solve("question", spec)
    handle, queued = helper.work.take("blind")
    assert helper.solve("blind", queued, handle)["independent_recovered"] == 1
    # Encode the f33d792 event schema. This generation had neither the
    # dispatch journal nor the two dispatch fields in its audit records.
    (live.QUEUE / "rollouts").rename(live.QUEUE / "unavailable")
    for worker in (student, helper):
        path = worker.directory / f"attempts-{spec['gen']:09}.jsonl"
        event = read(path)
        event.pop("dispatch_id")
        event.pop("first_hash")
        event["attempt_id"] = digest(
            [spec["gen"], spec["source"], spec["seed"], event["op"]]
        )
        if worker == helper:
            if mismatch == "student":
                event["student"] = digest("different")
            if mismatch == "task":
                for call in event["calls"]:
                    call["task_id"] = digest("different")
            if mismatch == "seed":
                event["calls"][0]["seed"] += 1
            if mismatch == "credit":
                event["stats"]["blind_student_passed"] = 1
        write(path, event)
        if damaged in (event["op"], "both"):
            path.write_bytes(_TORN + path.read_bytes())
            fused = path
        if mismatch == "conflict" and worker == helper:
            event["stats"]["tokens"] += 1
            event["calls"][0]["tokens"] += 1
            with path.open("ab") as out:
                out.write(_TORN + (dumps(event) + "\n").encode())

    original, imported, audit, errors = _replay(spec, monkeypatch, fused)
    assert not original
    affected = (2 if damaged == "both" else 1) + int(mismatch == "conflict")
    if mismatch:
        assert not imported and errors == {"incomplete_attempt": affected}
        return
    [item] = imported
    assert item["n"] == item["teacher_recovered"] == 1
    assert item["first_primary"] == 0 and item["calls"] == 4
    assert len(audit) == 2 and errors == {
        "recovered_after_incomplete_attempt": affected
    }
