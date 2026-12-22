"""Original native training replies survive restarts, including failed draws."""

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_all_failed_exploration import POLICY
from test_online import system  # noqa: F401
from test_online_teacher import job
from test_verified_experience import reply

from rsi.medchem import (
    blind,
    champion,
    live,
    online,
    rollout_history,
    teacher,
    teacher_effect,
)
from rsi.medchem.common import digest, dumps, read, write


@pytest.fixture
def engine(request):
    workers = request.getfixturevalue("system")
    state = read(live.STATE / "current.json")
    write(live.STATE / "current.json", dict(state, recipe=asdict(POLICY)))
    return workers


def _events(worker, spec):
    log = worker.directory / f"attempts-{spec['gen']:09}.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()]


def _native(**kwargs):
    return dict(
        job("prediction", **kwargs),
        learning_v3=True,
        native_learning=True,
        exploration=3,
    )


@pytest.mark.parametrize("truncated", [True, False])
def test_failed_planner_archived_before_fallback(engine, monkeypatch, truncated):
    planner = engine.workers[0]
    spec = _native(planned=True, mode="planner")
    raw = dict(reply(" {bad json\n", "失敗した出題の原文\t"), truncated=truncated)
    monkeypatch.setattr(
        engine.pool, "ask_one", lambda select, *a, **kw: (select(), raw)
    )
    assert planner.solve("plan", spec)["proposals"] == 0
    [event] = _events(planner, spec)
    assert "失敗した出題" not in dumps(event)
    [draw] = rollout_history.training_draws(
        live.QUEUE, spec["gen"], event["dispatch_id"]
    )
    assert draw["reply"] == raw
    assert draw["request"]["role"] == "curriculum"
    handle, queued = planner.work.take("question")
    with handle:
        assert "plan" not in queued and "plan_trial" not in queued
        assert "失敗した出題" not in dumps(queued)


@pytest.mark.parametrize("inline", [True, False])
def test_resume_uses_only_unfinished_draws_across_replicas(engine, monkeypatch, inline):
    another, specialist, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    truth = dumps(task.verifier_spec["expected"])
    calls = []

    def infer(select, query, *, follow_latest):
        public, seed, extra = query
        assert public == blind.view(task) and not extra
        calls.append(seed)
        if len(calls) == 3:
            raise TimeoutError("interrupt third draw")
        return select(), reply(
            truth if len(calls) == 5 else "{}", f"思考 {len(calls)} \n"
        )

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    assert student.work.put("question", spec)
    handle, queued = student.work.take("question")
    if inline:
        monkeypatch.setattr(student.work, "put", lambda *a: False)
        op, failed = "question", student
    else:
        student.solve("question", queued, handle)
        op, failed = "blind", specialist
        handle, queued = failed.work.take(op)
    with pytest.raises(TimeoutError):
        failed.solve(op, queued, handle)
    assert handle.closed
    write(live.SERVE / "latest.json", {"key": digest("newer"), "step": 999})
    handle, queued = another.work.take(op)
    result = another.solve(op, queued, handle)
    assert result["independent_recovered"] == 1
    assert calls == [blind.draw_seed(spec["seed"], i) for i in (0, 1, 2, 2, 3)]
    [row] = [read(p) for p in another.ready.glob("*.json")]
    trials = row["recipe"]["native"]["trials"]
    assert [x["reasoning"] for x in trials] == [f"思考 {i} \n" for i in (1, 2, 4, 5)]
    assert trials[0]["checkpoint"] != trials[2]["checkpoint"] == digest("newer")
    event = _events(another, spec)[0]
    assert "思考" not in json.dumps(event, ensure_ascii=False)
    draws = rollout_history.training_draws(
        live.QUEUE, spec["gen"], event["dispatch_id"]
    )
    assert [d["reply"]["ids"] for d in draws] == [t["sampled_ids"] for t in trials]
    assert not another.work.size("blind")
    path = rollout_history._path(live.QUEUE, spec["gen"])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE draws SET checksum='modified'")
    with pytest.raises(ValueError, match="checksum mismatch"):
        rollout_history.training_draws(live.QUEUE, spec["gen"], event["dispatch_id"])


def test_orphaned_success_cannot_join_new_first_answer(engine, monkeypatch):
    _, specialist, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    truth = dumps(task.verifier_spec["expected"])
    calls = []

    def infer(select, query, *, follow_latest):
        assert query[0] == blind.view(task) and not query[2]
        calls.append(select())
        return calls[-1], reply(truth if len(calls) in (4, 5) else "{}", "original")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    student.solve("question", spec)
    old = _events(student, spec)[0]
    (student.directory / f"attempts-{spec['gen']:09}.jsonl").unlink()
    handle, pending = specialist.work.take("blind")
    assert specialist.solve("blind", pending, handle)["independent_recovered"]
    write(live.SERVE / "latest.json", {"key": digest(253), "step": 253})
    assert student.solve("question", spec)["first_correct"]
    current = _events(student, spec)[0]
    assert old["dispatch_id"] != current["dispatch_id"]
    assert old["first_hash"] != current["first_hash"]
    earlier = _events(specialist, spec)[0]
    assert teacher_effect.estimate_recovery_gain(current, [earlier]) is None
    assert not teacher_effect.observations_since(live.QUEUE, [], spec["gen"])
    handle, pending = specialist.work.take("blind")
    specialist.solve("blind", pending, handle)
    windows = teacher_effect.observations_since(live.QUEUE, [], spec["gen"])
    row = windows[0]["by_topic"]["estimation"]
    assert row["n"] == row["first_primary"] == 1
    assert row["calls"] == 4
    assert row["recovered"] == row["teacher_recovered"] == 0
    assert not teacher_effect.observations_since(live.QUEUE, windows, spec["gen"])


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("successes", [(2,), (3,), (4,), (2, 3), (3, 4), (1, 4), ()])
def test_worker_progress_tracks_deferred_and_inline_recovery(
    engine, monkeypatch, inline, successes
):
    _, specialist, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    truth = dumps(task.verifier_spec["expected"])
    calls = []

    def infer(select, query, *, follow_latest):
        assert query[0] == blind.view(task) and not query[2]
        calls.append(query[1])
        return select(), reply(truth if len(calls) in successes else "{}", "original")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    if inline:
        monkeypatch.setattr(student.work, "put", lambda *a: False)
    student.report("question", student.solve("question", spec))
    student.done = 16
    student.flush(False)
    path = student.directory / "last.json"
    assert read(path)["by_topic"]["estimation"]["recovery_pending"] == (not inline)
    if not inline:
        handle, pending = specialist.work.take("blind")
        specialist.report("blind", specialist.solve("blind", pending, handle))
        resumed = online.Worker(
            student.replica, engine.cfg, engine.pool, None, engine.records, None
        )
        resumed.flush(False)
    item = read(path)["by_topic"]["estimation"]
    recovered = int(bool(successes) and 1 not in successes)
    assert item["recovery_pending"] == 0
    assert item["n"] == 1
    assert item["recovered"] == recovered
    assert item["teacher_recovered"] == int(recovered and 3 not in successes)


@pytest.mark.parametrize("retained", [False, True])
def test_historical_planner_flip_uses_real_topic_and_its_owner(
    engine, monkeypatch, retained
):
    planner, specialist, student, *_ = engine.workers
    spec = _native(seed=102, planned=True, mode="planner")
    spec["exploration"] = 1
    registry = {
        "learning_v3": True,
        "family_teachers": {
            "classification": digest("current"),
            "estimation": digest("planned"),
        },
        "review_bank": {
            "prediction": {"key": digest("family"), "probe_sources": 4, "gap": 0.2}
        },
    }
    if retained:
        registry["review_bank"]["classification"] = {"key": digest("past")}
    write(planner.registry / "registry.json", registry)
    plan = dumps({"target": 0, "variant": 1, "difficulty": 1})
    calls = []

    def infer(select, query, *, follow_latest):
        assert not query[2] and set(query[0].verifier_spec) == {"draw", "style"}
        calls.append((select(), query[0]))
        return calls[-1][0], reply(
            plan if query[0].kind == "medchem_plan" else "{}", "unchanged"
        )

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    planner.solve("plan", spec)
    handle, queued = student.work.take("question")
    student.solve("question", queued, handle)
    handle, queued = specialist.work.take("blind")
    queued["actual_topic"] = "estimation"
    specialist.solve("blind", queued, handle)
    assert calls[1][1] == calls[2][1]
    assert calls[2][0] == digest("past" if retained else "current")
    event = _events(specialist, spec)[0]
    assert (
        event["actual"]
        == event["calls"][0]["topic"]
        == event["calls"][0]["basis"]
        == "classification"
    )
    assert event["calls"][0]["role"] == "historical"


def test_past_topic_winner_is_retained_and_pinned():
    past, new = digest("past"), digest("new")
    state = champion._new("test")
    state.update(
        learning_v3=True,
        forms=["classification" if i % 8 == 3 else "observation" for i in range(64)],
        family_teachers={"classification": past},
        scores={
            past: {str(i): [1, 1] for i in range(64)},
            new: {str(i): [0, 0] for i in range(64)},
        },
    )
    champion._remember(state)
    state["family_teachers"]["classification"] = new
    champion._remember(state)
    assert state["review_bank"]["classification"]["key"] == past
    assert past in champion._owners(state)


def test_compatibility_review_routes_and_audits_rendered_topic(system, monkeypatch):  # noqa: F811
    planner, specialist, *_ = system.workers
    case = system.records[0]
    case["compounds"] = [{"smiles": s, "value": 1} for s in ("C", "N", "O")]
    spec = dict(job("structure", seed=102), learning_v3=True)
    spec["slot"].update(form=1, topic="reassembly")
    write(
        planner.registry / "registry.json",
        {
            "review_bank": {
                "structure": {"key": digest("family"), "probe_sources": 4, "gap": 0.2},
                "transcription": {"key": digest("transcription")},
            },
        },
    )
    assert planner.solve("plan", spec)["historical_requested"]
    handle, pending = specialist.work.take("historical")
    task = teacher.build(pending, case, "M0")

    def infer(select, query, *, follow_latest):
        assert query[0] == blind.view(task) and not query[2]
        return select(), reply(dumps(task.verifier_spec["expected"]), "reproduce")

    monkeypatch.setattr(system.pool, "ask_one", infer)
    specialist.solve("historical", pending, handle)
    [event] = _events(specialist, spec)
    assert event["actual"] == event["calls"][0]["topic"] == "transcription"
    assert event["calls"][0]["key"] == digest("transcription")


def test_planner_job_restart_reuses_the_first_record_before_enqueue(
    engine, monkeypatch
):
    planner = online.Worker(3, engine.cfg, engine.pool, None, engine.records, None)
    spec = _native(planned=True, mode="planner")
    planner.plans.append(spec)
    calls = []

    def infer(select, query, *, follow_latest):
        assert query[0].kind == "medchem_plan" and not query[2]
        calls.append(select())
        return calls[-1], reply('{"target": 1,"difficulty":1,"variant":0}', "first")

    monkeypatch.setattr(engine.pool, "ask_one", infer)

    def crash(*args):
        raise TimeoutError("before proposal publication")

    op, queued, handle = planner.next_job(0)
    monkeypatch.setattr(planner.work, "put", crash)
    with pytest.raises(TimeoutError):
        planner.solve(op, queued, handle)
    another = online.Worker(3, engine.cfg, engine.pool, None, engine.records, None)
    another.solve(*another.next_job(0))
    assert len(calls) == 1
    assert not another.work.size("plan") and another.work.size("question") == 1
    handle, queued = another.work.take("question")
    with handle:
        assert queued["plan_trial"]["reasoning"] == "first"


def test_pending_assist_cannot_replace_the_first_answer(engine, monkeypatch):
    _, specialist, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    calls = []

    def infer(select, query, *, follow_latest):
        calls.append(select())
        return calls[-1], reply("{}", "miss")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    student.solve("question", spec)
    handle, pending = specialist.work.take("blind")
    with handle:
        other = reply(dumps(task.verifier_spec["expected"]), "another answer")
        changed = blind.sample(
            task,
            pending["student"],
            "student",
            pending["initial"]["seed"],
            other,
            engine.cfg,
        )
        with pytest.raises(ValueError, match="different first draw"):
            specialist.solve("blind", dict(pending, initial=changed))
        assert len(calls) == 1


def test_completed_assist_survives_missing_question_audit(engine, monkeypatch):
    _, specialist, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    calls = []

    def infer(select, query, *, follow_latest):
        calls.append(select())
        return calls[-1], reply(
            dumps(task.verifier_spec["expected"]) if len(calls) == 4 else "{}",
            "original",
        )

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    student.work.put("question", spec)
    handle, queued = student.work.take("question")
    first = student.directory / f"attempts-{spec['gen']:09}.jsonl"
    orig = type(first).open

    def fail(path, *args, **kwargs):
        if path == first:
            raise OSError("simulated interruption")
        return orig(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(first), "open", fail)
        with pytest.raises(OSError):
            student.solve("question", queued, handle)
    assert handle.closed and student.work.size("question") == 1
    handle, pending = specialist.work.take("blind")
    specialist.solve("blind", pending, handle)
    write(live.SERVE / "latest.json", {"step": 253, "key": digest(253)})
    handle, queued = student.work.take("question")
    assert not student.solve("question", queued, handle)["first_correct"]
    assert len(calls) == 4 and not student.work.size("blind")
    row = teacher_effect.observations_since(live.QUEUE, [], spec["gen"])[0]["by_topic"][
        "estimation"
    ]
    assert row["calls"] == 4 and row["recovered"] == row["teacher_recovered"] == 1
