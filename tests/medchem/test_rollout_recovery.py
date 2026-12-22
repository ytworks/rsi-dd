"""Process interruption and concurrent replay of native training work."""

import json
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_online import system  # noqa: F401
from test_rollout_history import _events, _native, engine  # noqa: F401
from test_verified_experience import reply

from rsi.medchem import blind, live, online, rollout_history, teacher, teacher_effect
from rsi.medchem.common import digest, dumps, write
from scripts.continuous_audit import _attempts


def _worker(context, replica):
    return online.Worker(
        replica, context.cfg, context.pool, None, context.records, None
    )


@pytest.mark.parametrize("historical", [True, False])
@pytest.mark.parametrize(
    "stop",
    [
        "before",
        "published",
        "consumed",
        "audit",
        "lost",
        "full",
        "legacy",
        "legacy_done",
    ],
)
def test_frozen_question_handoff_survives_registry_switch(
    engine,  # noqa: F811
    monkeypatch,
    historical,
    stop,
):
    planner = _worker(engine, 3)
    spec = _native(seed=102, planned=True, mode="planner")
    planner.plans.append(spec)
    registry = planner.registry / "registry.json"
    past = {
        "review_bank": {
            "prediction": {"key": digest("past"), "probe_sources": 4, "gap": 0.2}
        }
    }
    write(registry, past if historical else {})
    plan = reply('{"target":0,"variant":1,"difficulty":1}', "unchanged proposal")
    calls = []

    def infer(select, query, *, follow_latest):
        assert not query[2] and set(query[0].verifier_spec) == {"draw", "style"}
        calls.append(query[0].kind)
        return select(), plan if query[0].kind == "medchem_plan" else reply(
            "{}", "student"
        )

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    op, payload, handle = planner.next_job(0)
    put = planner.work.put
    expected = []

    def interrupt(kind, question):
        assert kind == "question"
        expected.append(question)
        if stop == "full":
            return False
        if stop != "before":
            assert put(kind, question)
        if stop in ("audit", "lost", "legacy", "legacy_done"):
            return True
        raise OSError("planner stopped")

    with monkeypatch.context() as patch:
        patch.setattr(planner.work, "put", interrupt)
        if stop in ("legacy", "legacy_done"):
            patch.setattr(
                rollout_history.Journal,
                "handoff",
                lambda self, question, put: put("question", question),
            )
        if stop in ("audit", "lost", "legacy", "legacy_done"):

            def fail(*args, **kw):
                raise OSError("before plan audit")

            patch.setattr(online, "_append_attempt", fail)
        with pytest.raises(OSError):
            planner.solve(op, payload, handle)

    assert handle.closed and planner.work.size("plan") == 1
    [original] = expected
    assert (original.get("blind_specialist") == "historical") == historical
    student = _worker(engine, 0)
    if stop == "lost":
        (student.work.root / "question" / (digest(original) + ".json")).unlink()
    if stop in ("consumed", "legacy_done"):
        handle, item = student.work.take("question")
        assert item == original
        student.solve("question", item, handle)
        if stop == "legacy_done":
            # Old students durably recorded delivery but lacked this table.
            path = rollout_history._path(live.QUEUE, spec["gen"])
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("DROP TABLE questions")
    write(registry, {} if historical else past)
    restarted = _worker(engine, 3)
    restarted.solve(*restarted.next_job(0))
    assert not planner.work.size("plan")
    if stop not in ("consumed", "legacy_done"):
        assert student.work.size("question") == 1
        handle, item = student.work.take("question")
        assert item == original
        student.solve("question", item, handle)
    assert student.work.size("question") == 0
    assert student.work.size("blind") == 1
    assert calls == ["medchem_plan", "medchem"]
    draws = rollout_history.training_draws(
        live.QUEUE, spec["gen"], original["dispatch_id"]
    )
    assert [d["reply"]["reasoning"] for d in draws] == ["unchanged proposal", "student"]


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("order", ["planner", "later", "earlier", "concurrent", "tie"])
def test_two_old_routes_elect_the_original_before_any_draw(
    engine,  # noqa: F811
    monkeypatch,
    historical,
    order,
):
    planner = _worker(engine, 3)
    spec = _native(seed=102, planned=True, mode="planner")
    assert planner.work.put("plan", spec)
    bank = {
        "review_bank": {
            "prediction": {"key": digest("past"), "probe_sources": 4, "gap": 0.2}
        }
    }
    requests = []

    def infer(select, query, *, follow_latest):
        assert not query[2] and set(query[0].verifier_spec) == {"draw", "style"}
        requests.append(query[0].kind)
        if query[0].kind == "medchem_plan":
            return select(), reply(
                '{"target":0,"variant":1,"difficulty":1}', "raw plan"
            )
        return select(), reply("{}", "raw draw")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    published = []
    directory = planner.work.root / "question"

    def legacy(self, question, put):
        published.append(question)
        assert put("question", question)
        # Use the old writer's ordering, including its filename tie-break.
        stamp = (1 if order == "tie" else len(published)) * 1_000_000_000
        os.utime(directory / (digest(question) + ".json"), ns=(stamp, stamp))
        raise OSError("legacy producer stopped before audit")

    with monkeypatch.context() as patch:
        patch.setattr(rollout_history.Journal, "handoff", legacy)
        for old in (historical, not historical):
            write(planner.registry / "registry.json", bank if old else {})
            handle, pending = planner.work.take("plan")
            with pytest.raises(OSError, match="legacy producer"):
                planner.solve("plan", pending, handle)
    assert planner.work.size("question") == 2
    original = min(published, key=digest) if order == "tie" else published[0]
    student, other, helper = (_worker(engine, i) for i in range(3))
    first, a = student.work.take("question")
    second, b = other.work.take("question")
    assert a == original and a["dispatch_id"] == b["dispatch_id"]
    assert a.get("blind_specialist") != b.get("blind_specialist")
    plan, job = planner.work.take("plan")

    def run(which):
        if which == "planner":
            assert planner.solve("plan", job, plan)["planned"] == 1
        elif which == "earlier":
            assert student.solve("question", a, first)["blind_requested"] == 1
        else:
            stats = other.solve("question", b, second)
            assert stats == {"superseded_questions": 1}
            other.report("question", stats)
            assert other.done == 0

    if order == "concurrent":
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run, ("planner", "later", "earlier")))
    elif order == "planner":
        run("planner")
        assert planner.work.size("question") == 1 and Path(first.name).is_file()
        run("later")
        run("earlier")
    else:
        run("earlier" if order == "earlier" else "later")
        run("later" if order == "earlier" else "earlier")
        run("planner")
    assert not planner.work.size("question") and not planner.work.size("plan")
    assert not list(planner.work.root.rglob("*.invalid"))
    assert not list(other.directory.glob("attempts-*"))
    assert requests == ["medchem_plan", "medchem"]
    assert helper.work.size("blind") == 1
    handle, continuation = helper.work.take("blind")
    assert continuation.get("blind_specialist") == original.get("blind_specialist")
    helper.solve("blind", continuation, handle)
    draws = rollout_history.training_draws(live.QUEUE, spec["gen"], a["dispatch_id"])
    assert draws[0]["reply"]["reasoning"] == "raw plan"
    assert draws[2]["request"]["role"] == original.get("blind_specialist", "specialist")
    assert len(requests) == len(draws)


@pytest.mark.parametrize("phase", ["question", "consumer", "attempt"])
def test_directory_sync_failure_never_acknowledges_visible_work(
    engine,  # noqa: F811
    monkeypatch,
    phase,
):
    planner = _worker(engine, 3)
    spec = _native(seed=102, planned=True, mode="planner")
    planner.work.put("plan", spec)
    calls = []

    def infer(select, query, *, follow_latest):
        calls.append(query[0].kind)
        return select(), reply("{}", "original")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    folder = planner.directory if phase == "attempt" else planner.work.root / "question"
    sync = online.atomic.sync_directory
    failures = []

    def fail(path):
        if path == folder:
            failures.append(path)
            raise OSError("directory sync failed")
        return sync(path)

    with monkeypatch.context() as patch:
        patch.setattr(online.atomic, "sync_directory", fail)
        for i in range(2):
            op = "question" if phase == "consumer" and i == 1 else "plan"
            handle, pending = planner.work.take(op)
            with pytest.raises(OSError, match="directory sync failed"):
                planner.solve(op, pending, handle)
            assert planner.work.size("plan") == planner.work.size("question") == 1
    assert len(failures) == 2
    handle, pending = planner.work.take("plan")
    planner.solve("plan", pending, handle)
    assert planner.work.size("plan") == 0 and planner.work.size("question") == 1
    assert calls == ["medchem_plan"]
    (live.QUEUE.parent / "incoming").symlink_to(live.QUEUE, target_is_directory=True)
    errors = Counter()
    assert len(list(_attempts(live.QUEUE.parent, spec["gen"], errors))) == 1
    assert errors.get("duplicate_attempt", 0) == (2 if phase == "attempt" else 0)


def test_same_dispatch_across_replicas_owns_one_draw_and_one_continuation(
    engine,  # noqa: F811
    monkeypatch,
):
    first, second = _worker(engine, 0), _worker(engine, 1)
    job = dict(_native(), dispatch_id="1" * 32)
    barrier = Barrier(2)
    entered = Event()
    release = Event()
    calls = []
    first_reply = reply("{}", "original raw response")
    task = teacher.build(job, engine.records[0], "M0")

    def infer(select, query, *, follow_latest):
        assert follow_latest and query[0] == blind.view(task) and not query[2]
        calls.append(query[1])
        entered.set()
        assert release.wait(5)
        return select(), first_reply

    monkeypatch.setattr(engine.pool, "ask_one", infer)

    def solve(worker):
        barrier.wait(5)
        return worker.solve("question", job)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(solve, worker) for worker in (first, second)]
        try:
            assert entered.wait(5)
            # Unrelated tickets must not wait behind a serving model.
            other = rollout_history.Journal(
                live.QUEUE, "question", dict(job, dispatch_id="2" * 32), engine.cfg
            )
            other.draw(
                "student",
                (blind.view(task), 1, ""),
                "estimation",
                lambda: ("M0", reply("{}", "other"), {}),
            )
        finally:
            release.set()
        for future in futures:
            assert future.result(timeout=5)["blind_requested"] == 1
    assert calls == [blind.draw_seed(job["seed"], 0)]
    assert first.work.size("blind") == 1
    [stored] = rollout_history.training_draws(
        live.QUEUE, job["gen"], job["dispatch_id"]
    )
    assert stored["reply"] == first_reply
    with pytest.raises(ValueError, match="conflicting dispatched"):
        second.solve("question", dict(job, blind_specialist="historical"))
    assert calls == [blind.draw_seed(job["seed"], 0)]
    assert not list((live.QUEUE / "rollouts").glob("*.lock"))


@pytest.mark.parametrize(
    "fragment", [b'{"attempt_id":"torn', b'"' + b"a" * 19000 + b"\xe6"]
)
def test_torn_audit_preserves_committed_offsets_and_recovers_pending_teacher(
    engine,  # noqa: F811
    monkeypatch,
    fragment,
):
    _, specialist, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    calls = []

    def infer(select, query, *, follow_latest):
        assert query[0] == blind.view(task) and not query[2]
        calls.append(query[1])
        answer = dumps(task.verifier_spec["expected"]) if len(calls) % 4 == 0 else "{}"
        return select(), reply(answer, f"draw {len(calls)}")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    # First complete episode already consumed by the training ledger.
    index = {}

    def collect():
        updates = {}
        result = teacher_effect.observations_since(
            live.QUEUE,
            [],
            spec["gen"],
            ledger=SimpleNamespace(observation=index.get),
            updates=updates,
        )
        index.update(updates)
        return result

    student.solve("question", spec)
    handle, pending = specialist.work.take("blind")
    specialist.solve("blind", pending, handle)
    assert collect()[0]["by_topic"]["estimation"]["teacher_recovered"] == 1
    file = student.directory / f"attempts-{spec['gen']:09}.jsonl"
    offset = "file:" + str(file.relative_to(live.QUEUE))
    prefix = file.read_bytes()
    assert len(prefix) == index[offset]
    student.work.put("question", spec)
    handle, queued = student.work.take("question")
    original = Path.open

    def torn(path, *args, **kwargs):
        if path == file:
            with original(path, "ab") as out:
                out.write(fragment)
            raise OSError("interrupted writer")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", torn)
        with pytest.raises(OSError, match="interrupted writer"):
            student.solve("question", queued, handle)
    handle, pending = specialist.work.take("blind")
    specialist.solve("blind", pending, handle)
    assert not collect() and index[offset] == len(prefix)
    resumed = _worker(engine, student.replica)
    handle, queued = resumed.work.take("question")
    resumed.solve("question", queued, handle)
    assert not resumed.work.size("question") and not resumed.work.size("blind")
    assert len(calls) == 8
    assert file.read_bytes().startswith(prefix) and len(_events(resumed, spec)) == 2
    item = collect()[0]["by_topic"]["estimation"]
    assert item["n"] == item["recovered"] == item["teacher_recovered"] == 1
    assert item["calls"] == 4
    assert index[offset] == file.stat().st_size and not collect()


@pytest.mark.parametrize("op", ["question", "blind"])
@pytest.mark.parametrize("damage", [None, "hash", "call", "receipt", "credit"])
def test_old_fused_event_is_recovered_only_with_journal_proof(
    engine,  # noqa: F811
    monkeypatch,
    op,
    damage,
):
    _, specialist, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    truth = dumps(task.verifier_spec["expected"])
    calls = []

    def infer(select, query, *, follow_latest):
        calls.append(query[1])
        return select(), reply(truth if len(calls) % 4 == 0 else "{}", "raw")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    # Two completed episodes with identical seeds, but independent tickets.
    for _ in range(2):
        student.solve("question", spec)
        handle, pending = specialist.work.take("blind")
        assert specialist.solve("blind", pending, handle)["independent_recovered"]
    worker = student if op == "question" else specialist
    path = worker.directory / f"attempts-{spec['gen']:09}.jsonl"
    lost, other = _events(worker, spec)
    assert lost["dispatch_id"] != other["dispatch_id"]
    if damage == "hash":
        lost["first_hash"] = digest("wrong")
    if damage == "call":
        lost["calls"][0]["seed"] += 5
    if damage == "receipt":
        lost["attempt_id"] = digest("different")
    if damage == "credit":
        if op == "question":
            lost["stats"]["credit"] = 2
        else:
            lost["stats"]["independent_recovered"] = 0
    fragment = b'{"actual":"bad prefix\xe6'
    raw = fragment + (dumps(lost) + "\n" + dumps(other) + "\n").encode()
    path.write_bytes(raw)
    (live.QUEUE.parent / "incoming").symlink_to(live.QUEUE, target_is_directory=True)
    index = {}

    def collect():
        updates = {}
        result = teacher_effect.observations_since(
            live.QUEUE,
            [],
            spec["gen"],
            ledger=SimpleNamespace(observation=index.get),
            updates=updates,
        )
        index.update(updates)
        return result

    # The old observer already committed the byte offset beyond the torn line.
    with monkeypatch.context() as patch:
        patch.setattr(
            teacher_effect,
            "read_attempt",
            lambda line, *args, **kw: (json.loads(line), False),
        )
        assert collect()[0]["by_topic"]["estimation"]["n"] == 1
    index = {k: v for k, v in index.items() if not k.startswith("boundary-v1:")}
    offset = "file:" + str(path.relative_to(live.QUEUE))
    assert index[offset] == len(raw)
    imported = collect()
    errors = Counter()
    audit = list(_attempts(live.QUEUE.parent, spec["gen"], errors))
    assert not collect() and index[offset] == len(raw) and path.read_bytes() == raw
    whole = teacher_effect.observations_since(live.QUEUE, [], spec["gen"])
    total = whole[0]["by_topic"]["estimation"]
    if damage is None:
        recovered = imported[0]["by_topic"]["estimation"]
        assert recovered["n"] == recovered["teacher_recovered"] == 1
        assert total["n"] == total["teacher_recovered"] == 2
        assert len(audit) == 4 and errors == {"recovered_after_incomplete_attempt": 1}
    else:
        assert not imported and total["n"] == 1
        assert len(audit) == 3 and errors == {"incomplete_attempt": 1}


def test_concurrent_audit_repair_is_single_prefix_preserving_operation(tmp_path):
    path = tmp_path / "incoming/0/attempts-000000001.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b'{"truncated": "\xe6')
    errors = Counter()
    assert list(_attempts(tmp_path, 1, errors)) == []
    assert errors == {"incomplete_attempt": 1}

    def append(i):
        online._append_attempt(
            path,
            {"op": "question", "seed": i, "source": "s", "stats": {}, "calls": []},
            durable=True,
        )

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(append, range(48)))
    assert sorted(
        json.loads(line)["seed"] for line in path.read_bytes().splitlines()
    ) == list(range(48))
    errors.clear()
    assert len(list(_attempts(tmp_path, 1, errors))) == 48 and not errors


@pytest.mark.parametrize("historical", [True, False])
@pytest.mark.parametrize("order", ["plan", "student", "concurrent", "stale_receipt"])
@pytest.mark.parametrize(
    "phase",
    [
        "single",
        "inline",
        "queued",
        "completed",
        "before_delivery",
        "before_audit",
        "late_teacher",
    ],
)
def test_pre_receipt_student_progress_outranks_stale_planner_routes(
    engine,  # noqa: F811
    monkeypatch,
    historical,
    order,
    phase,
):
    planner, student, other, helper = (_worker(engine, i) for i in (3, 0, 1, 2))
    spec = _native(seed=102, planned=True, mode="planner")
    if phase == "single":
        spec["score"] = 0.9
    calls = []

    def infer(select, query, *, follow_latest):
        assert not query[2] and set(query[0].verifier_spec) == {"draw", "style"}
        calls.append(query[1])
        return select(), reply("{}", "original response")

    def stop(*a, **kw):
        raise OSError("legacy worker interrupted")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    bank = {
        "review_bank": {
            "prediction": {"key": digest("past"), "probe_sources": 4, "gap": 0.2}
        }
    }
    write(planner.registry / "registry.json", bank if historical else {})
    assert planner.work.put("plan", spec)
    handle, plan = planner.work.take("plan")
    with monkeypatch.context() as patch:
        patch.setattr(online, "_append_attempt", stop)
        with pytest.raises(OSError, match="legacy worker"):
            planner.solve("plan", plan, handle)
    handle, original = student.work.take("question")
    assert ("blind_specialist" in original) == historical
    unfinished = phase in ("before_delivery", "before_audit", "late_teacher")
    with monkeypatch.context() as patch:
        if unfinished:
            if phase == "before_delivery":
                patch.setattr(student.work, "put", stop)
            else:
                patch.setattr(online, "_append_attempt", stop)
            with pytest.raises(OSError, match="legacy worker"):
                student.solve("question", original, handle)
        else:
            if phase == "inline":
                patch.setattr(student.work, "put", lambda *args: False)
            student.solve("question", original, handle)
    if phase in ("completed", "late_teacher"):
        handle, task = helper.work.take("blind")
        helper.solve("blind", task, handle)
    # 41e5432 had durable draws/delivery/outcomes but no question receipts.
    # The old planner can have republished either or both routes before dying.
    path = rollout_history._path(live.QUEUE, spec["gen"])
    write(planner.registry / "registry.json", {} if historical else bank)
    alternative = dict(original)
    if historical:
        del alternative["blind_specialist"]
    else:
        alternative["blind_specialist"] = "historical"
    with closing(sqlite3.connect(path)) as db, db:
        if order == "stale_receipt":
            # Previous upgrades could elect the only remaining (wrong)
            # route, then stop before discovering the delivery conflict.
            db.execute(
                "UPDATE questions SET request=?,specialist=?",
                (digest(alternative), alternative.get("blind_specialist")),
            )
        else:
            db.execute("DROP TABLE questions")
    assert planner.work.put("question", alternative)
    assert planner.work.put("question", original)
    # The stale route sorts first, even though the old receipt proves otherwise.
    os.utime(
        planner.work.root / "question" / (digest(alternative) + ".json"), ns=(1, 1)
    )
    stale, job = other.work.take("question")
    assert job == alternative
    current, pending = student.work.take("question")
    assert pending == original
    held, plan = planner.work.take("plan")
    before = list(calls)
    if not unfinished:
        # A consumed training candidate must not reappear on the stale worker.
        for p in live.QUEUE.glob("[0-4]/ready/*.json"):
            p.unlink()

    def run(op):
        if op == "plan":
            assert planner.solve("plan", plan, held)["planned"] == 1
        elif op == "stale":
            assert other.solve("question", job, stale) == {"superseded_questions": 1}
        else:
            result = student.solve("question", pending, current)
            if unfinished:
                assert result["blind_requested"] == 1
            else:
                assert result == {"superseded_questions": 1}

    if order == "concurrent":
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run, ["plan", "stale", "current"]))
    else:
        run("plan" if order == "plan" else "stale")
        run("stale" if order == "plan" else "plan")
        run("current")
    assert calls == before
    assert not planner.work.size("question") and not planner.work.size("plan")
    assert not list(planner.work.root.rglob("*.invalid"))
    assert len(_events(student, spec)) == len(_events(planner, spec)) == 1
    assert not list(other.directory.glob("attempts-*"))
    assert not list(live.QUEUE.glob("[0-4]/ready/*.json")) or unfinished
    assert helper.work.size("blind") == int(
        phase in ("queued", "before_audit", "before_delivery")
    )
    if helper.work.size("blind"):
        handle, task = helper.work.take("blind")
        assert task.get("blind_specialist") == original.get("blind_specialist")
        helper.solve("blind", task, handle)
    windows = teacher_effect.observations_since(live.QUEUE, [], spec["gen"])
    row = windows[0]["by_topic"]["estimation"]
    assert row["n"] == 1 and row["calls"] == len(calls)


@pytest.mark.parametrize("inline", [True, False])
def test_audit_without_inline_outcome_still_completes_the_budget(
    engine,  # noqa: F811
    monkeypatch,
    inline,
):
    student = _worker(engine, 0)
    job = dict(_native(), dispatch_id="a" * 32, score=0.5 if inline else 0.9)
    calls = []

    def infer(select, query, *, follow_latest):
        calls.append(query[1])
        return select(), reply("{}", "untouched")

    def stop(*a, **kw):
        raise OSError("after audit before outcome")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    assert student.work.put("question", job)
    handle, pending = student.work.take("question")
    with monkeypatch.context() as patch:
        patch.setattr(student.work, "put", lambda *a: False)
        patch.setattr(rollout_history.Journal, "report", stop)
        with pytest.raises(OSError, match="before outcome"):
            student.solve("question", pending, handle)
    [event] = _events(student, job)
    assert event["stats"]["independent_draws"] == len(calls)
    assert rollout_history.recovery(live.QUEUE, job["gen"], job["dispatch_id"]) is None
    before = list(calls)
    handle, pending = student.work.take("question")
    stats = student.solve("question", pending, handle)
    assert stats["independent_draws"] == len(calls) and calls == before
    assert rollout_history.recovery(live.QUEUE, job["gen"], job["dispatch_id"]) == (
        0,
        0,
    )
    assert not student.work.size("question") and not student.work.size("blind")


@pytest.mark.parametrize(
    "family,kind", [("prediction", "blind"), ("rationale", "rescue")]
)
@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize(
    "resume", ["plan", "helper_first", "stale_only", "concurrent", "full", "sync"]
)
def test_lost_question_restores_exact_route_after_continuation_dispatch(
    engine,  # noqa: F811
    monkeypatch,
    family,
    kind,
    historical,
    resume,
):
    from test_online_teacher import job

    planner, student, other, helper = (_worker(engine, i) for i in (3, 0, 1, 2))
    spec = dict(
        job(family, seed=102, planned=True, mode="planner"),
        learning_v3=True,
        native_learning=True,
        exploration=3,
    )
    bank = {
        "review_bank": {family: {"key": digest("past"), "probe_sources": 4, "gap": 0.2}}
    }
    calls = []

    def infer(select, query, *, follow_latest):
        assert not query[2] and set(query[0].verifier_spec) == {"draw", "style"}
        calls.append(query[1])
        return select(), reply("{}", f"unchanged response {len(calls)}")

    def stop(*args, **kwargs):
        raise OSError("interrupted before audit")

    def solve(worker, op):
        handle, payload = worker.work.take(op)
        return worker.solve(op, payload, handle)

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    write(planner.registry / "registry.json", bank if historical else {})
    assert planner.work.put("plan", spec)
    with monkeypatch.context() as patch:
        patch.setattr(online, "_append_attempt", stop)
        with pytest.raises(OSError, match="before audit"):
            solve(planner, "plan")
        handle, original = student.work.take("question")
        assert ("blind_specialist" in original) == historical
        with pytest.raises(OSError, match="before audit"):
            student.solve("question", original, handle)
    assert helper.work.size(kind) == 1
    assert len(calls) == 2
    ticket = original["dispatch_id"]
    draws = rollout_history.training_draws(live.QUEUE, spec["gen"], ticket)
    # A prior upgrade elected an earlier, unconsumed route, deleted the
    # question already forwarded to the teacher, and quarantined the loser.
    # Only the pending plan, the exact initial draw and delivery survive.
    directory = student.work.root / "question"
    path = directory / (digest(original) + ".json")
    path.unlink()
    stale = rollout_history._routed(original, None if historical else "historical")
    write(planner.registry / "registry.json", {} if historical else bank)
    journal = rollout_history._path(live.QUEUE, spec["gen"])
    with closing(sqlite3.connect(journal)) as db, db:
        db.execute(
            "UPDATE questions SET request=?,specialist=?,queued=1 WHERE ticket=?",
            (digest(stale), stale.get("blind_specialist"), ticket),
        )

    if resume == "helper_first":
        solve(helper, kind)
    if resume == "sync":
        real_sync = online.atomic.sync_directory

        def fail(folder):
            if folder == directory:
                raise OSError("question sync")
            return real_sync(folder)

        with monkeypatch.context() as patch:
            patch.setattr(online.atomic, "sync_directory", fail)
            for _ in range(2):
                with pytest.raises(OSError, match="question sync"):
                    solve(planner, "plan")
                assert path.exists() and planner.work.size("plan") == 1
    if resume == "full":
        with monkeypatch.context() as patch:
            patch.setattr(online, "WORK_LIMIT", 0)
            with pytest.raises(BlockingIOError, match="queue full"):
                solve(planner, "plan")
            assert not path.exists() and planner.work.size("plan") == 1
    if resume in ("concurrent", "stale_only"):
        assert other.work.put("question", stale)
        if resume == "concurrent":
            held, stale_job = other.work.take("question")
            with ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(other.solve, "question", stale_job, held)
                b = pool.submit(solve, planner, "plan")
                assert a.result() == {"superseded_questions": 1}
                assert b.result()["planned"] == 1
        else:
            # Even before the planner resumes, a stale route must
            # hand over its own slot before it can be acknowledged.
            with monkeypatch.context() as patch:
                patch.setattr(online, "WORK_LIMIT", 1)
                assert solve(other, "question") == {"superseded_questions": 1}
            assert path.exists()
    if resume != "concurrent":
        assert solve(planner, "plan")["planned"] == 1
    assert not planner.work.size("plan") and student.work.size("question") == 1
    assert rollout_history.training_draws(live.QUEUE, spec["gen"], ticket)[:2] == draws
    handle, restored = student.work.take("question")
    assert restored == original
    before = list(calls)
    stats = student.solve("question", restored, handle)
    assert stats["blind_requested" if kind == "blind" else "teacher_requested"] == 1
    assert calls == before
    if resume != "helper_first":
        solve(helper, kind)
    assert not helper.work.size(kind)
    assert not student.work.size("question")
    assert len(_events(student, spec)) == len(_events(helper, spec)) == 1
    [window] = teacher_effect.observations_since(live.QUEUE, [], spec["gen"])
    [result] = window["by_topic"].values()
    assert result["n"] == 1 and result["calls"] == len(calls)
    # A late duplicate must not resurrect an already audited question.
    with closing(sqlite3.connect(journal)) as db:
        assert db.execute(
            "SELECT queued FROM questions WHERE ticket=?", (ticket,)
        ).fetchone() == (rollout_history._CONSUMED,)
    assert other.work.put("question", stale)
    assert solve(other, "question") == {"superseded_questions": 1}
    assert not student.work.size("question") and not list(directory.glob("*.invalid"))
