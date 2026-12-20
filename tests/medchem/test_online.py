"""Multiple live roles share the filesystem, never development answers."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import live, online, stream
from rsi.medchem import teacher as teaching
from rsi.medchem.common import config, digest, dumps, read, write


class Pool:
    def __init__(self):
        self.calls = []
        self.answers = {}
        self.last = None

    def ask_one(self, selector, query, *, follow_latest):
        key = selector()
        task, _, _ = query
        self.last = key
        self.calls.append((key, task.kind, follow_latest))
        if task.kind == "medchem_plan":
            answer = '{"difficulty":1,"target":0,"variant":1}'
        else:
            answer = self.answers[task.task_id]
        return key, {"answer": answer, "tokens": 31}

    def snapshot(self):
        return {"active": {}, "last_key": self.last}


@pytest.fixture
def system(tmp_path, monkeypatch):
    for key in ("QUEUE", "META", "STATE", "SERVE", "STEER", "CKPT"):
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setattr(live, key, path)
    records = [
        {
            "group": f"train-{i}",
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [
                {"smiles": "C" * n + "c1ccccc1", "value": n} for n in range(1, 7)
            ],
        }
        for i in range(64)
    ]
    cfg = config()
    write(
        live.STATE / "current.json",
        {"completed": 5, "recipe": asdict(live.Recipe()), "history": []},
    )
    write(live.SERVE / "latest.json", {"step": 252, "key": digest(252)})
    write(
        live.QUEUE / "champions/registry.json",
        {"general": digest(211), "specialists": {"structure": digest(185)}},
    )
    write(
        live.QUEUE / "champions/educators.json",
        {"teaching": digest(160), "curriculum": digest(198)},
    )
    pool = Pool()
    workers = [online.Worker(i, cfg, pool, None, records, None) for i in range(5)]
    return SimpleNamespace(workers=workers, pool=pool, records=records, cfg=cfg)


def test_producer_consumer_continues_after_one_outstanding_task(system):
    planner, teacher, s1, s2, dev = system.workers
    assert teacher.who("teaching", "ranking") == digest(160)
    assert teacher.who("specialist", "structure") == digest(185)
    assert teacher.who("review", "ranking") == digest(211)
    for _ in range(16):
        job = planner.next_job(0)
        planner.report(job[0], planner.solve(*job))
    planner.flush(True)
    assert len(planner.pool.calls) == 4
    assert {key for key, _, _ in planner.pool.calls} == {digest(198)}
    assert not (planner.directory / "last.json").exists()
    # The masked prediction request carries no answer, even in the simulated
    # provider. Build the fixture responses separately from the train source.
    hidden = 0
    for path in (planner.work.root / "question").glob("*.json"):
        spec = read(path)
        task = teaching.build(spec, planner.data[spec["source"]], "M0")
        planner.pool.answers[task.task_id] = dumps(task.verifier_spec["expected"])
        hidden += stream._hidden(task)
    delayed = s2.next_job(0)
    for i in range(15):
        worker = (s1, s2, dev)[i % 3]
        write(live.SERVE / "latest.json", {"step": 253 + i, "key": digest(253 + i)})
        job = worker.next_job(0)
        assert job[1]["source"] != delayed[1]["source"]
        worker.report(job[0], worker.solve(*job))
        assert worker.pool.calls[-1] == (digest(253 + i), "medchem", True)
        worker.flush(True)
    assert s1.next_job(0) is None
    delayed[-1].close()  # process interruption before the claim was finalized
    recovered = s1.next_job(0)
    assert recovered[1] == delayed[1]
    s1.report("question", s1.solve(*recovered))
    assert planner.work.size("question") == 0
    assert teacher.work.size("rescue") == hidden > 0
    for _ in range(hidden):
        op, job, handle = teacher.next_job(0)
        teacher.report(op, teacher.solve(op, job, handle))
    assert teacher.totals["blind_passed"] == hidden
    rows = list(live.ingest(SimpleNamespace(used=lambda _: False)))
    assert len(rows) == 16 and len({r["source_id"] for r in rows}) == 16
    for r in rows:
        assert stream._restore(s1.data[r["source_id"]], r).answer == r["answer"]
    samples, _, used = stream.TrainStream(system.cfg, system.records).reserve_batch(
        6, 1, {"offset": 1}, rows, live.Recipe()
    )
    assert len(used) == 4 and len(samples) == 16


def test_nested_pins_and_missing_snapshot(tmp_path):
    lock = tmp_path / "retention.lock"
    lock.touch()
    key = digest(42)
    write(tmp_path / "ckpt" / key / "binding.json", {})
    claims = online.Claims(tmp_path / "incoming/champions", 2, tmp_path / "ckpt", lock)
    with claims({key, "M0"}):
        with claims({key}):
            assert read(claims.file)["pins"] == [key]
        assert read(claims.file)["pins"] == [key]
        with pytest.raises(FileNotFoundError), claims({digest(1)}):
            pytest.fail("lost key admitted")
        assert read(claims.file)["pins"] == [key]
    assert read(claims.file)["pins"] == []


@pytest.mark.parametrize("family", ["prediction", "structure"])
def test_regressed_family_serves_history_once_without_replacing_the_student(
    system, family
):
    planner, teacher, student, *_ = system.workers
    history = digest("retained")
    write(
        planner.registry / "registry.json",
        {
            "review_bank": {family: {"key": history, "gap": 0.1}},
        },
    )
    spec = next(
        job
        for job in (planner.plan() for _ in range(8))
        if job["slot"]["family"] == family
    )
    task = teaching.build(spec, planner.data[spec["source"]], "M0")
    planner.pool.answers[task.task_id] = dumps(task.verifier_spec["expected"])
    planner.solve("plan", spec)
    assert teacher.work.size("historical") == int(family == "structure")
    student.solve(*student.next_job(0))
    teacher.solve(*teacher.next_job(0))
    assert planner.pool.calls == [
        (digest(252), "medchem", True),
        (history, "medchem", False),
    ]
    assert teacher.next_job(0) is None
    rows = [read(p) for p in teacher.ready.glob("*.json")]
    assert len(rows) == 1 and rows[0]["recipe"]["role"] == "historical"
    restored = stream._restore(teacher.data[spec["source"]], rows[0])
    assert restored.task.proposer_ckpt == history


def test_held_out_source_cannot_enter_worker(system):
    worker = system.workers[2]
    worker.work.put("question", {"source": "dev", "seed": 1})
    op, job, handle = worker.next_job(0)
    with pytest.raises(KeyError):
        worker.solve(op, job, handle)
    assert worker.work.size("question") == 0
    assert not list(worker.ready.glob("*.json"))
    assert not worker.pool.calls


def test_skip_when_backlogged_but_selector_can_still_run(system, monkeypatch):
    worker = system.workers[4]
    worker.limit = 0
    assert worker.next_job(0) is None
    monkeypatch.setattr(online.champion, "run_once", lambda *args: True)
    ran, totals = worker.select()
    assert ran and not totals
    worker.report("select", (ran, totals))
    assert worker.done == 0
    assert not list(worker.ready.iterdir())


@pytest.mark.parametrize(
    ("status", "remaining"), [(400, 0), (413, 0), (422, 0), (429, 1)]
)
def test_bad_query_quarantined_transient_failure_retried(
    system, monkeypatch, status, remaining
):
    def reject(*args, **kwargs):
        raise online.RequestRejected(status, "fixture", "test")

    planner, _, student, *_ = system.workers
    monkeypatch.setattr(student.pool, "ask_one", reject)
    student.work.put("question", planner.plan())
    with pytest.raises(online.RequestRejected):
        student.solve(*student.next_job(0))
    assert student.work.size("question") == remaining
