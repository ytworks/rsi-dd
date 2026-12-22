import json
import multiprocessing as mp
import os

import pytest

from rsi.store.artifacts import ArtifactCorrupt, ArtifactNotFound, ArtifactStore, data_root
from rsi.store.registry import ConflictError, CorruptStoreError, Registry, record_id
from rsi.store.schemas import Attempt, Experience, InferenceConfig, Role, Task, Verdict

CFG = InferenceConfig(reasoning_effort=0.2, max_tokens=16)


def task(i: int, gen: int = 0, prompt: str = "p") -> Task:
    return Task(task_id=f"task-{i}", gen=gen, domain="code", kind="deduction", prompt=prompt,
                verifier_spec={"type": "pytest"}, proposer_ckpt="ck0", seed=i)


def attempt(i: int, text: str = "x") -> Attempt:
    return Attempt(attempt_id=f"att-{i}", task_id="task-0", ckpt="ck0", role=Role.student,
                   config=CFG, level=0, text=text, n_api_calls=1, out_tokens=3, wall_s=0.1,
                   gpu_s=0.1, seed=i)


def lines(path):
    return path.read_bytes().splitlines()


# ------------------------------------------------------------------ records

def test_put_get_roundtrip_and_layout(tmp_path):
    reg = Registry(tmp_path)
    t, a = task(1, gen=3), attempt(1)
    assert reg.put(t) is True  # gen taken from the record
    assert reg.put(a, gen=3) is True
    assert reg.get(Task, "task-1") == t
    assert reg.get(Attempt, "att-1") == a
    assert reg.get(Task, "missing") is None
    assert reg.has(Task, "task-1") and not reg.has(Attempt, "task-1")
    assert (tmp_path / "records" / "gen_0003" / "task.jsonl").is_file()
    assert (tmp_path / "records" / "gen_0003" / "attempt.jsonl").is_file()
    env = json.loads(lines(tmp_path / "records" / "gen_0003" / "task.jsonl")[0])
    assert env["id"] == "task-1" and env["digest"] == t.digest()
    assert Task.model_validate(env["record"]) == t


def test_gen_required_when_record_has_none(tmp_path):
    with pytest.raises(ValueError):
        Registry(tmp_path).put(attempt(1))


def test_put_is_idempotent(tmp_path):
    reg = Registry(tmp_path)
    assert reg.put(task(1)) is True
    assert reg.put(task(1)) is False
    assert Registry(tmp_path).put(task(1)) is False  # also from a fresh handle
    assert len(lines(tmp_path / "records" / "gen_0000" / "task.jsonl")) == 1


def test_different_record_under_same_id_is_a_conflict(tmp_path):
    reg = Registry(tmp_path)
    reg.put(task(1, prompt="a"))
    with pytest.raises(ConflictError):
        reg.put(task(1, prompt="b"))
    with pytest.raises(ConflictError):  # ids are global, not per generation
        reg.put(task(1, gen=5, prompt="b"))
    assert reg.get(Task, "task-1").prompt == "a"
    assert len(lines(tmp_path / "records" / "gen_0000" / "task.jsonl")) == 1
    assert not (tmp_path / "records" / "gen_0005").exists()


def test_iteration_by_generation(tmp_path):
    reg = Registry(tmp_path)
    assert reg.put_many([task(i, gen=i % 2) for i in range(6)]) == 6
    assert [t.task_id for t in reg.iter_records(Task, gen=0)] == ["task-0", "task-2", "task-4"]
    assert reg.ids(Task, gen=1) == ["task-1", "task-3", "task-5"]
    assert len(list(reg.iter_records(Task))) == 6
    assert list(reg.iter_records(Attempt)) == []


def test_record_ids():
    v = Verdict(attempt_id="att-1", passed=True, verifier_id="pytest", verifier_version="1",
                evidence_hash="e")
    e = Experience(exp_id="exp-1", task_id="task-1", student_attempt_ids=("a",),
                   teacher_attempt_id="b", teacher_cost_tokens=1)
    assert record_id(task(1)) == "task-1"
    assert record_id(attempt(1)) == "att-1"
    assert record_id(v) == "att-1:pytest:1"
    assert record_id(e) == "exp-1"
    assert record_id(CFG) == CFG.digest()


def test_two_verifiers_on_one_attempt(tmp_path):
    reg = Registry(tmp_path)
    mk = lambda vid, passed: Verdict(attempt_id="att-1", passed=passed, verifier_id=vid,  # noqa: E731
                                     verifier_version="1", evidence_hash="e")
    assert reg.put(mk("pytest", True), gen=0)
    assert reg.put(mk("static", False), gen=0)
    with pytest.raises(ConflictError):
        reg.put(mk("pytest", False), gen=0)
    assert reg.get(Verdict, "att-1:pytest:1").passed is True


# ------------------------------------------------------------------ resume markers

def test_resume_markers(tmp_path):
    reg = Registry(tmp_path)
    assert not reg.is_done(2, "STUDENT", "h1")
    reg.mark_done(2, "STUDENT", "h1", "out-1")
    reg.mark_done(2, "STUDENT", "h1", "out-1")  # idempotent
    assert reg.is_done(2, "STUDENT", "h1")
    assert not reg.is_done(2, "STUDENT", "h2")
    assert not reg.is_done(2, "TEACH", "h1")
    assert not reg.is_done(3, "STUDENT", "h1")
    assert reg.done_ref(2, "STUDENT", "h1") == "out-1"
    with pytest.raises(ConflictError):
        reg.mark_done(2, "STUDENT", "h1", "out-2")
    reg.mark_done(2, "TEACH", "h9", "out-3")
    reg.close()

    again = Registry(tmp_path)  # a restarted process sees the markers
    assert again.is_done(2, "STUDENT", "h1")
    assert [s[0] for s in again.done_states(2)] == ["STUDENT", "TEACH"]
    assert len(lines(tmp_path / "state" / "gen_0002" / "done.jsonl")) == 2


# ------------------------------------------------------------------ crash recovery

def test_partial_last_line_is_dropped_and_writes_continue(tmp_path):
    reg = Registry(tmp_path)
    reg.put(task(1))
    reg.put(task(2))
    reg.close()
    path = tmp_path / "records" / "gen_0000" / "task.jsonl"
    whole = path.read_bytes()
    with open(path, "ab") as f:  # a writer died mid-line
        f.write(b'{"id":"task-3","kind":"task","gen":0,"dig')

    reg = Registry(tmp_path)
    assert path.read_bytes() == whole
    assert reg.get(Task, "task-3") is None
    assert reg.put(task(3)) is True
    assert reg.put(task(1)) is False
    assert [t.task_id for t in reg.iter_records(Task)] == ["task-1", "task-2", "task-3"]
    assert all(json.loads(x) for x in lines(path))


def test_partial_line_seen_by_a_live_handle(tmp_path):
    reg = Registry(tmp_path)
    reg.put(task(1))
    path = tmp_path / "records" / "gen_0000" / "task.jsonl"
    with open(path, "ab") as f:
        f.write(b'{"id":"task-9"')
    assert reg.put(task(2)) is True  # no reopen needed
    assert [json.loads(x)["id"] for x in lines(path)] == ["task-1", "task-2"]
    assert reg.get(Task, "task-2") == task(2)


def test_line_written_but_not_indexed_is_recovered(tmp_path):
    """Crash after the JSONL fsync and before the index commit."""
    reg = Registry(tmp_path)
    reg.put(task(1))
    reg._append(reg._records_path("task", 0), {
        "id": "task-2", "kind": "task", "gen": 0, "digest": task(2).digest(),
        "record": task(2).model_dump(mode="json"),
    })
    assert reg.get(Task, "task-2") is None  # index has not seen it yet
    assert reg.put(task(2)) is False  # the next write notices it instead of duplicating
    assert reg.get(Task, "task-2") == task(2)
    reg.close()
    assert Registry(tmp_path).get(Task, "task-2") == task(2)
    assert len(lines(tmp_path / "records" / "gen_0000" / "task.jsonl")) == 2


def test_index_is_rebuilt_from_jsonl(tmp_path):
    reg = Registry(tmp_path)
    reg.put_many([task(i) for i in range(5)])
    reg.put(attempt(1), gen=1)
    reg.mark_done(0, "PROPOSE", "h", "ref")
    reg.close()
    for p in tmp_path.glob("index.sqlite*"):
        p.unlink()

    reg = Registry(tmp_path)
    assert len(list(reg.iter_records(Task))) == 5
    assert reg.get(Attempt, "att-1") == attempt(1)
    assert reg.is_done(0, "PROPOSE", "h")
    assert reg.put(task(0)) is False
    with pytest.raises(ConflictError):
        reg.put(task(0, prompt="changed"))


def test_garbage_complete_line_is_reported(tmp_path):
    reg = Registry(tmp_path)
    reg.put(task(1))
    reg.close()
    with open(tmp_path / "records" / "gen_0000" / "task.jsonl", "ab") as f:
        f.write(b"not json\n")
    with pytest.raises(CorruptStoreError):
        Registry(tmp_path)


# ------------------------------------------------------------------ concurrent writers

def _writer(root, worker, n, q):
    reg = Registry(root)
    new = 0
    for i in range(n):
        new += reg.put(task(i))  # every worker writes the same ids
        new += reg.put(attempt(worker * 1000 + i), gen=0)  # and its own
        reg.mark_done(0, "STUDENT", f"h{i}", f"out{i}")
    reg.close()
    q.put(new)


def test_concurrent_writer_processes(tmp_path):
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    n_workers, n = 4, 25
    procs = [ctx.Process(target=_writer, args=(tmp_path, w, n, q)) for w in range(n_workers)]
    for p in procs:
        p.start()
    news = [q.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert sum(news) == n + n_workers * n  # each shared id was written exactly once

    reg = Registry(tmp_path)
    assert sorted(reg.ids(Task)) == sorted(f"task-{i}" for i in range(n))
    assert len(reg.ids(Attempt)) == n_workers * n
    task_lines = lines(tmp_path / "records" / "gen_0000" / "task.jsonl")
    assert len(task_lines) == n
    assert len({json.loads(x)["id"] for x in task_lines}) == n
    assert len(lines(tmp_path / "state" / "gen_0000" / "done.jsonl")) == n
    for a in reg.iter_records(Attempt):
        assert a.task_id == "task-0"


# ------------------------------------------------------------------ root / artifacts

def test_data_root_resolution(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path / "env"))
    assert data_root() == tmp_path / "env"
    assert data_root(tmp_path / "explicit") == tmp_path / "explicit"
    assert Registry().root == tmp_path / "env"
    monkeypatch.delenv("RSI_DATA_ROOT")
    assert str(data_root()) == "data"


def test_artifact_store(tmp_path):
    import hashlib

    store = ArtifactStore(tmp_path)
    data = os.urandom(3000)
    sha = store.put_bytes(data)
    assert sha == hashlib.sha256(data).hexdigest()
    assert store.put_bytes(data) == sha
    assert store.exists(sha)
    assert store.get_bytes(sha) == data
    assert store.get_path(sha) == tmp_path / "artifacts" / "sha256" / sha[:2] / sha

    src = tmp_path / "adapter.bin"
    src.write_bytes(b"weights" * 1000)
    fsha = store.put_file(src)
    assert fsha == hashlib.sha256(src.read_bytes()).hexdigest()
    assert store.put_file(src) == fsha
    assert src.exists()
    assert store.get_path(fsha).read_bytes() == src.read_bytes()

    missing = "0" * 64
    assert not store.exists(missing)
    with pytest.raises(ArtifactNotFound):
        store.get_bytes(missing)
    with pytest.raises(ValueError):
        store.path("../../etc/passwd")
    assert not [p for p in (tmp_path / "artifacts").rglob(".tmp-*")]

    p = store.get_path(sha)
    os.chmod(p, 0o644)
    p.write_bytes(b"tampered")
    with pytest.raises(ArtifactCorrupt):
        store.get_bytes(sha)
