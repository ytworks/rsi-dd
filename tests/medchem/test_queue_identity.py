"""A queue claim must retain its inode through retries and migration."""

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_online import system  # noqa: F401

from rsi.medchem import online
from rsi.medchem.common import digest, read, write


@pytest.mark.parametrize("kind", ["question", "blind", "rescue"])
def test_slow_publication_cannot_displace_an_active_claim(tmp_path, monkeypatch, kind):
    first = online.Work(tmp_path)
    second = online.Work(tmp_path)
    payload = {"seed": 21}
    entered, release = Event(), Event()
    publish = online.atomic.write

    def pause(path, body, **kwargs):
        if body is payload:
            entered.set()
            assert release.wait(10)
        publish(path, body, **kwargs)

    monkeypatch.setattr(online.atomic, "write", pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        slow = pool.submit(first.put, kind, payload)
        try:
            assert entered.wait(10)
            assert second.put(kind, dict(payload))
            handle, job = second.take(kind)
            assert job == payload
        finally:
            release.set()
        with handle:
            assert slow.result()
            path = Path(handle.name)
            assert os.path.samestat(os.fstat(handle.fileno()), path.stat())
            assert first.take(kind) is None
            second.retire(handle)
    assert not first.size(kind)


@pytest.mark.parametrize("invalid", [False, True])
def test_stale_worker_cannot_delete_or_quarantine_a_replacement(
    system,  # noqa: F811
    invalid,
):
    planner, _, student, *_ = system.workers
    job = planner.plan()
    if invalid:
        job["revision_context"] = "retired"
    else:
        # A rejected answer is a complete, valid attempt.
        system.pool.answers = defaultdict(lambda: "{}")
    assert student.work.put("question", job)
    stale, claimed = student.work.take("question")
    path = Path(stale.name)
    write(path, claimed)
    current, _ = student.work.take("question")
    with current:
        if invalid:
            with pytest.raises(ValueError, match="retired training prompt"):
                student.solve("question", claimed, stale)
        else:
            student.solve("question", claimed, stale)
        assert stale.closed
        assert os.path.samestat(path.stat(), os.fstat(current.fileno()))
        assert not path.with_suffix(".invalid").exists()
        assert student.work.take("question") is None
        student.work.retire(current)
    assert not student.work.size("question")


@pytest.mark.parametrize("active", [False, True])
def test_migration_deduplicates_without_replacing_the_blind_inode(tmp_path, active):
    work = online.Work(tmp_path)
    job = {"blind_first": "original", "seed": 13}
    name = digest(job) + ".json"
    target = tmp_path / "blind" / name
    write(target, job)
    inode = target.stat().st_ino
    if active:
        handle, _ = work.take("blind")
    write(tmp_path / "rescue" / name, job)
    assert work.migrate_pairs() == 1
    assert work.migrate_pairs() == 0
    assert target.stat().st_ino == inode and read(target) == job
    assert not work.size("rescue")
    if not active:
        handle, _ = work.take("blind")
    with handle:
        assert work.put("rescue", job) and not work.size("rescue")
        assert work.take("blind") is None
        work.retire(handle)
    assert not work.size("blind")


def test_worker_claims_preexisting_duplicates_once_before_migrator_starts(tmp_path):
    work = online.Work(tmp_path)
    job = {"blind_first": "original"}
    name = digest(job) + ".json"
    for kind in ("rescue", "blind"):
        write(tmp_path / kind / name, job)
    assert work.take("rescue") is None
    handle, _ = work.take("blind")
    with handle:
        assert not work.size("rescue")
        assert work.take("blind") is None
        work.retire(handle)
    assert not work.size("blind")


def test_migration_preserves_source_when_destination_is_corrupt(tmp_path):
    work = online.Work(tmp_path)
    job = {"blind_first": "original"}
    path = tmp_path / "blind" / (digest(job) + ".json")
    assert work.put("rescue", job)
    path.write_bytes(b"truncated")
    assert work.migrate_pairs() == 1
    assert not work.size("rescue") and read(path) == job
    assert path.with_suffix(".invalid").read_bytes() == b"truncated"


@pytest.mark.parametrize("damaged", [b"truncated", b'{"seed":987}'])
def test_invalid_existing_job_does_not_confirm_publication(tmp_path, damaged):
    work = online.Work(tmp_path)
    job = {"seed": 123}
    path = tmp_path / "question" / (digest(job) + ".json")
    path.write_bytes(damaged)
    with pytest.raises(OSError, match="invalid pending work|checksum mismatch"):
        work.put("question", job)
    assert work.take("question") is None
    assert path.with_suffix(".invalid").read_bytes() == damaged
    assert work.put("question", job)
    handle, actual = work.take("question")
    with handle:
        assert actual == job


def test_duplicate_destination_must_be_durable_before_retiring_source(
    tmp_path, monkeypatch
):
    work = online.Work(tmp_path)
    job = {"blind_first": "original"}
    name = digest(job) + ".json"
    for kind in ("rescue", "blind"):
        write(tmp_path / kind / name, job)
    sync = online.atomic.sync_directory

    def fail(path):
        if path == tmp_path / "blind":
            raise OSError("unsynced")
        sync(path)

    with monkeypatch.context() as patch:
        patch.setattr(online.atomic, "sync_directory", fail)
        with pytest.raises(OSError, match="unsynced"):
            work.migrate_pairs()
    assert work.size("rescue") == work.size("blind") == 1
    assert online.Work(tmp_path).migrate_pairs() == 1
    assert not work.size("rescue") and work.size("blind") == 1
