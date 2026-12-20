import hashlib
import json
import sqlite3
import struct
import sys

import pytest

from scripts import continuous_cache as cache


def write(path, body):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(body))


def checkpoint(root, step, ended=False):
    key = f"{step:064x}"
    ckpt = root / "ckpt" / key
    src = ckpt / "adapter"
    src.mkdir(parents=True)
    (ckpt / ".export.lock").touch()
    (src / cache.WEIGHTS).write_bytes(struct.pack("<Q", 2) + b"{}data")
    (src / "adapter_config.json").write_text("{}")
    copy = ckpt / "vllm" / cache.WEIGHTS
    copy.parent.mkdir()
    copy.write_bytes(b"converted")
    training = {
        "step": step,
        "key": key,
        "peft": cache.tensors_sha256(src),
        "peft_config": hashlib.sha256(b"{}").hexdigest(),
    }
    write(ckpt / "train_binding.json", training)
    write(ckpt / "serve_binding.json", dict(training, served=cache.sha(copy)))
    row = {
        "step": step,
        "key": key,
        "ended": ended,
        "metrics": {"peft": training["peft"]},
    }
    with sqlite3.connect(root / "state/ledger.db") as db:
        db.execute("CREATE TABLE IF NOT EXISTS steps(step,key,ended,body)")
        db.execute(
            "INSERT INTO steps VALUES(?,?,?,?)", (step, key, ended, json.dumps(row))
        )
    return copy


@pytest.fixture
def run(tmp_path):
    (tmp_path / "state").mkdir()
    checkpoint(tmp_path, 135)
    write(tmp_path / "serve/latest.json", {"step": 135, "key": f"{135:064x}"})
    return tmp_path


def test_only_recoverable_intermediate_exports_are_retired(run):
    copy = checkpoint(run, 1)
    original = copy.parents[1] / "adapter" / cache.WEIGHTS
    before = cache.sha(original)
    protected = [
        checkpoint(run, 2, True),
        checkpoint(run, 3),
        checkpoint(run, 4),
        checkpoint(run, 5),
        checkpoint(run, 8),
    ]
    write(run / "incoming/0/progress.json", {"key": f"{3:064x}"})
    write(run / "state/jobs/000000000004.json", {})
    (protected[3].parents[1] / "optimizer.pt").touch()
    size = copy.stat().st_size
    assert cache.sweep(run) == (0, size) and copy.exists()
    assert cache.sweep(run, apply=True) == (0, size)
    assert not copy.exists() and cache.sha(original) == before
    assert all(p.exists() for p in protected)
    assert cache.sweep(run, apply=True) == (0, 0)


@pytest.mark.parametrize("damage", ["original", "copy", "symlink", "in_use", "late"])
def test_inconsistent_or_referenced_export_is_preserved(run, damage):
    copy = checkpoint(run, 1)
    folder = copy.parents[1]
    with (folder / ".export.lock").open("rb") as lock:
        if damage == "original":
            (folder / "adapter" / cache.WEIGHTS).write_bytes(
                struct.pack("<Q", 2) + b"{}oops"
            )
        if damage == "copy":
            copy.write_bytes(b"altered")
        if damage == "symlink":
            actual = folder / "elsewhere"
            copy.rename(actual)
            copy.symlink_to(actual)
        if damage == "in_use":
            cache.fcntl.flock(lock, cache.fcntl.LOCK_EX)
        if damage == "late":
            write(run / "serve/latest.json", {"step": 1, "key": folder.name})
        assert cache.sweep(run, apply=True) == (0, 0)
        assert copy.exists()


def test_watcher_exits_on_stop_or_epoch_change(monkeypatch, run):
    copy = checkpoint(run, 1)
    monkeypatch.setattr(
        sys, "argv", ["cache", "--root", str(run), "--watch-epoch", "one", "--apply"]
    )
    write(run / "supervisor.json", {"epoch": "two"})
    cache.main()
    write(run / "supervisor.json", {"epoch": "one"})
    (run / "state/stop").touch()
    cache.main()
    assert copy.exists()
