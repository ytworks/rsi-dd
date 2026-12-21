"""Archive invariants using the host retention worker's actual on-disk layout."""

import fcntl
import json
import shutil
import sqlite3
import struct
import sys

import pytest

from scripts import continuous_archive as archive
from scripts import continuous_cache as cache
from tests.medchem import test_continuous_cache as fixtures

run = fixtures.run


def boundary(root, gen=1):
    with sqlite3.connect(root / "state/ledger.db") as db:
        query = "SELECT body FROM steps WHERE generation=? AND ended=1"
        return json.loads(db.execute(query, (gen,)).fetchone()[0])


def score(root):
    for role in ("gate", "steer"):
        fixtures.report(root, role)


def test_archives_latest_and_history_before_scoring_and_keeps_every_adapter(run):
    cache.sweep(run)
    assert not (run / "archive-lora").exists()
    saved = cache.sweep(run, apply=True)
    assert saved["archived"] == [1, 2]
    assert saved["archive_count"] == 2 and saved["archive_latest"] == 2
    assert saved["archive_bytes"] > 0 and not saved["archive_pending"]
    history = cache.read(run / "retention.json")["history"]
    assert history[-1]["archive_bytes"] == saved["archive_bytes"]
    root = archive.archive_path(run, 1)
    assert root == run / "archive-lora/G000000001"
    assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == {
        *archive.FILES,
        "manifest.json",
    }
    manifest = archive.verify_archive(run, boundary(run))
    assert manifest["step"] == 8 and manifest["key"] == fixtures.key(8)
    for name in archive.FILES:
        assert manifest["sha256"][name] == cache.sha(fixtures.folder(run, 8) / name)
    score(run)
    again = cache.sweep(run, apply=True)
    assert again["steps"] == [8] and again["archived"] == []
    assert not fixtures.folder(run, 8).exists()
    assert archive.verify_archive(run, boundary(run)) == manifest
    assert archive.verify_archive(run, boundary(run, 2))["generation"] == 2
    assert cache.sweep(run, apply=True)["archive_count"] == 2
    for change in ({"identity": "other"}, {"key": fixtures.key(7)}, {"ended": False}):
        with pytest.raises(ValueError):
            archive.verify_archive(run, {**boundary(run), **change})


@pytest.mark.parametrize("name", [*archive.FILES, "manifest.json"])
def test_damaged_archive_never_releases_the_source(run, name):
    cache.sweep(run, apply=True)
    score(run)
    path = archive.archive_path(run, 1) / name
    path.write_bytes(b"broken")
    with pytest.raises((ValueError, struct.error)):
        archive.verify_archive(run, boundary(run))
    assert cache.sweep(run, apply=True)["errors"] == 1
    assert fixtures.folder(run, 8).exists() and path.read_bytes() == b"broken"


def test_failed_copy_retries_without_partial_archive_or_blocking_other_work(
    run, monkeypatch
):
    score(run)
    copy = archive.shutil.copyfile

    def fail(src, dst):
        if src == fixtures.folder(run, 8) / "vllm" / archive.WEIGHTS:
            raise OSError("disk full")
        return copy(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(archive.shutil, "copyfile", fail)
        result = cache.sweep(run, apply=True)
    assert result["archive_pending"] == [1] and result["archive_errors"] == 1
    assert result["steps"] == [1] and result["archived"] == [2]
    assert fixtures.folder(run, 8).is_dir()
    assert list((run / "archive-lora").iterdir()) == [archive.archive_path(run, 2)]
    retry = cache.sweep(run, apply=True)
    assert retry["steps"] == [8] and retry["archived"] == [1]
    assert archive.verify_archive(run, boundary(run))["step"] == 8


def test_export_lease_and_linked_file_keep_boundary_pinned(run):
    score(run)
    ckpt = fixtures.folder(run, 8)
    with (ckpt / ".export.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        waiting = cache.sweep(run, apply=True)
        assert waiting["archive_pending"] == [1] and waiting["archive_errors"] == 0
    config = ckpt / "adapter" / archive.CONFIG
    config.rename(run / "elsewhere")
    config.symlink_to(run / "elsewhere")
    result = cache.sweep(run, apply=True)
    assert result["archive_errors"] == 1
    assert ckpt.is_dir() and not archive.archive_path(run, 1).exists()


def test_cli_imports_rescued_files_without_reclaiming_or_inventing_history(
    run, monkeypatch
):
    ckpt = fixtures.folder(run, 8)
    rescue = run / "protected-lora/G1"
    rescue.mkdir(parents=True)
    for name in archive.FILES:
        (rescue / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ckpt / name, rescue / name)
    shutil.rmtree(ckpt)
    monkeypatch.setattr(
        sys, "argv", ["cache", "--root", str(run), "--archive-only", "--apply"]
    )
    cache.main()
    assert archive.verify_archive(run, boundary(run))["generation"] == 1
    assert fixtures.folder(run, 1).is_dir() and not (run / "retention.json").exists()
    assert archive.archive_path(run, 2).exists() and rescue.exists()


def test_prior_cleanup_is_not_an_error_and_shutdown_before_export_is_covered(run):
    shutil.rmtree(fixtures.folder(run, 8))
    newest = fixtures.folder(run, 16)
    (newest / "serve_binding.json").unlink()
    (newest / "binding.json").unlink()
    (newest / ".export.lock").unlink()
    shutil.rmtree(newest / "vllm")
    result = cache.sweep(run, apply=True, archive_only=True)
    assert result["archived"] == [2] and result["archive_errors"] == 0
    assert not (newest / "vllm").exists()
    assert not archive.archive_path(run, 1).exists()
    assert archive.verify_archive(run, boundary(run, 2))["step"] == 16


def test_early_archive_must_match_subsequent_production_binding(run):
    ckpt = fixtures.folder(run, 8)
    export = run / "original"
    export.mkdir()
    for name in ("binding.json", "serve_binding.json", "vllm"):
        (ckpt / name).rename(export / name)
    cache.sweep(run, apply=True, archive_only=True)
    first = archive.verify_archive(run, boundary(run))
    for name in ("binding.json", "serve_binding.json", "vllm"):
        (export / name).rename(ckpt / name)
    score(run)
    with pytest.raises(ValueError, match="production export"):
        archive.verify_archive(run, boundary(run))
    assert cache.sweep(run, apply=True)["archive_pending"] == [1]
    assert ckpt.is_dir()
    # The real converter rebuilt exactly the staged weights.
    archive.convert(ckpt / "adapter", ckpt / "vllm")
    for name in ("binding.json", "serve_binding.json"):
        shutil.copyfile(archive.archive_path(run, 1) / "binding.json", ckpt / name)
    assert cache.sweep(run, apply=True)["steps"] == [8]
    assert archive.verify_archive(run, boundary(run)) == first
