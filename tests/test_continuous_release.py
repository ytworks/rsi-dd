"""Exercise scoring, private publishing and retention together without a network."""

import fcntl
import hashlib
import json
import sqlite3
from unittest.mock import Mock

import pytest

from scripts import continuous_archive as archive
from scripts import continuous_cache as cache
from scripts import continuous_progress as progress
from scripts import continuous_release as release
from scripts.continuous_hub import FILES, HubError
from tests.medchem import test_continuous_cache as fixtures

run = fixtures.run
IDENTITY = "1" * 64
SUITE = "a" * 64
REV = "b" * 40


def gate(root, g, credit):
    key = fixtures.key(g * 8)
    served = (
        REV
        if not g
        else cache.read(archive.archive_path(root, g) / "binding.json")["served"]
    )
    result = {
        "role": "gate",
        "generation": g,
        "key": key,
        "suite": release.BENCHMARK,
        "suite_id": SUITE,
        "model_id": release._model_id(SUITE, key, served),
        "finished_at": 20,
        "stats": {
            "items": 192,
            "clusters": 192,
            "responses": 576,
            "credit": credit,
            "exact": 0.5,
            "blind_credit": 0.42,
        },
    }
    path = root / f"reports/continuous/gate-{g:09d}.json"
    fixtures.write(path, result)
    return path


@pytest.fixture()
def main(run, monkeypatch):
    root = run / "main"
    root.mkdir()
    for folder in ("state", "serve", "ckpt"):
        (run / folder).rename(root / folder)
    with sqlite3.connect(root / "state/ledger.db") as db:
        for table in ("run", "steps"):
            db.execute(
                f"UPDATE {table} SET body=json_set(body,'$.identity',?)", (IDENTITY,)
            )
    for n in (8, 16):
        ckpt = fixtures.folder(root, n)
        cfg = ckpt / "adapter/adapter_config.json"
        fixtures.write(cfg, {"base_model_name_or_path": release.BASE})
        train = cache.read(ckpt / "train_binding.json")
        train.pop("manifest_hash")
        train.update(model_revision=REV, train_revision=REV, peft_config=cache.sha(cfg))
        train["manifest_hash"] = hashlib.sha256(
            json.dumps(train, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        fixtures.write(ckpt / "train_binding.json", train)
        for name in ("binding.json", "serve_binding.json"):
            fixtures.write(ckpt / name, {**cache.read(ckpt / name), **train})
    assert cache.sweep(root, apply=True, archive_only=True)["archived"] == [1, 2]
    gate(root, 0, 0.6)
    monkeypatch.setattr(release, "_account", lambda: ("user", "test-auth"))
    return root


@pytest.fixture()
def uploads(monkeypatch):
    records = []

    def upload(self, directory):
        files = {
            p.relative_to(directory).as_posix()
            for p in directory.rglob("*")
            if p.is_file()
        }
        assert files == set(FILES)
        metrics = cache.read(directory / "evaluation/metrics.json")
        for name, sha in metrics["sha256"].items():
            assert archive.sha(directory / name) == sha
        assert metrics["identity"] == IDENTITY
        assert metrics["exact_count"] == 288
        assert "test-auth" not in (directory / "README.md").read_text()
        records.append(metrics["generation"])
        return "a" * 40

    monkeypatch.setattr(release.PrivateHub, "publish", upload)
    return records


def test_off_by_default_then_best_only_no_rollbacks(main, uploads):
    assert release.launch(main) is None
    assert release.sync(main)["state"] == "disabled"
    fixtures.write(
        main / "reports/continuous/gate-000000001.progress", {"completed": 575}
    )
    fixtures.write(main / "reports/forecast-v1/000000002.json", {"score": 100})
    assert release.sync(main, enable=True)["state"] == "waiting_for_score"
    assert not uploads
    gate(main, 1, 0.62111)
    assert release.sync(main)["published"]["generation"] == 1
    for credit in [0.5, 0.62111]:
        gate(main, 2, credit)
        assert release.sync(main)["state"] == "published"
        assert uploads == [1]
    gate(main, 2, 0.62112)
    assert release.sync(main)["published"]["generation"] == 2
    assert uploads == [1, 2]
    (main / "reports/continuous/gate-000000002.json").unlink()
    assert release.sync(main)["error"] == "refuse_downgrade"
    assert uploads == [1, 2]


@pytest.mark.parametrize(
    ("key", "wrong"),
    [
        ("key", "0" * 64),
        ("generation", 2),
        ("suite_id", "0" * 64),
        ("model_id", "0" * 64),
        ("role", "steer"),
        ("finished_at", 0),
        ("suite", "wrong"),
        ("responses", 575),
        ("clusters", 191),
        ("items", 191),
        ("credit", float("nan")),
        ("blind_credit", 2),
    ],
)
def test_reject_malformed_or_unbound_gate(main, uploads, key, wrong):
    path = gate(main, 1, 0.8)
    doc = cache.read(path)
    (doc if key in doc else doc["stats"])[key] = wrong
    fixtures.write(path, doc)
    assert release.sync(main, enable=True)["error"] == "local_verification"
    assert not uploads


def test_missing_old_weights_are_not_eligible(main, uploads):
    gate(main, 1, 0.88)
    gate(main, 2, 0.65)
    archive.archive_path(main, 1).rename(main / "old")
    result = release.sync(main, enable=True)
    assert result["published"]["generation"] == 2
    assert uploads == [2]


def test_transient_failures_are_retried_without_secret_or_lock_leak(
    main, uploads, monkeypatch
):
    gate(main, 1, 0.7)

    def missing():
        raise HubError("invalid_token")

    with monkeypatch.context() as patch:
        patch.setattr(release, "_account", missing)
        status = release.sync(main, enable=True)
        assert status["state"] == "waiting_for_login"
        assert "本人認証待ち" in progress._hub_lines(status, status["time"])[0]
    with monkeypatch.context() as patch:
        patch.setattr(
            release.PrivateHub, "publish", Mock(side_effect=RuntimeError("test-auth"))
        )
        assert release.sync(main)["state"] == "retry"
        assert "test-auth" not in (main / "private-hub/status.json").read_text()
    with (main / "retention.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = release.sync(main)
        assert status["state"] == "published"
        assert "登録済み G1 70.00 点" in progress._hub_lines(status, status["time"])[0]
    assert uploads == [1]
    with (main / "private-hub/sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert release.sync(main, force=True)["state"] == "busy"
    monkeypatch.setattr(release, "_account", lambda: ("someoneelse", "test-auth"))
    assert release.sync(main, force=True)["error"] == "account_mismatch"
    assert uploads == [1]


def test_release_rechecks_bytes_and_launch_has_no_inherited_secrets(
    main, uploads, monkeypatch
):
    gate(main, 1, 0.64)
    (archive.archive_path(main, 1) / "adapter/adapter_model.safetensors").write_bytes(
        b"error"
    )
    assert release.sync(main, enable=True)["state"] == "retry"
    assert uploads == []
    monkeypatch.setenv("HF_TOKEN", "secret")
    start = Mock()
    monkeypatch.setattr(release.subprocess, "Popen", start)
    release.launch(main)
    assert "secret" not in repr(start.call_args)
    assert "scripts.continuous_release" in start.call_args.args[0]
    with pytest.raises(ValueError):
        release.sync(main.parent / "control", enable=True)
