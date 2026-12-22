"""Failure injection around educator publication and the first M0 records."""

import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from test_continuous_host import host, paired_result  # noqa: F401
from test_native_host_recovery import interrupted, mock_launch
from test_native_operations import cli

from rsi.continuous import atomic, trial_archive
from rsi.continuous.ledger import Ledger
from rsi.medchem import live
from rsi.medchem.common import digest


def role_trial(module, root, monkeypatch, role):
    module.setup(root)
    candidate = digest("candidate")
    job = {
        "key": candidate,
        "generation": 1,
        "role": role,
        "recipe": {"native_learning": True},
        "candidate_key": candidate,
        "incumbent_key": "M0",
        "trial_id": "a" * 32,
        "slice_id": "b" * 32,
    }
    meta = root / "meta"
    active = {"start": 100, "heartbeat": 104, "prior": 13}
    module.write(meta / "request.json", job)
    module.write(meta / "active.json", active)
    module.write(
        meta / "slice-result.json",
        dict(
            paired_result(job),
            gpu_seconds=4,
            trial_id=job["trial_id"],
            slice_id=job["slice_id"],
            trials=[{"cells": 1}, {"cells": 1}],
        ),
    )
    journal = root / "trials" / ("trial-" + job["trial_id"]) / "journal"
    for k in ("parent", "candidate", "incumbent"):
        module.write(journal / "replies" / (digest(k) + ".json"), {"response": k})
        module.write(journal / "scores" / (digest(k) + ".json"), {"score": 0.5})
    educators = root / "incoming/champions/educators.json"
    other = "teaching" if role == "curriculum" else "curriculum"
    module.write(educators, {role: "M0", other: "M0", "pins": ["M0"]})
    monkeypatch.setattr(module, "_available_model", lambda *a, **kw: True)
    return job, educators, journal


@pytest.mark.parametrize("role", ["teaching", "curriculum"])
@pytest.mark.parametrize(
    "failure",
    [
        "archive",
        "after_archive",
        "cost.json",
        "progress.json",
        "role-decision.json",
        "educators.json",
        "after_publish",
    ],
)
def test_role_is_last_durable_publication(host, tmp_path, monkeypatch, role, failure):  # noqa: F811
    job, registry, journal = role_trial(host, tmp_path, monkeypatch, role)
    original = registry.read_bytes()
    meta = tmp_path / "meta"
    active = meta / "active.json"
    archive_path = trial_archive.location(tmp_path, job["trial_id"])
    clock = [106]
    monkeypatch.setattr(host, "time", SimpleNamespace(time=lambda: clock[0]))
    archive = host.archive_trial
    write = host.write

    def fail_archive(*args):
        if failure == "archive":
            raise OSError("disk full")
        archive(*args)
        if failure == "after_archive":
            raise OSError("disk full")

    def fail_write(path, body):
        if path.name == failure:
            raise OSError("disk full")
        if path == registry:
            assert archive_path.exists()
            assert host.read(meta / "cost.json")["spent"] == 25
            assert host.read(meta / "role-decision.json")["winner_key"] == job["key"]
            assert active.exists()
        write(path, body)
        if failure == "after_publish" and path == registry:
            raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(host, "archive_trial", fail_archive)
        m.setattr(host, "write", fail_write)
        with pytest.raises(OSError, match="disk full"):
            host.finish_trial(meta, host.read(active))
    assert journal.is_dir() and active.exists()
    if failure != "after_publish":
        assert registry.read_bytes() == original
    if failure in ("archive", "after_archive"):
        assert not (meta / "cost.json").exists()
        assert not (meta / "role-decision.json").exists()

    # Reopening the supervisor later cannot charge downtime or score twice.
    clock[0] = 12000
    host.finish_trial(meta, host.read(active))
    assert not active.exists() and not journal.exists()
    assert host.read(meta / "cost.json")["spent"] == 25
    receipt = host.read(meta / "role-decision.json")
    with ZipFile(archive_path) as z:
        assert json.loads(z.read("manifest.json"))["decision"] == receipt
    assert receipt["winner_key"] == host.read(registry)[role] == job["key"]
    assert host.read(registry)["pins"] == sorted(["M0", job["key"]])


@pytest.mark.parametrize("missing", ["replies", "scores"])
def test_torn_role_journal_cannot_publish(host, tmp_path, monkeypatch, missing):  # noqa: F811
    job, registry, journal = role_trial(host, tmp_path, monkeypatch, "curriculum")
    (journal / missing / (digest("parent") + ".json")).unlink()
    meta = tmp_path / "meta"
    with pytest.raises(ValueError, match="incomplete educator evidence"):
        host.finish_trial(meta, host.read(meta / "active.json"))
    assert host.read(registry)[job["role"]] == "M0"
    assert (meta / "active.json").exists() and journal.exists()


@pytest.mark.parametrize("action", ["start", "resume"])
@pytest.mark.parametrize("stage", ["policy", "heartbeat"])
@pytest.mark.parametrize("mode", ["legacy", "full", "partial"])
def test_crash_before_first_record_rename(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    action,
    stage,
    mode,
):
    root = interrupted(host, tmp_path)
    state = root / "state"
    epochs = mock_launch(host, monkeypatch)
    monkeypatch.setattr(live, "STATE", state)
    monkeypatch.setattr(live, "identity", lambda cfg: "assets")
    replace = atomic.os.replace
    copies = []

    def interrupted_replace(source, target):
        if Path(target) == state / f"{stage}.json":
            path = Path(source)
            assert path.suffix == ".tmp"
            copies.append((path, path.read_bytes()))
            raise OSError("interrupted before rename")
        return replace(source, target)

    def first_pulse(*args, **kwargs):
        live.pulse(Event())

    with monkeypatch.context() as m:
        m.setattr(atomic.os, "replace", interrupted_replace)
        if stage == "heartbeat":
            m.setattr(Ledger, "begin", first_pulse)
        with pytest.raises(OSError, match="interrupted before rename"):
            live._run_lineage()
    [(path, data)] = copies
    assert not path.exists()  # routine exceptions clean up their stage
    assert (state / "ledger.db").exists() == (stage == "heartbeat")

    # A hard process loss skips finally, possibly during the write itself.
    if mode == "legacy":
        path = state / "tmpabc_1234"
    if mode == "partial":
        data = data[:7]
    path.write_bytes(data)
    cli(host, monkeypatch, tmp_path, action)
    command = host.read(state / "command.json")
    assert epochs == [command["epoch"]]
    assert not command["resume"]
    assert command["count"] == (3 if action == "resume" else None)
    assert not (state / f"{stage}.json").exists()


@pytest.mark.parametrize("source", ["foreign", "link", "old_result", "unrelated"])
def test_staging_recovery_never_accepts_foreign_state(host, tmp_path, source):  # noqa: F811
    root = interrupted(host, tmp_path)
    state = root / "state"
    path = atomic._temporary(state / "heartbeat.json")
    if source == "link":
        path.symlink_to(state / "command.json")
    elif source == "foreign":
        atomic._temporary(state / "current.json").write_bytes(b"{}")
    elif source == "old_result":
        (state / "tmpabc_1234").write_text('{"score":1}')
    else:
        (root / "reports" / path.name).write_text('{"time":1.0}')
    with pytest.raises(ValueError, match="existing training artifacts"):
        host.validate_start(root)
