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
from rsi.medchem.common import digest, dumps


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


@pytest.mark.parametrize("failure", ["evalstate", "root"])
def test_first_archive_sync_retries_all_ancestors(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    failure,
):
    job, registry, journal = role_trial(host, tmp_path, monkeypatch, "teaching")
    meta = tmp_path / "meta"
    active = meta / "active.json"
    archive = trial_archive.location(tmp_path, job["trial_id"])
    assert not archive.parent.exists()
    target = tmp_path if failure == "root" else tmp_path / failure
    sync = trial_archive.sync_directory
    seen = []

    def observe(path):
        seen.append(path)
        assert archive.exists() and active.exists() and journal.exists()
        assert host.read(registry)["teaching"] == "M0"
        if path == target and seen.count(path) == 1:
            raise OSError("unsynced directory")
        sync(path)

    monkeypatch.setattr(trial_archive, "sync_directory", observe)
    with pytest.raises(OSError, match="unsynced directory"):
        host.finish_trial(meta, host.read(active))
    assert not (meta / "cost.json").exists()
    original = archive.read_bytes()
    host.finish_trial(meta, host.read(active))
    assert seen[-3:] == [archive.parent, tmp_path / "evalstate", tmp_path]
    assert archive.read_bytes() == original
    assert host.read(registry)["teaching"] == job["key"]
    assert not journal.exists() and not active.exists()


@pytest.mark.parametrize("role", ["teaching", "curriculum"])
@pytest.mark.parametrize(
    "stage", ["archive_only", "stale_end", "changed", "changed_bytes"]
)
def test_preupgrade_zip_precedes_cost_and_owns_the_same_slice(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    role,
    stage,
):
    job, registry, journal = role_trial(host, tmp_path, monkeypatch, role)
    meta = tmp_path / "meta"
    active = meta / "active.json"
    job_result = meta / "slice-result.json"
    worker = host.read(job_result)
    # Recreate 41e5432 with a prior charged slice. The old supervisor had
    # already published the educator, then died between ZIP and cost.json.
    previous = {
        "trial_id": job["trial_id"],
        "slice_gpu_seconds": {"0" * 32: 7},
        "total_gpu_seconds": 7,
    }
    host.write(meta / "cost.json", {"spent": 13, "trial": previous})
    host.write(registry, {role: job["key"], "pins": [job["key"]]})
    receipt = host._settle_slice(meta, job, worker, previous, 6, True)
    saved = dict(worker, **receipt)
    saved["gpu_seconds"] = 12
    trial_archive.persist(tmp_path, job, saved)
    target = trial_archive.location(tmp_path, job["trial_id"])
    payload = target.read_bytes()
    monkeypatch.setattr(host, "time", SimpleNamespace(time=lambda: 12000))
    if stage == "stale_end":
        # An earlier recovery attempt wrongly froze heartbeat + 10.
        host.write(active, dict(host.read(active), ended=114))
    if stage in ("changed", "changed_bytes"):
        if stage == "changed":
            host.write(job_result, dict(worker, trials=[{"cells": 1}]))
        else:
            host.write(next((journal / "replies").glob("*.json")), {"response": "new"})
        with pytest.raises(
            ValueError, match="archived trial changed|differs from archive"
        ):
            host.finish_trial(meta, host.read(active))
        assert active.exists() and journal.exists()
        assert host.read(meta / "cost.json")["spent"] == 13
        return

    host.finish_trial(meta, host.read(active))
    assert target.read_bytes() == payload
    assert host.read(meta / "role-decision.json") == saved
    cost = host.read(meta / "cost.json")
    assert cost["spent"] == 25 and cost["trial"] == receipt
    assert not active.exists() and not journal.exists()


@pytest.mark.parametrize("action", ["start", "resume"])
@pytest.mark.parametrize("stage", ["policy", "heartbeat"])
@pytest.mark.parametrize(
    "mode", ["legacy", "legacy_empty", "legacy_partial", "full", "partial"]
)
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
    if mode.startswith("legacy"):
        path = state / "tmpabc_1234"
    if mode == "legacy_empty":
        data = b""
    elif mode.endswith("partial"):
        data = data[:7]
    path.write_bytes(data)
    cli(host, monkeypatch, tmp_path, action)
    command = host.read(state / "command.json")
    assert epochs == [command["epoch"]]
    assert not command["resume"]
    assert command["count"] == (3 if action == "resume" else None)
    assert not (state / f"{stage}.json").exists()
    assert path.read_bytes() == data


def test_legacy_stages_can_end_at_any_byte_of_the_original_write(host, tmp_path):  # noqa: F811
    path = tmp_path / "tmpabc_1234"
    settings = dict(live.settings(), max_recovery_attempts=5)
    custom = live.settings()
    custom["meta"]["fraction"] = 1e-5
    custom["metadata"] = ["復旧🧪\n", -1.25e25, 5e-324, 0.5, None, True, False]
    for body in ({"time": 1234.5}, {"time": 3.125e19}, settings, custom):
        data = (dumps(body) + "\n").encode()
        for index in range(len(data) + 1):
            path.write_bytes(data[:index])
            assert host._legacy_bootstrap_stage(path), data[:index]


@pytest.mark.parametrize("action", ["start", "resume"])
@pytest.mark.parametrize("cut", [b"1e", b"1e-", b"1e-0"])
def test_legacy_fraction_cut_preserves_the_original_m0_intent(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    action,
    cut,
):
    root = interrupted(host, tmp_path)
    state = root / "state"
    epochs = mock_launch(host, monkeypatch)
    custom = live.settings()
    custom["meta"]["fraction"] = 1e-5
    payload = dumps(custom).encode()
    partial = payload[: payload.index(b"1e-05")] + cut
    stage = state / "tmpabc_1234"
    stage.write_bytes(partial)
    cli(host, monkeypatch, tmp_path, action)
    command = host.read(state / "command.json")
    assert epochs == [command["epoch"]]
    assert not command["resume"]
    assert command["count"] == (3 if action == "resume" else None)
    assert not (state / "policy.json").exists()
    assert stage.read_bytes() == partial


@pytest.mark.parametrize(
    "token", [b"1e--", b"1ee", b"1e+-", b"1.2.", b"1e4e", b"truE", b'"\\u4Z']
)
def test_malformed_legacy_values_are_not_partial_writes(host, tmp_path, token):  # noqa: F811
    path = tmp_path / "tmpabc_1234"
    path.write_bytes(b'{"batch_size":16,"evaluation":{"n":' + token)
    assert not host._legacy_bootstrap_stage(path)
    path.write_bytes(b'{"time":' + token)
    assert not host._legacy_bootstrap_stage(path)


@pytest.mark.parametrize("case", ["unbound", "linked", "malformed", "unrelated"])
def test_legacy_stages_require_a_matching_start_and_payload(
    host,  # noqa: F811
    tmp_path,
    case,
):
    root = interrupted(host, tmp_path)
    state = root / "state"
    path = state / "tmpabc_1234"
    path.touch()
    if case == "unbound":
        (state / "command.json").unlink()
    elif case == "linked":
        (tmp_path / "other").hardlink_to(path)
    elif case == "malformed":
        path.write_bytes(b'{"time":1234,"score":1}')
    else:
        path.write_bytes(b'{"batch_size":16,"evaluation":{},"score":1}')
    with pytest.raises(ValueError, match="existing training artifacts"):
        host.validate_start(root)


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
