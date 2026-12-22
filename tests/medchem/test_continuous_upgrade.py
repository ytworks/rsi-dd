"""Exercise the live upgrade CLI without launching any service."""

import os
import sys
from pathlib import Path

import pytest
import yaml

from rsi.continuous import holdouts
from scripts import continuous_host as host
from scripts import continuous_upgrade as upgrade


@pytest.fixture
def running_main(tmp_path, monkeypatch):
    # Model a pre-registry execution. Calling setup() here would hide the bug.
    assets = tmp_path.resolve()
    root = assets / "continuous/main"
    host.bind_native_lineage(root, resume=False)
    (root / "state/ledger.db").touch()
    host.write(root / "state/command.json", {"epoch": "old", "count": None})
    host.write(root / "state/current.json", {"epoch": "old", "step": 23})
    host.write(root / "supervisor.json", {"epoch": "old"})
    monkeypatch.setattr(os, "environ", dict(os.environ, MC_LINEAGE="stale"))
    monkeypatch.setattr(sys, "argv", ["upgrade", "--assets", str(assets)])
    monkeypatch.setattr(host, "build", lambda _: None)
    monkeypatch.setattr(host, "running", lambda: {"train", "assessment", "vllm6"})
    monkeypatch.setattr(host, "docker", lambda *_: pytest.fail("unexpected docker"))
    monkeypatch.setattr(
        host, "launch_supervisor", lambda *_: pytest.fail("unexpected handover")
    )
    return assets, root


@pytest.mark.parametrize("role", holdouts.ROLES)
@pytest.mark.parametrize("previous", ["main", "late_main", "finite"])
def test_upgrade_prepares_claims_before_recreating_assessment(
    running_main, monkeypatch, role, previous
):
    assets, root = running_main
    job = {"role": role, "generation": 2, "key": "a" * 64}
    if role == "l2_holdout":
        job["fixed"] = "b" * 64
    if previous != "finite":

        def old_claim(_assets):
            host.write(root / "evalstate" / f"{role}.json", dict(job, suite_id="prior"))

        if previous == "late_main":
            monkeypatch.setattr(host, "build", old_claim)
        else:
            old_claim(assets)
        owner = {"lineage": "main", "request": job}
    else:
        finite = {"role": role, "models": {"M0": "M0", "best": job["key"]}}
        host.write(assets / "evalstate" / f"{role}.json", finite)
        owner = {"finite": finite}
    directory = assets / "holdouts"
    assert not directory.exists()
    events = []

    def compose(*args):
        assert "--force-recreate" in args and "assessment" in args
        assert "vllm6" not in args
        assert os.environ["COMPOSE_PROJECT_NAME"] == "medchem-live-main"
        assert os.environ["MC_ROOT"] == str(root)
        assert os.environ["MC_INPUT"] == str(assets)
        assert os.environ["MC_LINEAGE"] == "main"
        config = Path(host.__file__).resolve().parents[1] / "docker/continuous.yaml"
        service = yaml.safe_load(config.read_text())["services"]["assessment"]
        assert "${MC_INPUT}/holdouts:/holdouts" in service["volumes"]
        assert service["environment"]["MC_LINEAGE"] == "${MC_LINEAGE:-}"
        assert (directory / ".ready").is_file()
        assert host.read(directory / f"{role}.json") == owner
        # Exercise the evaluator's container branch, which cannot prepare
        # or discover sibling runs itself. Remap its mount to the fixture.
        with monkeypatch.context() as m:
            m.setattr(
                holdouts, "Path", lambda p: directory if p == "/holdouts" else Path(p)
            )
            if previous != "finite":
                holdouts.acquire("/private", "/evalstate", job, continuous=True)
            else:
                with pytest.raises(ValueError, match=holdouts.CONFLICT):
                    holdouts.acquire("/private", "/evalstate", job, continuous=True)
        events.append("recreated")

    def launch(data, run, name, epoch, lease):
        command = host.read(root / "state/command.json")
        assert (data, run, name) == (assets, root, "main")
        assert not lease.closed and epoch == command["epoch"] != "old"
        assert command["resume"] and command["count"] is None
        events.append("supervisor")

    monkeypatch.setattr(host, "compose", compose)
    monkeypatch.setattr(host, "launch_supervisor", launch)
    upgrade.main()
    assert events == ["recreated", "supervisor"]
    assert host.read(directory / f"{role}.json") == owner


def test_unavailable_claims_leave_the_original_epoch_live(running_main, monkeypatch):
    assets, root = running_main
    command = root / "state/command.json"
    original = command.read_bytes()
    (assets / "holdouts").write_text("unavailable")
    monkeypatch.setattr(
        host, "compose", lambda *_: pytest.fail("must not replace the evaluator")
    )
    with pytest.raises(FileExistsError):
        upgrade.main()
    assert command.read_bytes() == original


@pytest.mark.parametrize("role", holdouts.ROLES)
@pytest.mark.parametrize("failure", ["owner", "marker", "assets"])
def test_upgrade_retries_all_directory_barriers_before_handover(
    running_main, monkeypatch, role, failure
):
    assets, root = running_main
    directory = assets / "holdouts"
    marker = directory / ".ready"
    command = root / "state/command.json"
    original = command.read_bytes()
    job = {"role": role, "generation": 2, "key": "a" * 64}
    if role == "l2_holdout":
        job["fixed"] = "b" * 64
    host.write(root / "evalstate" / f"{role}.json", job)
    claim = directory / f"{role}.json"
    visited = []
    actions = []
    sync = holdouts.sync_directory
    fail_at = assets if failure == "assets" else directory

    def synchronize(path):
        visited.append(path)
        assert command.read_bytes() == original
        if path == fail_at and (failure == "owner" or marker.exists()):
            raise OSError("registry unsynced")
        sync(path)

    monkeypatch.setattr(host, "compose", lambda *_: actions.append("recreate"))
    monkeypatch.setattr(host, "launch_supervisor", lambda *_: actions.append("launch"))
    monkeypatch.setattr(holdouts, "sync_directory", synchronize)
    for _ in range(2):
        with pytest.raises(OSError, match="registry unsynced"):
            upgrade.main()
        assert command.read_bytes() == original and not actions
        assert host.read(claim) == {"lineage": "main", "request": job}
    inode = claim.stat().st_ino
    visited.clear()
    fail_at = None
    upgrade.main()
    assert visited[-2:] == [directory, assets]
    assert marker.is_file() and claim.stat().st_ino == inode
    assert host.read(command)["epoch"] != "old"
    assert actions == ["recreate", "launch"]


@pytest.mark.parametrize("role", holdouts.ROLES)
@pytest.mark.parametrize("continuous", [False, True])
def test_mounted_evaluator_retries_a_visible_unsynced_claim(
    tmp_path, monkeypatch, role, continuous
):
    directory = holdouts.prepare(tmp_path)
    monkeypatch.setenv("MC_LINEAGE", "main")
    monkeypatch.setattr(
        holdouts, "Path", lambda p: directory if p == "/holdouts" else Path(p)
    )
    sync = holdouts.sync_directory
    seen = []

    def synchronize(path):
        seen.append(path)
        if len(seen) < 3:
            raise OSError("unsynced ownership")
        sync(path)

    monkeypatch.setattr(holdouts, "sync_directory", synchronize)
    job = {"role": role, "generation": 2, "key": "a" * 64}
    if role == "l2_holdout":
        job["fixed"] = "b" * 64
    for _ in range(2):
        with pytest.raises(OSError, match="unsynced ownership"):
            holdouts.acquire("/private", "/evalstate", job, continuous=continuous)
        with pytest.raises(ValueError, match=holdouts.CONFLICT):
            holdouts.acquire("/private", "/evalstate", job, continuous=not continuous)
    holdouts.acquire("/private", "/evalstate", job, continuous=continuous)
    assert seen == [directory] * 3
