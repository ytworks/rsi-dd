"""Exercise the live upgrade CLI without launching any service."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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


@pytest.mark.parametrize("phase", ["normal", "drain", "active"])
@pytest.mark.parametrize(
    "outcome",
    ["ok", "restarting", "new_worker", "stop", "error", "unsynced", "superseded"],
)
def test_writer_shutdown_precedes_epoch_proof_and_trainer(
    running_main, monkeypatch, phase, outcome
):
    assets, root = running_main
    command = root / "state/command.json"
    old = dict(host.read(command), legacy_writer_epoch="old")
    host.write(command, old)
    write = host.write

    def publish(path, value):
        write(path, value)
        if (
            outcome == "unsynced"
            and path == command
            and value.get("legacy_writer_epoch") not in (None, "old")
        ):
            raise OSError("unsynced writer handoff")

    monkeypatch.setattr(host, "write", publish)
    if phase != "normal":
        host.write(root / f"meta/{phase}.json", {"generation": 4})
    events = []
    writers = {f"generate{i}" for i in range(5)}
    # generate1 is absent from ps --status running. It could be restarting.
    live = {"train", "shadow", "vllm2", "generate0", "generate3", "generate4"}
    monkeypatch.setattr(host, "running", lambda: live.copy())

    def compose(action, *args, **kwargs):
        current = host.read(command)
        assert current["epoch"] != "old"
        assert "shadow" not in args and "vllm2" not in args
        if action == "up":
            events.append(action)
            assert current["legacy_writer_epoch"] == current["epoch"]
            assert "train" in args and "generate0" in args
            assert ("generate3" in args) == (phase == "normal")
            return
        assert "legacy_writer_epoch" not in current
        if "train" in args:
            assert not writers.intersection(args)
            if action == "stop":
                events.append("retire-train")
                live.remove("train")
                return
            assert action == "ps" and "--all" in args and kwargs["capture"]
            return SimpleNamespace(stdout="trainer\n")
        assert "train" not in live
        events.append(action)
        assert writers <= set(args) and "train" not in args
        if action == "stop":
            if outcome == "error":
                raise OSError("failed to stop")
            if outcome == "stop":
                host.write(root / "state/stop", {})
            if outcome == "superseded":
                host.write(command, {"epoch": "other"})
            live.difference_update(writers)
            return
        assert action == "ps" and "--all" in args and kwargs["capture"]
        if outcome == "new_worker" and events.count("ps") > 1:
            return SimpleNamespace(stdout="first\nsecond\nthird\n")
        return SimpleNamespace(stdout="first\nsecond\n")

    def inspect(*args, **kwargs):
        if args[-1] == "trainer":
            assert "train" not in live
            return SimpleNamespace(stdout="exited\n")
        assert args[0] == "inspect" and args[-2:] == ("first", "second")
        events.append("inspect")
        status = "restarting" if outcome == "restarting" else "exited"
        return SimpleNamespace(stdout=f"exited\n{status}\n")

    def launch(data, run, name, epoch, lock):
        assert not lock.closed
        assert epoch == host.read(command)["epoch"]
        events.append("supervisor")

    monkeypatch.setattr(host, "compose", compose)
    monkeypatch.setattr(host, "docker", inspect)
    monkeypatch.setattr(host, "launch_supervisor", launch)
    if outcome not in ("stop", "ok"):
        with pytest.raises(
            (RuntimeError, OSError),
            match="not stopped|failed to stop|unsynced|superseded",
        ):
            upgrade.handover(assets)
    else:
        upgrade.handover(assets)
    if outcome == "ok":
        assert events == [
            "retire-train",
            "ps",
            "stop",
            "inspect",
            "ps",
            "up",
            "supervisor",
        ]
    elif outcome == "superseded":
        assert "up" not in events and "supervisor" not in events
        assert host.read(command) == {"epoch": "other"}
    else:
        assert "up" not in events and events[-1] == "supervisor"
        assert host.read(command) == old


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("interrupt", [False, True])
def test_failed_recreation_recovers_without_restarting_a_new_trainer(
    running_main, monkeypatch, partial, interrupt
):
    assets, root = running_main
    command = root / "state/command.json"
    current = root / "state/current.json"
    host.write(command, dict(host.read(command), native_learning=True))
    helpers = set(host._WRITERS)
    keep = {"assessment", "dispatcher", *(f"vllm{i}" for i in range(7))}
    live = {"train", *helpers, *keep}
    stopped, starts, supervisors = [], [], []

    def compose(action, *args, **kwargs):
        if action == "ps":
            return SimpleNamespace(stdout="trainer" if "train" in args else "producer")
        targets = live.union(helpers, {"train"}).intersection(args)
        if action == "stop":
            stopped.append(targets)
            live.difference_update(targets)
            return
        assert action == "up" and "--force-recreate" in args
        assert live == keep and stopped == [{"train"}, helpers]
        if partial:
            # Compose started some new containers but the trainer has not
            # acknowledged the new epoch yet. It must be left alone.
            live.update(("train", "generate0"))
        if interrupt:
            raise KeyboardInterrupt
        raise subprocess.CalledProcessError(1, ["mock-compose"])

    def inspect(*args, **kwargs):
        assert args[0] == "inspect"
        assert args[-1] == ("trainer" if len(stopped) == 1 else "producer")
        return SimpleNamespace(stdout="exited")

    def start(*names, **kwargs):
        starts.append(set(names))
        assert not live.intersection(names)
        live.update(names)

    monkeypatch.setattr(host, "compose", compose)
    monkeypatch.setattr(host, "docker", inspect)
    monkeypatch.setattr(host, "running", live.copy)
    monkeypatch.setattr(host, "available", lambda: {7: 96000})
    monkeypatch.setattr(host, "up", start)
    monkeypatch.setattr(
        host, "launch_supervisor", lambda *args: supervisors.append(args[3])
    )
    with pytest.raises(
        KeyboardInterrupt if interrupt else subprocess.CalledProcessError
    ):
        upgrade.handover(assets)
    confirmed = host.read(command)
    epoch = confirmed["epoch"]
    assert epoch == confirmed["legacy_writer_epoch"] != "old"
    assert supervisors == [epoch]
    assert host.read(current)["epoch"] == "old"
    for _ in range(2):
        host.required(root, host.running(), False)
    assert starts == ([] if partial else [{"train"}])
    host.write(current, dict(host.read(current), epoch=epoch))
    host.required(root, host.running(), False)
    assert starts[-1] == (helpers - {"generate0"} if partial else helpers)
    assert live == {"train", *helpers, *keep}


@pytest.mark.parametrize("outcome", ["stop", "interrupted", "trainer_busy"])
def test_incomplete_fence_never_authorizes_new_epoch(
    running_main, monkeypatch, outcome
):
    assets, root = running_main
    command = root / "state/command.json"
    old = dict(host.read(command), native_learning=True)
    host.write(command, old)
    live = {"train", "assessment", "dispatcher", *host._WRITERS}
    launches = []

    def compose(action, *args, **kwargs):
        assert "legacy_writer_epoch" not in host.read(command)
        if action == "ps":
            return SimpleNamespace(stdout="trainer" if "train" in args else "producer")
        assert action == "stop"
        if "train" in args:
            if outcome != "trainer_busy":
                live.remove("train")
            if outcome == "stop":
                host.write(root / "state/stop", {})
        else:
            assert outcome == "interrupted"
            live.remove("generate0")
            raise KeyboardInterrupt

    monkeypatch.setattr(host, "compose", compose)
    monkeypatch.setattr(host, "running", live.copy)
    monkeypatch.setattr(host, "available", lambda: {7: 96000})
    monkeypatch.setattr(host, "up", lambda *args: live.update(args))
    monkeypatch.setattr(
        host,
        "docker",
        lambda *a, **kw: SimpleNamespace(
            stdout="running" if "train" in live else "exited"
        ),
    )
    monkeypatch.setattr(
        host, "launch_supervisor", lambda *args: launches.append(args[3])
    )
    if outcome == "stop":
        upgrade.handover(assets)
        assert (root / "state/stop").exists() and "train" not in live
    else:
        with pytest.raises(
            KeyboardInterrupt if outcome == "interrupted" else RuntimeError
        ):
            upgrade.handover(assets)
        live.update(f"vllm{i}" for i in range(7))
        host.required(root, host.running(), False)
        assert {"train", *host._WRITERS} <= live
    assert launches == ["old"] and host.read(command) == old


@pytest.mark.parametrize("role", holdouts.ROLES)
@pytest.mark.parametrize("previous", ["main", "late_main", "finite"])
def test_upgrade_prepares_claims_before_recreating_assessment(
    running_main, monkeypatch, role, previous
):
    assets, root = running_main
    monkeypatch.setattr(host, "writer_containers", lambda *_: [])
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
    monkeypatch.setattr(host, "writer_containers", lambda *_: [])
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
