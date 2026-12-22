"""CLI regression tests with no service process or GPU."""

import sys
from types import SimpleNamespace

import pytest
from test_continuous_host import host, snapshot  # noqa: F401


def cli(module, monkeypatch, assets, action, *args, name="native-v4"):
    monkeypatch.setattr(
        sys, "argv", ["host", action, "--name", name, "--root", str(assets), *args]
    )
    module.main()


def lineage(module, root, *, fixed=False, identity="same-assets"):
    module.bind_native_lineage(root, resume=False)
    module.setup(root)
    (root / "state/ledger.db").touch()
    module.write(
        root / "state/current.json",
        {
            "fixed": fixed,
            "identity": identity,
            "recipe": {"native_learning": True},
        },
    )
    snapshot(module, root, 2, key=("d" if fixed else "e") * 64)


@pytest.mark.parametrize("action,role", [("final", "sealed"), ("l2", "l2_holdout")])
def test_fresh_name_can_submit_one_protected_holdout(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    action,
    role,
):
    root = tmp_path / "continuous/native-v4"
    other = root.parent / "other"
    lineage(host, root)
    lineage(host, other)
    lineage(host, root.parent / "control", fixed=True)
    old = root.parent / "main/state/ledger.db"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"preserve")
    for _ in range(2):
        cli(host, monkeypatch, tmp_path, action, "--gen", "2")
    request = host.read(root / "requests/continuous" / f"{role}-000000002.json")
    assert request["role"] == role and request["key"] == "e" * 64
    if action == "l2":
        assert request["fixed"] == "d" * 64
    with pytest.raises(SystemExit):
        cli(host, monkeypatch, tmp_path, action, "--gen", "2", name="other")
    assert not list((other / "requests/continuous").iterdir())
    assert old.read_bytes() == b"preserve"


def test_branch_or_unrelated_control_cannot_claim_final(host, tmp_path, monkeypatch):  # noqa: F811
    root = tmp_path / "continuous/native-v4"
    lineage(host, root)
    lineage(host, root.parent / "control", fixed=True, identity="unrelated")
    with pytest.raises(SystemExit):
        cli(host, monkeypatch, tmp_path, "l2", "--gen", "2")
    host.write(root / "state/branch.json", {"experiment": "R11"})
    with pytest.raises(SystemExit):
        cli(host, monkeypatch, tmp_path, "final", "--gen", "2")
    assert not list((root / "requests/continuous").iterdir())


@pytest.mark.parametrize("retry", ["start", "resume"])
def test_crashed_launch_can_retry_prior_to_opening_first_ledger(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    retry,
):
    root = tmp_path / "continuous/native-v4"
    monkeypatch.setattr(host, "build", lambda *_: None)
    monkeypatch.setattr(host, "running", set)
    monkeypatch.setattr(host, "writer_containers", list)

    def crash(*a, **kw):
        raise OSError("synthetic launch failure")

    monkeypatch.setattr(host.subprocess, "Popen", crash)

    def launch():
        try:
            cli(host, monkeypatch, tmp_path, "start", "--count", "3")
        except OSError as exc:
            # Release the inherited descriptor as the CLI process would do.
            exc.__traceback__ = None
            return str(exc)

    assert launch() == "synthetic launch failure"
    prior = host.read(root / "state/command.json")
    assert not (root / "state/ledger.db").exists()
    invoked = []
    monkeypatch.setattr(
        host, "launch_supervisor", lambda *args: invoked.append(args[3])
    )
    cli(host, monkeypatch, tmp_path, retry)
    now = host.read(root / "state/command.json")
    assert now["epoch"] != prior["epoch"] and invoked == [now["epoch"]]
    assert not now["resume"] and now["native_learning"]
    assert now["count"] == (3 if retry == "resume" else None)
    host.write(root / "incoming/1/ready/old.json", {})
    with pytest.raises(SystemExit):
        cli(host, monkeypatch, tmp_path, retry)


@pytest.mark.parametrize("blocked", [True, False])
def test_resume_confirms_previous_writers_even_when_absent_from_running(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    blocked,
):
    root = tmp_path / "continuous/native-v4"
    lineage(host, root)
    command = root / "state/command.json"
    old = {"epoch": "old", "legacy_writer_epoch": "old"}
    host.write(command, old)
    events = []
    monkeypatch.setattr(host, "running", set)
    monkeypatch.setattr(host, "build", lambda *_: None)
    monkeypatch.setattr(host, "lease", lambda _: None)

    def docker(*args, **kwargs):
        assert host.read(command) == old
        if args[0] == "inspect":
            events.append("inspect")
            return SimpleNamespace(stdout="paused" if blocked else "exited")
        assert args[0] == "compose"
        assert set(args[-5:]) == {f"generate{i}" for i in range(5)}
        events.append(args[3])
        return SimpleNamespace(stdout="container")

    monkeypatch.setattr(host, "docker", docker)
    monkeypatch.setattr(host, "launch_supervisor", lambda *_: events.append("launch"))
    if blocked:
        with pytest.raises(RuntimeError, match="not stopped"):
            cli(host, monkeypatch, tmp_path, "resume")
        assert events == ["ps", "stop", "inspect"] and host.read(command) == old
    else:
        cli(host, monkeypatch, tmp_path, "resume")
        current = host.read(command)
        assert current["epoch"] == current["legacy_writer_epoch"] != "old"
        assert events == ["ps", "stop", "inspect", "ps", "launch"]


def test_only_unreported_regular_requests_wait(host, tmp_path):  # noqa: F811
    host.setup(tmp_path)
    complete = "gate-000000001.json"
    for file in [complete, "gate-000000002.json", "steer-000000003.json"]:
        host.write(tmp_path / "requests/continuous" / file, {})
    host.write(
        tmp_path / "reports/continuous" / complete, {"stats": {"responses": 576}}
    )
    current = {"step": 10, "recipe": {}}
    sample = host.telemetry.supply(tmp_path, current, host.read, host.write)
    assert sample["evaluation_waiting"] == 1
