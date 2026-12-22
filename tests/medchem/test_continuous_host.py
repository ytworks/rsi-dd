"""Exercise the actual host supervisor with simulated Compose/GPU boundaries."""

import fcntl
import hashlib
import importlib.util
import json
import os
import struct
import sys
from types import SimpleNamespace

import pytest
import yaml

from rsi.medchem.common import ROOT, digest

SCRIPT = ROOT / "scripts/continuous_host.py"


@pytest.fixture
def host(monkeypatch):
    spec = importlib.util.spec_from_file_location("continuous_host", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        module, "docker", lambda *a, **kw: pytest.fail(f"unexpected docker {a}")
    )
    # main() modifies its environment to pass an isolated project to Compose.
    monkeypatch.setattr(module.os, "environ", dict(os.environ))
    return module


def test_compose_separates_training_rollout_and_assessment():
    continuous = yaml.safe_load((ROOT / "docker/continuous.yaml").read_text())
    legacy = yaml.safe_load((ROOT / "docker/medchem.yaml").read_text())
    services = continuous["services"]
    assert all(n["internal"] for n in continuous["networks"].values())
    for name, service in services.items():
        inherited = service.get("extends", {})
        parent = legacy["services"].get(inherited.get("service"), {})
        resolved = {**parent, **service}
        mounts = [*parent.get("volumes", []), *service.get("volumes", [])]
        assert not any("docker.sock" in m for m in mounts)
        if name != "assessment":
            assert not any("/private" in m or "/evalstate" in m for m in mounts)
        if name.startswith("generate") or name == "train":
            assert not any(
                "meta_dev" in m or "/reports/continuous" in m for m in mounts
            )
            assert any(m.endswith("train.jsonl:ro") for m in mounts)
        if name in {"vllm5", "vllm6", "assessment"}:
            assert resolved["networks"] == ["assessment"]
            assert not any(m.endswith(":/state") for m in mounts)
        if name.startswith("generate") or name in {
            "shadow",
            *(f"vllm{i}" for i in range(5)),
        }:
            assert resolved["networks"] == ["rollout"]
        if name in {"train", "dispatcher"}:
            assert resolved["network_mode"] == "none"
        if name.startswith("vllm") or name in {"train", "shadow"}:
            gpu = {"train": "7", "shadow": "4"}.get(name, name[-1])
            devices = resolved["deploy"]["resources"]["reservations"]["devices"]
            assert [d["device_ids"] for d in devices] == [[gpu]]
    assert {f"generate{i}" for i in range(5)} <= services.keys()
    assert {f"vllm{i}" for i in range(7)} <= services.keys()


def test_train_starts_first_and_unavailable_helpers_do_not_block(
    host, tmp_path, monkeypatch
):
    starts = []
    monkeypatch.setattr(host, "up", lambda *names, **kw: starts.append(names))
    monkeypatch.setattr(host, "available", lambda: {7: 97000, 2: 1000})
    host.required(tmp_path, set(), False)
    assert starts[0] == ("train",)
    assert not any(s.startswith("vllm") for call in starts for s in call)
    starts.clear()
    monkeypatch.setattr(host, "available", lambda: dict.fromkeys(range(8), 97000))
    host.required(tmp_path, {"train", "vllm1", "generate1"}, True)
    names = {s for call in starts for s in call}
    assert not names & {
        "train",
        "vllm1",
        "generate1",
        "generate3",
        "vllm4",
        "generate4",
    }
    assert names >= {"vllm0", "generate0", "vllm2", "generate2", "vllm5", "vllm6"}


def test_cached_images_reused_and_modified_input_refused(host, tmp_path, monkeypatch):
    f = tmp_path / "public/train.jsonl"
    f.parent.mkdir()
    f.write_text('{"train":true}\n')
    manifest = {"files": {"train": hashlib.sha256(f.read_bytes()).hexdigest()}}
    host.write(tmp_path / "public/manifest.json", manifest)
    host.write(tmp_path / "ready.json", {"data": digest(manifest)})
    commands = []

    def fake_docker(*args, **kw):
        commands.append(args)
        if "--images" in args:
            value = "vllm/vllm-openai@sha256:" + "a" * 64
        else:
            value = "cpu\ntrain\n"
        return SimpleNamespace(stdout=value, returncode=0)

    monkeypatch.setattr(host, "docker", fake_docker)
    monkeypatch.setattr(host, "fingerprint", lambda: "build-id")
    host.build(tmp_path)
    host.build(tmp_path)
    assert sum("build" in args for args in commands) == 1
    assert not any("pull" in args or "run" in args for args in commands)
    f.write_text('{"train":null}\n')
    with pytest.raises(ValueError, match="training partition"):
        host.build(tmp_path)


@pytest.mark.parametrize("count", [None, 1, 9])
def test_launch_detaches_only_one_supervisor_and_stop_can_interrupt_the_lease(
    host, tmp_path, monkeypatch, count
):
    calls = []

    def detached(command, **kwargs):
        calls.append((command, kwargs))
        with pytest.raises(SystemExit):
            host.lease(tmp_path)
        return SimpleNamespace(pid=42)

    monkeypatch.setattr(host.subprocess, "Popen", detached)
    monkeypatch.setattr(host, "running", lambda: set())
    monkeypatch.setattr(host, "writer_containers", list)
    monkeypatch.setattr(host, "build", lambda _assets: None)
    args = [str(SCRIPT), "start", "--root", str(tmp_path)]
    if count is not None:
        args.extend(["--count", str(count)])
    monkeypatch.setattr(sys, "argv", args)
    host.main()
    root = tmp_path / "continuous/main"
    command = host.read(root / "state/command.json")
    assert command["count"] == count and not command["resume"]
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert "supervise" in argv and command["epoch"] in argv
    assert kwargs["start_new_session"] and len(kwargs["pass_fds"]) == 1
    assert host.os.environ["MC_ROOT"] == str(root.resolve())
    assert host.os.environ["MC_INPUT"] == str(tmp_path.resolve())
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "stop", "--root", str(tmp_path)])
    with host.lease(tmp_path):
        host.main()
    assert (root / "state/stop").is_file()


@pytest.mark.parametrize("flag", ["0", "-1"])
def test_nonpositive_generation_counts_rejected_without_acquiring_gpus(
    host, tmp_path, monkeypatch, flag
):
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "start", "--root", str(tmp_path), "--count", flag]
    )
    with pytest.raises(SystemExit) as ex:
        host.main()
    assert ex.value.code == 2


def test_stop_finishes_current_step_then_tears_down_even_without_scores(
    host, tmp_path, monkeypatch
):
    host.setup(tmp_path)
    state = tmp_path / "state"
    host.write(state / "command.json", {"epoch": "new", "requested": 10})
    host.write(state / "current.json", {"epoch": "new"})
    host.write(state / "status.json", {"stage": "training", "time": 11})
    host.write(state / "stop", {"requested": 12})
    calls = []

    def finish(seconds):
        assert not calls
        calls.append("updated")
        host.write(state / "status.json", {"stage": "stopped", "time": 13})

    monkeypatch.setattr(host, "running", lambda: {"train", "assessment"})
    monkeypatch.setattr(host, "compose", lambda *args, **kw: calls.append(args[0]))
    monkeypatch.setattr(host.time, "sleep", finish)
    host.serve(tmp_path, "new")
    assert calls == ["updated", "down"]
    assert host.read(tmp_path / "supervisor.json")["stopped"]


@pytest.mark.parametrize("worker_exited", [False, True])
def test_stopping_trainer_still_accounts_for_observed_shadow_lifetime(
    host, tmp_path, monkeypatch, worker_exited
):
    host.setup(tmp_path)
    state = tmp_path / "state"
    meta = tmp_path / "meta"
    job = {
        "generation": 2,
        "key": "f" * 64,
        "trial_id": "a" * 32,
        "slice_id": "b" * 32,
    }
    host.write(state / "command.json", {"epoch": "new", "requested": 10})
    host.write(state / "current.json", {"epoch": "new"})
    host.write(state / "stop", {"requested": 110})
    host.write(meta / "request.json", job)
    host.write(meta / "active.json", {"start": 100, "heartbeat": 110, "prior": 600})
    host.write(
        meta / "progress.json",
        dict(job, gpu_seconds=20, arm="proposed", seed=417, arm_limit_gpu_seconds=7200),
    )
    now = 110

    def wait(seconds):
        nonlocal now
        assert seconds == 10 and now < 150
        now += seconds
        if now == 150:
            host.write(state / "status.json", {"stage": "stopped", "time": now})

    def services():
        return {"train"} if worker_exited and now >= 130 else {"train", "shadow"}

    def shutdown(*args, **kwargs):
        nonlocal now
        if args[0] == "stop":
            assert not worker_exited and args[-1] == "shadow" and now == 150
            assert host.read(meta / "active.json")["heartbeat"] == now
            now += 22  # time until forced container termination
        else:
            assert args[0] == "down"
            now += 90  # unrelated teardown must not be charged to this trial
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(host, "time", SimpleNamespace(time=lambda: now, sleep=wait))
    monkeypatch.setattr(host, "running", services)
    monkeypatch.setattr(host, "compose", shutdown)
    host.serve(tmp_path, "new")
    cost = host.read(meta / "cost.json")
    charged = 2 * ((130 if worker_exited else 172) - 100)
    assert cost["spent"] == 600 + charged
    assert cost["trial"]["total_gpu_seconds"] == charged
    assert cost["trial"]["arm_gpu_seconds"][0]["seconds"] == charged - 20
    assert not cost["trial"]["arm_cost_complete"]
    assert host.read(meta / "paused.json") == job
    assert not (meta / "active.json").exists()


def test_shadow_trial_uses_real_cost_and_switches_helpers_only(
    host, tmp_path, monkeypatch
):
    host.setup(tmp_path)
    settings = yaml.safe_load((ROOT / "configs/continuous.yaml").read_text())
    host.write(tmp_path / "state/policy.json", settings)
    current = {
        "completed": 7,
        "recipe": {"lr": 1e-4},
        "gpu_seconds": 36000,
        "history": [],
    }
    host.write(tmp_path / "state/current.json", current)
    parent = {"key": "a" * 64, "recipe": current["recipe"], "generation": 7}
    host.write(tmp_path / "state/generations/000000007.json", parent)
    assert host.trial_request(tmp_path) is None
    host.write(tmp_path / "ckpt" / parent["key"] / "binding.json", parent)
    host.write(tmp_path / "incoming/0/counter.json", {"gpu_seconds": 90000})
    host.write(tmp_path / "meta/cost.json", {"spent": 100})
    job = host.trial_request(tmp_path)
    assert job["generation"] == 7
    assert job["budget"] == pytest.approx((36000 + 90000) / 4 - 100)
    actions = []
    monkeypatch.setattr(host, "compose", lambda *args, **kw: actions.append(args))
    monkeypatch.setattr(host, "up", lambda *names, **kw: actions.append(("up", *names)))
    monkeypatch.setattr(host, "available", lambda: {4: 97000})
    awake = {"train", "vllm3", "vllm4", "generate3", "generate4"}
    write = host.write

    def claim(path, job):
        if path.name == "active.json":
            assert_locked(tmp_path)
        write(path, job)

    monkeypatch.setattr(host, "write", claim)
    assert host.shadow_step(tmp_path, awake)
    assert host.shadow_step(tmp_path, {"shadow", "train", "vllm3"})
    assert actions[-1] == ("up", "shadow")
    assert all("train" not in action for action in actions)
    host.write(
        tmp_path / "meta/decision.json",
        {"generation": 7, "status": "unchanged", "gpu_seconds": 20},
    )
    assert not host.shadow_step(tmp_path, {"train", "vllm3"})
    assert host.read(tmp_path / "meta/cost.json")["spent"] >= 120
    assert host.trial_request(tmp_path) is None
    assert all("train" not in action for action in actions)


def assert_locked(root):
    with (root / "retention.lock").open("a") as lock, pytest.raises(BlockingIOError):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def snapshot(host, root, gen, *, key=None, retired=False, step=None):
    key = key or str(gen) * 64
    folder = root / "ckpt" / key
    peft = hashlib.sha256(b"{}weights").hexdigest()
    row = {
        "ended": step is None,
        "generation": gen,
        "step": gen * 10 if step is None else step,
        "parent": "f" * 64,
        "key": key,
        "metrics": {"peft": peft},
    }
    if row["ended"]:
        host.write(root / "state/generations" / f"{gen:09}.json", row)
    if retired:
        return row
    cfg = hashlib.sha256(b"{}").hexdigest()
    for prefix in ("adapter", "vllm"):
        (folder / prefix).mkdir(parents=True)
        (folder / prefix / "adapter_config.json").write_bytes(b"{}")
    (folder / "adapter/adapter_model.safetensors").write_bytes(
        struct.pack("<Q", 2) + b"{}weights"
    )
    (folder / "vllm/adapter_model.safetensors").write_bytes(b"served")
    (folder / "optimizer.pt").write_bytes(b"state")
    training = {
        "key": key,
        "step": row["step"],
        "parent": row["parent"],
        "peft": peft,
        "peft_config": cfg,
        "optimizer": hashlib.sha256(b"state").hexdigest(),
    }
    training["manifest_hash"] = digest(training)
    host.write(folder / "train_binding.json", training)
    host.write(
        folder / "binding.json",
        {
            **training,
            "served_config": cfg,
            "served": hashlib.sha256(b"served").hexdigest(),
        },
    )
    return row


@pytest.fixture
def smoke(host, tmp_path, monkeypatch):
    """Trainer committed step 256 inside G6. The dispatcher still serves 254."""
    from rsi.continuous.experiments import spec
    from rsi.continuous.ledger import Ledger
    from rsi.medchem import live

    host.setup(tmp_path)
    state, serve = tmp_path / "state", tmp_path / "serve"
    branch = spec("E10", 254, "a" * 64, 2, 417)
    host.write(state / "branch.json", branch)
    host.write(serve / "development.json", branch)
    host.write(serve / "latest.json", {"key": branch["parent"], "step": 254})
    row = snapshot(host, tmp_path, 6, step=256)
    folder = tmp_path / "ckpt" / row["key"]
    binding = host.read(folder / "binding.json")
    (folder / "binding.json").unlink()
    (folder / "vllm/adapter_model.safetensors").unlink()
    ledger = Ledger(state / "ledger.db", "test", {})
    run = ledger.begin("smoke", None)
    run.update(
        step=255,
        latest=row["parent"],
        completed=5,
        within=7,
        experiment=branch["experiment"],
    )
    with ledger.db:
        ledger._set(run)
    batch = dict(row, identity="test", cursor={}, recipe={}, used=[])
    ledger.reserve(batch)
    tip = ledger.commit(batch, dict(row["metrics"], step=256, loss=1), 128)
    host.write(state / "current.json", ledger.state())
    ledger.db.close()
    host.write(state / "command.json", {"epoch": "smoke", "requested": 10})
    host.write(state / "status.json", {"stage": "stopped", "step": 256, "time": 11})
    monkeypatch.setattr(live, "STATE", state)
    monkeypatch.setattr(live, "SERVE", serve)
    monkeypatch.setattr(live, "CKPT", tmp_path / "ckpt")
    monkeypatch.setattr(
        live, "post_request", lambda *a: pytest.fail("unexpected score")
    )
    live.publish_step(tip)
    events = []

    def export(root, key, cfg):
        assert root / key == folder
        events.append("export")
        (folder / ".export.lock").touch()
        (folder / "vllm/adapter_model.safetensors").write_bytes(b"served")
        host.write(folder / "binding.json", binding)

    def end_poll(_):
        raise StopIteration

    def poll(_):
        with pytest.raises(StopIteration):
            live.dispatch()

    def archive(args, **kw):
        from scripts.continuous_cache import sweep

        assert args[-1] == "--archive-only"
        events.append("archive")
        sweep(tmp_path, apply=True, archive_only=True)

    monkeypatch.setattr(live, "export_adapter", export)
    monkeypatch.setattr(
        live, "time", SimpleNamespace(time=host.time.time, sleep=end_poll)
    )
    monkeypatch.setattr(host.time, "sleep", poll)
    monkeypatch.setattr(host, "running", lambda: {"dispatcher"})
    monkeypatch.setattr(host, "compose", lambda *args, **kw: events.append(args[0]))
    monkeypatch.setattr(host.subprocess, "run", archive)
    return SimpleNamespace(
        events=events,
        folder=folder,
        poll=poll,
        job=state / "jobs/000000000256.json",
        latest=serve / "latest.json",
        tip={"key": row["key"], "step": 256},
    )


def test_serving_ack_precedes_smoke_shutdown(host, smoke, tmp_path):
    from scripts.continuous_progress import snapshot as progress

    assert progress(tmp_path)["health"] == "exporting"
    host.serve(tmp_path, "smoke")
    assert smoke.events == ["export", "down", "archive"]
    assert not smoke.job.exists()
    assert host.read(smoke.latest)["step"] == 256
    assert host.export_valid(smoke.folder, smoke.tip["key"])
    assert host.read(tmp_path / "supervisor.json")["exported"] == smoke.tip
    assert progress(tmp_path)["health"] == "finished"
    host.serve(tmp_path, "smoke")
    assert smoke.events.count("export") == 1


@pytest.mark.parametrize("damage", ["weights", "binding", "latest", "lost_job"])
def test_smoke_replays_only_the_exact_tip(host, smoke, tmp_path, damage):
    expected = host.read(smoke.job)
    if damage == "lost_job":
        smoke.job.unlink()
    else:
        smoke.poll(1)
        if damage == "weights":
            (smoke.folder / "vllm/adapter_model.safetensors").write_bytes(b"corrupt")
        elif damage == "binding":
            binding = smoke.folder / "binding.json"
            host.write(binding, dict(host.read(binding), peft="wrong-training-source"))
        else:
            host.write(smoke.latest, dict(expected, key="e" * 64))
    smoke.events.clear()
    host.serve(tmp_path, "smoke")
    assert smoke.events == ["export", "down", "archive"]
    assert host.read(smoke.latest) == expected
    assert host.read(tmp_path / "supervisor.json")["exported"] == smoke.tip


def test_smoke_timeout_is_not_success_and_can_resume(
    host, smoke, tmp_path, monkeypatch
):
    from scripts.continuous_progress import snapshot as progress

    waits = []
    monkeypatch.setattr(host.time, "sleep", waits.append)
    with pytest.raises(RuntimeError, match="dispatcher did not acknowledge step 256"):
        host.serve(tmp_path, "smoke")
    assert sum(waits) == 120 and smoke.job.exists()
    assert smoke.events == ["down", "archive"]
    assert progress(tmp_path)["health"] == "export_failed"
    assert "export_error" in host.read(tmp_path / "supervisor.json")
    monkeypatch.setattr(host.time, "sleep", smoke.poll)
    monkeypatch.setattr(host, "running", set)
    host.serve(tmp_path, "smoke")
    assert smoke.events[-4:] == ["up", "export", "down", "archive"]
    assert progress(tmp_path)["health"] == "finished"


def test_smoke_never_passes_a_bad_dispatch_ack(host, smoke, tmp_path, monkeypatch):
    def corrupt(delay):
        smoke.poll(delay)
        (smoke.folder / "vllm/adapter_config.json").write_bytes(b"corrupt")

    monkeypatch.setattr(host.time, "sleep", corrupt)
    with pytest.raises(RuntimeError, match="invalid serving export"):
        host.serve(tmp_path, "smoke")
    assert smoke.events == ["export", "export", "down", "archive"]
    supervisor = host.read(tmp_path / "supervisor.json")
    assert "export_error" in supervisor and "exported" not in supervisor
    with pytest.raises(ValueError, match="completed development run"):
        host.development_score(tmp_path)


def test_manual_stop_interrupts_smoke_wait(host, smoke, tmp_path, monkeypatch):
    monkeypatch.setattr(host.time, "sleep", lambda _: (tmp_path / "state/stop").touch())
    host.serve(tmp_path, "smoke")
    assert smoke.events == ["down", "archive"] and smoke.job.exists()
    assert "export_error" not in host.read(tmp_path / "supervisor.json")


def test_final_is_explicit_one_shot_and_generation_independent(host, tmp_path):
    host.setup(tmp_path)
    for gen in (7, 8):
        snapshot(host, tmp_path, gen)
    with pytest.raises(ValueError, match="not committed"):
        host.submit_final(tmp_path, 9)
    host.submit_final(tmp_path, 7)
    host.submit_final(tmp_path, 7)
    with pytest.raises(ValueError, match="already"):
        host.submit_final(tmp_path, 8)
    requested = list((tmp_path / "requests/continuous").glob("*.json"))
    assert len(requested) == 1
    assert json.loads(requested[0].read_text()) == {
        "role": "sealed",
        "generation": 7,
        "key": "7" * 64,
    }


def test_retired_or_broken_models_cannot_claim_holdouts_or_create_forks(host, tmp_path):
    source = tmp_path / "main"
    branch = tmp_path / "branch"
    host.setup(source)
    snapshot(host, source, 1, retired=True)
    with pytest.raises(ValueError, match="G1: training checkpoint not retained"):
        host.fork(branch, source, 1)
    with pytest.raises(ValueError, match="G1: serving checkpoint not retained"):
        host.submit_final(source, 1)
    row = snapshot(host, source, 2)
    folder = source / "ckpt" / row["key"]
    (folder / "optimizer.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="G2: training checkpoint"):
        host.fork(branch, source, 2)
    (folder / "vllm/adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="G2: serving checkpoint"):
        host.submit_final(source, 2)
    assert not branch.exists()
    assert not list((source / "requests/continuous").glob("*.json"))


def test_branch_keeps_history_and_skips_retired_jobs(host, tmp_path, monkeypatch):
    source = tmp_path / "main"
    branch = tmp_path / "branch"
    host.setup(source)
    snapshots = [snapshot(host, source, g, retired=g == 2) for g in (1, 2, 3)]

    def simulate_live_fork(*args):
        assert_locked(source)
        assert args[-2:] == ("--gen", "3")
        for row in snapshots:
            host.write(
                branch / "state/generations" / f"{row['generation']:09}.json", row
            )
            host.write(branch / "state/jobs" / f"{row['step']:012}.json", row)

    monkeypatch.setattr(host, "compose", simulate_live_fork)
    host.fork(branch, source, 3)
    assert len(list((branch / "state/generations").glob("*.json"))) == 3
    assert {
        host.read(p)["generation"] for p in (branch / "state/jobs").glob("*.json")
    } == {1, 3}
    assert {p.name for p in (branch / "ckpt").iterdir()} == {"1" * 64, "3" * 64}
    host.saved(branch, snapshots[-1], training=True)
    with (source / "retention.lock").open("a") as released:
        fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_l2_holds_both_snapshots_through_publication(host, tmp_path, monkeypatch):
    root, control = tmp_path / "main", tmp_path / "control"
    for path in (root, control):
        host.setup(path)
    snapshot(host, root, 3)
    snapshot(host, control, 3, key="a" * 64, retired=True)
    with pytest.raises(ValueError, match="control G3: serving checkpoint"):
        host.submit_final(root, 3, control)
    assert not list((root / "requests/continuous").glob("*.json"))
    fixed = snapshot(host, control, 3, key="a" * 64)
    write = host.write

    def claim(path, data):
        assert_locked(root)
        assert_locked(control)
        write(path, data)

    monkeypatch.setattr(host, "write", claim)
    host.submit_final(root, 3, control)
    (control / "ckpt" / fixed["key"]).rename(control / "retired")
    host.submit_final(root, 3, control)
    job = host.read(root / "requests/continuous/l2_holdout-000000003.json")
    assert job["fixed"] == fixed["key"]
    host.saved(root, fixed)


def test_cleaner_starts_as_soon_as_a_third_step_exists(host, tmp_path, monkeypatch):
    host.setup(tmp_path)
    state = tmp_path / "state"
    host.write(state / "command.json", {"epoch": "live", "requested": 0})
    host.write(state / "current.json", {"epoch": "live", "step": 2})
    started = []

    def advance(_seconds):
        step = host.read(state / "current.json")["step"]
        if step == 2:
            assert not started
            host.write(state / "current.json", {"epoch": "live", "step": 3})
        else:
            host.write(state / "status.json", {"stage": "stopped", "time": 1})

    monkeypatch.setattr(host, "compose", lambda *args, **kw: None)
    monkeypatch.setattr(host, "running", lambda: {"train"})
    monkeypatch.setattr(host, "required", lambda *args: None)
    monkeypatch.setattr(host.time, "sleep", advance)
    monkeypatch.setattr(host.subprocess, "Popen", lambda cmd, **kw: started.append(cmd))
    host.serve(tmp_path, "live")
    assert len(started) == 1 and "scripts.continuous_cache" in started[0]


def teacher_state(host, root, generation=7):
    host.setup(root)
    settings = yaml.safe_load((ROOT / "configs/continuous.yaml").read_text())
    host.write(root / "state/policy.json", settings)
    current = {
        "code": "test-build",
        "completed": generation,
        "recipe": {"lr": 1e-4},
        "gpu_seconds": 100_000,
        "history": [],
        "latest": "b" * 64,
    }
    host.write(root / "state/current.json", current)
    parent = {
        "key": f"{generation:064x}",
        "recipe": current["recipe"],
        "generation": generation,
    }
    host.write(root / f"state/generations/{generation:09}.json", parent)
    host.write(root / "ckpt" / parent["key"] / "binding.json", parent)
    host.write(root / "incoming/champions/registry.json", {"general": "M0"})
    return current


def paired_result(job, adopted=True):
    return {
        "role": job["role"],
        "parent": job["key"],
        "generation": job["generation"],
        "candidate_key": job["candidate_key"],
        "incumbent_key": job["incumbent_key"],
        "winner_key": job["candidate_key" if adopted else "incumbent_key"],
        "gpu_seconds": 30,
        "status": "adopted" if adopted else "unchanged",
    }


def enhanced_state(host, root):
    current = teacher_state(host, root)
    current["recipe"]["enhanced"] = True
    parent = root / "state/generations/000000007.json"
    host.write(parent, dict(host.read(parent), recipe=current["recipe"]))
    host.write(root / "state/current.json", current)
    return host.read(parent)["key"]


@pytest.mark.parametrize("observed", [7199, 7200, 7300])
def test_killed_slice_cannot_restart_an_exhausted_arm(
    host, tmp_path, monkeypatch, observed
):
    enhanced_state(host, tmp_path)
    meta = tmp_path / "meta"
    job = host.trial_request(tmp_path)
    assert job["role"] == "teaching"
    active = {"start": 100, "heartbeat": 200, "prior": 7100}
    host.write(meta / "active.json", active)
    host.write(meta / "request.json", job)
    host.write(
        meta / "progress.json",
        dict(
            job,
            arm="proposed",
            seed=417,
            arm_limit_gpu_seconds=7200,
            arm_gpu_seconds=[
                {"arm": "proposed", "seed": 417, "seconds": observed - 100}
            ],
            gpu_seconds=100,
        ),
    )
    monkeypatch.setattr(host, "time", SimpleNamespace(time=lambda: 200))
    host.finish_trial(meta, active)
    receipt = host.read(meta / "cost.json")
    assert receipt["trial"]["arm_gpu_seconds"][0]["seconds"] == observed
    assert receipt["spent"] == 7300
    if observed < 7200:
        assert receipt["status"] == "paused"
        assert host.trial_request(tmp_path)["trial_id"] == job["trial_id"]
        return
    assert receipt["status"] == "insufficient"
    result = host.read(meta / "role-decision.json")
    assert result["reason"] == "arm_budget_exhausted"
    assert result["status"] == "insufficient"
    assert not (meta / "paused.json").exists()
    assert host.trial_request(tmp_path)["role"] == "curriculum"
    # Old hosts could have left this exact receipt with a stale pause marker.
    host.write(meta / "paused.json", job)
    assert host.trial_request(tmp_path)["role"] == "curriculum"


@pytest.mark.parametrize("damage", [None, "weight", "key"])
def test_teacher_winner_from_selection_cache_is_verified_and_pinned(
    host, tmp_path, damage
):
    incumbent = enhanced_state(host, tmp_path)
    meta = tmp_path / "meta"
    champions = tmp_path / "incoming/champions"
    ckpt = tmp_path / "ckpt"
    key = snapshot(host, tmp_path, 6)["key"]
    cached = ckpt / ".selection-cache" / key
    cached.mkdir(parents=True)
    for part in ("vllm", "binding.json"):
        (ckpt / key / part).rename(cached / part)
    (cached / ".export.lock").touch()
    (ckpt / key).rename(tmp_path / "retired")
    host.write(champions / "educators.json", {"teaching": incumbent})
    host.write(champions / "registry.json", {"general": key})
    job = host.trial_request(tmp_path)
    assert job["role"] == "teaching" and job["candidate_key"] == key
    assert not host._available_model(tmp_path, key, teacher=False)
    if damage == "weight":
        (cached / "vllm/adapter_model.safetensors").write_bytes(b"bad")
    elif damage == "key":
        binding = cached / "binding.json"
        host.write(binding, dict(host.read(binding), key=incumbent))
    host.write(meta / "request.json", job)
    host.write(
        meta / "slice-result.json",
        dict(paired_result(job), trial_id=job["trial_id"], slice_id=job["slice_id"]),
    )
    host.finish_trial(meta, {"start": host.time.time(), "prior": 0})
    result = host.read(meta / "role-decision.json")
    educators = host.read(champions / "educators.json")
    if damage is None:
        assert result["status"] == "adopted"
        assert educators == {"teaching": key, "pins": [key]}
    else:
        assert result["status"] == "incomplete"
        assert educators == {"teaching": incumbent}


def test_public_trials_drain_exactly_once_and_swap_only_tested_educator(
    host, tmp_path, monkeypatch
):
    root = tmp_path
    meta = root / "meta"
    champions = root / "incoming/champions"
    current = teacher_state(host, root)
    previous_strategy = {"status": "unchanged", "generation": 2}
    host.write(meta / "decision.json", previous_strategy)
    actions = []
    monkeypatch.setattr(host, "compose", lambda *args, **kw: actions.append(args))
    monkeypatch.setattr(host, "up", lambda *names, **kw: actions.append(("up", *names)))
    monkeypatch.setattr(host, "available", lambda: {4: 97000})
    awake = {"train", "vllm3", "vllm4", "generate3", "generate4"}
    write = host.write

    def verify(path, data):
        if path.name in {"request.json", "active.json", "drain.json", "educators.json"}:
            assert_locked(root)
        write(path, data)

    monkeypatch.setattr(host, "write", verify)
    assert not host.shadow_step(root, awake)
    job = host.read(meta / "request.json")
    assert job["role"] == "teaching" and job["incumbent_key"] == "M0"
    assert job["candidate_key"] == job["key"]
    token = host.read(meta / "drain.json")
    assert token["generation"] == 7 and token["id"]
    host.write(root / "incoming/3/drained.json", token)
    host.write(root / "incoming/4/drained.json", dict(token, id="old"))
    assert not host.shadow_step(root, awake)
    assert not actions and not (meta / "active.json").exists()
    host.write(root / "incoming/4/drained.json", token)
    assert host.shadow_step(root, awake)
    assert actions == [
        ("stop", "-t", "12", "generate3", "generate4", "vllm4"),
        ("up", "shadow"),
    ]
    assert host.shadow_step(root, {"train", "shadow", "vllm3"})
    host.write(meta / "role-decision.json", paired_result(job))
    assert not host.shadow_step(root, {"train", "vllm3"})
    assert not (meta / "drain.json").exists()
    assert not (meta / "active.json").exists()
    assert host.read(champions / "educators.json") == {
        "teaching": job["key"],
        "pins": [job["key"]],
    }
    assert host.read(meta / "decision.json") == previous_strategy
    assert host.read(root / "state/current.json") == current
    assert host.read(meta / "cost.json")["spent"] >= 30
    assert host.trial_request(root) is None

    teacher_state(host, root, 10)
    next_job = host.trial_request(root)
    assert next_job["role"] == "curriculum"
    write(meta / "request.json", next_job)
    write(meta / "role-decision.json", paired_result(next_job, False))
    write(meta / "active.json", {"start": host.time.time(), "prior": 30})
    host.finish_trial(meta, host.read(meta / "active.json"))
    assert host.read(champions / "educators.json") == {
        "teaching": job["key"],
        "curriculum": "M0",
        "pins": sorted([job["key"], "M0"]),
    }
    assert host.read(meta / "cost.json")["spent"] >= 60
    teacher_state(host, root, 13)
    assert "role" not in host.trial_request(root)


@pytest.mark.parametrize(
    "field",
    [
        "parent",
        "role",
        "incumbent_key",
        "candidate_key",
        "generation",
        "winner_key",
        "gpu_seconds",
    ],
)
def test_mismatched_teaching_results_do_not_change_role_or_training(
    host, tmp_path, field
):
    current = teacher_state(host, tmp_path)
    meta = tmp_path / "meta"
    job = host.trial_request(tmp_path)
    decision = paired_result(job)
    decision[field] = -1 if field in {"generation", "gpu_seconds"} else "mismatch"
    host.write(meta / "request.json", job)
    host.write(meta / "role-decision.json", decision)
    host.write(meta / "active.json", {"start": host.time.time(), "prior": 10})
    host.finish_trial(meta, host.read(meta / "active.json"))
    assert not (tmp_path / "incoming/champions/educators.json").exists()
    assert host.read(meta / "cost.json")["status"] == "incomplete"
    assert host.read(tmp_path / "state/current.json") == current
    assert not (meta / "decision.json").exists()
    assert host.trial_request(tmp_path) is None


def test_attach_reuses_live_epoch_without_compose_changes_or_build(
    host, tmp_path, monkeypatch
):
    root = tmp_path / "continuous/main"
    command = {"epoch": "same", "count": None, "requested": 31}
    host.write(root / "state/current.json", {"epoch": "same", "step": 55})
    host.write(root / "state/command.json", command)
    calls = []

    def detached(args, **kwargs):
        with pytest.raises(SystemExit):
            host.lease(tmp_path)
        calls.append((args, kwargs["pass_fds"]))
        return SimpleNamespace(pid=123)

    monkeypatch.setattr(host, "running", lambda: {"train"})
    monkeypatch.setattr(host.subprocess, "Popen", detached)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "attach", "--root", str(tmp_path)])
    host.main()
    assert len(calls) == 1 and "same" in calls[0][0] and calls[0][1]
    assert (root / "retention.lock").is_file()
    assert host.read(root / "state/command.json") == command
    host.write(root / "state/stop", {})
    with pytest.raises(SystemExit):
        host.main()
    assert len(calls) == 1


def test_initial_selection_also_drains_before_first_registry(host, tmp_path):
    teacher_state(host, tmp_path)
    (tmp_path / "incoming/champions/registry.json").unlink()
    host.write(tmp_path / "incoming/4/progress.json", {"role": "selection"})
    awake = {"train", "generate3", "generate4", "vllm3", "vllm4"}
    assert not host.shadow_step(tmp_path, awake)
    assert "role" not in host.read(tmp_path / "meta/request.json")
    assert host.read(tmp_path / "meta/drain.json")["generation"] == 7
    assert not (tmp_path / "meta/active.json").exists()


def test_continuous_budget_resumes_exact_job_then_rotates_without_generation_delay(
    host, tmp_path
):
    current = teacher_state(host, tmp_path)
    current["recipe"]["enhanced"] = True
    state = tmp_path / "state"
    meta = tmp_path / "meta"
    parent = state / "generations/000000007.json"
    host.write(parent, dict(host.read(parent), recipe=current["recipe"]))
    current["gpu_seconds"] = 7200
    host.write(state / "current.json", current)
    job = host.trial_request(tmp_path)
    assert job["budget"] == 1800
    assert job["estimate_hours"] > 0.5
    assert job["role"] == "teaching"
    host.write(meta / "request.json", job)
    host.write(
        meta / "slice-result.json",
        dict(
            paired_result(job),
            status="paused",
            trial_id=job["trial_id"],
            slice_id=job["slice_id"],
            gpu_seconds=1800,
        ),
    )
    active = {"start": host.time.time() - 99999, "prior": 0}
    active["heartbeat"] = active["start"] + 880
    host.write(meta / "active.json", active)
    host.finish_trial(meta, active)
    assert host.read(meta / "cost.json")["spent"] == 1800
    assert host.read(meta / "paused.json") == job
    assert not (meta / "role-decision.json").exists()
    assert not host.trial_request(tmp_path)
    host.write(state / "current.json", dict(current, gpu_seconds=23000))
    resumed = host.trial_request(tmp_path)
    assert resumed["trial_id"] == job["trial_id"]
    assert resumed["slice_id"] != job["slice_id"]
    assert resumed["budget"] == pytest.approx(23000 / 4 - 1800)
    host.write(meta / "request.json", resumed)
    host.write(
        meta / "slice-result.json",
        dict(
            paired_result(resumed),
            trial_id=job["trial_id"],
            slice_id=resumed["slice_id"],
        ),
    )
    active = {"start": host.time.time(), "prior": 1800}
    host.write(meta / "active.json", active)
    host.finish_trial(meta, active)
    assert not (meta / "paused.json").exists()
    assert host.read(meta / "cost.json")["spent"] == 1830
    assert host.trial_request(tmp_path)["role"] == "curriculum"
    policy = host.read(state / "policy.json")
    policy["meta"]["fraction"] = 0.21
    host.write(state / "policy.json", policy)
    with pytest.raises(ValueError, match="20%"):
        host.trial_request(tmp_path)


@pytest.mark.parametrize("phase", ["paused", "draining", "single-shot"])
@pytest.mark.parametrize("old_code", [None, "earlier-build"])
def test_legacy_trials_pin_all_models_before_any_reallocation(
    host, tmp_path, phase, old_code, monkeypatch
):
    from scripts.continuous_cache import protected

    enhanced_state(host, tmp_path)
    current = host.read(tmp_path / "state/current.json")
    current.update(step=48)
    host.write(tmp_path / "state/current.json", current)
    host.write(tmp_path / "serve/latest.json", {"key": current["latest"], "step": 48})
    job = host.trial_request(tmp_path)
    assert job.pop("code") == current["code"]
    job.update(incumbent_key="8" * 64, candidate_key="9" * 64)
    if old_code:
        job["code"] = old_code
    if phase == "single-shot":
        job.pop("trial_id")
        job.pop("slice_id")
    meta = tmp_path / "meta"
    host.write(meta / "request.json", job)
    if phase == "paused":
        host.write(meta / "paused.json", job)
        assert host.trial_request(tmp_path) is None
    else:
        token = {"generation": job["generation"], "id": "ack"}
        host.write(meta / "drain.json", token)
        for worker in ("3", "4"):
            host.write(tmp_path / "incoming" / worker / "drained.json", token)
    # Simulate a same-generation result. Only quarantine should retain these keys.
    host.write(meta / "role-decision.json", {"generation": job["generation"]})
    monkeypatch.setattr(host, "trial_request", lambda root: None)
    monkeypatch.setattr(
        host, "compose", lambda *_: pytest.fail("dispatched incompatible job")
    )
    assert not host.shadow_step(tmp_path, {"vllm3", "vllm4", "generate3", "generate4"})
    assert not (meta / "paused.json").exists() and not (meta / "drain.json").exists()
    (quarantined,) = (meta / "incompatible").glob("*.json")
    record = host.read(quarantined)
    if phase != "single-shot":
        assert quarantined.stem == job["trial_id"]
    assert record["reason"] == ("code_changed" if old_code else "unknown_code")
    pins = set()
    protected(tmp_path, pins)
    assert {job[k] for k in ("key", "candidate_key", "incumbent_key")} <= pins
