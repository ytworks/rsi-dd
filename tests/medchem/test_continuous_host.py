"""Exercise the actual host supervisor with simulated Compose/GPU boundaries."""

import hashlib
import importlib.util
import json
import os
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
    assert job["budget"] == pytest.approx((36000 + 90000) / 9 - 100)
    actions = []
    monkeypatch.setattr(host, "compose", lambda *args, **kw: actions.append(args))
    monkeypatch.setattr(host, "up", lambda *names, **kw: actions.append(("up", *names)))
    monkeypatch.setattr(host, "available", lambda: {4: 97000})
    awake = {"train", "vllm3", "vllm4", "generate3", "generate4"}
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


def test_final_is_explicit_one_shot_and_generation_independent(host, tmp_path):
    host.setup(tmp_path)
    for gen in (7, 8):
        host.write(
            tmp_path / "state/generations" / f"{gen:09}.json", {"key": str(gen) * 64}
        )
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
