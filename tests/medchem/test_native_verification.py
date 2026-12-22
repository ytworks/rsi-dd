"""Exercise the real orchestration without a GPU or a Docker daemon."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import medchem_verify as v


@pytest.fixture
def prepared(tmp_path):
    assets = tmp_path / "assets"
    (assets / "public").mkdir(parents=True)
    (assets / "hf").mkdir()
    (assets / "hf/revisions.json").write_text("{}")
    data = {}
    for name in ("train", "train_dev"):
        (assets / f"public/{name}.jsonl").write_bytes(name.encode())
        data[name] = hashlib.sha256(name.encode()).hexdigest()
    manifest = json.dumps(
        {"files": data}, sort_keys=True, separators=(",", ":")
    ).encode()
    (assets / "public/manifest.json").write_bytes(manifest)
    v.write(assets / "ready.json", {"data": hashlib.sha256(manifest).hexdigest()})
    return assets


def test_prepare_is_fresh_even_after_aborted_run(prepared):
    old = prepared / "continuous/main/state/ledger.db"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old")
    first, second = v.prepare(prepared), v.prepare(prepared)
    assert first != second and old.read_bytes() == b"old"
    for root in (first, second):
        assert v.host.read(root / "state/native-lineage.json") == v.host.NATIVE_LINEAGE
        assert not (root / "state/ledger.db").exists()
        assert not any((root / "incoming").iterdir())
        assert "initial_examples: 16" in (root / "check.yaml").read_text()
        assert "max_examples: 16" in (root / "check.yaml").read_text()
    (prepared / "public/train_dev.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="train_dev"):
        v.prepare(prepared)


@pytest.mark.parametrize(
    "failure", [None, "interrupt", "late", "boot", "stop", "no_trace", "different"]
)
def test_smoke_run_is_finite_and_always_cleans_up(prepared, monkeypatch, failure):
    root = v.prepare(prepared)
    process = v.Verification(prepared, root)
    calls = []
    epochs = []
    running = set()
    done = set()
    monkeypatch.setattr(v.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        v.subprocess,
        "check_output",
        lambda cmd, **kw: "".join(
            f"{i},{95000 if 'free' in cmd[1] else 20000}\n" for i in range(8)
        ),
    )
    monkeypatch.setattr(
        v, "export_valid", lambda folder, key: folder == root / "ckpt" / key
    )
    monkeypatch.setattr(
        v,
        "training_summary",
        lambda _, step: {
            "key": str(step) * 64,
            "reasoning_tokens": int(failure != "no_trace"),
        },
    )

    def compose(*args, **kw):
        calls.append(args)
        cmd = args[0]
        if cmd == "up":
            services = set(args[args.index("--force-recreate") + 1 :])
            assert services <= {*v.ALWAYS, *v.WORKERS, "assessment", "train"}
            running.update(services)
            if failure == "boot":
                raise RuntimeError("boot")
            if "train" in services:
                launch = v.host.read(root / "state/command.json")
                assert (
                    launch["count"] == 1
                    and launch["native_learning"]
                    and not launch["resume"]
                )
                epochs.append(launch["epoch"])
                step = len(epochs)
                assert step <= 2
                current = {
                    "step": step,
                    "recipe": {"native_learning": True},
                    "latest": str(step) * 64,
                }
                v.write(root / "state/current.json", current)
                v.write(
                    root / "serve/latest.json", {"step": step, "key": current["latest"]}
                )
                v.write(root / "incoming/0/ready/test.json", {"id": "test"})
                done.add("train")
            if "assessment" in services:
                key = process.env["MC_VERIFY_KEY"]
                inputs = key if failure == "different" else "same"
                v.write(
                    root / "evalstate" / (key + ".json"),
                    {"n": 8, "key": key, "inputs": inputs, "calls": 8, "exact": 0},
                )
                done.add("assessment")
        if cmd == "ps":
            if "--quiet" in args:
                return "" if not running else "orphaned"
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "late":
                raise TimeoutError("late")
            return "\n".join(
                json.dumps(
                    {
                        "Service": s,
                        "State": "exited" if s in done else "running",
                        "ExitCode": 0,
                    }
                )
                for s in running
            )
        if cmd == "stop":
            running.difference_update(v.WORKERS)
        if cmd == "down" and failure != "stop":
            running.clear()
        return ""

    monkeypatch.setattr(process, "compose", compose)
    monkeypatch.setattr(v, "supply", lambda _: {"ready": 4, "eligible": 2})
    if failure:
        with pytest.raises((RuntimeError, ValueError, KeyboardInterrupt, TimeoutError)):
            process.execute()
        assert not (root / "verified.json").exists()
    else:
        process.execute()
        result = v.host.read(root / "verified.json")
        assert [x["key"] for x in result["evaluation"]] == ["M0", "2" * 64]
        assert len(epochs) == len(set(epochs)) == 2
        assert result["stage"] == "verified" and result["teardown"]
        assert len(result["updates"]) == 2
    assert any(command[0] == "down" for command in calls)
    assert not running or failure == "stop"


def test_failed_training_container_and_missing_workers():
    with pytest.raises(RuntimeError, match="train"):
        v.check_services(
            '[{"Service":"train","State":"exited","ExitCode":1}]', [], ["train"]
        )
    with pytest.raises(RuntimeError, match="generate1"):
        v.check_services("", ["generate1"], [])


@pytest.mark.skipif(not shutil.which("docker"), reason="Compose CLI unavailable")
def test_compose_isolates_private_data_and_never_restarts(prepared):
    run = v.Verification(prepared, v.prepare(prepared))
    if subprocess.run(
        ["docker", "compose", "version"], capture_output=True, check=False
    ).returncode:
        pytest.skip("Compose CLI unavailable")
    services = json.loads(run.compose("config", "--format", "json", capture=True))[
        "services"
    ]
    for name in [*v.ALWAYS, *v.WORKERS, "train", "assessment"]:
        service = services[name]
        assert service["restart"] == "no"
        assert all(
            mount["read_only"]
            for mount in service["volumes"]
            if Path(mount["source"]).is_relative_to(prepared)
            and not Path(mount["source"]).is_relative_to(run.root)
        )
    assessment = services["assessment"]
    assert assessment["command"][-1] == "M0"
    assert {v["target"] for v in assessment["volumes"]} == {
        "/public/manifest.json",
        "/public/train_dev.jsonl",
        "/ckpt",
        "/admitted",
        "/evalstate",
    }
    assert set(assessment["networks"]) == {"assessment"}
    assert set(services["generate2"]["networks"]) == {"rollout"}
    assert services["train"]["network_mode"] == "none"
    assert "verify-" in services["train"]["image"]
