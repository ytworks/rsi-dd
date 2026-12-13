"""Offline acceptance of the runner's real HTTP, storage and launch contracts."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from importlib import import_module

import httpx
import pytest

from rsi.medchem import __main__ as cli
from rsi.medchem.common import BASE, ROOT, config, digest, read, sha, version, write

pytest.importorskip("rdkit")
prepare = import_module("rsi.medchem.prepare")
inference = import_module("rsi.medchem.inference")
tasks = import_module("rsi.medchem.tasks")


def test_cached_snapshots_and_worker_scratch(monkeypatch, tmp_path):
    hf = tmp_path / "hf"
    for repo, rev, kind, ref, _ in prepare.SOURCE_PINS:
        directory = hf / "hub" / prepare.repo_name(repo, kind)
        (directory / "refs").mkdir(parents=True)
        (directory / "refs" / ref).write_text(rev)
        snapshot = directory / "snapshots" / rev
        snapshot.mkdir(parents=True)
        for file in (
            "tokenizer.json",
            "config.json",
            "chat_template.jinja",
            "model-00001-of-00001.safetensors",
            "native.so",
        ):
            (snapshot / file).write_bytes(b"mock")
    monkeypatch.setattr(prepare, "WEIGHT_SHA", sha(snapshot / "native.so"))
    initial = prepare.verify_models(hf)
    monkeypatch.setenv("HF_HOME", "/hf")
    monkeypatch.setenv("HF_HUB_CACHE", "/hf/hub")
    local = tmp_path / "scratch"
    prepare.stage_cache(hf, local)
    assert os.environ["HF_HUB_CACHE"] == str(local / "hub")
    assert prepare.verify_models(local) == initial
    (directory / "refs" / ref).write_text("another revision")
    with pytest.raises(ValueError, match="revision"):
        prepare.verify_models(hf)


def test_preflight_resume_never_resets_budget_or_assets(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    runs = tmp_path / "runs"
    marker = {"data": "fixture"}
    write(assets / "ready.json", marker)
    monkeypatch.setattr(prepare, "verify_assets", lambda root: marker)
    seconds = cli.preflight(runs, "main", assets)
    assert 0 < seconds <= 72 * 3600
    book = runs / "main/cost.json"
    write(book, {**read(book), "start": time.time() - 3600})
    assert cli.preflight(runs, "main", assets) < seconds - 3590
    path = runs / "main/state.json"
    state = {"identity": digest([version(), config(), "fixture", "main"])}
    write(path, state)
    with pytest.raises(ValueError, match="control"):
        cli.preflight(runs, "control", assets)
    write(path, dict(state, final={"role": "sealed"}))
    assert cli.preflight(runs, "main", assets) == 0
    assert cli.preflight(runs, "control", assets) > 0
    write(assets / "ready.json", {})
    with pytest.raises(ValueError, match="assets"):
        cli.preflight(runs, "main", assets)


def test_fleet_uses_local_images_raw_sample_tokens_and_hard_cutoff(
    tmp_path, monkeypatch
):
    fleet = inference.Fleet(config(), tmp_path, tmp_path / "cache")
    case = {
        "group": "synthetic",
        "endpoint": "LogD",
        "unit": "log10",
        "compounds": [{"smiles": "C" * i, "value": i} for i in range(1, 5)],
    }
    task = tasks.MedChemFamily().make(case, "structure", 11)
    queries = [(task, 13, "")]
    seen = []
    delay = [0]

    async def handle(request):
        assert request.url.host in {f"vllm{i}" for i in range(5)}
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == BASE and body["return_token_ids"] is True
        assert body["reasoning_effort"] == "medium" and body["seed"] == 13
        assert body["messages"] == tasks.messages(task)
        seen.append(body)
        await asyncio.sleep(delay[0])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "response", "reasoning": "trace"},
                        "finish_reason": "stop",
                        "token_ids": [1, 3, 7],
                    }
                ],
                "usage": {"completion_tokens": 3},
            },
        )

    client = inference.Client
    monkeypatch.setattr(
        inference,
        "Client",
        lambda *a, **kw: client(*a, **kw, transport=httpx.MockTransport(handle)),
    )
    monkeypatch.setattr(fleet, "activate", lambda key: BASE)
    first = fleet.ask("M0", queries, lambda: time.time() + 60)
    assert first[0]["ids"] == [1, 3, 7] and first[0]["reasoning"] == "trace"
    assert first == fleet.ask("M0", queries, lambda: time.time() + 60)
    assert len(seen) == 1
    delay[0] = 2
    with pytest.raises(TimeoutError):
        fleet.ask("M0", queries, lambda: time.time() + 0.01, fresh=True)


@pytest.mark.skipif(not shutil.which("sha256sum"), reason="Linux launcher")
def test_launcher_runs_once_offline_and_propagates_failure(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "commands"
    data = tmp_path / "data"

    def mock(name, script):
        path = bin_dir / name
        path.write_text("#!/bin/bash\nset -eu\n" + script + "\n")
        path.chmod(0o755)

    mock("uname", 'if [[ "$1" == "-m" ]]; then echo x86_64; else echo Linux; fi')
    mock("nvidia-smi", 'if [[ "$*" == *uuid* ]]; then seq 8; else echo 96000; fi')
    mock("flock", '[[ "$*" == "-n 9" ]]')
    mock(
        "timeout",
        '[[ "$*" == "--signal=TERM --kill-after=120 90s "* ]]\nshift 3\nexec "$@"',
    )
    mock(
        "docker",
        r"""
echo "$@" >> "$LOG"
case "$*" in
    *" config --images vllm0") echo "$IMAGE" ;;
    "image inspect $IMAGE") [[ -s "$MC_ROOT/vllm-present" ]] ;;
    *" pull vllm0")
        if [[ "$PULL" == ok ]]; then echo pulled > "$MC_ROOT/vllm-present"; fi ;;
    "image inspect --format "*) printf 'cpu\ntrain\n' ;;
    *" -T prepare") echo prepared > "$MC_ROOT/ready.json" ;;
    *" -T admin preflight"*) echo 90 ;;
    *" up "*) exit "$UP_CODE" ;;
    *" build prepare worker"|*" -T admin report "*|*" down --timeout 30") ;;
    *) echo "unexpected docker command $*" >&2; exit 10 ;;
esac
""",
    )
    env = dict(
        os.environ,
        RSI_MEDCHEM_ROOT=str(data),
        LOG=str(log),
        IMAGE="vllm/vllm-openai@sha256:" + "1" * 64,
        PULL="ok",
        UP_CODE="0",
        PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
    )

    def launch(action):
        return subprocess.run(
            ["bash", "scripts/medchem.sh", action],
            cwd=ROOT,
            env=env,
            capture_output=True,
            check=False,
            text=True,
        )

    result = launch("main")
    assert result.returncode == 0, result.stderr
    first = log.read_text()
    assert "build prepare worker" in first and "pull vllm0" in first
    assert first.count("image inspect " + env["IMAGE"]) == 2
    assert "up --pull never --no-build" in first
    assert "vllm0 vllm1 vllm2 vllm3 vllm4 vllm5 vllm6 evaluator worker" in first
    assert "--require-final" in first and "down --timeout" in first
    log.write_text("")
    env["UP_CODE"] = "12"
    assert launch("main").returncode == 12
    second = log.read_text()
    assert "down --timeout" in second
    assert (
        " pull " not in second
        and " build " not in second
        and "admin report" not in second
    )

    # An image prune must not trigger a model/dataset download or start a
    # timed run until the pinned digest is independently verified again.
    (data / "vllm-present").write_text("")
    env.update(PULL="missing", UP_CODE="0")
    log.write_text("")
    assert launch("main").returncode != 0
    failed = log.read_text()
    assert "pull vllm0" in failed and "admin preflight" not in failed
    assert " build " not in failed and " up " not in failed

    log.write_text("")
    env["PULL"] = "ok"
    assert launch("main").returncode == 0
    restored = log.read_text()
    assert restored.index("pull vllm0") < restored.index("admin preflight")
    assert " build " not in restored and "-T prepare" not in restored

    log.write_text("")
    env["IMAGE"] = "vllm/vllm-openai:latest"
    assert launch("main").returncode != 0
    invalid = log.read_text()
    assert " pull " not in invalid and "admin preflight" not in invalid
