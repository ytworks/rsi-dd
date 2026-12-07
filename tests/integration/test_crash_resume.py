"""Kill the orchestrator process inside every state, rerun the same command, compare with an uninterrupted run."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
STATES = ["ANALYZE", "PROPOSE", "STUDENT", "TEACH", "VERIFY", "SELECT", "TRAIN", "BUILD", "EVAL", "PROMOTE", "META"]


@pytest.fixture(scope="module")
def conf(tmp_path_factory):
    d = tmp_path_factory.mktemp("conf")
    base = yaml.safe_load((REPO / "configs" / "base.yaml").read_text())
    base["budgets"] = {"generation": {"gpu_s": 1000}}
    (d / "strategy").mkdir()
    (d / "base.yaml").write_text(yaml.safe_dump(base))
    (d / "strategy" / "default.yaml").write_text((REPO / "configs" / "strategy" / "default.yaml").read_text())
    return d / "base.yaml"


def rsi(conf, root, *argv, script=None):
    env = {k: v for k, v in os.environ.items() if k != "RSI_FAKE_SCRIPT"}
    env.update(RSI_CODE_VERSION="itest", PYTHONPATH=str(REPO))
    if script:
        env["RSI_FAKE_SCRIPT"] = json.dumps(script)
    return subprocess.run(
        [sys.executable, "-m", "rsi.cli", "--config", str(conf), "--data-root", str(root), "--stages", "fake", *argv],
        env=env, cwd=REPO, capture_output=True, text=True, timeout=120)


def snapshot(conf, root):
    p = rsi(conf, root, "status", "--json")
    assert p.returncode == 0, p.stderr
    st = json.loads(p.stdout)
    return {"current": st["current"], "history": st["promoted_history"],
            "lineage": [(e["kind"], e["ckpt"]) for e in st["lineage"]],
            "states": [(r["state"], r["done"], r["last_output_ref"]) for r in st["generations"][0]["states"]],
            "status": st["generations"][0]["last_run"]["status"]}


def starts(root):
    log = Path(root) / "orchestrator" / "gen_0000" / "run_log.jsonl"
    events = [json.loads(x) for x in log.read_text().splitlines()]
    return [e["state"] for e in events if e["event"] == "start"]


@pytest.fixture(scope="module")
def baseline(conf, tmp_path_factory):
    root = tmp_path_factory.mktemp("baseline")
    p = rsi(conf, root, "run", "--gen", "0")
    assert p.returncode == 0, p.stderr
    assert "generation 0: promoted" in p.stdout
    return snapshot(conf, root)


@pytest.mark.parametrize("state", STATES)
def test_killed_process_resumes_to_the_same_result(conf, tmp_path, baseline, state):
    crashed = rsi(conf, tmp_path, "run", "--gen", "0", script={"crash_at": state, "crash_mode": "exit"})
    assert crashed.returncode == 70, crashed.stderr
    i = STATES.index(state)
    assert starts(tmp_path) == STATES[: i + 1]

    resumed = rsi(conf, tmp_path, "run", "--gen", "0")
    assert resumed.returncode == 0, resumed.stderr
    assert f"executed {len(STATES) - i}" in resumed.stdout and f"skipped {i}" in resumed.stdout
    # every stage was started once, except the interrupted one, which was started again from its beginning
    assert starts(tmp_path) == STATES[: i + 1] + STATES[i:]
    assert snapshot(conf, tmp_path) == baseline

    again = rsi(conf, tmp_path, "resume", "--gen", "0")
    assert again.returncode == 0 and "executed 0" in again.stdout


def test_rejected_generations_go_on_from_the_last_built_candidate(conf, tmp_path):
    """Review of 2026-12-07: generations the gate does not confirm better neither stop the run nor force
    META; each trains from the candidate before it."""
    script = {"promote": {"0": True, "default": False}}
    codes = [rsi(conf, tmp_path, "run", "--gen", str(g), script=script) for g in range(6)]
    assert [p.returncode for p in codes] == [0] * 6
    assert not any("META[forced]" in p.stdout or "stopped" in p.stdout for p in codes)
    assert "generation 5: rejected" in codes[5].stdout
    st = json.loads(rsi(conf, tmp_path, "status", "--json").stdout)
    assert len(st["promoted_history"]) == 2 and st["consecutive_rejections"] == 5
    assert len(st["tip_history"]) == 7 and st["current"] == st["tip_history"][-1] != st["confirmed"]
    parents = [g["manifest"]["parent_ckpt"] for g in st["generations"]]
    assert parents == st["tip_history"][:6]  # base, c0, c1, ... c4
