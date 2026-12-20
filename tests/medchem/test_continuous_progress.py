"""Exercise the read-only reporting CLI in an isolated host interpreter."""

import json
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/continuous_progress.py"


def cli(root, *args):
    return subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT), "--root", str(root), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def save(root, path, **content):
    output = root / path
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(content))
    return output


def score(root, g, credit, key):
    save(
        root,
        f"reports/continuous/gate-{g:09d}.json",
        generation=g,
        key=key,
        stats={
            "credit": credit,
            "exact": credit / 2,
            "responses": 576,
            "truncated": 0,
            "blind_credit": 0.25,
            "components": {"structure": 0.5},
        },
        delta={"delta": credit - 0.25, "lower": -0.03, "upper": 0.05},
        vs_previous={"delta": -0.10},
    )


def test_read_only_progress_and_ongoing_evaluation(tmp_path):
    t = tmp_path
    save(
        t,
        "state/current.json",
        latest="z",
        completed=2,
        step=26,
        within=2,
        limit=32,
        counts={"self": 3, "reference": 29},
        totals={"reference": 413, "self": 3},
        metrics={"loss": 0.65, "tokens": 1989, "peak_vram_gb": 62.8},
        updated=time.time(),
    )
    save(t, "state/heartbeat.json", time=time.time())
    save(t, "state/status.json", stage="training")
    save(t, "state/generations/000000001.json", generation=1, key="x", step=8)
    save(t, "state/generations/000000002.json", generation=2, key="y", step=24)
    save(t, "serve/latest.json", key="y", step=24)
    save(
        t,
        "incoming/0/counter.json",
        tokens=900,
        calls=5,
        gpu_seconds=3600,
        counts={"tasks": 16},
    )
    save(t, "incoming/0/progress.json", tasks=16, completed=8)
    save(t, "incoming/0/ready/held.json", answer="DO-NOT-PRINT")
    save(t, "meta/progress.json", generation=1, stage="trial")
    score(t, 0, 0.25, "M0")
    score(t, 1, 0.5, "x")
    save(
        t,
        "reports/continuous/gate-000000002.progress",
        key="y",
        generation=2,
        completed=281,
        total=576,
        status="measuring",
    )
    before = set(t.rglob("*"))
    full = cli(t)
    assert "DO-NOT-PRINT" not in full
    for term in [
        "稼働中",
        "G3",
        "2/32 更新",
        "累積 26 更新",
        "残り 30 更新",
        "配信差 2 更新",
        "自己解答 3",
        "損失 0.65000",
        "待機 1 件",
        "8/16 問",
        "構造 50.00",
        "(144/576)",
        "+25.00",
        "-10.00",
        "未測定",
        "281/576",
        "戦略比較・試験",
        "900 生成トークン",
    ]:
        assert term in full
    brief = cli(t, "--brief")
    assert "G3" in brief and "281/576" in brief and "構造" not in brief
    raw = json.loads(cli(t, "--json"))
    assert raw["eval_lag"] == 1 and raw["best"]["key"] == "x"
    assert raw["rollout_cost"]["gpu_seconds"] == 3600
    assert raw["target"] is None
    assert set(t.rglob("*")) == before


def test_unbounded_generation_gap_and_different_checkpoint(tmp_path):
    t = tmp_path
    save(t, "state/current.json", completed=10, step=543, target=11, limit=128)
    for i in range(1, 11):
        save(t, f"state/generations/{i:09d}.json", key=str(i), step=i)
        if i != 6:
            score(t, i, 0 if i < 10 else 0.95, str(i))
    score(t, 6, 1, "stale")
    raw = json.loads(cli(t, "--json"))
    assert raw["best"]["generation"] == 10 and raw["eval_lag"] == 5
    text = cli(t)
    assert "重みID不一致" in text and "G11 まで" in text
    assert "0.00% (0/576)" in text and "最高平均点  G10" in text


@pytest.mark.parametrize(
    "stage,recent,stop,expected",
    [
        ("stopped", True, True, "stopped"),
        ("stopped", False, False, "finished"),
        ("recovering", True, False, "recovering"),
        ("training", False, False, "stale"),
        ("training", False, True, "stop_requested"),
        ("training", True, True, "stopping"),
    ],
)
def test_liveness_is_not_conflated_with_last_operation(
    tmp_path, stage, recent, stop, expected
):
    save(tmp_path, "state/status.json", stage=stage)
    save(tmp_path, "state/heartbeat.json", time=time.time() if recent else 1)
    if stop:
        (tmp_path / "state/stop").touch()
    assert json.loads(cli(tmp_path, "--json"))["health"] == expected


def test_restart_waiting_for_new_heartbeat_and_active_steer(tmp_path):
    save(tmp_path, "state/status.json", stage="stopped", time=1)
    save(tmp_path, "state/command.json", epoch="new", requested=2)
    save(tmp_path, "state/heartbeat.json", time=time.time())
    save(tmp_path, "supervisor.json", epoch="old", stopped=True)
    assert json.loads(cli(tmp_path, "--json"))["health"] == "starting"
    save(
        tmp_path,
        "supervisor.json",
        epoch="new",
        services=["train", *[f"vllm{i}" for i in range(7)]],
        time=time.time(),
    )
    save(tmp_path, "state/status.json", stage="loading", time=time.time())
    save(
        tmp_path,
        "reports/continuous/steer-000000000.progress",
        role="steer",
        generation=0,
        completed=12,
        total=32,
    )
    report = cli(tmp_path, "--brief")
    assert "出題用の弱点測定  M0" in report and "12/32 回答" in report
    assert "起動済み 8/8 台" in report and "モデル読込" in report


def test_disk_projection_uses_published_checkpoint_and_generation_intervals(
    tmp_path, monkeypatch
):
    progress = runpy.run_path(str(SCRIPT))
    published = "a" * 64
    current = "b" * 64
    save(
        tmp_path,
        "state/current.json",
        completed=5,
        step=129,
        latest=current,
        updated=202,
    )
    for g, (step, updated) in enumerate(
        [(8, 1), (16, 100), (32, 120), (64, 130), (128, 200)], 1
    ):
        save(
            tmp_path,
            f"state/generations/{g:09d}.json",
            step=step,
            updated=updated,
            key=published if g == 5 else str(g),
        )
    save(tmp_path, "serve/latest.json", step=128, key=published)
    folder = tmp_path / "ckpt" / published
    files = [folder / p for p in ("optimizer.pt", "adapter/model", "vllm/model")]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 2**20)
    (folder / "vllm/hardlink").hardlink_to(files[2])
    (folder / "alias").symlink_to(files[0])
    save(folder, ".serve-tmp/partial")
    save(tmp_path, f"ckpt/{current}/optimizer.pt")
    actual = sum(p.stat().st_blocks * 512 for p in files)
    optimizer_bytes = files[0].stat().st_blocks * 512
    daily = ((actual - optimizer_bytes) * 112 + optimizer_bytes * 3) * 86400 / 100

    def disk_usage(path):
        assert path == tmp_path / "ckpt"
        return SimpleNamespace(free=daily / 2)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    result = progress["snapshot"](tmp_path)
    storage = result["storage"]
    assert storage["checkpoint_key"] == published
    assert storage["bytes_per_checkpoint"] == actual
    assert storage["sample_steps"] == 112 and storage["elapsed_s"] == 100
    assert storage["gib_per_day"] == pytest.approx(daily / 2**30)
    assert storage["days_remaining"] == pytest.approx(0.5)
    assert storage["pressure"] == "critical"
    assert storage["free_gib"] == result["free_gib"]
    full = progress["render"](result)
    brief = progress["render"](result, brief=True)
    for text in (full, brief):
        assert "容量逼迫" in text and "GiB/日" in text and "残り 約 0.50 日" in text
    assert all(f"G{g} " in full for g in range(1, 6))


def test_disk_after_restart_ignores_downtime_and_handles_missing_files(
    tmp_path, monkeypatch
):
    progress = runpy.run_path(str(SCRIPT))
    key = "c" * 64
    save(tmp_path, "state/command.json", requested=900)
    save(
        tmp_path,
        "state/current.json",
        completed=1,
        step=12,
        latest=key,
        created=1,
        updated=920,
    )
    save(tmp_path, "state/generations/000000001.json", key="a", step=8, updated=30)
    save(tmp_path, f"ckpt/{key}/optimizer.pt")
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=30 * 2**30)
    )
    result = progress["snapshot"](tmp_path)
    assert result["storage"]["gib_per_day"] is None
    assert result["storage"]["days_remaining"] is None
    assert "容量注意" in progress["render"](result)
    save(tmp_path, "state/generations/000000001.json", key="a", step=8, updated=910)
    storage = progress["snapshot"](tmp_path)["storage"]
    assert storage["sample_steps"] == 4 and storage["elapsed_s"] == 10
    assert storage["gib_per_day"] > 0
    save(
        tmp_path,
        "state/current.json",
        completed=1,
        step=12,
        latest="../other",
        updated=920,
    )
    assert json.loads(cli(tmp_path, "--json"))["storage"]["gib_per_day"] is None
    assert "計測待ち" in cli(tmp_path, "--brief")


def test_diagnostic_is_labeled_and_does_not_change_independent_score(tmp_path):
    save(tmp_path, "state/current.json", completed=1, step=8)
    save(tmp_path, "state/generations/000000001.json", key="test", step=8)
    path = "reports/steer/steer-000000001.json"
    stats = {"credit": 0.59818, "responses": 32, "exact": 18 / 32}
    save(tmp_path, path, key="test", stats=stats)
    text = cli(tmp_path)
    assert "独立評価の対象外" in text and "18/32" in text
    assert "G1     未測定" in text
    save(tmp_path, path, key="other", stats=stats)
    assert "18/32" not in cli(tmp_path)
