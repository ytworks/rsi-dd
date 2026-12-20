"""Exercise the read-only reporting CLI in an isolated host interpreter."""

import json
import runpy
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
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


def test_projection_measures_post_cleanup_growth_and_preserves_generation_rows(
    tmp_path, monkeypatch
):
    progress = runpy.run_path(str(SCRIPT))
    save(tmp_path, "state/current.json", completed=5, step=129, latest="a" * 64)
    for g in range(1, 6):
        save(
            tmp_path,
            f"state/generations/{g:09d}.json",
            key=str(g),
            step=g * 8,
            updated=g,
        )
    save(tmp_path, "ckpt/" + "a" * 64 + "/optimizer.pt")
    now = 100000
    record = {
        "time": now,
        "removed": 3,
        "removed_bytes": 2 * 2**30,
        "total_removed": 180,
        "total_bytes": 120 * 2**30,
        "remaining": 20,
        "retained_bytes": 16 * 2**30,
        "boundaries": [2, 4, 5],
        "history": [
            {"time": now - 86401, "retained_bytes": 50 * 2**30},
            {"time": now - 3600, "retained_bytes": 10 * 2**30},
            {"time": now - 60, "retained_bytes": 15 * 2**30},
            {"time": now, "retained_bytes": 16 * 2**30},
        ],
        "errors": 2,
    }
    save(tmp_path, "retention.json", **record)

    def disk_usage(path):
        assert path == tmp_path / "ckpt"
        return SimpleNamespace(free=72 * 2**30)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    result = progress["snapshot"](tmp_path, now=now)
    storage = result["storage"]
    assert result["retention"] == record
    assert storage["sample_count"] == 3 and storage["elapsed_s"] == 3600
    assert storage["gib_per_day"] == pytest.approx(144)
    assert storage["days_remaining"] == pytest.approx(0.5)
    assert storage["pressure"] == "critical"
    assert storage["free_gib"] == result["free_gib"] == 72
    full = progress["render"](result)
    brief = progress["render"](result, brief=True)
    for text in (full, brief):
        assert (
            "容量逼迫" in text
            and "+144.00 GiB/日" in text
            and "残り 約 0.50 日" in text
        )
        for term in (
            "直近の回収 3 件（2.00 GiB）",
            "累計 180 件（120.00 GiB）",
            "残存 20 件（16.00 GiB）",
            "保護中の世代末  G2・G4・G5",
            "回収エラー 2 件",
        ):
            assert term in text
    assert all(f"G{g} " in full for g in range(1, 6))
    stale = progress["snapshot"](tmp_path, now=now + 181)
    assert stale["storage"]["stale"] and stale["storage"]["days_remaining"] is None
    assert "3分以上更新" in progress["render"](stale, brief=True)


@pytest.mark.parametrize(
    "seconds,change,rate", [(3599, 5, None), (3600, -1, -24), (3600, 0, 0)]
)
def test_no_remaining_days_with_insufficient_or_nonpositive_growth(
    tmp_path, monkeypatch, seconds, change, rate
):
    progress = runpy.run_path(str(SCRIPT))
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=30 * 2**30)
    )
    save(tmp_path, "state/command.json", requested=8000)
    save(
        tmp_path,
        "retention.json",
        time=12000,
        history=[
            {"time": 7000, "retained_bytes": 0},  # before restart
            {"time": 12000 - seconds, "retained_bytes": 3 * 2**30},
            {"time": 12000, "retained_bytes": (3 + change) * 2**30},
        ],
    )
    result = progress["snapshot"](tmp_path, now=12000)
    assert result["storage"]["gib_per_day"] == rate
    assert result["storage"]["days_remaining"] is None
    report = progress["render"](result)
    assert "容量注意" in report and "残り 未算出" in report


def test_no_estimate_from_writes_or_legacy_cleanup_without_history(tmp_path):
    key = "a" * 64
    save(
        tmp_path,
        "state/current.json",
        completed=1,
        step=12,
        latest=key,
        created=1,
        updated=920,
    )
    save(tmp_path, "state/generations/000000001.json", key="a", step=8, updated=910)
    save(tmp_path, f"ckpt/{key}/optimizer.pt")
    assert "チェックポイント回収  記録なし" in cli(tmp_path, "--brief")
    save(tmp_path, "retention.json", time=time.time(), removed=2)
    raw = json.loads(cli(tmp_path, "--json"))
    assert raw["retention"]["removed"] == 2
    assert raw["storage"]["gib_per_day"] is None
    assert raw["storage"]["days_remaining"] is None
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


def test_token_means_and_coverage_are_separate_for_each_diagnostic_and_gate(tmp_path):
    save(tmp_path, "state/current.json", completed=2, step=24)
    for g in range(3):
        key = f"model-{g}" if g else "M0"
        if g:
            save(
                tmp_path,
                f"state/generations/{g:09d}.json",
                key=key,
                step=8 if g == 1 else 24,
            )
        stats = {
            "credit": 0.5,
            "exact": 0.25,
            "responses": 576,
            "tokens": 2000.5 + g,
            "reasoning_tokens": (1900.5, None, 0)[g],
            "reasoning_reported": (576, 0, 500)[g],
            "invalid": 0.125,
            "truncated": 0.0625,
        }
        save(tmp_path, f"reports/continuous/gate-{g:09d}.json", key=key, stats=stats)
        diagnostic = dict(
            stats,
            responses=32,
            tokens=700 + g,
            reasoning_tokens=600 + g,
            reasoning_reported=30,
            invalid=0.25,
            truncated=0.125,
        )
        save(tmp_path, f"reports/steer/steer-{g:09d}.json", key=key, stats=diagnostic)

    full = cli(tmp_path)
    steer, gate = full.split("独立評価  連続して")
    for g in range(3):
        assert (
            f"平均総生成 {700 + g}.0 トークン  平均推論 {600 + g}.0 トークン（報告 30/32）"
            in steer
        )
        assert f"平均総生成 2,00{g}.5 トークン" in gate
    assert steer.count("形式不正 25.00%  打切率 12.50%") == 3
    assert gate.count("形式不正 12.50%") == 3 and gate.count("6.25%") == 3
    assert "平均推論 1,900.5 トークン（報告 576/576）" in gate
    assert "平均推論 未測定（報告 0/576）" in gate
    assert "平均推論 0.0 トークン（報告 500/576）" in gate
    brief = cli(tmp_path, "--brief")
    assert "平均推論 602.0" in brief and "平均推論 600.0" not in brief
    assert "平均推論 0.0 トークン（報告 500/576）" in brief


def test_training_details_use_only_latest_committed_metrics(tmp_path):
    current = {"step": 1, "recipe": {"lr": 0.3}}
    save(tmp_path, "state/current.json", **current, metrics={"loss": 0.7})
    old = cli(tmp_path)
    assert "直近の確定更新" not in old and "学習率" not in old
    metrics = {
        "loss_profile": "test_loss",
        "examples": 16,
        "thinking_examples": 3,
        "thinking_tokens": 2134,
        "answer_tokens": 504,
        "branch_examples": 0,
        "lr": 0.0001,
    }
    save(tmp_path, "state/current.json", **current, metrics=metrics)
    for text in (cli(tmp_path), cli(tmp_path, "--brief")):
        for term in (
            "損失設定 test_loss",
            "思考学習 3/16 例",
            "推論開始の学習 0/16 例",
            "思考 2,134 トークン",
            "回答 504 トークン",
            "学習率 0.0001",
        ):
            assert term in text
        assert "学習率 0.3" not in text
    save(tmp_path, "state/current.json", **current, metrics={"lr": 0.0001})
    partial = cli(tmp_path)
    assert "学習率 0.0001" in partial and "思考学習" not in partial


def _ledger(tmp_path):
    save(
        tmp_path, "state/current.json", completed=4, step=147, within=3, latest="key147"
    )
    ledger = tmp_path / "state/ledger.db"
    with closing(sqlite3.connect(ledger)) as db:
        db.execute(
            "CREATE TABLE steps(step INTEGER PRIMARY KEY, key TEXT, generation INTEGER, body TEXT)"
        )
        for step in range(144, 149):
            metrics = {"step": step, "lr": 0.0001}
            if step != 145:
                metrics.update(
                    loss_profile="test",
                    thinking_examples=2,
                    base_thinking_examples=int(step == 146),
                    thinking_tokens=1000,
                    answer_tokens=450,
                    discarded_turns=int(step == 147),
                    branch_examples=16,
                )
            key = f"key{step}"
            record = {
                "metrics": metrics,
                "key": key,
                "step": step,
                "private": "DO-NOT-PRINT",
            }
            db.execute(
                "INSERT INTO steps VALUES(?, ?, ?, ?)",
                (step, key, 4 if step == 144 else 5, json.dumps(record)),
            )
        db.commit()
    return ledger


@pytest.mark.parametrize("at_boundary", [False, True])
def test_generation_training_totals_are_bounded_by_announced_step(
    tmp_path, at_boundary
):
    ledger = _ledger(tmp_path)
    if at_boundary:
        save(
            tmp_path,
            "state/current.json",
            completed=5,
            step=147,
            within=0,
            latest="key147",
        )
        save(tmp_path, "state/generations/000000004.json", step=144, key="key144")
    before = ledger.read_bytes()
    raw = cli(tmp_path, "--json")
    assert "DO-NOT-PRINT" not in raw
    result = json.loads(raw)["generation_reasoning"]
    assert result == {
        "generation": 5,
        "first_step": 146,
        "last_step": 147,
        "updates": 2,
        "thinking_examples": 4,
        "base_thinking_examples": 1,
        "other_thinking_examples": 3,
        "branch_examples": 32,
        "thinking_tokens": 2000,
        "answer_tokens": 900,
        "discarded_turns": 1,
    }
    for text in (cli(tmp_path), cli(tmp_path, "--brief")):
        for part in (
            "G5 の推論学習累計",
            "通算 146 更新目",
            "適用 2 更新",
            "推論開始分布の学習 32 例",
            "思考学習 4 例",
            "初期 M0 1 例",
            "他の自己解答 3 例",
            "思考部分の除外 1 例",
            "思考 2,000 トークン",
            "回答 900 トークン",
        ):
            assert part in text
    assert ledger.read_bytes() == before


@pytest.mark.parametrize(
    "issue", ["missing", "locked", "wrong_key", "corrupt", "legacy", "gap"]
)
def test_unavailable_or_inconsistent_ledger_never_contributes_partial_totals(
    tmp_path, issue
):
    if issue == "missing":
        save(
            tmp_path,
            "state/current.json",
            completed=4,
            step=147,
            within=3,
            latest="key147",
        )
        assert "推論学習累計" not in cli(tmp_path)
        assert not (tmp_path / "state/ledger.db").exists()
        return
    with closing(sqlite3.connect(_ledger(tmp_path))) as db:
        if issue == "locked":
            db.execute("BEGIN EXCLUSIVE")
        else:
            db.execute(
                {
                    "wrong_key": "UPDATE steps SET key='stale' WHERE step=147",
                    "corrupt": "UPDATE steps SET body='bad' WHERE step=146",
                    "legacy": """UPDATE steps SET body='{"metrics":{"loss":1}}'""",
                    "gap": "DELETE FROM steps WHERE step=146",
                }[issue]
            )
            db.commit()
        text = cli(tmp_path, "--brief")
        assert "累積 147 更新" in text and "推論学習累計" not in text
