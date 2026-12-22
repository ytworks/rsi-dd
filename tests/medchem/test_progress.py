"""Exercise the host CLI with site-packages disabled, outside the repository."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/medchem_progress.py"


def cli(root, *args, success=True):
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT), "--root", str(root), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (0 if success else 1), result.stderr
    return result.stdout if success else result.stderr


def save(root, state=None, *, run="main", active=None):
    path = root / "runs" / run
    path.mkdir(parents=True, exist_ok=True)
    if state is not None:
        (path / "state.json").write_text(json.dumps(state))
    cost = {"start": 1, "spent": {"setup": 5400}, "active": active}
    (path / "cost.json").write_text(json.dumps(cost))
    return path


def stats(value):
    return {"credit": value, "exact": value / 2, "items": 192, "responses": 576}


def generation(gen, parent, best, candidate, decision="retain"):
    key = f"key{gen}"
    return {
        "gen": gen,
        "n": 128,
        "parent": parent,
        "built": key,
        "gate": {
            "decision": decision,
            "models": {"M0": "M0", "best": best, "candidate": key},
            "stats": {
                "M0": stats(0.1),
                "best": stats(0.1 if best == "M0" else 0.42),
                "candidate": stats(candidate),
            },
        },
    }


def test_actual_parent_and_rollback_during_pending_meta(tmp_path):
    first = generation(1, "M0", "M0", 0.4, "promote")
    second = generation(2, "key1", "key1", 0.38)
    third = generation(3, "key2", "key1", 0.21) | {"reverted_to": "key1"}
    fourth = generation(4, "key1", "key1", 0.6, "promote")
    first["gate"]["stats"]["candidate"]["truncated"] = 0.125
    state = {
        "generations": [first, second, third],
        "pending": fourth,
        "current": "key4",
        "best": "key4",
        "rollbacks": [{"after": 2, "target": "key2"}],
        "calibration": {"M0": stats(0.8), "after_reload": stats(0.99)},
    }
    d = save(
        tmp_path, state, active={"stage": "meta", "gen": 4, "cards": 5, "start": 1}
    )
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    report = json.loads(cli(tmp_path, "--json"))
    assert report["completed"] == 3
    assert report["pending"]["evaluated"] and not report["gates"][3]["completed"]
    assert report["gates"][0]["M0"] == stats(0.1)
    assert report["gates"][1]["parent_score"] == stats(0.42)
    assert report["gates"][2]["best_score_before"] == stats(0.42)
    assert report["gates"][2]["parent_score"] == stats(0.38)
    assert report["gates"][2]["parent_gate"] == 2
    assert report["gates"][3]["parent"] == "G1"
    assert report["gates"][3]["candidate"] == stats(0.6)
    assert report["settled_gpu_hours"] == 1.5
    text = cli(tmp_path)
    for token in (
        "G2@G2",
        "12.50%",
        "完了 3 / 6 世代",
        "G4/6",
        "G1 に復帰",
        "手動復帰 1 回",
        "G4 META",
        "世代未完了",
        "30.00% / 0.6000",
    ):
        assert token in text
    assert before == {p.name: p.read_bytes() for p in d.iterdir()}


@pytest.mark.parametrize(
    "stage,gen,cards,fields,label",
    [
        ("setup", 0, 8, {}, "起動・校正"),
        ("generation", 1, 5, {"weak": {}}, "出題・解答収集"),
        ("train", 1, 1, {}, "SFT"),
        ("train", 1, 1, {"strategy": {"opsd": True}}, "SFT または OPSD"),
        ("gate", 1, 2, {}, "steer"),
        ("gate", 1, 2, {"weak": {}, "built": "key1"}, "昇格評価"),
        ("gate", 2, 2, {"weak": {}}, "G2 出題配分"),
        ("meta", 1, 1, {}, "META 試行学習"),
        ("final", 0, 2, {}, "独立最終評価"),
    ],
)
def test_stage_is_a_record_not_a_heartbeat(tmp_path, stage, gen, cards, fields, label):
    state = {"generations": [], "current": "M0", "best": "M0"}
    if gen:
        state["pending"] = {"gen": 1, "n": 64, "parent": "M0", **fields}
    save(
        tmp_path, state, active={"stage": stage, "gen": gen, "cards": cards, "start": 1}
    )
    result = cli(tmp_path)
    assert label in result and "稼働は未確認" in result
    assert "最終評価完了" not in result and "0.00%" not in result


def test_missing_interrupted_failed_and_resumed_runs(tmp_path):
    assert "実行記録がありません" in cli(tmp_path, success=False)
    d = save(tmp_path)
    assert "予算台帳のみ" in cli(tmp_path)
    state = {"generations": [], "calibration": {"M0": stats(0.6)}}
    save(tmp_path, state)
    assert "切替中または停止中" in cli(tmp_path)
    save(tmp_path, state | {"failure": {"error": "Exhausted", "message": "deadline"}})
    assert "Exhausted  deadline" in cli(tmp_path)
    save(tmp_path, state, active={"stage": "setup", "gen": 0, "cards": 8, "start": 20})
    assert "起動・再接続" in cli(tmp_path)
    (d / "cost.json").write_text("{")
    assert "進捗を読み取れません" in cli(tmp_path, success=False)


def test_recorded_operation_takes_priority_over_legacy_phase(tmp_path):
    span = {"stage": "train", "gen": 3, "cards": 1, "start": 8, "operation": "蒸留学習"}
    save(tmp_path, {"generations": []}, active=span)
    report = json.loads(cli(tmp_path, "--json"))
    assert report["phase"] == "G3 蒸留学習"
    assert report["total"] == 6


def test_control_holdout_is_separate_from_main_and_gate(tmp_path):
    save(tmp_path, {"generations": []})
    holdout = {
        "role": "l2_holdout",
        "stats": {"evolved": stats(0.7), "fixed": stats(0.6)},
        "conclusion": "not_confirmed",
    }
    save(tmp_path, {"generations": [], "final": holdout}, run="control")
    assert "l2_holdout" not in cli(tmp_path)
    text = cli(tmp_path, "--run", "control")
    assert "最終評価完了" in text and "改善は未確認" in text
    assert "l2_holdout" in text and "evolved" in text and "昇格評価 gate" not in text
