"""Read-only reporting of measured, overlapping trace statistics."""

import json
import sqlite3
from contextlib import closing

from test_continuous_progress import _ledger, save

from scripts import continuous_progress as progress


def test_latest_reports_recorded_zeros_but_never_infers_kl_or_fallbacks(tmp_path):
    metrics = {
        "thinking_tokens": 100,
        "trace_weight": 0.1,
        "trace_prose_tokens": 60,
        "trace_prose_weight": 0,
        "trace_prose_loss": 0,
        "narrative_context_fallback": 1,
        "narrative_unmapped": 2,
        "narrative_prompt_too_long": 3,
        "narrative_teacher_positions": None,
    }
    save(tmp_path, "state/current.json", step=1, metrics=metrics)
    text = progress.render(progress.snapshot(tmp_path), brief=True)
    assert "思考への損失配分 10.00%" in text
    assert "説明文 60 トークン・損失配分 0.00%・損失寄与 0" in text
    assert "教師の入力長超過で蒸留を省略 1 例" in text
    assert "トークンの対応が不明で回答のみ 2 例" in text
    assert "入力長超過で回答のみ 3 例" in text
    assert "メモリ不足" not in text and "KL計算" not in text
    metrics["narrative_teacher_positions"] = 0
    assert "KL計算 0 位置" in "\n".join(progress._trace_lines(metrics, "直近"))
    assert progress._trace_lines({"thinking_tokens": 100}, "直近") == []


def test_generation_uses_only_reported_updates_and_disjoint_component_totals(tmp_path):
    ledger = _ledger(tmp_path)
    with closing(sqlite3.connect(ledger)) as db:
        for step in (144, 146, 147, 148):
            (body,) = db.execute(
                "SELECT body FROM steps WHERE step=?", (step,)
            ).fetchone()
            record = json.loads(body)
            metrics = record["metrics"]
            metrics.update(
                structured_forecast_examples=3,
                structured_thinking_examples=2,
                structured_thinking_tokens=198,
                structured_partial_examples=1,
                trace_prose_tokens=120,
                trace_prose_weight=0.03,
                trace_prose_loss=0.02,
                trace_step_tokens=65,
                trace_step_weight=0.045,
                trace_step_loss=0.081,
                trace_protocol_tokens=15,
                trace_protocol_weight=0.005,
                narrative_distilled=1,
                narrative_teacher_positions=80,
                per_example=[{"reasoning_components": {"prose": {"tokens": 120}}}],
            )
            if step == 146:
                metrics.update(narrative_context_fallback=1, trace_protocol_loss=0.003)
            else:
                metrics.update(narrative_oom_fallback=1, trace_prose_loss=0.04)
            if step == 147:
                save(
                    tmp_path,
                    "state/current.json",
                    completed=4,
                    step=147,
                    within=3,
                    latest="key147",
                    metrics=metrics,
                )
            db.execute(
                "UPDATE steps SET body=? WHERE step=?", (json.dumps(record), step)
            )
        db.commit()
    before = ledger.read_bytes()
    report = progress.snapshot(tmp_path)
    totals = report["generation_reasoning"]
    assert totals["thinking_tokens"] == 2000
    assert totals["structured_thinking_tokens"] == 396
    assert totals["trace_prose_tokens"] == 240
    assert totals["trace_step_tokens"] == 130
    assert totals["trace_protocol_tokens"] == 30
    assert totals["narrative_teacher_positions"] == 160
    assert totals["narrative_distilled"] == 2
    assert totals["trace_metric_updates"]["trace_protocol_loss"] == 1
    assert "narrative_unmapped" not in totals
    for brief in (True, False):
        text = progress.render(report, brief=brief)
        assert "直近の確定更新 構造化した思考の内訳（終了記号を含む）" in text
        assert "説明文 120 トークン・損失配分 3.00%・損失寄与 0.04" in text
        assert "KL計算 80 位置" in text
        assert "G5 累計（記録分）" in text and "各指標を記録した更新の平均" in text
        assert "思考（終了記号を除く） 396 トークン" in text
        assert "説明文 240 トークン・損失配分 3.00%・損失寄与 0.03" in text
        assert "検証済みの事実 130 トークン・損失配分 4.50%・損失寄与 0.081" in text
        assert "書式・終了記号 30 トークン・損失配分 0.50%・損失寄与 0.003" in text
        assert "適用 2 例  KL計算 160 位置" in text
        assert text.count("教師の入力長超過で蒸留を省略 1 例") == 1
        assert text.count("メモリ不足で蒸留を省略 1 例") == 2
    assert ledger.read_bytes() == before
