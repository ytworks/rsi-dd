"""Read one bounded ledger generation with asynchronous, anonymous attempts."""

import json
import runpy
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/continuous_audit.py"
audit = SimpleNamespace(**runpy.run_path(str(SCRIPT)))


def batch(step=2, generation=2):
    admissions, metrics = [], []
    for i in range(16):
        item = {
            "category": "blind_reference" if not i else "anchor",
            "role": "reference",
            "origin": "reference",
            "planned": "ordering" if not i else "transcription",
            "topic": "subset" if not i else "transcription",
            "family": "ranking" if not i else "structure",
            "rows": 3 if not i else 4,
            "candidates": 2,
            "hidden": not i,
            "constrained": not i,
            "tied": False,
            "student": "k1" if not i else None,
            "row_id": f"r{step}" if not i else None,
            "source_id": f"training-source-{i}",
            "exercise_id": f"exercise-{i}",
            "recovery": "primary_only" if not i else None,
            "trigger": "reference_after_aux_miss" if not i else None,
        }
        admissions.append(item)
        field = {"tokens": 21, "weight": 1 / 16, "loss": 1 / 32}
        metrics.append(
            {
                "family": item["family"],
                "topic": item["topic"],
                "mass": 1 / 16,
                "loss": 1 / 32,
                "fields": {"primary": field},
                "windows": 1 if i else 2,
                "after_omission": {}
                if i
                else {"primary": {"tokens": 5, "weight": 0.01, "loss": 0.005}},
                "max_omitted_history": 7 if not i else 0,
            }
        )
    return {
        "key": f"k{step}",
        "generation": generation,
        "step": step,
        "updated": step * 10,
        "ordered_ids": [str(i) for i in range(16)],
        "metrics": {
            "per_example": metrics,
            "grad_norm": 2,
            "clipped": True,
            "clip_scale": 0.5,
            "train_s": 8,
            "gradient_probe": {
                "families": {"ranking": {"norm": 1, "cosine": 0.3}},
                "pairs": {"ranking/structure": -0.7},
            },
        },
        "audit": {
            "admissions": admissions,
            "queue_reasons": {"capacity": 9, "admitted": 1},
        },
    }


def fixture(root, *, broken=None):
    state = root / "state"
    state.mkdir()
    current = {"step": 3, "completed": 1, "within": 2, "latest": "k3"}
    (state / "current.json").write_text(json.dumps(current))
    with closing(sqlite3.connect(state / "ledger.db")) as db:
        db.execute(
            "CREATE TABLE steps(step INTEGER PRIMARY KEY, key TEXT UNIQUE, generation INTEGER, ended INTEGER, body TEXT)"
        )
        # Invalid historical and unannounced rows deliberately catch full scans.
        db.execute("INSERT INTO steps VALUES (1,'k1',1,1,'unreadable old body')")
        db.execute("INSERT INTO steps VALUES (4,'k4',2,0,'unannounced')")
        for step in (2, 3):
            row = batch(step)
            if step == 3 and broken:
                broken(row)
            db.execute(
                "INSERT INTO steps VALUES (?,?,2,0,?)",
                (step, f"k{step}", json.dumps(row)),
            )
        db.commit()
    folder = root / "incoming/1"
    folder.mkdir(parents=True)
    question = {
        "op": "question",
        "source": "training-source-0",
        "seed": 1,
        "issued": 1,
        "completed": 2,
        "time": 24,
        "published": [],
        "seconds": 4,
        "planned": "ordering",
        "actual": "subset",
        "calls": [
            {
                "role": "student",
                "key": "k1",
                "accepted": 21,
                "inference": 2,
                "wait": 1,
                "tokens": 7,
            }
        ],
        "stats": {"credit": 1},
        "answer": "secret-trace",
    }
    pair = dict(
        question,
        op="blind",
        published=["r3"],
        time=26,
        calls=[{"role": "historical", "key": "k1", "tokens": 11}],
        stats={"blind_attempted": 1, "blind_neither": 1, "blind_primary_only": 1},
    )
    (folder / "attempts-000000002.jsonl").write_text(
        "\n".join(map(json.dumps, (question, pair, pair))) + "\n{"
    )
    return current


def test_format_gradient_pairs_and_numeric_fallback_survive_aggregation(tmp_path):
    pair = "prediction:estimation:full/prediction:estimation:reverse"

    def update(row):
        row["metrics"].update(
            numeric_distance_oom_fallback=1,
            gradient_audit={
                "families": {"prediction": {"examples": 2}},
                "formats": {"prediction:estimation:full": {"examples": 1}},
                "format_pairs": {pair: -0.5},
            },
        )

    result = audit.snapshot(tmp_path, fixture(tmp_path, broken=update))
    assert result["totals"]["numeric_distance_oom_fallback"] == 1
    stats = result["distributions"]
    assert stats["exact_gradient/prediction/examples"]["median"] == 2
    assert (
        stats["exact_gradient/format/prediction:estimation:full/examples"]["median"]
        == 1
    )
    assert stats["exact_gradient/format_pair/" + pair]["median"] == -0.5
    assert "メモリ不足） 0/0/0/0/1例" in "\n".join(audit.lines(result))


def test_audit_is_aggregate_only_and_joins_real_accepted_weight(tmp_path):
    state = fixture(tmp_path)
    result = audit.snapshot(tmp_path, state)
    body = json.dumps(result, allow_nan=False)
    assert not any(
        key in body for key in ("training-source-0", "secret-trace", "exercise-1")
    )
    assert result["generation"] == 2
    assert result["totals"]["joined"] == 1
    assert result["totals"]["queued_examples"] == 2
    assert result["totals"]["updates"] == 2
    assert result["totals"]["examples"] == 32
    assert result["totals"]["clipped"] == result["totals"]["gradient_probes"] == 2
    assert result["totals"]["distinct_roles"] == 2
    assert result["totals"]["unique_models"] == 1
    assert result["totals"]["windows"] == 34
    assert result["counts"]["hidden"] == {"subset": 2}
    assert result["counts"]["pairs"]["neither"] == 1
    assert result["counts"]["queue"] == {"capacity": 18, "admitted": 2}
    assert result["counts"]["recovery"]["primary_only"] == 2
    assert result["fields"]["primary"]["weight"] == 2
    assert result["fields"]["primary"]["tokens"] == 32 * 21
    assert result["after_omission"]["primary"]["tokens"] == 10
    assert result["repeat"]["non_review"]["repeated"] == 16
    assert result["errors"] == {"duplicate_attempt": 1, "incomplete_attempt": 1}
    stats = result["distributions"]
    assert stats["grad_cosine/ranking/structure"]["mean"] == -0.7
    assert stats["accept_lag"]["median"] == stats["completion_lag"]["median"] == 1
    assert stats["issue_to_use"]["n"] == 1 and stats["issue_to_use"]["mean"] == 2
    assert stats["student_use_lag"]["median"] == 0.5
    assert stats["publish_to_use_s"]["mean"] == 4
    report = "\n".join(audit.lines(result))
    assert "独立評価とは別" in report and "0/0/0/1問" in report
    assert "投入直前" in report and "未記録" not in report
    output = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(SCRIPT),
            "--root",
            str(tmp_path),
            "--generation",
            "2",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert json.loads(output.stdout) == result


@pytest.mark.parametrize("kind", ["incomplete_batch", "mass_mismatch"])
def test_incomplete_batches_are_not_credited_and_missing_reports_are_quiet(
    tmp_path, kind
):
    def alter(row):
        if kind == "incomplete_batch":
            row["audit"]["admissions"].pop()
        else:
            row["metrics"]["per_example"][0]["fields"]["primary"]["weight"] = 0.7

    assert audit.snapshot(tmp_path, {}) is None
    state = fixture(tmp_path, broken=alter)
    result = audit.snapshot(tmp_path, state)
    assert result["totals"]["updates"] == 1
    assert result["errors"][kind] == 1
    assert not audit.lines(None)
    assert not audit.snapshot(tmp_path, state, 3)
    assert audit.snapshot(tmp_path, dict(state, completed=2, within=0)) == result
    mismatch = audit.snapshot(tmp_path, dict(state, latest="other"))
    assert "取得不可" in audit.lines(mismatch)[0]


def test_stage_trace_and_lag_use_actual_admissions_and_optimizer_metrics(tmp_path):
    def expand(row):
        items = row["audit"]["admissions"]
        row["metrics"].update(
            parameter_delta_l2=0.000025,
            prepare_and_backward_s=7.98,
            optimizer_and_check_s=0.02,
            serialize_checkpoint_s=1.4,
            lr=0.00003,
            long_window_requested=True,
            long_window_examples=2,
        )
        data = row["metrics"]["per_example"]
        for item, detail in zip(items, data, strict=True):
            item["turn_candidate"] = False
            detail["turn_status"] = "answer_only"
        items[0].update(
            turn_candidate=True,
            turn_source="student",
            trace_evidence=2,
            issued_generation=2,
            issued_step=1,
        )
        data[0].update(turn_status="trained", thinking_tokens=12)
        data[0]["fields"] = {
            "primary": {"weight": 1 / 32, "tokens": 4, "loss": 1 / 64},
            "thinking": {"weight": 1 / 32, "tokens": 13, "loss": 1 / 64},
        }
        items[1].update(
            issued_generation=1,
            issued_step=0,
            row_id="prior",
            projection="structure",
            recovery="primary_only",
        )
        items[2].update(turn_candidate=True, turn_source="specialist")
        data[2]["turn_status"] = "invalid_ids"
        items[3].update(trace_rejection="contradiction")
        items[4].update(stage=0)
        data[4]["fields"] = {
            "graph": {"weight": 1 / 32, "tokens": 8, "loss": 1 / 64},
            "structure": {"weight": 1 / 32, "tokens": 8, "loss": 1 / 64},
        }
        items[5].update(stage=5)
        data[5].update(family="prediction")
        data[5]["fields"] = {
            "calculation": {"weight": 1 / 32, "tokens": 12, "loss": 1 / 64},
            "value": {"weight": 1 / 32, "tokens": 3, "loss": 1 / 64},
        }

    result = audit.snapshot(tmp_path, fixture(tmp_path, broken=expand))
    t = result["totals"]
    counts = result["counts"]
    stats = result["distributions"]
    assert t["candidate_status_known"] == 16 and t["turn_candidates"] == 2
    assert t["prior_generation"] == 1 and t["structure_recoveries"] == 1
    assert counts["recovery"] == {"primary_only": 2}
    assert counts["turn_status"] == {"trained": 1, "invalid_ids": 1, "answer_only": 14}
    assert counts["turn_source"] == {"student": 1}
    assert counts["turn_weight"] == {"student": 1 / 32}
    assert counts["turn_tokens"] == {"student": 12}
    assert counts["trace_rejection"] == {"contradiction": 1, "invalid_ids": 1}
    assert counts["issued_generation"] == {"1": 1, "2": 1}
    assert counts["stage"] == {"structure/0": 1, "prediction/5": 1}
    assert counts["stage_aux_weight"] == {"structure/0": 1 / 32, "prediction/5": 1 / 32}
    assert counts["stage_field_loss"]["prediction/5/value"] == 1 / 64
    assert stats["issue_to_use"]["n"] == 2 and stats["issue_to_use"]["median"] == 2.5
    assert stats["trace_evidence"]["median"] == 2
    assert stats["parameter_delta_l2"]["median"] == 0.000025
    assert stats["prepare_and_backward_s"]["median"] == 7.98
    assert stats["serialize_checkpoint_s"]["median"] == 1.4
    assert stats["commit_interval_s"]["median"] == 10
    report = "\n".join(audit.lines(result))
    for expected in (
        "思考の採否",
        "数値の段階別投入",
        "構造の段階別投入",
        "重み変化",
        "過去世代の出題から投入 1/2例",
    ):
        assert expected in report
