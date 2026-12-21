"""Compile, validate and compare synthetic receipts only. No process launcher."""

import json
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from rsi.continuous.experiments import SEEDS, fingerprint, spec, validate
from rsi.medchem import native_experiments as plan


def test_all_experiments_use_known_commands_and_have_no_side_effects(
    tmp_path, capsys, monkeypatch
):
    root = tmp_path / "absent"
    monkeypatch.setattr(
        sys, "argv", ["plan", "--root", str(root), "--long-updates", "512"]
    )
    plan.main()
    manifest = json.loads(capsys.readouterr().out)
    assert not root.exists()
    assert manifest.pop("manifest_hash") == fingerprint(manifest)
    entries = manifest["comparisons"]
    assert set(entries) == {f"R{i}" for i in range(12)}
    assert set(entries["R8"]["groups"]) == {f"G{i}" for i in range(7)}
    assert entries["R8"]["deferred"] == ["pcgrad"]
    assert entries["R11"]["updates"] == 512
    assert not manifest["auto_promote"]
    assert entries["R1"]["compare"] == entries["R0"]["compare"]
    assert entries["R0"]["read"] == "control"
    assert not plan.manifest(root, trial_ids=["R0"])["runs"]
    visions = set()
    for name, run in manifest["runs"].items():
        if run.get("runtime") == "isolated-vision":
            assert run["start"][2:4] == ["rsi.medchem.vision_trial", "run"]
            visions.add(
                (run["arm"], int(run["start"][run["start"].index("--seed") + 1]))
            )
            continue
        item = validate(run["policy"])
        assert item["parent"] == "M0" and item["start_step"] == 0
        assert item["updates"] == run["after_stopped_at_update"]
        assert item["arm"] != "pcgrad"
        assert run["create"][2] == "scripts.medchem_branch"
        assert run["start"][2] == run["score"][2] == f"RUN_NAME={name}"
        assert run["score"][1] == "medchem-dev-score"
    assert visions == {(f"V{i}", seed) for i in range(4) for seed in SEEDS}
    for row in entries.values():
        for cli in row["compare"]:
            for arg in cli:
                if arg.startswith("/"):
                    assert Path(arg).name in manifest["runs"]


def test_pcgrad_requires_real_negative_skill_cosine(tmp_path):
    pair = "exact_gradient/pair/structure/prediction"
    audit = {"distributions": {pair: {"n": 4, "median": -0.2}}}
    m = plan.manifest(tmp_path, trial_ids=["R8"], audit=audit)
    assert m["comparisons"]["R8"]["conflicts"] == [pair]
    assert m["runs"]["v4-pcgrad-417-64"]["policy"]["overrides"] == {
        "gradient_mode": "pcgrad"
    }
    assert not plan.conflicts(dict(audit, errors={"mass_mismatch": 1}))
    assert not plan.conflicts({"totals": {"clipped": 256}})
    audit["distributions"][pair]["median"] = 0
    assert not plan.conflicts(audit)
    with pytest.raises(ValueError):
        plan.manifest(tmp_path, long_updates=127)


def test_measured_ablation_changes_exactly_one_training_field():
    pytest.importorskip("rdkit")
    from rsi.medchem import live

    def policy(arm):
        return asdict(live.branch_recipe(live.Recipe(), spec(arm, 0, "M0", 32, 417)))

    baseline = policy("measured")
    assert baseline["native_learning"]
    assert baseline["self_slots"] == 0 and baseline["repair_slots"] == 0
    assert not any(
        baseline[k]
        for k in (
            "structure_graph",
            "forecast_steps",
            "numeric_distance",
            "pair_learning",
            "kd_learning",
        )
    )
    assert policy("measured_numeric") == dict(baseline, numeric_distance=True)
    assert policy("measured_graph") == dict(baseline, structure_graph=True)


def test_committed_exposure_and_parent_mode(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    from scripts import medchem_compare as comparison

    policy = spec("measured_numeric", 0, "M0", 32, 417)
    (tmp_path / "state").mkdir()
    with sqlite3.connect(tmp_path / "state/ledger.db") as db:
        db.execute("CREATE TABLE steps(step,key,parent,body)")
        for n in range(1, 33):
            key, parent = str(n), str(n - 1) if n > 1 else "M0"
            row = {
                "step": n,
                "key": key,
                "parent": parent,
                "experiment": policy["experiment"],
                "metrics": {"numeric_distance_examples": 3},
                "audit": {"admissions": [{"origin": "reference"}] * 16},
            }
            db.execute(
                "INSERT INTO steps VALUES (?,?,?,?)", (n, key, parent, json.dumps(row))
            )
    assert (
        comparison._exposure(tmp_path, policy, "32")["numeric_distance_examples"] == 96
    )
    with pytest.raises(ValueError, match="missing committed"):
        comparison._exposure(tmp_path, policy, "31")

    def load(path, *, parent=False):
        arm, seed = path
        run = spec(arm, 0, "M0", 32, seed)
        return (
            (dict(run, arm="M0") if parent else run),
            "same",
            [int(not parent)],
            {"joint_gain_per_gpu_hour": None, "exposure": {"graph": 5}},
        )

    monkeypatch.setattr(comparison, "_load", load)
    monkeypatch.setattr(comparison, "summary", lambda rows: rows)
    monkeypatch.setattr(comparison, "compare_strategies", lambda *args: {})
    monkeypatch.setattr(
        comparison, "_contrast", lambda a, b: {"overall": {"delta": a[0] - b[0]}}
    )
    paths = lambda arm: [(arm, seed) for seed in SEEDS]
    assert comparison.compare(None, paths("measured"))["mean_delta"] == 1
    assert (
        comparison.compare(paths("measured"), paths("measured_graph"))["mean_delta"]
        == 0
    )
    assert (
        comparison.compare(paths("measured"), paths("measured_numeric"))["mean_delta"]
        is None
    )
    with pytest.raises(ValueError, match="match parent"):
        comparison.compare(
            paths("measured"), [("measured_graph", 417), ("measured_numeric", 733)]
        )
