"""Evaluation sizes from what a decision must detect, and the whole experiment's estimate before it runs
(dev instruction 2/2 item 7)."""
import json

import pytest

from rsi.eval import sizing
from rsi.orchestrator.config import load_config, load_experiment
from rsi.orchestrator.ledger import experiment_estimate, generation_estimate


def test_items_and_detectable_difference_are_two_sides_of_one_formula():
    d = sizing.PowerDesign(mde_pp=3.0)
    n = sizing.items_needed(d)
    assert n == 1031 and sizing.mde_for(n, d) <= 3.0 < sizing.mde_for(n - 20, d)
    # seeds that agree add nothing (the default); uncorrelated ones count like more items
    assert sizing.items_needed(d, seeds=3) == n
    assert sizing.items_needed(d.model_copy(update={"seed_correlation": 0.0}), seeds=3) == pytest.approx(n / 3, rel=0.01)
    assert sizing.items_needed(d.model_copy(update={"design_effect": 2.0})) == pytest.approx(2 * n, rel=0.01)
    assert sizing.items_needed(sizing.PowerDesign(mde_pp=40.0)) == 50  # the floor
    assert sizing.measured_discordance({"a": [(True, True), (True, False)], "b": [(False, False)]}) == {"a": 0.5, "b": 0.0}


def test_measured_discordance_replaces_the_planning_value(tmp_path):
    f = tmp_path / "discordance.json"
    f.write_text(json.dumps({"discordance": {"arith": 0.30, "count": 0.05}}))
    d = sizing.PowerDesign(mde_pp=3.0, discordance_file=str(f))
    assert sizing.discordance_of(d, "count") == 0.05 and sizing.discordance_of(d) == 0.30
    p = sizing.plan(d, groups=["arith", "count"], seeds=1)
    assert p["discordance"] == 0.30 and p["items"] == 2 * p["items_per_group"] and p["reached_mde_pp"] <= 3.0


def test_the_base_gate_is_sized_by_power_and_an_explicit_size_wins():
    cfg, _ = load_config("configs/base.yaml")
    assert cfg.gate.items_per_domain == 786 and cfg.gate.power.mde_pp == 2.0
    small = cfg.gate.model_validate({**cfg.gate.model_dump(mode="json"), "items_per_domain": 4})
    assert small.items_per_domain == 4 and sizing.mde_for(4 * 5, small.power) > 20


def test_the_whole_experiment_is_estimated_before_it_runs():
    cfg, strategy = load_config("configs/base.yaml")
    g = generation_estimate(cfg, strategy)
    assert set(g) >= {"PROPOSE", "STUDENT", "TEACH", "TRAIN", "EVAL", "total"} and g["total"] > g["EVAL"] > 0
    e3 = experiment_estimate(load_experiment("E3"), seeds=1)
    runs = {r["run"]: r for r in e3["runs"]}
    assert runs["E3-sft-s0"]["forked_from"] is None and runs["E3-opsd-s0"]["forked_from"] == "E3-sft-s0"
    assert runs["E3-opsd-s0"]["STUDENT"] == 0.0 < runs["E3-sft-s0"]["STUDENT"]  # shared stages counted once
    assert e3["common_eval"]["design"]["mde_pp"] == 3.0 and e3["common_eval"]["models"] == len(runs) + 1
    assert e3["total_gpu_h"] > 0 and e3["fits"] in (True, False)


def test_estimate_includes_lineage_generations_branch_points_and_training_seeds():
    e8 = experiment_estimate(load_experiment("E8"), seeds=1)
    assert e8["common_eval"]["models"] == 3
    assert {r["gen"] for r in e8["runs"] if r["entry"] == "lineage"} == set(range(6))
    e9 = experiment_estimate(load_experiment("E9"))
    assert len([r for r in e9["runs"] if r["entry"] in ("fixed", "evolving")]) == 12
    trial = next(r for r in e9["runs"] if r["entry"] == "branch-points/s0")
    assert trial["trials"] == 36 and trial["TRIALS"] == 36 * 90000
    assert len({(t["gen"], t["seed"], t["arm"]) for t in trial["trial_plan"]}) == 36
    assert not e9["unestimated"] and e9["total_gpu_h"] > 900
    e10 = experiment_estimate(load_experiment("E10"))
    assert e10["unestimated"] and not e10["fits"]


def test_track_b_pass_estimates_follow_each_arm_configuration():
    e5 = experiment_estimate(load_experiment("E5"), seeds=1)
    assert not e5["unestimated"] and len(e5["runs"]) == 4
    for row in e5["runs"]:
        passes = 5 if row["entry"] == "teacher5/s0" else 3
        assert set(row["inference_gpu_s_by_pass"]) == {1, passes}
        assert all(cost > 0 for cost in row["inference_gpu_s_by_pass"].values())
    assert e5["common_eval"]["models_by_pass"] == {1: 5, 3: 4, 5: 2}
