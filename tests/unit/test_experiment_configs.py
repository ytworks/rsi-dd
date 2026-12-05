"""configs/experiments: every file loads, and every override key is accepted by the config loader."""
import json
from pathlib import Path

import pytest

from rsi import cli
from rsi.orchestrator.config import ConfigError, ExperimentSpec, experiments_dir, load_config, load_experiment
from rsi.pipeline.runconfig import derive

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "configs" / "base.yaml"
IDS = [f"E{i}" for i in range(11)] + ["ablation"]


def test_every_planned_experiment_has_a_file():
    assert sorted(p.stem for p in experiments_dir().glob("*.yaml")) == sorted(IDS)
    assert experiments_dir() == REPO / "configs" / "experiments"


@pytest.mark.parametrize("exp_id", IDS)
def test_experiment_loads_and_its_overrides_are_accepted(exp_id, tmp_path):
    spec = load_experiment(exp_id)
    assert spec.id == exp_id and spec.hypothesis and spec.control and spec.success and spec.stop
    assert spec.independent_variables and spec.budget_gpu_hours > 0
    arms = spec.all_arms()
    assert any(a.control for a in arms.values())
    for name, arm in arms.items():
        overrides = list(spec.arm_overrides(name))
        conf = derive(BASE, tmp_path / name, overrides)  # raises ConfigError for a key or value the loader rejects
        cfg, strategy = load_config(conf)
        for item in overrides:  # and the value really arrived where the key points
            key, _, _ = item.partition("=")
            node = strategy.model_dump(mode="json") if key.startswith("strategy.") else cfg.model_dump(mode="json")
            for part in key.removeprefix("strategy.").split("."):
                assert part in node, f"{exp_id}/{name}: {key} is not in the loaded configuration"
                node = node[part]
    for v in spec.independent_variables:
        if v.key is not None:  # a variable that names a key names one the loader knows
            for value in v.values:
                derive(BASE, tmp_path / "var", [f"{v.key}={json.dumps(value)}"])


def test_budgets_follow_the_plan():
    hours = {e: load_experiment(e).budget_gpu_hours for e in IDS[:-1]}
    assert hours == {"E0": 80, "E1": 150, "E2": 120, "E3": 150, "E4": 200, "E5": 200, "E6": 200, "E7": 200,
                     "E8": 1500, "E9": 2400, "E10": 100}  # E9: 6 x 250 + branch points 6 x 3 x 2 x 25
    assert [load_experiment(e).phase for e in IDS[:-1]] == [1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7]


def test_ablation_matrix_is_generated():
    spec = load_experiment("ablation")
    arms = spec.all_arms()
    assert spec.arms == {} and list(arms)[:6] == ["full", "minus-curriculum", "minus-selection", "minus-reviser",
                                                 "minus-proposer_training", "minus-efficiency_reward"]
    cells = [n for n in arms if n.startswith("cell-")]
    assert cells == ["cell-none", "cell-E3", "cell-E6", "cell-E3_E6", "cell-E7", "cell-E3_E7", "cell-E6_E7"]
    assert arms["full"].control and arms["cell-none"].control and not arms["cell-E3"].control
    on = "strategy.train.params.loss=opsd"
    assert on in arms["cell-E3_E7"].overrides and on not in arms["cell-E6_E7"].overrides
    assert "strategy.train.params.loss=sft" in arms["cell-E6_E7"].overrides
    assert arms["minus-curriculum"].overrides == ("strategy.curriculum.params.adaptive_difficulty=false",)
    # the final configuration is the experiment's own overrides; an arm's come after them and win
    assert spec.arm_overrides("full") == spec.overrides and spec.arm_overrides("minus-reviser")[-1] == "strategy.train.params.loss=sft"
    assert not any(a.needs for a in arms.values()) and len(cli.experiment_commands(spec, seeds=1)) == 13
    # needs are inherited: by the component arms from the matrix, by a cell from the factors that are on
    data = spec.model_dump(mode="json")
    data["ablation"]["needs"] = ["the final configuration"]
    data["ablation"]["factors"]["E3"]["needs"] = ["x"]
    data["ablation"]["factors"]["E7"]["needs"] = ["y"]
    gated = ExperimentSpec.model_validate(data).all_arms()
    assert gated["full"].needs == gated["minus-reviser"].needs == ("the final configuration",)
    assert gated["cell-E3_E7"].needs == ("x", "y") and gated["cell-E3"].needs == ("x",) and not gated["cell-E6"].needs


def test_commands_of_an_experiment(monkeypatch):
    monkeypatch.setenv("RSI_REPLICA_URLS", "http://h:1/v1")
    e2 = load_experiment("E2")
    cmds = cli.experiment_commands(e2, "n8000")
    assert cmds == [["host", "scripts/run_generation.sh", "--gen", str(s), "--run", f"E2-n8000-s{s}", "--set",
                     "strategy.curriculum.n_tasks=8000"] for s in range(3)]
    assert len(cli.experiment_commands(e2)) == 9 and len(cli.experiment_commands(e2, seeds=1)) == 3  # 3 runnable arms
    with pytest.raises(NotImplementedError, match="SELECT honouring"):
        cli.experiment_commands(e2, "any-solution")
    with pytest.raises(NotImplementedError, match="no arm"):
        cli.experiment_commands(load_experiment("E5"))
    assert len(cli.experiment_commands(load_experiment("E3"), seeds=1)) == 6  # every arm but the JSD one
    with pytest.raises(ConfigError, match="no arm"):
        cli.experiment_commands(e2, "nope")
    e1 = cli.experiment_commands(load_experiment("E1"), "L2-k8", seeds=1)[0]
    assert e1[:7] == ["host", "scripts/run_generation.sh", "--gen", "0", "--run", "E1-L2-k8-s0", "--until"]
    assert e1[7] == "VERIFY" and "strategy.teacher.params.l2_samples=8" in e1
    e0 = cli.experiment_commands(load_experiment("E0"), "public")
    assert e0 == [["dev", "python", "scripts/run_public_bench.py", "--base", "http://h:1/v1", "--half", "gate",
                   "--effort", "0.7", "--out", "/data/runs/E0-public-s0"]]
    e8 = cli.experiment_commands(load_experiment("E8"))
    assert e8[0][:6] == ["host", "scripts/run_lineage.sh", "--run", "E8-lineage", "--gens", "6"]
    assert ["host", "scripts/experiments/l2_improver.sh", "--run", "E8-lineage", "--gens", "0 3 6", "--seeds", "3"] in e8


def test_experiment_files_are_strict(tmp_path):
    good = {"id": "X1", "title": "t", "phase": 2, "hypothesis": "h", "control": "c",
            "independent_variables": [{"name": "v", "values": [1]}], "metrics": ["m"], "budget_gpu_hours": 1,
            "success": "s", "stop": ["budget spent"], "driver": "generation", "arms": {"a": {"control": True}}}
    assert ExperimentSpec.model_validate(good).all_arms()["a"].control
    for change in ({"colour": 1}, {"arms": {"a": {}}}, {"arms": {}}, {"arms": {"a b": {"control": True}}},
                   {"overrides": ["no-equals-sign"]}, {"driver": "cloud"}, {"budget_gpu_hours": 0}, {"stop": []},
                   {"arms": {"a": {"control": True, "overrides": ["=3"]}}}):
        with pytest.raises(ValueError):
            ExperimentSpec.model_validate(good | change)
    (tmp_path / "X2.yaml").write_text("id: X1\n")
    with pytest.raises(ConfigError):
        load_experiment(tmp_path / "X2.yaml")
    with pytest.raises(ConfigError):
        load_experiment("E99")
