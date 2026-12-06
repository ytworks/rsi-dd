"""configs/experiments: every file loads, and every override key is accepted by the config loader."""
import importlib
import inspect
import json
from pathlib import Path

import pytest

from rsi import cli
from rsi.orchestrator.config import (
    ConfigError,
    ExperimentSpec,
    experiments_dir,
    load_config,
    load_experiment,
)
from rsi.pipeline import select as select_stage
from rsi.pipeline import trackb
from rsi.pipeline import train as train_stage
from rsi.pipeline.runconfig import derive
from rsi.store.schemas import Track

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "configs" / "base.yaml"
IDS = [f"E{i}" for i in range(12)] + ["ablation"]
# the arms today's pipeline cannot realise, and the file whose owner has to add the missing piece
NEEDS: dict[tuple[str, str], str] = {}


def base_config(*arg_lists) -> Path:
    """The run configuration a generation arm starts from: its `--config` argument, else configs/base.yaml."""
    args = [w for words in arg_lists for w in words]
    return REPO / args[args.index("--config") + 1] if "--config" in args else BASE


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
        # raises ConfigError for a key or value the loader rejects
        conf = derive(base_config(spec.args, arm.args), tmp_path / name, overrides)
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
                derive(base_config(spec.args), tmp_path / "var", [f"{v.key}={json.dumps(value)}"])


def test_only_the_listed_arms_are_left_out_and_say_precisely_why():
    left = {(e, name): arm.needs for e in IDS for name, arm in load_experiment(e).all_arms().items() if arm.needs}
    assert set(left) == set(NEEDS)
    for key, where in NEEDS.items():
        assert len(left[key]) == 1 and where in left[key][0]


@pytest.mark.parametrize("exp_id", IDS)
def test_runnable_generation_arms_are_understood_by_the_stages(exp_id, tmp_path):
    """An arm without `needs` names only settings the stages implement: its loss and selection mode
    are ones TRAIN has (Track A) or its `track_b` section is a valid Track B configuration whose loss
    is a loop-SD loss (Track B)."""
    spec = load_experiment(exp_id)
    for name, arm in spec.all_arms().items():
        if arm.needs or (arm.driver or spec.driver) not in ("generation", "lineage"):
            continue
        base = base_config(spec.args, arm.args)
        cfg, strategy = load_config(derive(base, tmp_path / name, list(spec.arm_overrides(name))))
        if cfg.track == Track.b:
            tb = trackb.trackb_config(cfg)  # the section travels in the derived run config
            plan = trackb.train_plan(tb, strategy, cfg.base_model)
            assert plan.loss in trackb.LOSSES and not plan.notes, f"{exp_id}/{name}: {plan.notes}"
            assert {s.passes for s in tb.steps()} <= {g.passes for g in tb.replica_groups}
            assert cfg.replicas.urls == tb.urls(tb.student_passes)
        else:
            assert base == BASE and cfg.track_b is None
            settings = train_stage.TrainSettings.from_spec(strategy)  # StageFailure for an unknown loss or mode
            assert settings.loss in train_stage.LOSSES + train_stage.EXTRA_LOSSES
            # SELECT's answer target and tool-trace switch (StageFailure for a value SELECT does not have)
            assert select_stage.answer_target(strategy.select.params) in select_stage.TARGETS
            select_stage.tool_trace_policy(strategy)
            # train.params.opsd / grpo reach the trainer as keyword arguments: it must have them
            for kind, trainer in (("opsd", "rsi.train.opsd:train_opsd"), ("grpo", "rsi.train.grpo:train_grpo")):
                module, _, fn = trainer.partition(":")
                known = inspect.signature(getattr(importlib.import_module(module), fn)).parameters
                unknown = set(strategy.train.params.get(kind) or {}) - set(known)
                assert not unknown, f"{exp_id}/{name}: {trainer} has no argument {sorted(unknown)}"


def test_the_any_solution_arm_of_e2_differs_from_the_control_in_the_target_only(tmp_path):
    spec = load_experiment("E2")
    _, strategy = load_config(derive(BASE, tmp_path / "any", list(spec.arm_overrides("any-solution"))))
    _, control = load_config(derive(BASE, tmp_path / "control", list(spec.arm_overrides("n4000"))))
    assert select_stage.answer_target(strategy.select.params) == select_stage.ANY
    assert select_stage.answer_target(control.select.params) == select_stage.SHORTEST  # the default
    assert {k: v for k, v in strategy.select.params.items() if k != "target"} == control.select.params
    assert strategy.model_copy(update={"select": control.select}) == control


def test_the_jsd_arm_of_e3_trains_with_the_jsd(tmp_path):
    from rsi.train.opsd import check_divergence

    spec = load_experiment("E3")
    _, strategy = load_config(derive(BASE, tmp_path, list(spec.arm_overrides("opsd-jsd"))))
    _, plain = load_config(derive(BASE, tmp_path / "opsd", list(spec.arm_overrides("opsd"))))
    opsd = strategy.train.params["opsd"]
    assert opsd == {"divergence": "jsd", "jsd_beta": 0.5}
    check_divergence(opsd["divergence"], opsd["jsd_beta"], training=True)
    # the arm differs from the reverse-KL opsd arm in the divergence only
    rest = {k: v for k, v in strategy.train.params.items() if k != "opsd"}
    assert rest == plain.train.params and "opsd" not in plain.train.params


STUDENT = "http://127.0.0.1:8010/v1,http://127.0.0.1:8011/v1"
TEACHER = "http://127.0.0.1:8012/v1,http://127.0.0.1:8013/v1"


def ensure(teacher, groups):
    return [*cli.TRACKB_ENSURE, "--student-passes", "1", "--teacher-passes", str(teacher),
            *[w for g in groups for w in ("--expect", g)]]


def test_track_b_arms_carry_their_settings(monkeypatch):
    for v in ("RSI_REPLICA_URLS", "RSI_TRACKB_TEACHER_URLS"):
        monkeypatch.delenv(v, raising=False)
    e5 = load_experiment("E5")
    assert all("--config" in e5.args for _ in e5.all_arms()) and base_config(e5.args).name == "track_b.yaml"
    cmd = cli.experiment_commands(e5, "teacher3", seeds=1)
    # the replica groups are switched to the arm's pass counts and verified on the servers first
    assert cmd == [ensure(3, [f"1={STUDENT}", f"3={TEACHER}"]),
                   ["host", "scripts/run_generation.sh", "--gen", "0", "--run", "E5-teacher3-s0", "--config",
                    "configs/track_b.yaml", "--set", "strategy.train.params.loss=loop_sd", "--set",
                    "strategy.select.min_experiences=1", "--set", "track_b.teacher_passes=3", "--set",
                    "strategy.train.params.rounds=3"]]
    e1 = load_experiment("E1")
    for name in ("passes", "passes-k4", "passes5", "loopcd", "loopcd-w0.5", "loopcd-w2.0"):
        (switch, cmd) = cli.experiment_commands(e1, name, seeds=1)
        assert cmd[cmd.index("--until") + 1] == "VERIFY" and cmd[cmd.index("--config") + 1] == "configs/track_b.yaml"
        assert ("track_b.teach.loopcd.enabled=true" in cmd) == name.startswith("loopcd")
        assert switch == ensure(5, [f"1={STUDENT}", f"5={TEACHER}"]) if name == "passes5" else \
            switch == ensure(3, [f"1={STUDENT}", f"3={TEACHER}"])
    (cmd,) = cli.experiment_commands(e1, "L2-k8", seeds=1)
    assert "--config" not in cmd and cmd[0] == "host"  # the Track A arms are as before


def test_e5_switches_and_verifies_the_teacher_passes_before_every_arm(monkeypatch, capsys):
    """Review 4810811479: 3, 5, 3 teacher passes in the arms' order, each verified before the arm starts;
    then the common evaluation of the 1-pass students and each teacher condition at its own count."""
    monkeypatch.delenv("RSI_REPLICA_URLS", raising=False)
    monkeypatch.setenv("RSI_TRACKB_TEACHER_URLS", "http://127.0.0.1:8012/v1")  # one teacher GPU (serve_trackb.sh up)
    e5 = load_experiment("E5")
    plan = cli.experiment_commands(e5)
    served, arms_at = None, []
    for cmd in plan:
        if cmd[:3] == cli.TRACKB_ENSURE:
            served = int(cmd[cmd.index("--teacher-passes") + 1])
            assert cmd[-4:] == ["--expect", f"1={STUDENT}", "--expect", f"{served}=http://127.0.0.1:8012/v1"]
        elif cmd[1] == "scripts/run_generation.sh":
            assert f"track_b.teacher_passes={served}" in cmd  # every run computes on the count just verified
            arms_at.append((cmd[cmd.index("--run") + 1], served))
    assert [p for run, p in arms_at if run.endswith("-s0")] == [3, 5, 3, 3] and len(arms_at) == 12
    tail = plan[-5:]
    assert tail == [ensure(3, [f"1={STUDENT}", "3=http://127.0.0.1:8012/v1"]),
                    ["host", "scripts/experiments/common_eval.sh", "E5"],
                    ["dev", "python", "-m", "rsi.eval.compare", "experiment", "E5", "--teacher-passes", "3"],
                    ensure(5, [f"1={STUDENT}", "5=http://127.0.0.1:8012/v1"]),
                    ["dev", "python", "-m", "rsi.eval.compare", "experiment", "E5", "--teacher-passes", "5"]]
    assert len(plan) == 4 * 4 + 5  # a switch and three seeds per arm, then the common evaluation
    assert e5.common_eval is not None and e5.common_eval.suites == ("standard",)
    assert cli.main(["experiment", "E5", "--common-eval"]) == 0
    assert capsys.readouterr().out.splitlines()[1] == "host scripts/experiments/common_eval.sh E5"


def test_budgets_follow_the_plan():
    hours = {e: load_experiment(e).budget_gpu_hours for e in IDS[:-1]}
    assert hours == {"E0": 80, "E1": 150, "E2": 120, "E3": 150, "E4": 200, "E5": 200, "E6": 200, "E7": 200,
                     "E8": 1500, "E9": 2400, "E10": 100, "E11": 300}  # E9: 6 x 250 + branch points 6 x 3 x 2 x 25
    assert [load_experiment(e).phase for e in IDS[:-1]] == [1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7, 4]


def test_ablation_matrix_is_generated(monkeypatch):
    monkeypatch.setenv("RSI_EVAL_REPLICA_URLS", "http://e:9/v1")  # the ablation is formal (its arms evaluate in the box)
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
    assert "eval.isolation.enabled=true" in spec.overrides
    # the eval box's lock check, the replica identity check, 13 arms, then the common evaluation of their
    # candidates (rsi.eval.compare)
    assert not any(a.needs for a in arms.values()) and len(cli.experiment_commands(spec, seeds=1)) == 16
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
    # E2-E4, E6, E7 and the ablation are formal like E8 and E9: their arms evaluate in the eval box
    monkeypatch.setenv("RSI_EVAL_REPLICA_URLS", "http://e:9/v1")
    box = ["--set", "eval.isolation.enabled=true"]
    pin = ["--set", 'eval.isolation.replica_urls=["http://e:9/v1"]']
    e2 = load_experiment("E2")
    cmds = cli.experiment_commands(e2, "n8000")
    ids = [*cli.REPLICA_PREFLIGHT, "--eval", "http://e:9/v1", "--train", "http://h:1/v1"]
    assert cmds == [cli.FORMAL_PREFLIGHT, ids] + [
        ["host", "scripts/run_generation.sh", "--gen", str(s), "--run", f"E2-n8000-s{s}", *box, "--set",
         "strategy.curriculum.n_tasks=8000", *pin] for s in range(3)]
    # the lock check, the replica identity check, every arm, then the common evaluation
    assert len(cli.experiment_commands(e2)) == 15 and len(cli.experiment_commands(e2, seeds=1)) == 7
    (_, _, anyone) = cli.experiment_commands(e2, "any-solution", seeds=1)
    assert anyone[-4:-2] == ["--set", "strategy.select.params.target=any"]
    blocked = e2.model_copy(update={"arms": {"only": e2.arms["any-solution"].model_copy(
        update={"control": True, "needs": ("something SELECT lacks",)})}})
    with pytest.raises(NotImplementedError, match="something SELECT lacks"):
        cli.experiment_commands(blocked, "only")
    with pytest.raises(NotImplementedError, match="no arm"):
        cli.experiment_commands(blocked)
    e4 = cli.experiment_commands(load_experiment("E4"), "two-phase", seeds=1)[-1]
    assert "strategy.train.params.loss=srt_then_opsd" in e4
    e7 = cli.experiment_commands(load_experiment("E7"), "random-0.5", seeds=1)[-1]
    assert "strategy.select.params.gradient_mode=random" in e7 and "strategy.select.params.fraction=0.5" in e7
    e10 = cli.experiment_commands(load_experiment("E10"), "edit-k8-r4", seeds=2)
    assert e10 == [["host", "scripts/run_selfwrite.sh", "--run", f"E10-edit-k8-r4-s{s}", "--urls", "http://h:1/v1",
                    "--candidates", "8", "--max-rank", "4"] for s in (0, 1)]
    e3 = cli.experiment_commands(load_experiment("E3"), seeds=1)
    assert len(e3) == 10  # the lock and replica checks, every arm (the JSD one included), the common evaluation
    (_, _, jsd) = cli.experiment_commands(load_experiment("E3"), "opsd-jsd", seeds=1)
    assert "strategy.train.params.opsd.divergence=jsd" in jsd and "--fork-from" not in jsd  # alone: nothing to share
    # dev instruction 2/2 item 2: the arms that differ only after SELECT take ANALYZE..SELECT over from the first
    # arm of their seed; opsd-effort0 changes the standard inference config and computes its own. 7 -> 2 per seed.
    gens = [c for c in e3 if c[:2] == ["host", "scripts/run_generation.sh"]]
    forks = {c[5]: (c[c.index("--fork-from") + 1] if "--fork-from" in c else None) for c in gens}
    assert forks == {"E3-sft-s0": None, "E3-opsd-s0": "E3-sft-s0", "E3-opsd-top64-s0": "E3-sft-s0",
                     "E3-sft-then-opsd-s0": "E3-sft-s0", "E3-opsd-effort0-s0": None, "E3-opsd-jsd-s0": "E3-sft-s0",
                     "E3-grpo-s0": "E3-sft-s0"}
    full_jsd = next(c for c in gens if c[5] == "E3-opsd-jsd-s0")
    assert [w for w in full_jsd if w not in ("--fork-from", "E3-sft-s0")] == jsd
    two = cli.experiment_commands(load_experiment("E3"), seeds=2)
    assert ["host", "scripts/run_generation.sh", "--gen", "1", "--run", "E3-opsd-s1", "--fork-from", "E3-sft-s1"] \
        == next(c for c in two if c[5:6] == ["E3-opsd-s1"])[:8]  # seed 1 forks from seed 1, never across seeds
    with pytest.raises(ConfigError, match="no arm"):
        cli.experiment_commands(e2, "nope")
    e1 = cli.experiment_commands(load_experiment("E1"), "L2-k8", seeds=1)[0]
    assert e1[:7] == ["host", "scripts/run_generation.sh", "--gen", "0", "--run", "E1-L2-k8-s0", "--until"]
    assert e1[7] == "VERIFY" and "strategy.teacher.params.l2_samples=8" in e1
    e0 = cli.experiment_commands(load_experiment("E0"), "public")
    assert e0 == [["dev", "python", "scripts/run_public_bench.py", "--base", "http://h:1/v1", "--half", "gate",
                   "--out", "/data/runs/E0-public-s0"]]  # C_std: inference.standard of configs/base.yaml
    monkeypatch.setenv("RSI_EVAL_REPLICA_URLS", "http://e:9/v1")  # E8 is formal (tests/unit/test_formal_experiments.py)
    e8 = cli.experiment_commands(load_experiment("E8"))
    assert e8[0] == cli.FORMAL_PREFLIGHT and e8[1][:3] == cli.REPLICA_PREFLIGHT
    assert e8[2][:6] == ["host", "scripts/run_lineage.sh", "--run", "E8-lineage", "--gens", "6"]
    assert e8[-1] == ["host", "scripts/experiments/common_eval.sh", "E8"]  # the end point (review 4810811482)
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


def test_the_cost_comparison_computes_one_arm_again_with_sharing_off_and_names_its_file():
    """Dev instruction 2/2, first cost comparisons: `fixed-shared` takes the control's ANALYZE..SELECT over,
    `fixed-unshared` (share_pretrain: false) computes them again under the same conditions; the common
    evaluation is given the experiment file, which is not under configs/experiments."""
    path = str(Path(cli.__file__).resolve().parents[1] / "configs" / "experiments" / "cost" / "COST.yaml")
    spec = load_experiment(path)
    assert spec.id == "COST" and not spec.formal and spec.arms["fixed-unshared"].share_pretrain is False
    plan = cli.experiment_commands(spec, seeds=1, ref=path)
    gens = {c[5]: c for c in plan if c[:2] == ["host", "scripts/run_generation.sh"]}
    forks = {run: (c[c.index("--fork-from") + 1] if "--fork-from" in c else None) for run, c in gens.items()}
    assert forks == {"COST-fixed-s0": None, "COST-adaptive-s0": None, "COST-fixed-shared-s0": "COST-fixed-s0",
                     "COST-fixed-unshared-s0": None}
    assert [w for w in gens["COST-fixed-unshared-s0"] if w != "COST-fixed-unshared-s0"] == \
        [w for w in gens["COST-fixed-s0"] if w != "COST-fixed-s0"]          # the same conditions, run again
    assert plan[-1] == ["host", "scripts/experiments/common_eval.sh", path, "--seeds", "1"]
