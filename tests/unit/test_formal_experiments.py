"""Formal experiments (review 4810501673): an experiment whose conclusion rests on the independent
evaluation (PLAN §4.9) declares `formal: true`, and `rsi experiment` refuses to launch it unless every
arm that runs generations evaluates in the eval box on evaluation replicas of its own."""
from pathlib import Path

import pytest

from rsi import cli
from rsi.orchestrator.config import ConfigError, ExperimentSpec, load_config, load_experiment

REPO = Path(__file__).resolve().parents[2]
TRAIN = "http://127.0.0.1:8000/v1"  # one of configs/base.yaml's replicas
EVAL = "http://127.0.0.1:8100/v1"


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("RSI_REPLICA_URLS", raising=False)
    monkeypatch.delenv(cli.EVAL_REPLICAS_ENV, raising=False)
    return monkeypatch


def test_e8_and_e9_are_formal_and_ask_for_the_eval_box_in_every_arm_that_runs_generations():
    assert load_config(REPO / "configs" / "base.yaml")[0].eval.isolation.enabled is False  # smoke runs: as before
    for exp_id in ("E8", "E9"):
        spec = load_experiment(exp_id)
        assert spec.formal
        for name, arm in spec.all_arms().items():
            runs_generations = (arm.driver or spec.driver) in ("generation", "lineage")
            assert ("eval.isolation.enabled=true" in spec.arm_overrides(name)) == runs_generations, (exp_id, name)
    assert not load_experiment("E1").formal  # the default


def test_a_formal_experiment_is_refused_without_evaluation_replicas_of_its_own(env):
    e9 = load_experiment("E9")
    with pytest.raises(ConfigError, match="E9 is formal") as e:
        cli.experiment_commands(e9)
    assert "arm evolving: no evaluation replicas" in str(e.value) and "arm fixed: no evaluation replicas" in str(e.value)
    assert "branch-points" not in str(e.value)  # a host arm runs no gate
    # the evaluation replicas must not be the servers that generate and train
    env.setenv(cli.EVAL_REPLICAS_ENV, f"{EVAL},{TRAIN}")
    with pytest.raises(ConfigError, match=f"the evaluation replicas {TRAIN} also generate and train"):
        cli.experiment_commands(e9)
    env.setenv("RSI_REPLICA_URLS", "http://h:1/v1")  # the replicas of this launch replace the config's
    assert cli.formal_problems(e9, ["evolving"]) == []
    env.setenv("RSI_REPLICA_URLS", EVAL)
    assert cli.formal_problems(e9, ["evolving"]) == [f"arm evolving: the evaluation replicas {EVAL} also generate and train"]


def test_a_formal_experiment_starts_with_the_lock_check_and_pins_its_evaluation_replicas(env, tmp_path):
    env.setenv(cli.EVAL_REPLICAS_ENV, f"{EVAL}, http://127.0.0.1:8101/v1")
    cmds = cli.experiment_commands(load_experiment("E9"))
    assert cmds[0] == ["preflight", "scripts/eval_isolation.sh", "probe"] == cli.FORMAL_PREFLIGHT
    pin = f'eval.isolation.replica_urls=["{EVAL}", "http://127.0.0.1:8101/v1"]'
    lineage = [c for c in cmds if c[:2] == ["host", "scripts/run_lineage.sh"]]
    assert len(lineage) == 2 and all(c[-2:] == ["--set", pin] and "eval.isolation.enabled=true" in c for c in lineage)
    (branch,) = [c for c in cmds if "scripts/experiments/l2_branch.sh" in c]
    assert pin not in branch and branch[branch.index("--gens") + 1] == "1 2 3 4 5 6"
    # the run configuration an arm gets from these overrides does evaluate in the box, on those replicas
    from rsi.pipeline.runconfig import derive
    sets = [w for w in lineage[0] if "=" in w]
    cfg, _ = load_config(derive(REPO / "configs" / "base.yaml", tmp_path, sets))
    assert cfg.eval.isolation.enabled and cfg.eval.isolation.replica_urls == (EVAL, "http://127.0.0.1:8101/v1")
    # one arm alone: the same check and the same lock check first
    assert cli.experiment_commands(load_experiment("E8"), "single-generation")[0] == cli.FORMAL_PREFLIGHT
    # an experiment that is not formal is launched as before: no lock check, nothing added
    e1 = cli.experiment_commands(load_experiment("E1"), "L2-k8", seeds=1)
    assert e1 == [["host", "scripts/run_generation.sh", "--gen", "0", "--run", "E1-L2-k8-s0", "--until", "VERIFY",
                   "--set", "strategy.teacher.params.adaptive_start=false", "--set",
                   "strategy.teacher.params.start_level=2", "--set", "strategy.teacher.params.max_level=2", "--set",
                   "strategy.teacher.params.l2_samples=8"]]


def test_the_mechanism_is_generic_any_experiment_can_declare_itself_formal(env, tmp_path):
    """What another experiment (E3) does to become formal: `formal: true` plus
    eval.isolation.enabled=true for its generation arms."""
    # E2 without its own isolation override (E2 itself is formal: tests/unit/test_eval_compare.py)
    data = load_experiment("E2").model_dump(mode="json") | {"id": "X1", "formal": True, "overrides": [],
                                                             "common_eval": None}
    spec = ExperimentSpec.model_validate(data)
    env.setenv(cli.EVAL_REPLICAS_ENV, EVAL)
    problems = cli.formal_problems(spec, ["n1000", "n4000"])
    assert problems == ["arm n1000: eval.isolation.enabled is false", "arm n4000: eval.isolation.enabled is false"]
    with pytest.raises(ConfigError, match="X1 is formal"):
        cli.experiment_commands(spec, "n1000", seeds=1)
    spec = ExperimentSpec.model_validate(data | {"overrides": [*data["overrides"], "eval.isolation.enabled=true"]})
    pre, ids, run = cli.experiment_commands(spec, "n1000", seeds=1)
    assert pre == cli.FORMAL_PREFLIGHT and run[-1] == f'eval.isolation.replica_urls=["{EVAL}"]'
    base_urls = ",".join(load_config(REPO / "configs" / "base.yaml")[0].replicas.urls)  # TRAIN is one of them
    assert ids == [*cli.REPLICA_PREFLIGHT, "--eval", EVAL, "--train", base_urls] and TRAIN in base_urls
    # or the replicas in the configuration itself instead of the environment
    env.delenv(cli.EVAL_REPLICAS_ENV)
    pinned = ExperimentSpec.model_validate(data | {"overrides": [
        *data["overrides"], "eval.isolation.enabled=true", f'eval.isolation.replica_urls=["{EVAL}"]']})
    assert cli.formal_problems(pinned, ["n1000"]) == []
    with pytest.raises(ValueError):
        ExperimentSpec.model_validate(data | {"formal": "maybe"})


def test_rsi_experiment_says_so_and_refuses(env, capsys):
    assert cli.main(["experiment", "E8", "--list"]) == cli.EXIT_OK
    assert "formal: the arms that run generations evaluate in the eval box" in capsys.readouterr().out
    assert cli.main(["experiment", "E8"]) == cli.EXIT_ERROR
    out = capsys.readouterr()
    assert out.out == "" and "E8 is formal" in out.err and cli.EVAL_REPLICAS_ENV in out.err
    env.setenv(cli.EVAL_REPLICAS_ENV, EVAL)
    assert cli.main(["experiment", "E8"]) == cli.EXIT_OK
    assert capsys.readouterr().out.splitlines()[0] == "preflight scripts/eval_isolation.sh probe"
