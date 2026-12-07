"""Stages that work in two containers: persisted sub-steps, hand-over, re-entry, crash inside a sub-step."""
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from rsi.orchestrator.budget import Allotment, BudgetLedger, GenerationBudget
from rsi.orchestrator.config import RunConfig, StrategySpec, StrategyStore
from rsi.orchestrator.fakes import FakeScript, FakeStages, SimulatedCrash
from rsi.orchestrator.stages import (
    STATE_ORDER, NeedsContainer, StageContext, State, SubSteps, TrainOutput,
)
from rsi.orchestrator.state_machine import (
    EXIT_NEEDS_CONTAINER, ContainerHandoff, GenerationRunner, GenStatus, gen_dir, pending_container,
    read_envelope, read_handoff,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import CkptStatus, Track

REPO = Path(__file__).resolve().parents[2]
STRATEGY = StrategySpec.model_validate({
    "curriculum": {"n_tasks": 100, "difficulty": 0.6, "fallback_difficulty": 0.3},
    "teacher": {"b_max_tokens": 1000},
    "select": {"min_experiences": 10},
    "train": {"learning_rate": 1e-4},
})
ALL = [s.value for s in STATE_ORDER]
# gradient selection and two on-policy rounds: train, dev, train, dev, then a step that runs anywhere
SUBSTEPS = (("train", "select"), ("dev", "rollouts1"), ("train", "fit1"), ("dev", "probe1"),
            ("dev", "rollouts2"), ("train", "fit2"), ("dev", "probe2"), ("any", "finish"))
NAMES = [name for _, name in SUBSTEPS]
QUIET = {"TRAIN": [0, 0]}  # the fake TRAIN then charges through its sub-steps only (1 GPU-s each)


def make(root, script=None, container=None, wrap=None):
    cfg = RunConfig.model_validate({
        "data_root": str(root), "base_model": "tiny", "stage_set": "fake",
        "replicas": {"urls": ["http://127.0.0.1:1/v1"]},
        "inference": {"standard": {"reasoning_effort": "medium", "max_tokens": 64}},
        "gate": {"items_per_domain": 5, "seeds_per_item": 3}, "strategy": "unused.yaml",
    })
    reg, art = Registry(root), ArtifactStore(root)
    fake = FakeStages(art, StrategyStore(root), script)
    stages = fake.bundle() if wrap is None else wrap(fake.bundle())
    runner = GenerationRunner(config=cfg, strategy=STRATEGY, stages=stages, registry=reg, artifacts=art,
                              version="v1", container=container)
    runner.bootstrap_base()
    return runner, fake


def log(root, gen=0):
    return [json.loads(x) for x in (gen_dir(root, gen) / "run_log.jsonl").read_text().splitlines()]


def drive(root, script, start="train", until=None, max_hops=20):
    """What scripts/run_generation.sh does: the same command in alternating containers until it returns."""
    container, hops, ran = start, [], []
    for _ in range(max_hops):
        runner, fake = make(root, script, container)
        try:
            res = runner.run(0, until=until)
        except ContainerHandoff as h:
            assert h.code == EXIT_NEEDS_CONTAINER and h.container != container
            assert h.result.status == GenStatus.needs_container
            hops.append((container, h.container))
            ran.append((container, list(fake.substep_calls.elements())))
            container = h.container
            continue
        finally:
            runner.registry.close()
        ran.append((container, list(fake.substep_calls.elements())))
        return res, hops, ran
    raise AssertionError("the containers kept handing over")


# ---------------------------------------------------------------- SubSteps

def _budget(tmp_path):
    return GenerationBudget(Allotment(), {}, BudgetLedger(tmp_path / "budget.jsonl")).open("TRAIN", "h")


def test_substep_runs_once_and_returns_the_recorded_result(tmp_path):
    budget = _budget(tmp_path)
    steps = SubSteps(tmp_path / "s", "train", budget)
    calls = []

    def fit():
        calls.append(1)
        budget.charge(gpu_s=2.5, tokens=7)
        return {"sha": "abc", "pair": (1, 2)}

    first = steps.run("fit", fit, container="train")
    assert first == {"sha": "abc", "pair": [1, 2]}  # as JSON gives it back, already on the first call
    again = SubSteps(tmp_path / "s", "dev", _budget(tmp_path))  # another process, the other container
    assert again.run("fit", fit, container="train") == first and len(calls) == 1
    assert again.done("fit") and again.result("fit") == first and again.names() == ["fit"]
    assert again.usage() == (2.5, 7)  # the cost is recorded with the sub-step
    assert not again.done("other")
    with pytest.raises(KeyError):
        again.result("other")
    with pytest.raises(ValueError, match="bad sub-step name"):
        steps.run("a/b", lambda: 1)


def test_substep_in_the_wrong_container_asks_for_the_right_one_before_doing_anything(tmp_path):
    steps = SubSteps(tmp_path / "s", "dev")
    with pytest.raises(NeedsContainer) as err:
        steps.run("fit", lambda: pytest.fail("must not run here"), container="train")
    assert err.value.container == "train" and "sub-step fit" in str(err.value)
    assert not isinstance(err.value, Exception)  # no `except Exception` on the way up can swallow it
    assert steps.run("anywhere", lambda: 1) == 1 and steps.names() == ["anywhere"]
    unbound = SubSteps(tmp_path / "u", None)  # one process for everything
    assert unbound.run("fit", lambda: 2, container="train") == 2 and unbound.run("probe", lambda: 3, container="dev") == 3
    with pytest.raises(ValueError):
        NeedsContainer("gpu")


def test_a_crash_inside_a_substep_records_nothing(tmp_path):
    steps = SubSteps(tmp_path / "s", None)
    steps.run("one", lambda: 1)

    def dies():
        (tmp_path / "leftover").write_text("partial")
        raise SimulatedCrash("two")

    with pytest.raises(SimulatedCrash):
        steps.run("two", dies)
    assert steps.names() == ["one"] and list((tmp_path / "s").glob("*.tmp")) == []
    assert steps.run("two", lambda: 2) == 2 and steps.names() == ["one", "two"]
    with pytest.raises(TypeError):  # a result that is not JSON is refused, not half-written
        steps.run("three", lambda: {1, 2})
    assert steps.names() == ["one", "two"]


def test_a_context_with_another_work_dir_has_its_own_substeps(tmp_path):
    ctx = StageContext(gen=0, state=State.META, track=Track.a, parent_ckpt="p", best_ancestor_ckpt="p",
                       strategy_id="s", seed=0, code_version="v", input_hash="h", work_dir=tmp_path / "meta",
                       budget=_budget(tmp_path), container="dev")
    trial = dataclasses.replace(ctx, work_dir=tmp_path / "meta" / "trials" / "t1")
    assert ctx.steps.run("fit", lambda: "outer") == "outer"
    assert trial.steps.run("fit", lambda: "trial") == "trial" and trial.steps.container == "dev"
    assert ctx.steps.result("fit") == "outer"


# ------------------------------------------------- state machine: hand-over

@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    """The same generation done by one process that is not bound to a container."""
    runner, fake = make(tmp_path_factory.mktemp("baseline"), FakeScript(train_substeps=SUBSTEPS, usage=QUIET))
    res = runner.run(0)
    assert res.status == GenStatus.promoted and list(fake.substep_calls.elements()) == NAMES
    return res


def test_containers_alternate_until_the_stage_completes(tmp_path, baseline):
    script = FakeScript(train_substeps=SUBSTEPS, usage=QUIET)
    until, hops, ran = drive(tmp_path, script, start="train", until=State.TRAIN)
    assert until.status == GenStatus.paused
    assert hops == [("train", "dev"), ("dev", "train"), ("train", "dev"), ("dev", "train"), ("train", "dev")]
    assert ran == [("train", ["select"]), ("dev", ["rollouts1"]), ("train", ["fit1"]),
                   ("dev", ["probe1", "rollouts2"]), ("train", ["fit2"]), ("dev", ["probe2", "finish"])]
    assert pending_container(Registry(tmp_path), 0) is None and read_handoff(tmp_path, 0) is None

    res, hops, ran = drive(tmp_path, script, start="dev")  # BUILD .. META, in the dev container
    assert res.status == GenStatus.promoted and hops == [] and ran == [("dev", [])]
    # the same records as one unbound process produces: the usage of all six processes is in TRAIN's envelope
    assert res.outputs == baseline.outputs and res.candidate_ckpt == baseline.candidate_ckpt
    art = ArtifactStore(tmp_path)
    assert read_envelope(art, res.outputs["TRAIN[lr_scale=1]"])["usage"] == {"gpu_s": 8.0, "tokens": 0}
    reg = Registry(tmp_path)
    assert reg.get(type(_ckpt(reg, res)), res.candidate_ckpt).train_budget_gpu_s == 8.0

    events = log(tmp_path)
    handoffs = [e for e in events if e["event"] == "handoff"]
    assert [(e["label"], e["container"]) for e in handoffs] == [("TRAIN[lr_scale=1]", c) for _, c in
                                                                [("train", "dev"), ("dev", "train")] * 2 + [("train", "dev")]]
    ends = [e["status"] for e in events if e["event"] == "generation_end"]
    assert ends == ["needs_container"] * 5 + ["paused", "promoted"]
    starts = [e for e in events if e["event"] == "start" and e["state"] == "TRAIN"]
    assert [e["container"] for e in starts] == ["train", "dev", "train", "dev", "train", "dev"]
    assert [e.get("resumed_after_handoffs") for e in starts] == [None, 1, 2, 3, 4, 5]
    assert [s for s, _, _ in reg.done_states(0)] == ALL  # every state exactly once


def _ckpt(reg, res):
    from rsi.orchestrator.generation import Lineage

    return Lineage(reg).checkpoint(res.candidate_ckpt)


def test_handover_is_visible_while_it_is_pending(tmp_path):
    script = FakeScript(train_substeps=SUBSTEPS, usage=QUIET)
    runner, fake = make(tmp_path, script, "dev")
    with pytest.raises(ContainerHandoff) as err:  # the dev container gets as far as TRAIN's first sub-step
        runner.run(0)
    h = err.value
    assert (h.state, h.label, h.container, h.code) == (State.TRAIN, "TRAIN[lr_scale=1]", "train", 75)
    assert "TRAIN[lr_scale=1] continues in the train container" in str(h) and fake.calls["BUILD"] == 0
    assert [e.label for e in h.result.executions][-1] == "SELECT[round=0]" and h.result.candidate_ckpt is None
    assert "TRAIN" not in [s for s, _, _ in runner.registry.done_states(0)]
    pointer = read_handoff(tmp_path, 0)
    assert (pointer["state"], pointer["container"], pointer["from"]) == ("TRAIN", "train", "dev")
    assert pending_container(runner.registry, 0) == "train"
    with pytest.raises(ContainerHandoff):  # the same container again: nothing to do here, the same answer
        runner.run(0)
    assert not fake.substep_calls


def test_crash_in_the_middle_of_a_substep_reruns_only_that_substep(tmp_path, baseline):
    crashing = FakeScript(train_substeps=SUBSTEPS, usage=QUIET, crash_in_substep="rollouts2")
    runner, fake = make(tmp_path, crashing, "train")
    with pytest.raises(ContainerHandoff):
        runner.run(0)
    runner.registry.close()
    runner, fake = make(tmp_path, crashing, "dev")
    with pytest.raises(ContainerHandoff):
        runner.run(0)
    runner.registry.close()
    runner, fake = make(tmp_path, crashing, "train")
    with pytest.raises(ContainerHandoff):
        runner.run(0)
    runner.registry.close()
    runner, fake = make(tmp_path, crashing, "dev")
    with pytest.raises(SimulatedCrash):  # probe1 completes, then the process dies inside rollouts2
        runner.run(0)
    assert list(fake.substep_calls.elements()) == ["probe1", "rollouts2"]
    work = next((tmp_path / "work" / "gen_0000").glob("TRAIN-*"))
    assert SubSteps(work / "substeps").names() == ["select", "rollouts1", "fit1", "probe1"]
    runner.registry.close()

    res, hops, ran = drive(tmp_path, FakeScript(train_substeps=SUBSTEPS, usage=QUIET), start="dev")
    assert ran == [("dev", ["rollouts2"]), ("train", ["fit2"]), ("dev", ["probe2", "finish"])]
    assert res.status == GenStatus.promoted and res.candidate_ckpt == baseline.candidate_ckpt  # the same adapter
    # What the crashed process charged (probe1, and rollouts2 up to the crash) is not in the envelope, as
    # for any crashed stage execution; it is in the ledger, which the checkpoint's budget is taken from.
    env = read_envelope(ArtifactStore(tmp_path), res.outputs["TRAIN[lr_scale=1]"])
    assert env["usage"]["gpu_s"] == 7.0
    assert _ckpt(Registry(tmp_path), res).train_budget_gpu_s == 9.0


def test_process_killed_inside_a_substep_and_exit_status_of_the_cli(tmp_path):
    """Through the real command line: exit status 75 asks for the other container."""
    conf = tmp_path / "conf"
    (conf / "strategy").mkdir(parents=True)
    base = yaml.safe_load((REPO / "configs" / "base.yaml").read_text())
    base["budgets"] = {"generation": {"gpu_s": 1000}}
    (conf / "base.yaml").write_text(yaml.safe_dump(base))
    (conf / "strategy" / "default.yaml").write_text((REPO / "configs" / "strategy" / "default.yaml").read_text())
    root = tmp_path / "data"
    steps = [["train", "fit1"], ["dev", "probe1"], ["train", "fit2"]]

    def rsi(container, *argv, **script):
        env = {k: v for k, v in os.environ.items() if k not in ("RSI_FAKE_SCRIPT", "RSI_CONTAINER")}
        env.update(RSI_CODE_VERSION="itest", PYTHONPATH=str(REPO), RSI_CONTAINER=container,
                   RSI_FAKE_SCRIPT=json.dumps({"train_substeps": steps, **script}))
        return subprocess.run([sys.executable, "-m", "rsi.cli", "--config", str(conf / "base.yaml"), "--data-root",
                               str(root), "--stages", "fake", *argv], env=env, cwd=REPO, capture_output=True,
                              text=True, timeout=120)

    p = rsi("dev", "run", "--gen", "0", "--until", "SELECT")
    assert p.returncode == 0, p.stderr
    p = rsi("train", "run", "--gen", "0", "--until", "TRAIN")
    assert p.returncode == EXIT_NEEDS_CONTAINER == 75, p.stderr
    assert "TRAIN[lr_scale=1] continues in the dev container" in p.stderr
    p = rsi("dev", "run", "--gen", "0", "--until", "TRAIN", crash_in_substep="probe1", crash_mode="exit")
    assert p.returncode == 70  # killed inside probe1
    p = rsi("dev", "run", "--gen", "0", "--until", "TRAIN")
    assert p.returncode == 75, p.stderr
    p = rsi("train", "run", "--gen", "0", "--until", "TRAIN")
    assert p.returncode == 0 and "generation 0: paused" in p.stdout, p.stderr
    p = rsi("dev", "run", "--gen", "0")
    assert p.returncode == 0 and "generation 0: promoted" in p.stdout, p.stderr
    work = next((root / "work" / "gen_0000").glob("TRAIN-*"))
    recs = [json.loads((work / "substeps" / f"{n}.json").read_text()) for n in ("fit1", "probe1", "fit2")]
    assert [(r["seq"], r["container"], r["usage"]["gpu_s"]) for r in recs] == [(0, "train", 1.0), (1, "dev", 1.0),
                                                                               (2, "train", 1.0)]


def test_a_stage_cannot_ask_for_the_container_it_is_in_or_hand_over_from_an_unbound_process(tmp_path):
    def asks_for(container):
        def wrap(stages):
            def train(ctx, inp):
                raise NeedsContainer(container, "confused")
            return dataclasses.replace(stages, train=train)
        return wrap

    runner, _ = make(tmp_path / "a", container="train", wrap=asks_for("train"))
    with pytest.raises(RuntimeError, match="asked for the train container while running in it"):
        runner.run(0)
    runner, _ = make(tmp_path / "b", container=None, wrap=asks_for("dev"))
    with pytest.raises(RuntimeError, match="not bound to one"):
        runner.run(0)
    with pytest.raises(ValueError, match="unknown container"):
        make(tmp_path / "c", container="gpu")


def test_replay_reports_a_stage_that_would_leave_the_container(tmp_path):
    runner, _ = make(tmp_path / "data", FakeScript(train_substeps=SUBSTEPS, usage=QUIET))
    runner.run(0)
    runner.registry.close()
    bound, _ = make(tmp_path / "data", FakeScript(train_substeps=SUBSTEPS, usage=QUIET), container="dev")
    (rep,) = bound.replay(0, State.TRAIN, tmp_path / "scratch")
    assert not rep["match"] and "needs the train container" in rep["differences"][0]
    unbound, _ = make(tmp_path / "data", FakeScript(train_substeps=SUBSTEPS, usage=QUIET))
    (rep,) = unbound.replay(0, State.TRAIN, tmp_path / "scratch2")
    assert rep["match"]


# ------------------------------------- candidate registered when TRAIN completes

def with_hashes(stages):
    """A trainer that already knows the hashes of the served model (an adapter checkpoint)."""
    inner = stages.train

    def train(ctx, inp):
        out = inner(ctx, inp)
        return out.model_copy(update={"master_hash": f"m-{out.adapter_hash}", "served_hash": f"s-{out.adapter_hash}"})

    def build(ctx, inp):
        out = stages.build(ctx, inp)
        return out.model_copy(update={"master_hash": f"m-{inp.adapter_hash}", "served_hash": f"s-{inp.adapter_hash}"})

    return dataclasses.replace(stages, train=train, build=build)


def test_candidate_is_registered_when_train_completes(tmp_path):
    runner, fake = make(tmp_path, wrap=with_hashes)
    res = runner.run(0, until=State.TRAIN)
    assert res.status == GenStatus.paused and fake.calls["BUILD"] == 0
    ck = runner.lineage.checkpoint(res.candidate_ckpt)
    assert runner.lineage.status(ck.ckpt_id) == CkptStatus.candidate and ck.train_budget_gpu_s == 1.0
    assert ck.served_hash == f"s-{ck.adapter_hash}" and ck.parent_id == res.parent_ckpt
    assert [e.kind.value for e in runner.lineage.events()] == ["registered", "promoted", "registered"]
    registered = [e for e in log(tmp_path) if e["event"] == "candidate_registered"]
    assert [e["ckpt"] for e in registered] == [ck.ckpt_id]

    done = runner.run(0)  # BUILD agrees with TRAIN: no second registration, then promoted
    assert done.status == GenStatus.promoted and done.candidate_ckpt == ck.ckpt_id == done.current_ckpt
    kinds = [e.kind.value for e in runner.lineage.events()]
    assert kinds == ["registered", "promoted", "registered", "inherited", "promoted"]
    assert len([e for e in log(tmp_path) if e["event"] == "candidate_registered"]) == 1


def test_diverged_attempt_counts_in_the_budget_of_a_candidate_registered_at_train(tmp_path):
    runner, fake = make(tmp_path, FakeScript(diverge_at_lr_scale=1.0), wrap=with_hashes)
    res = runner.run(0, until=State.TRAIN)
    assert fake.calls["TRAIN"] == 2 and runner.lineage.checkpoint(res.candidate_ckpt).train_budget_gpu_s == 2.0


def test_build_that_disagrees_with_the_registered_candidate_fails_the_generation(tmp_path):
    def wrap(stages):
        stages = with_hashes(stages)
        build = stages.build
        return dataclasses.replace(stages, build=lambda ctx, inp: build(ctx, inp).model_copy(
            update={"served_hash": "something-else"}))

    runner, fake = make(tmp_path, wrap=wrap)
    base = runner.lineage.current(Track.a)
    res = runner.run(0)
    assert res.status == GenStatus.failed and "the adapter changed between TRAIN and BUILD" in res.detail
    assert res.current_ckpt == base and fake.calls["EVAL"] == 0
    assert runner.lineage.status(res.candidate_ckpt) == CkptStatus.candidate


def test_train_output_without_hashes_is_registered_after_build_as_before(tmp_path):
    runner, _ = make(tmp_path)
    res = runner.run(0, until=State.TRAIN)
    assert res.candidate_ckpt is None and len(runner.lineage.events()) == 2
    res = runner.run(0, until=State.BUILD)
    assert res.candidate_ckpt is not None and runner.lineage.status(res.candidate_ckpt) == CkptStatus.candidate
    assert TrainOutput(adapter_hash="a", adapter_path="p").master_hash is None
