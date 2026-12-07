"""Role overrides, strategy files <-> rsi.meta strategies, and the host-driven META stage."""
import dataclasses
import json
import random
from pathlib import Path

import pytest
import yaml

from rsi.eval.holdout_gen import generate
from rsi.meta.controller import MetaDecision, MetaTrialResult
from rsi.meta.guard import MetaDevGuard
from rsi.meta.stage import MetaInheritance
from rsi.meta.strategy_schema import SPACE, WHITELIST, SchemaError
from rsi.orchestrator.budget import Allotment, BudgetLedger, Usage
from rsi.orchestrator.config import (
    ConfigError, RolesConfig, StrategySpec, StrategyStore, load_config, load_strategy,
)
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.promoter import load_results
from rsi.orchestrator.stages import MetaInput, MetaOutput, PromoteInput, StageFailure, State
from rsi.orchestrator.state_machine import GenerationRunner, GenStatus, gen_dir
from rsi.pipeline import build_stages
from rsi.pipeline import meta as pm
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime, role_ckpt
from rsi.pipeline.testing import (
    META_PROPOSAL, FakeTrainer, ModelPool, finish_meta_trials, make_ctx, scripted,
)
from rsi.pipeline.train import TrainSettings
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Checkpoint, Role, Task, Track

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "configs" / "base.yaml"
META_ON = ["strategy.meta.enabled=true", "budgets.generation.gpu_s=36000", "budgets.stages={}",
           "inference.standard.max_tokens=1000"]


# ------------------------------------------------------------------ roles (run config)

def test_roles_default_to_the_parent_and_do_not_change_the_result_hash(tmp_path):
    cfg, _ = load_config(BASE)
    ctx = make_ctx(tmp_path, State.TEACH, parent="P", strategy_id="s")
    assert cfg.roles == RolesConfig() and all(role_ckpt(cfg, ctx, r) == "P" for r in ("student", "teacher", "proposer"))
    over, _ = load_config(derive(BASE, tmp_path / "c", ["roles.teacher=g0003-abc", "roles.proposer=g0003-abc"]))
    assert role_ckpt(over, ctx, "teacher") == role_ckpt(over, ctx, Role.teacher) == "g0003-abc"
    assert role_ckpt(over, ctx, "student") == "P" and over.roles.overridden() == {
        "teacher": "g0003-abc", "proposer": "g0003-abc"}
    assert over.result_hash() != cfg.result_hash()  # a role override changes what the stages compute
    assert cfg.result_hash() == cfg.model_copy(update={"roles": RolesConfig()}).result_hash()
    with pytest.raises(KeyError, match="unknown role"):
        role_ckpt(cfg, ctx, "selector")
    for bad in ("roles.judge=x", "roles.teacher=two words", "roles.teacher=''"):
        with pytest.raises(ConfigError):
            derive(BASE, tmp_path / "bad", [bad])


# ----------------------------------------------------- strategy file <-> meta Strategy

def test_default_strategy_id_is_unchanged_by_the_meta_section(tmp_path):
    spec = load_strategy(REPO / "configs" / "strategy" / "default.yaml")
    d = spec.model_dump(mode="json")
    assert d.pop("meta")["enabled"] is False
    from rsi.store.schemas import content_hash
    assert spec.strategy_id == content_hash(d)  # what the id was before the section existed
    on = StrategySpec.model_validate(spec.model_dump(mode="json") | {"meta": {"enabled": True}})
    assert on.strategy_id != spec.strategy_id
    store = StrategyStore(tmp_path)
    assert store.get(store.put(on)) == on and store.get(store.put(spec)) == spec


def test_every_whitelisted_field_round_trips_through_a_strategy_file(tmp_path):
    base = load_strategy(REPO / "configs" / "strategy" / "default.yaml")
    assert pm.strategy_of(base) == SPACE.default()
    rng = random.Random(1)
    for i in range(40):
        s = SPACE.sample(rng)
        path = tmp_path / f"s{i}.yaml"
        spec = pm.strategy_to_file(base, s, path)
        assert load_strategy(path) == spec and load_strategy(path).strategy_id == spec.strategy_id
        assert pm.strategy_from_file(path) == s
        assert spec.parent_id == base.strategy_id and spec.meta == base.meta
        # every whitelisted field has a place in the file: a typed field or params
        d = yaml.safe_load(path.read_text())
        assert d["curriculum"]["n_tasks"] == s["curriculum.n_proposals"]
        assert d["teacher"]["b_max_tokens"] == s["teacher.max_tokens_per_task"]
        assert d["train"]["learning_rate"] == s["train.learning_rate"]
        for name in WHITELIST:
            section, key = name.split(".", 1)
            if name not in ("curriculum.n_proposals", "teacher.max_tokens_per_task", "train.learning_rate"):
                assert d[section]["params"].get(key, WHITELIST[name].default) == s[name], name
    assert pm.spec_with(base, SPACE.default()) is base


def test_names_the_stages_read_are_kept_in_step(tmp_path):
    base = load_strategy(REPO / "configs" / "strategy" / "default.yaml")
    s = SPACE.apply(SPACE.default(), {"teacher.l2_samples": 8, "teacher.l3_revisions": 2,
                                      "curriculum.mix_induction": 0})
    spec = pm.spec_with(base, s)
    assert spec.teacher.params["k_schedule"] == [4, 8] and spec.teacher.params["max_revisions"] == 2
    assert spec.curriculum.params["kinds"] == ["deduction", "abduction"]
    # and they are read back when a hand-written file has only those names (as run g0a's does)
    hand = StrategySpec.model_validate(base.model_dump(mode="json") | {
        "teacher": {"b_max_tokens": 200000, "params": {"k_schedule": [4, 8], "max_revisions": 1}},
        "train": {"learning_rate": 1e-4, "params": {"rank": 8, "epochs": 2}},
        "curriculum": base.curriculum.model_dump(mode="json") | {"params": {"kinds": ["deduction"]}}})
    got = pm.strategy_of(hand)
    assert (got["teacher.l2_samples"], got["teacher.l3_revisions"]) == (8, 1)
    assert (got["curriculum.mix_deduction"], got["curriculum.mix_abduction"]) == (1, 0)
    # the LoRA rank is a setting of the lineage: no strategy field, and whatever META writes leaves it alone
    assert not any("rank" in name for name in got.values)
    changed = pm.spec_with(hand, SPACE.apply(got, {"train.loss": "grpo", "teacher.max_level": 4,
                                                   "select.gradient_mode": "lora"}))
    assert changed.train.params == {"rank": 8, "epochs": 2, "loss": "grpo"}
    assert changed.teacher.params == {"k_schedule": [4, 8], "max_revisions": 1, "l2_samples": 8, "l3_revisions": 1,
                                      "max_level": 4}
    assert changed.select.params["gradient_mode"] == "lora"
    # ... and what TRAIN and the ladder make of the file is what META meant
    cfg = TrainSettings.from_spec(changed)
    assert (cfg.loss, cfg.rank, cfg.gradient_mode) == ("grpo", 8, "lora")
    assert TrainSettings.from_spec(hand).gradient_mode == got["select.gradient_mode"] == "none"
    back = pm.spec_with(changed, SPACE.apply(pm.strategy_of(changed), {"select.gradient_mode": "none"}))
    assert TrainSettings.from_spec(back).gradient_mode == "none" and back.select.params["gradient_mode"] == "none"
    with pytest.raises(SchemaError):  # a schedule the space cannot hold: no search from it
        pm.strategy_of(StrategySpec.model_validate(base.model_dump(mode="json") | {
            "teacher": {"b_max_tokens": 200000, "params": {"k_schedule": [2, 3]}}}))


# A value other than the default for every whitelist field, and what has to be set with it for
# the field to act (strategy_schema.WHITELIST: select.w_* only with gradient selection).
OTHER_VALUE = {
    "curriculum.mix_deduction": 3, "curriculum.mix_abduction": 2, "curriculum.mix_induction": 0,
    "curriculum.pass_rate_low": 0.3, "curriculum.pass_rate_high": 0.8, "curriculum.n_proposals": 1000,
    "teacher.start_level": 1, "teacher.max_level": 4, "teacher.l2_samples": 8, "teacher.l3_revisions": 5,
    "teacher.max_tokens_per_task": 50_000,
    "select.w_align": 0.5, "select.w_novelty": 0.1, "select.w_brevity": 0.75, "select.w_redundancy": 0.2,
    "select.w_harm": 0.9, "select.fraction": 0.5, "select.gradient_mode": "random_projection",
    "train.loss": "grpo", "train.learning_rate": 3e-5, "train.steps_per_round": 100, "train.rounds": 6,
    "train.top_k": 64, "stop.patience": 4,
}
NEEDS = {f"select.w_{w}": {"select.gradient_mode": "lora"} for w in ("align", "novelty", "brevity", "redundancy", "harm")}


def stage_readers():
    """Whitelist field -> the value the stage that uses it takes from a strategy file, computed by that
    stage's own code (the typed fields go to the stage input unchanged: rsi.orchestrator.state_machine)."""
    import types

    from rsi.meta.strategy_schema import TASK_KINDS
    from rsi.pipeline import analyze, propose, teach
    from rsi.pipeline.train import grad_select_params
    from rsi.store.schemas import InferenceConfig

    std = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
    rt = types.SimpleNamespace(standard=std, verify_concurrency=1)

    def mix(kind):
        def read(spec):
            cfg = propose.azr_config(rt, dict(spec.curriculum.params), std, "")
            return (cfg.kind_weights or dict.fromkeys(cfg.kinds, 1.0)).get(kind, 0.0)
        return read

    def ladder(attr):
        return lambda spec: attr(teach.ladder_policy(rt, dict(spec.teacher.params)))

    def train(attr):
        return lambda spec: getattr(TrainSettings.from_spec(spec), attr)

    def weight(w):  # None: no gradient selection, the weights are not used
        return lambda spec: (grad_select_params(spec.select.params) or {}).get(f"w_{w}")

    return {
        **{f"curriculum.mix_{k}": mix(k) for k in TASK_KINDS},
        "curriculum.pass_rate_low": lambda spec: analyze.difficulty_controller(spec).band[0],
        "curriculum.pass_rate_high": lambda spec: analyze.difficulty_controller(spec).band[1],
        # PROPOSE: `n_proposals` of the params, else the stage input's n_tasks (the typed field)
        "curriculum.n_proposals": lambda spec: int(spec.curriculum.params.get("n_proposals", spec.curriculum.n_tasks)),
        "teacher.start_level": ladder(lambda p: p.start_level),
        "teacher.max_level": ladder(lambda p: p.max_level),
        "teacher.l2_samples": ladder(lambda p: max(p.k_schedule)),
        "teacher.l3_revisions": ladder(lambda p: p.max_revisions),
        "teacher.max_tokens_per_task": lambda spec: spec.teacher.b_max_tokens,  # TeachInput.b_max_tokens
        **{f"select.w_{w}": weight(w) for w in ("align", "novelty", "brevity", "redundancy", "harm")},
        # with gradient selection TRAIN keeps this fraction; without it SELECT does (test_pipeline_select)
        "select.fraction": lambda spec: grad_select_params({**spec.select.params, "gradient_mode": "lora"})["top_fraction"],
        "select.gradient_mode": train("gradient_mode"),
        "train.loss": train("loss"),
        "train.learning_rate": lambda spec: spec.train.learning_rate,  # TrainInput.learning_rate
        "train.steps_per_round": train("steps_per_round"),
        "train.rounds": train("rounds"),
        "train.top_k": train("top_k"),
        "stop.patience": train("patience"),
    }


def test_every_whitelisted_field_reaches_the_stage_that_reads_it():
    """A META trial differs from the incumbent only in what the stages make of its strategy file:
    a field no stage reads would make every trial of it a copy of the incumbent."""
    base = load_strategy(REPO / "configs" / "strategy" / "default.yaml")
    readers = stage_readers()
    assert set(readers) == set(OTHER_VALUE) == set(WHITELIST)
    default = pm.strategy_of(base)
    for name, value in OTHER_VALUE.items():
        assert value != WHITELIST[name].default, name
        before = pm.spec_with(base, SPACE.apply(default, NEEDS[name])) if name in NEEDS else base
        after = pm.spec_with(base, SPACE.apply(default, {**NEEDS.get(name, {}), name: value}))
        assert readers[name](before) == WHITELIST[name].default, name
        assert readers[name](after) == value, name
        # ... and nothing else differently (except a field that only acts together with this one)
        for other, read in readers.items():
            if other != name and name not in NEEDS.get(other, {}):
                assert read(after) == read(before), (name, other)
    # the weights act only with gradient selection
    assert readers["select.w_align"](base) is None


def test_strategy_file_loader_type_checks_whitelisted_params(tmp_path):
    for ok in ("strategy.train.params.top_k=32", "strategy.select.params.w_align=1",
               "strategy.train.params.loss=grpo", "strategy.train.params.epochs=two",  # epochs: no whitelist name
               "strategy.train.params.lora_rank=32"):  # nor is the rank; TRAIN checks it
        derive(BASE, tmp_path / "ok", [ok])
    for bad in ("strategy.train.params.top_k=big", "strategy.select.params.w_align=high",
                "strategy.teacher.params.start_level=2.5", "strategy.train.params.loss=3",
                "strategy.meta.budget_fraction=0.2", "strategy.meta.k=40", "strategy.meta.speed=1"):
        with pytest.raises(ConfigError):
            derive(BASE, tmp_path / "bad", [bad])


def test_trial_spec_is_the_strategy_at_trial_size():
    base = load_strategy(REPO / "configs" / "strategy" / "default.yaml")
    t = pm.trial_spec(base.model_copy(update={"meta": base.meta.model_copy(update={"enabled": True})}), 0.025)
    assert (t.curriculum.n_tasks, t.select.min_experiences, t.meta.enabled) == (100, 12, False)
    assert t.train == base.train and t.teacher == base.teacher
    assert pm.trial_spec(base, 1e-9).curriculum.n_tasks == 1


# ------------------------------------------------------------------------- META stage

class Env:
    """A run in the layout of scripts/run_generation.sh (<tmp>/pipeline/<run>, <tmp>/ckpt/pipeline/<run>)
    with a fake model pool. `answer(call)` handles what is neither a proposal nor an AZR task."""

    def __init__(self, tmp_path, overrides=(), run="main", correct=lambda call: True):
        self.tmp = tmp_path
        self.root = tmp_path / "pipeline" / run
        conf = derive(BASE, tmp_path / "conf" / run, list(overrides))
        self.config, self.strategy = load_config(conf, str(self.root))
        reg, art = Registry(self.root), ArtifactStore(self.root)
        self.sv = Services(self.config, reg, art, StrategyStore(self.root), Lineage(reg))
        self.meta_answer = META_PROPOSAL
        self.dev = {}
        self.wrong = lambda call: False
        self.pool = ModelPool(scripted(correct=correct, gate=self._other))
        self.served = {self.config.base_model}
        self.rt = Runtime.from_services(
            self.sv, urls=("http://fake/v1",), ckpt_dir=tmp_path / "ckpt" / "pipeline" / run,
            serve_prefix=f"/ckpt/pipeline/{run}", client_factory=self.pool,
            list_models=lambda url: sorted(self.served), load_adapter=lambda url, name, path: self.served.add(name),
            unload_adapter=lambda url, name: self.served.discard(name), train_fn=FakeTrainer())
        self.stages = build_stages(self.rt)
        self.runner = GenerationRunner(config=self.config, strategy=self.strategy, stages=self.stages,
                                       registry=reg, artifacts=art, version="test")
        self.base = self.runner.bootstrap_base()
        self.sid = self.sv.strategies.put(self.strategy)

    def _other(self, call):
        if call["task_id"].startswith("meta-propose-"):
            return self.meta_answer
        if not self.dev:
            raise AssertionError(f"unexpected request {call['task_id']}")
        a = self.dev[call["task_id"]]
        return f"work...\n{a + 1 if self.wrong(call) else a}"

    def ctx(self, gen=1, input_hash="m1", replay=False, **kw):
        return make_ctx(self.root, State.META, gen=gen, parent=self.base, strategy_id=self.sid,
                        input_hash=input_hash, stage=Allotment(gpu_s=3600.0), generation=self.config.budgets.generation,
                        replay=replay, **kw)

    def meta(self, ctx=None, **kw):
        inp = MetaInput(current_strategy_id=self.sid, promoted=True, consecutive_rejections=0, forced=False)
        return pm.Meta(self.rt)(ctx or self.ctx(**kw), inp)


def test_build_stages_wires_the_meta_stage_and_the_promoter_of_the_configuration(tmp_path, monkeypatch):
    from rsi.orchestrator.promoter import DecidePromoter
    from rsi.pipeline import evaluate as ev

    monkeypatch.delenv("RSI_ONLY_STATES", raising=False)
    env = Env(tmp_path)
    stages = build_stages(env.rt)
    # META is the real stage (a no-op only while strategy.meta.enabled is false); the old name still imports
    assert type(stages.meta) is pm.Meta and pm.NoOpMeta is pm.Meta
    # isolation off (the default): PROMOTE decides on the per-item results, exactly as before
    assert not ev.isolation_enabled(env.config) and type(stages.promote) is DecidePromoter
    assert stages.promote.artifacts is env.rt.artifacts and type(stages.eval) is ev.Evaluate
    # isolation on: PROMOTE applies the decision the eval box took, so a plain `rsi run` can finish the generation
    boxed = Env(tmp_path / "boxed", ["eval.isolation.enabled=true", f"eval.isolation.home={tmp_path / 'evalbox'}"])
    assert ev.isolation_enabled(boxed.config)
    promote = build_stages(boxed.rt).promote
    assert type(promote) is ev.BoxPromoter and promote.rt is boxed.rt
    ctx = make_ctx(boxed.root, State.PROMOTE, gen=0, parent=boxed.base, strategy_id=boxed.sid)
    inp = PromoteInput(ckpt_id="c", parent_ckpt=boxed.base, cand_results_ref="a" * 64, parent_results_ref="b" * 64,
                       ancestor_results_ref=None, public_bench_ref=None,
                       promotion_config=boxed.config.promotion.config)
    with pytest.raises(StageFailure, match="needs the report of an EVAL that came from the eval box"):
        promote(ctx, inp)  # nothing was evaluated in the box: refused, never decided from results found here
    # a container restricted to some states refuses the others, PROMOTE included
    monkeypatch.setenv("RSI_ONLY_STATES", "TRAIN")
    with pytest.raises(StageFailure, match="PROMOTE is not allowed in this container"):
        build_stages(boxed.rt).promote(ctx, inp)


def test_meta_disabled_carries_the_strategy_forward(tmp_path):
    env = Env(tmp_path)
    assert pm.NoOpMeta is pm.Meta
    assert env.meta() == MetaOutput(next_strategy_id=env.sid, n_candidates_tried=0)
    assert not env.pool.calls and pm.meta_state(env.root, 1)["state"] == "none"
    assert not list(env.rt.registry.iter_records(MetaInheritance))


def test_meta_plans_trials_then_decides_from_their_results(tmp_path):
    env = Env(tmp_path, META_ON)
    with pytest.raises(pm.MetaTrialsPending, match=pm.PENDING_MARK):
        env.meta()
    plan = pm.load_plan(env.root, 1)
    # incumbent, two valid model candidates (the third is out of range) and the random-search baseline
    assert [t["source"] for t in plan["trials"]] == ["incumbent", "model", "model", "random"]
    assert [c["values"] is not None for c in plan["candidates"]] == [True, True, False]
    # 10% of the generation budget, less what the proposal request already took from META's allotment
    per_trial = (0.10 * 36000 - 0.25) / 4
    assert plan["fraction"] == 0.10 and plan["per_trial"]["gpu_s"] == pytest.approx(per_trial)
    assert plan["base_ckpt"] == env.base and plan["dev"]["split"] == "meta_dev"
    state = pm.meta_state(env.root, 1)
    assert state["state"] == "pending" and {t["status"] for t in state["trials"]} == {"pending"}
    # each trial has a run configuration of its own: the candidate at trial size under the trial's budget
    lrs = set()
    for t in plan["trials"]:
        cfg, spec = load_config(pm.trial_dir(env.root, 1, t["trial_id"]) / "config" / "base.yaml")
        assert cfg.budgets.generation.gpu_s == pytest.approx(per_trial) and cfg.budgets.stages == {}
        assert spec.strategy_id == t["spec_id"] and not spec.meta.enabled and cfg.result_hash() == env.config.result_hash()
        assert spec.select.min_experiences == round(500 * 0.025) and spec.curriculum.n_tasks <= 16000 * 0.025
        assert t["subrun"] == f"main.meta-g0001-{t['trial_id'][:12]}"
        lrs.add(spec.train.learning_rate)
    assert {1e-4, 2e-4} <= lrs
    n_calls = len(env.pool.calls)
    with pytest.raises(pm.MetaTrialsPending):  # nothing new is asked while the trials are pending
        env.meta()
    assert len(env.pool.calls) == n_calls == 1 and pm.load_plan(env.root, 1) == plan
    with pytest.raises(LookupError):  # a replay needs a finished META
        env.meta(input_hash="other", replay=True)

    best = next(t for t in plan["trials"] if t["source"] == "model")
    finish_meta_trials(env.root, 1, lambda t: 0.85 if t["trial_id"] == best["trial_id"] else 0.5)
    assert pm.meta_state(env.root, 1)["state"] == "ready"
    ctx = env.ctx()
    out = env.meta(ctx)
    assert out.n_candidates_tried == 3 and out.next_strategy_id != env.sid
    adopted = env.sv.strategies.get(out.next_strategy_id)
    assert adopted.parent_id == env.sid and adopted.meta.enabled  # META stays on in the inherited strategy
    mdir = pm.meta_dir(env.root, 1)
    assert load_strategy(mdir / "next_strategy.yaml").strategy_id == out.next_strategy_id
    dec = json.loads((mdir / "decision.json").read_text())
    assert dec["adopted"] and dec["adopted_source"] == "model" and dec["lower_pp"] > 0 and dec["changes"]
    assert pm.strategy_of(adopted).diff_from(pm.strategy_of(env.strategy)) == dec["changes"]
    assert pm.meta_state(env.root, 1)["state"] == "decided"
    (inh,) = env.rt.registry.iter_records(MetaInheritance)
    assert inh.adopted and inh.next_spec_id == out.next_strategy_id
    assert len(list(env.rt.registry.iter_records(MetaTrialResult))) == 4
    # what the trials spent is charged to the generation once; the controller saw aggregates through the guard
    assert ctx.budget.spent.gpu_s == pytest.approx(400.0) and len(env.pool.calls) == 1  # 4 trials; no new request
    guard = MetaDevGuard(env.root / "meta" / "meta_dev_queries", 1)
    assert guard.n_queries == 5 <= guard.cap == 16
    again = env.ctx()
    assert env.meta(again) == out and again.budget.spent.gpu_s == 0 and guard.n_queries == 5
    replay = env.ctx(replay=True)
    assert env.meta(replay) == out and len(list(env.rt.registry.iter_records(MetaDecision))) == 1


def test_meta_keeps_the_strategy_when_no_trial_is_clearly_better(tmp_path):
    env = Env(tmp_path, META_ON)
    with pytest.raises(pm.MetaTrialsPending):
        env.meta()
    plan = pm.load_plan(env.root, 1)
    model = [t["trial_id"] for t in plan["trials"] if t["source"] == "model"]
    finish_meta_trials(env.root, 1, lambda t: 0.5 if t["source"] != "random" else 0.52, failed=tuple(model[:1]))
    out = env.meta()
    assert out == MetaOutput(next_strategy_id=env.sid, n_candidates_tried=2)  # the failed trial's candidate is dropped
    dec = json.loads((pm.meta_dir(env.root, 1) / "decision.json").read_text())
    assert not dec["adopted"] and dec["n_trials_ok"] == 3 and not (pm.meta_dir(env.root, 1) / "next_strategy.yaml").exists()


def test_meta_without_budget_or_outside_the_space_runs_no_trial(tmp_path):
    env = Env(tmp_path / "a", [*META_ON, "strategy.curriculum.n_tasks=6"])  # below the whitelist's range
    assert env.meta() == MetaOutput(next_strategy_id=env.sid, n_candidates_tried=0)
    (inh,) = env.rt.registry.iter_records(MetaInheritance)
    assert "outside the strategy space" in inh.reason and pm.load_plan(env.root, 1) is None
    env = Env(tmp_path / "b", [*META_ON, "budgets.generation.gpu_s=0"])
    assert env.meta() == MetaOutput(next_strategy_id=env.sid, n_candidates_tried=0)
    assert pm.load_plan(env.root, 1)["trials"] == []
    assert "no budget" in json.loads((pm.meta_dir(env.root, 1) / "decision.json").read_text())["reason"]


def test_the_proposal_prompt_shows_the_trials_of_earlier_generations(tmp_path):
    """Review 4810501639: the planning pass used no registry, so the model never saw what its
    earlier proposals achieved."""
    env = Env(tmp_path, META_ON)

    def proposals():
        return [c for c in env.pool.calls if c["task_id"].startswith("meta-propose-")]

    with pytest.raises(pm.MetaTrialsPending):
        env.meta(env.ctx(gen=0, input_hash="m0"))
    plan = pm.load_plan(env.root, 0)
    best = next(t for t in plan["trials"] if t["source"] == "model")
    finish_meta_trials(env.root, 0, lambda t: 0.85 if t["trial_id"] == best["trial_id"] else 0.5)
    assert env.meta(env.ctx(gen=0, input_hash="m0")).next_strategy_id != env.sid  # generation 0 adopted `best`
    (first,) = proposals()
    assert "(none yet)" in first["prompt"]
    n_decisions = len(list(env.rt.registry.iter_records(MetaDecision)))

    with pytest.raises(pm.MetaTrialsPending):
        env.meta(env.ctx(gen=1, input_hash="m1"))
    second = proposals()[-1]
    assert second is not first and "(none yet)" not in second["prompt"]
    rows = [ln for ln in second["prompt"].splitlines() if ln.startswith("0 | ")]
    # generation 0's challengers - two valid model candidates and the random-search strategy - with
    # their measured effect and whether they were adopted
    assert len(rows) == 3 and sum(r.endswith("| adopted") for r in rows) == 1
    assert sum(r.endswith("| not adopted") for r in rows) == 2 and sum(r.startswith("0 | random | ") for r in rows) == 1
    adopted = next(r for r in rows if r.endswith("| adopted"))
    decided = json.loads((pm.meta_dir(env.root, 0) / "decision.json").read_text())
    gain = decided["best_score_pp"] - decided["incumbent_score_pp"]
    assert gain > 0 and adopted.startswith("0 | model | ") and f"| {gain:+.1f} |" in adopted
    assert decided["adopted"] and json.loads(adopted.split(" | ")[2]) == decided["changes"]
    # the planning pass read the registry and wrote nothing to it
    assert len(list(env.rt.registry.iter_records(MetaDecision))) == n_decisions
    assert all(r.gen == 0 for r in env.rt.registry.iter_records(MetaTrialResult))


def _subrun_with_candidate(env: "Env", plan: dict, t: dict, trained: Usage) -> str:
    """The sub-run of trial `t` as it is after BUILD: a candidate (the base weights, so that the fake
    replicas serve it) and `trained` in its ledger. Returns the candidate's id."""
    name, _ = pm.prepare_trial(env.rt, plan["gen"], t["trial_id"])
    sub = env.tmp / "pipeline" / name
    reg = Registry(sub)
    try:
        ck = Checkpoint(ckpt_id=f"g0000-{t['trial_id'][:12]}", parent_id=env.base, track=Track.a, adapter_hash=None,
                        master_hash="m", served_hash="s", strategy_id=t["spec_id"], train_budget_gpu_s=trained.gpu_s,
                        distill_kind="self")
        Lineage(reg).register_candidate(ck, 0, reason="built in generation 0 (test)")
    finally:
        reg.close()
    (gen_dir(sub, 0) / "run_log.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (gen_dir(sub, 0) / "run_log.jsonl").write_text(json.dumps({"event": "generation_end", "status": "paused"}) + "\n")
    BudgetLedger(gen_dir(sub, 0) / "budget.jsonl").append("TRAIN", "t", trained)
    return ck.ckpt_id


def test_the_meta_dev_evaluation_is_paid_from_the_trial_budget(tmp_path):
    """Review 4810501643: the evaluation of a trial ran outside its budget and its cost never reached
    the generation."""
    env = Env(tmp_path, [*META_ON, "strategy.meta.dev_items_per_template=1"])
    with pytest.raises(pm.MetaTrialsPending):
        env.meta()
    plan = pm.load_plan(env.root, 1)
    per = plan["per_trial"]["gpu_s"]
    tasks = generate("meta_dev", plan["dev"]["seed"], 1)
    env.dev = {task.task_id: task.verifier_spec["answer"] for task in tasks}
    n = pm.dev_requests(plan["dev"])
    assert n == len(tasks) >= 4
    finish_meta_trials(env.root, 1, lambda t: 0.5)  # stand-ins; three trials are collected for real below
    a, b, c = plan["trials"][:3]
    for t in (a, b, c):
        for f in ("status.json", "results.jsonl"):
            (pm.trial_dir(env.root, 1, t["trial_id"]) / f).unlink()

    # a: training left room; the evaluation is paid from the rest and is part of what the trial spent
    _subrun_with_candidate(env, plan, a, Usage(10.0, 100))
    calls = len(env.pool.calls)
    st = pm.collect_trial(env.rt, 1, a["trial_id"])
    assert st["ok"] and len(env.pool.calls) == calls + n
    # the fake replicas: 0.25 GPU-seconds and 40 tokens a request
    assert st["eval_spent"]["gpu_s"] == pytest.approx(0.25 * n) and st["eval_spent"]["tokens"] == 40 * n
    assert st["spent"]["gpu_s"] == pytest.approx(10.0 + 0.25 * n) and st["spent"]["tokens"] == 100 + 40 * n
    assert pm.collect_trial(env.rt, 1, a["trial_id"]) == st and len(env.pool.calls) == calls + n  # kept, not paid twice

    # b: training used the whole trial budget; no evaluation is started
    _subrun_with_candidate(env, plan, b, Usage(per, 0))
    calls = len(env.pool.calls)
    st = pm.collect_trial(env.rt, 1, b["trial_id"])
    assert not st["ok"] and st["error"] == "budget_exceeded" and "left nothing" in st["detail"]
    assert len(env.pool.calls) == calls and st["eval_spent"] == {"gpu_s": 0.0, "tokens": 0}
    assert not (pm.trial_dir(env.root, 1, b["trial_id"]) / "results.jsonl").exists()

    # c: the evaluation runs out on the way; what it used is spent all the same, nothing is kept
    left = 0.25 * (n // 2) + 0.1
    _subrun_with_candidate(env, plan, c, Usage(per - left, 0))
    st = pm.collect_trial(env.rt, 1, c["trial_id"])
    assert not st["ok"] and st["error"] == "budget_exceeded" and "ran out" in st["detail"]
    assert st["eval_spent"]["gpu_s"] == pytest.approx(0.25 * (n // 2 + 1))  # the request that passed the limit counts
    assert st["spent"]["gpu_s"] == pytest.approx(per - left + 0.25 * (n // 2 + 1)) and st["spent"]["gpu_s"] > per
    assert not (pm.trial_dir(env.root, 1, c["trial_id"]) / "results.jsonl").exists()
    assert pm.meta_state(env.root, 1)["state"] == "ready"

    # META charges the generation what the trials spent, their evaluations included
    ctx = env.ctx()
    env.meta(ctx)
    spent = [pm.trial_status(env.root, 1, t["trial_id"])["spent"]["gpu_s"] for t in plan["trials"]]
    assert ctx.budget.spent.gpu_s == pytest.approx(sum(spent))
    dec = json.loads((pm.meta_dir(env.root, 1) / "decision.json").read_text())
    assert dec["n_trials_ok"] == len(plan["trials"]) - 2  # b and c failed: their candidates were dropped


def test_a_trial_keeps_back_what_its_meta_dev_evaluation_may_cost(tmp_path):
    env = Env(tmp_path, [*META_ON, "strategy.meta.dev_items_per_template=1", "budgets.generation.tokens=100000000"])
    # STUDENT of this generation measured 0.0005 GPU-seconds per output token
    BudgetLedger(gen_dir(env.root, 1) / "budget.jsonl").append("STUDENT", "s", Usage(50.0, 100_000))
    with pytest.raises(pm.MetaTrialsPending):
        env.meta()
    plan = pm.load_plan(env.root, 1)
    n = pm.dev_requests(plan["dev"])
    # the worst case: every request at the output cap (inference.standard.max_tokens=1000)
    assert plan["dev_reserve"] == {"gpu_s": pytest.approx(n * 1000 * 0.0005), "tokens": n * 1000}
    for t in plan["trials"]:
        cfg, _ = load_config(pm.trial_dir(env.root, 1, t["trial_id"]) / "config" / "base.yaml")
        assert cfg.budgets.generation.gpu_s == pytest.approx(plan["per_trial"]["gpu_s"] - plan["dev_reserve"]["gpu_s"])
        assert cfg.budgets.generation.tokens == plan["per_trial"]["tokens"] - plan["dev_reserve"]["tokens"]
    # never more than half of a trial: it must still be able to train
    assert pm.dev_reserve(env.rt, 1, plan["dev"], pm.Budget(1.0, 10)) == pm.Budget(0.5, 5)
    assert pm.dev_reserve(env.rt, 1, plan["dev"], pm.Budget(None, None)).tokens is None


# ---------------------------------------------------------------------------- sub-runs

def test_a_trial_runs_as_a_sub_run_and_is_collected_on_meta_dev(tmp_path):
    """prepare -> the generation until BUILD in the sub-run -> collect, as scripts/run_meta_trials.sh does it."""
    student_fails = lambda call: call["role"] != Role.student  # noqa: E731 - only the teacher is right
    env = Env(tmp_path, [*META_ON, "strategy.curriculum.n_tasks=250", "strategy.select.min_experiences=50",
                         "strategy.meta.trial_scale=0.02", "strategy.meta.dev_items_per_template=1",
                         "strategy.student.n_attempts=2", "strategy.teacher.params={k_schedule: [4], max_revisions: 1}"])
    env.pool.answer = scripted(correct=student_fails, gate=env._other)
    with pytest.raises(pm.MetaTrialsPending):
        env.meta()
    plan = pm.load_plan(env.root, 1)
    t = plan["trials"][0]
    with pytest.raises(LookupError, match="no finished run"):
        pm.collect_trial(env.rt, 1, t["trial_id"])
    name, conf = pm.prepare_trial(env.rt, 1, t["trial_id"])
    assert name == t["subrun"] and pm.prepare_trial(env.rt, 1, t["trial_id"]) == (name, conf)  # idempotent
    srt = pm.sub_runtime(env.rt, name, conf)
    try:
        assert srt.root == tmp_path / "pipeline" / name and srt.ckpt_dir == tmp_path / "ckpt" / "pipeline" / name
        assert srt.serve_prefix == f"/ckpt/pipeline/{name}" and srt.lineage.current(srt.config.track) == env.base
        cfg, spec = load_config(conf, str(srt.root))
        runner = GenerationRunner(config=cfg, strategy=spec, stages=build_stages(srt), registry=srt.registry,
                                  artifacts=srt.artifacts, version="test")
        res = runner.run(0, until=State.BUILD)
        assert res.status == GenStatus.paused and res.candidate_ckpt and spec.curriculum.n_tasks == 5
        assert pm.built_ckpt(srt, 0) == res.candidate_ckpt and pm.resolve_ckpt(srt, "candidate") == res.candidate_ckpt
        # the built candidate is the training tip at once; generation 0 started from the base
        assert pm.resolve_ckpt(srt, "current") == res.candidate_ckpt
        assert pm.resolve_ckpt(srt, "base") == pm.resolve_ckpt(srt, "gen:0") == env.base
    finally:
        srt.registry.close()
    tasks = generate("meta_dev", plan["dev"]["seed"], 1)
    env.dev = {task.task_id: task.verifier_spec["answer"] for task in tasks}
    env.wrong = lambda call: int(call["task_id"][-1], 16) % 4 == 0
    status = pm.collect_trial(env.rt, 1, t["trial_id"])
    assert status["ok"] and status["ckpt"] == res.candidate_ckpt and status["n_items"] == len(tasks)
    assert status["spent"]["tokens"] > 0 and status["run_status"] == "paused"
    results = load_results((pm.trial_dir(env.root, 1, t["trial_id"]) / "results.jsonl").read_bytes())
    assert {r.task_id for r in results} == set(env.dev) and 0 < sum(r.correct for r in results) < len(results)
    # the evaluation is part of what the trial spent, in the sub-run's ledger
    ledger = BudgetLedger(gen_dir(tmp_path / "pipeline" / name, 0) / "budget.jsonl").by_state()
    assert status["eval_spent"] == {"gpu_s": ledger[pm.DEV_STATE].gpu_s, "tokens": sum(r.out_tokens for r in results)}
    assert status["spent"]["tokens"] == sum(u.tokens for u in ledger.values()) > status["eval_spent"]["tokens"] > 0
    assert pm.meta_state(env.root, 1)["trials"][0]["status"] == "ok"
    n = len(env.pool.calls)
    assert pm.collect_trial(env.rt, 1, t["trial_id"]) == status and len(env.pool.calls) == n  # results are kept
    # nothing of the trial reached the main run's lineage
    assert env.rt.lineage.current(env.config.track) == env.base and len(env.rt.lineage.events()) == 2

    # a sub-run that ends without a candidate for a final reason is a failed trial
    t2 = plan["trials"][1]
    name2, conf2 = pm.prepare_trial(env.rt, 1, t2["trial_id"])
    srt = pm.sub_runtime(env.rt, name2, conf2)
    try:
        env.pool.answer = scripted(proposals=["no idea"], gate=env._other)
        cfg, spec = load_config(conf2, str(srt.root))
        res = GenerationRunner(config=cfg, strategy=spec, stages=build_stages(srt), registry=srt.registry,
                               artifacts=srt.artifacts, version="test").run(0, until=State.BUILD)
        assert res.status == GenStatus.insufficient_experiences
    finally:
        srt.registry.close()
    status = pm.collect_trial(env.rt, 1, t2["trial_id"])
    assert not status["ok"] and status["error"] == "insufficient_experiences"


def test_branch_makes_a_sub_run_with_roles_strategy_and_budget(tmp_path, capsys):
    env = Env(tmp_path, ["strategy.curriculum.n_tasks=300"])
    conf = tmp_path / "conf" / "main" / "base.yaml"
    args = ["--config", str(conf), "--data-root", str(env.root)]
    import os
    os.environ["RSI_CKPT_DIR"] = str(env.rt.ckpt_dir)
    try:
        assert pm.main([*args, "branch", "--to-run", "main.l2b-g0-s0-imp", "--current", "base", "--role",
                        "teacher=current", "--strategy", "random:3", "--budget-gpu-s", "500", "--search-mult", "2",
                        "--set", "gate.items_per_domain=7"]) == 0
        out = Path(capsys.readouterr().out.strip())
        assert out == tmp_path / "pipeline" / "main.l2b-g0-s0-imp" / "branch" / "base.yaml"
        cfg, spec = load_config(out)
        assert cfg.roles.teacher == env.base and cfg.budgets.generation.gpu_s == 500 and cfg.gate.items_per_domain == 7
        rand = pm.resolve_strategy(env.rt, "random:3", env.strategy)
        assert spec.curriculum.n_tasks == 2 * rand.curriculum.n_tasks and pm.strategy_of(rand) != pm.strategy_of(env.strategy)
        assert pm.resolve_strategy(env.rt, "config", env.strategy) is env.strategy
        small = env.strategy.model_copy(update={"curriculum": env.strategy.curriculum.model_copy(update={"n_tasks": 8})})
        with pytest.raises(ValueError, match="random:3: a random-search strategy .* outside the strategy space"):
            pm.resolve_strategy(env.rt, "random:3", small)  # found on the real host: Level 2 on a tiny lineage
        assert pm.main([*args, "adapter"]) == 0 and capsys.readouterr().out.strip() == "base"
        assert pm.main([*args, "branch", "--to-run", "x", "--current", "gen:9"]) == 1
        assert "never started" in capsys.readouterr().err
        assert pm.main([*args, "state", "--gen", "0"]) == 0 and json.loads(capsys.readouterr().out)["state"] == "none"
    finally:
        del os.environ["RSI_CKPT_DIR"]
    sub = Registry(tmp_path / "pipeline" / "main.l2b-g0-s0-imp")
    try:
        assert Lineage(sub).current(env.config.track) == env.base
    finally:
        sub.close()


def test_evaluate_ckpts_pairs_models_on_the_same_items(tmp_path):
    env = Env(tmp_path)
    tasks = generate("gate", 77, 1)
    env.dev = {t.task_id: t.verifier_spec["answer"] for t in tasks}
    out = pm.evaluate_ckpts(env.rt, [("before", env.base), ("after", env.base)], split="gate", seed=77,
                            n_per_template=1, n_seeds=2, out_dir=tmp_path / "l2")
    assert out["before"]["n"] == out["after"]["n"] == 2 * len(tasks) and out["before"]["correct"] == 2 * len(tasks)
    a, b = (load_results((tmp_path / "l2" / f"{x}.jsonl").read_bytes()) for x in ("before", "after"))
    assert [(r.task_id, r.seed) for r in a] == [(r.task_id, r.seed) for r in b]
    env.wrong = lambda call: True
    env.pool.answer = lambda call: ConnectionError("down")
    assert pm.evaluate_ckpts(env.rt, [("before", env.base)], split="gate", seed=77, n_per_template=1, n_seeds=2,
                             out_dir=tmp_path / "l2") == {"before": out["before"]}  # kept files are not redone
    with pytest.raises(pm.StageFailure, match="nothing was kept"):
        pm.evaluate_ckpts(env.rt, [("x", env.base)], split="gate", seed=77, n_per_template=1, n_seeds=2,
                          out_dir=tmp_path / "l2")
    assert not (tmp_path / "l2" / "x.jsonl").exists()
    assert dataclasses.is_dataclass(a[0]) and isinstance(env.rt.registry.get(Task, tasks[0].task_id), type(None))


def test_an_isolated_run_draws_and_scores_no_level_2_item_on_the_training_side(tmp_path, capsys):
    """Review 4810811457: under isolation `evaluate_ckpts` (the `eval` of the L2 drivers) only enters the
    models for the eval box - no item, no seed, no request, no per-item result in the shared run."""
    env = Env(tmp_path, ["eval.isolation.enabled=true", 'eval.isolation.replica_urls=["http://eval/v1"]'])
    # env.dev is empty: any request for an item raises in the fake pool
    out = pm.evaluate_ckpts(env.rt, [("before", env.base), ("after", env.base)], split="gate", seed=77,
                            n_per_template=2, n_seeds=3, out_dir=tmp_path / "l2" / "g0" / "s0")
    assert out["before"]["registered_for"] == "evalbox" and not list((tmp_path / "l2").rglob("*.jsonl"))
    entry = json.loads((tmp_path / "l2" / "g0" / "s0" / "after.model.json").read_text())
    assert entry["ckpt"] == env.base and entry["path"] is None and entry["run"] == "main"
    assert entry["conditions"] == {"split": "gate", "n_per_template": 2, "inference_seeds": 3}  # the seed is the box's
    assert entry["trained_here"] is False and entry["gpu_s"] is None  # the base model: this run trained nothing
    # the same through the drivers' command
    conf = tmp_path / "conf" / "main" / "base.yaml"
    assert pm.main(["--config", str(conf), "--data-root", str(env.root), "eval", "--model", "x=current", "--seed", "1",
                    "--n-per-template", "1", "--out-dir", str(tmp_path / "l2b")]) == 0
    assert json.loads(capsys.readouterr().out)["x"]["registered_for"] == "evalbox"
    assert (tmp_path / "l2b" / "x.model.json").is_file() and not (tmp_path / "l2b" / "x.jsonl").exists()
    # a box split is never scored here under isolation; META's own split (its trials) still is
    with pytest.raises(pm.StageFailure, match="only in the eval box"):
        pm.evaluate_ckpts(env.rt, [("x", env.base)], split="gate", seed=77, n_per_template=1, n_seeds=1,
                          out_dir=tmp_path / "x", register_only=False)
    tasks = generate("meta_dev", 5, 1)
    env.dev = {t.task_id: t.verifier_spec["answer"] for t in tasks}
    got = pm.evaluate_ckpts(env.rt, [("results", env.base)], split="meta_dev", seed=5, n_per_template=1, n_seeds=1,
                            out_dir=tmp_path / "trial")
    assert got["results"]["n"] == len(tasks) and (tmp_path / "trial" / "results.jsonl").is_file()


def test_matched_control_is_trained_on_a_fixed_set_and_registered(tmp_path, capsys):
    """The control arm of L2b: SELECT's data, cut to match a target, trained with the TRAIN stage."""
    from rsi.eval.l2 import ExampleStat, match_control

    student_fails = lambda call: call["role"] != Role.student  # noqa: E731
    env = Env(tmp_path, ["strategy.curriculum.n_tasks=4", "strategy.select.min_experiences=1",
                         "strategy.student.n_attempts=2", "strategy.teacher.params={k_schedule: [4], max_revisions: 1}"],
              correct=student_fails)
    res = env.runner.run(0, until=State.SELECT)
    assert res.status == GenStatus.paused
    stats = pm.example_stats(env.root, 0)
    assert stats and all(e["p_s"] == 0.0 and e["tokens"] > 0 and e["example"]["id"] == e["id"] for e in stats)
    target = [ExampleStat(e["id"], e["tokens"], e["p_s"]) for e in stats[: max(1, len(stats) // 2)]]
    out = tmp_path / "matched.jsonl"
    assert pm.main(["match", "--target-root", str(env.root), "--pool-root", str(env.root), "--out", str(out)]) == 0
    report = json.loads(out.with_suffix(".report.json").read_text())
    assert report["ok"] and report["n_selected"] == len(stats) == len(out.read_text().splitlines())  # a run matches itself
    keep = set(match_control(target, [ExampleStat(e["id"], e["tokens"], e["p_s"]) for e in stats], seed=0).selected)
    out.write_text("".join(json.dumps(e["example"]) + "\n" for e in stats if e["id"] in keep))
    capsys.readouterr()

    rec = pm.train_fixed(env.rt, env.strategy, out, 0)
    assert rec["parent_ckpt"] == env.base and rec["adapter_hash"] and env.rt.train_fn.calls[-1]["n_examples"] == len(keep)
    assert pm.built_ckpt(env.rt, 0) is None
    ckpt = pm.build_fixed(env.rt, 0)
    assert pm.built_ckpt(env.rt, 0) == pm.resolve_ckpt(env.rt, "cand:0") == ckpt and pm.build_fixed(env.rt, 0) == ckpt
    ck = env.rt.lineage.checkpoint(ckpt)
    assert ck.parent_id == env.base and ck.adapter_hash == rec["adapter_hash"]
    assert (env.rt.adapter_dir(ck.adapter_hash) / "vllm" / "adapter_model.safetensors").is_file()
    assert env.rt.lineage.current(env.config.track) == env.base  # a candidate only; nothing was promoted
    with pytest.raises(LookupError):
        pm.build_fixed(env.rt, 1)


# ------------------------------------------------- cheap trials first (dev instruction 2/2 item 6)

def _set_spent(env, gen, trial_id, gpu_s):
    p = pm.trial_dir(env.root, gen, trial_id) / "status.json"
    st = json.loads(p.read_text())
    st["spent"]["gpu_s"] = gpu_s
    p.write_text(json.dumps(st))


def test_a_gain_bought_with_more_gpu_time_is_not_adopted_and_a_cheaper_equal_strategy_is(tmp_path):
    env = Env(tmp_path, META_ON)
    with pytest.raises(pm.MetaTrialsPending):
        env.meta()
    plan = pm.load_plan(env.root, 1)
    a, b = [t for t in plan["trials"] if t["source"] == "model"]
    finish_meta_trials(env.root, 1, lambda t: 0.85 if t["trial_id"] == a["trial_id"] else 0.5)
    _set_spent(env, 1, a["trial_id"], 300.0)  # three times the incumbent's measured GPU time
    _set_spent(env, 1, b["trial_id"], 50.0)  # half of it, at the incumbent's accuracy
    out = env.meta()
    dec = json.loads((pm.meta_dir(env.root, 1) / "decision.json").read_text())
    assert dec["adopted"] and out.next_strategy_id != env.sid
    assert dec["reason"].startswith("adopted (efficiency): 0.50x the incumbent's GPU time")
    assert dec["costs_gpu_s"][a["strategy_id"]] == 300.0 and dec["halving"] is None
    adopted = env.sv.strategies.get(out.next_strategy_id)
    assert pm.strategy_of(adopted).strategy_id == b["strategy_id"]


def test_successive_halving_trains_every_strategy_small_and_the_best_at_full_size(tmp_path):
    env = Env(tmp_path, [*META_ON, "strategy.meta.halving_rungs=2"])
    with pytest.raises(pm.MetaTrialsPending):
        env.meta()
    plan = pm.load_plan(env.root, 1)
    assert [t["rung"] for t in plan["trials"]] == [0, 0, 0, 0] and plan["halving"]["rungs"] == 2
    full_budget = plan["halving"]["train_budget"]["gpu_s"]
    for t in plan["trials"]:  # rung 0: half the size and half the training budget
        cfg, spec = load_config(pm.trial_dir(env.root, 1, t["trial_id"]) / "config" / "base.yaml")
        assert cfg.budgets.generation.gpu_s == pytest.approx(full_budget / 2)
    a, b = [t for t in plan["trials"] if t["source"] == "model"]
    acc = {a["strategy_id"]: 0.85, b["strategy_id"]: 0.40}
    finish_meta_trials(env.root, 1, lambda t: acc.get(t["strategy_id"], 0.5))
    with pytest.raises(pm.MetaTrialsPending):  # rung 0 is in: the next rung is planned, nothing is decided yet
        env.meta()
    plan = pm.load_plan(env.root, 1)
    r1 = [t for t in plan["trials"] if t["rung"] == 1]
    assert {t["source"] for t in r1} == {"incumbent", "model", "random"} and len(r1) == 3
    assert [t["strategy_id"] for t in r1 if t["source"] == "model"] == [a["strategy_id"]]  # b was cut
    assert plan["halving"]["cuts"][0]["cut"] == [b["strategy_id"]]
    assert all(t["trial_id"].endswith(".r1") and t["subrun"].endswith("-r1") for t in r1)
    cfg, _ = load_config(pm.trial_dir(env.root, 1, r1[0]["trial_id"]) / "config" / "base.yaml")
    assert cfg.budgets.generation.gpu_s == pytest.approx(full_budget)
    assert not (pm.meta_dir(env.root, 1) / "decision.json").exists()
    finish_meta_trials(env.root, 1, lambda t: acc.get(t["strategy_id"], 0.5))
    out = env.meta()
    dec = json.loads((pm.meta_dir(env.root, 1) / "decision.json").read_text())
    assert dec["adopted"] and pm.strategy_of(env.sv.strategies.get(out.next_strategy_id)).strategy_id == a["strategy_id"]
    h = dec["halving"]
    assert h["rungs"] == 2 and set(h["gpu_s_by_rung"]) == {"0", "1"}
    assert h["rank_correlation_first_vs_last"] is not None  # incumbent, random and a are in both rungs
