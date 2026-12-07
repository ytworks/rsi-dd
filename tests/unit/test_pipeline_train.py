"""TRAIN: loss dispatch, on-policy rounds in two containers, gradient selection, proposer examples.

The stages up to SELECT are the real ones on a scripted fake model; the trainers and the
gradient scorer are fakes with the real signatures (`rsi.pipeline.testing`)."""
import dataclasses
import inspect
import json
import sys
from pathlib import Path

import pytest

from rsi.orchestrator.config import StrategySpec, StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import (
    BuildInput, NeedsContainer, StageFailure, State, TrainDiverged, TrainInput,
)
from rsi.orchestrator.state_machine import GenerationRunner, GenStatus, read_envelope, read_manifest
from rsi.pipeline import build_stages
from rsi.pipeline import rollout as ro
from rsi.pipeline import train as tr
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime, adapter_name
from rsi.pipeline.testing import (
    FakeGradSelect, FakeRoundTrainer, FakeTrainer, ModelPool, make_ctx, proposal_text, scripted, task_kind,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Checkpoint, Experience, Role, Task
from rsi.train.data import load_examples, load_rollouts

REPO = Path(__file__).resolve().parents[2]
OVERRIDES = [
    "inference.standard.max_tokens=1000", "gate.items_per_domain=6", "gate.seeds_per_item=2",
    "strategy.curriculum.n_tasks=6", "strategy.student.n_attempts=4", "strategy.teacher.b_max_tokens=4000",
    "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 1}", "strategy.select.min_experiences=4",
]


class Crash(BaseException):
    """The process dying in the middle of a sub-step."""


class World:
    """A generation run up to SELECT by the state machine, and what a test needs to call TRAIN.

    Student: deduction always right, abduction never, induction on every other sample.
    Teacher: right from its third request on a task. So of 12 tasks 4 are solved by the student
    every time, 4 never (the teacher solves them) and 4 half of the time.
    On probe tasks the n-th model that is probed gets `probe_schedule[n]` of them right.
    """

    def __init__(self, tmp_path, *overrides, monkeypatch=None, name="data"):
        self.root = tmp_path / name
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / f"conf-{name}", [*OVERRIDES, *overrides])
        self.config, strategy = load_config(conf, str(self.root))
        self.reg, self.art = Registry(self.root), ArtifactStore(self.root)
        sv = Services(self.config, self.reg, self.art, StrategyStore(self.root), Lineage(self.reg))
        self.seen: dict = {}
        self.probe_answers: dict[str, int] = {}
        self.probe_models: list[str] = []
        self.probe_schedule = [0.5, 0.75, 0.6, 0.9]
        self.student_always_wrong = False  # set after SELECT: every later sample of the student fails
        self.pool = ModelPool(self.answer)
        self.sft, self.rounds, self.grad = FakeTrainer(), FakeRoundTrainer(), FakeGradSelect()
        self.served = {self.config.base_model}
        self.lora: list[tuple] = []

        def load(url, name, path):
            assert (self.rt.ckpt_dir / Path(path).relative_to("/ckpt") / "adapter_model.safetensors").is_file()
            self.lora.append(("load", name))
            self.served.add(name)

        def unload(url, name):
            self.lora.append(("unload", name))
            self.served.discard(name)

        self.rt = Runtime.from_services(sv, urls=("http://fake/v1",), client_factory=self.pool,
                                        list_models=lambda url: sorted(self.served), load_adapter=load,
                                        unload_adapter=unload, train_fn=self.sft)
        self.stage = tr.Train(self.rt, trainers={"opsd": self.rounds, "grpo": self.rounds, "select": self.grad})
        self.runner = GenerationRunner(config=self.config, strategy=strategy, stages=build_stages(self.rt),
                                       registry=self.reg, artifacts=self.art, version="test")
        self.base = self.runner.bootstrap_base()
        res = self.runner.run(0, until=State.SELECT)
        assert res.status == GenStatus.paused, res.detail
        self.sid = read_manifest(self.root, 0).strategy_id
        self.sel = read_envelope(self.art, res.outputs["SELECT[round=0]"])
        self.select_dir = self.root / "work" / "gen_0000" / f"SELECT-{self.sel['input_hash']}"
        self.examples = load_examples(self.art.get_path(self.sel["output"]["selected_set_ref"]))
        if monkeypatch is not None:  # let the fake model know the answers of the probe tasks
            real = ro.probe_tasks

            def recording(seed, n, domains=None):
                tasks = real(seed, n, domains)
                self.probe_answers.update({t.task_id: t.verifier_spec["answer"] for t in tasks})
                return tasks

            monkeypatch.setattr(ro, "probe_tasks", recording)

    def answer(self, call):
        tid = call["task_id"]
        if tid in self.probe_answers:
            if call["model"] not in self.probe_models:
                self.probe_models.append(call["model"])
            share = self.probe_schedule[self.probe_models.index(call["model"])]
            ids = sorted(self.probe_answers)
            right = ids.index(tid) < share * len(ids)
            return f"so the result is\n{self.probe_answers[tid] + (0 if right else 1)}"

        def correct(c):
            kind = task_kind(c["prompt"])
            if c["role"] == Role.student:
                if self.student_always_wrong:
                    return False
                if kind != "induction":
                    return kind == "deduction"
                order = self.seen.setdefault(c["task_id"], [])
                if c["seed"] not in order:
                    order.append(c["seed"])
                return order.index(c["seed"]) % 2 == 0
            order = self.seen.setdefault(("teacher", c["task_id"]), [])
            if c["seed"] not in order:
                order.append(c["seed"])
            return order.index(c["seed"]) >= 2

        return scripted([proposal_text(i) for i in range(4)], correct=correct)(call)

    # ------------------------------------------------------------ TRAIN

    def ctx(self, input_hash="tr", container=None, **kw):
        kw.setdefault("parent", self.base)
        return make_ctx(self.root, State.TRAIN, strategy_id=self.sid, input_hash=input_hash, key="lr_scale=1",
                        container=container, **kw)

    def inp(self, parent=None):
        return TrainInput(selected_set_ref=self.sel["output"]["selected_set_ref"], parent_ckpt=parent or self.base,
                          learning_rate=1e-4, lr_scale=1.0)

    def drive(self, input_hash="tr", start="train", max_hops=20):
        """Call the stage in alternating containers until it returns: (output, [(container, sub-steps done there)])."""
        container, trail = start, []
        for _ in range(max_hops):
            ctx = self.ctx(input_hash, container)
            before = ctx.steps.names()
            try:
                out = self.stage(ctx, self.inp())
            except NeedsContainer as e:
                assert e.container != container
                trail.append((container, ctx.steps.names()[len(before):]))
                container = e.container
                continue
            trail.append((container, ctx.steps.names()[len(before):]))
            return out, trail
        raise AssertionError("the containers kept handing over")

    def experiences(self):
        return {e.exp_id: e for e in self.reg.iter_records(Experience, 0)}

    def kind(self, exp_id):
        return self.reg.get(Task, self.experiences()[exp_id].task_id).kind

    def record(self, out):
        return json.loads((self.rt.adapter_dir(out.adapter_hash) / "train_record.json").read_text())


def requests(w, since=0):
    return [c for c in w.pool.calls[since:]]


# ---------------------------------------------------------------- strategy

def spec(train=None, select=None, stop=None):
    return StrategySpec.model_validate({
        "curriculum": {"n_tasks": 10, "difficulty": 0.5, "fallback_difficulty": 0.3},
        "teacher": {"b_max_tokens": 1000}, "select": {"min_experiences": 1, "params": select or {}},
        "train": {"learning_rate": 1e-4, "params": train or {}}, "stop": {"params": stop or {}}})


def test_settings_defaults_are_the_whitelist_defaults_and_selection_is_off():
    cfg = tr.TrainSettings.from_spec(spec())
    assert (cfg.loss, cfg.rounds, cfg.steps_per_round, cfg.top_k, cfg.patience) == ("sft", 3, 200, 256, 2)
    assert cfg.gradient_mode == "none" and cfg.rank is None and cfg.rollouts_per_task == 1
    assert not cfg.train_proposer and tr.grad_select_params({}) is None
    cfg = tr.TrainSettings.from_spec(spec({"loss": "grpo", "lora_rank": 32, "rank": 32, "rounds": 5, "top_k": 64},
                                          {"gradient_mode": "lora"}, {"patience": 4}))
    assert (cfg.loss, cfg.rank, cfg.rounds, cfg.patience, cfg.rollouts_per_task) == ("grpo", 32, 5, 4, 4)
    assert cfg.gradient_mode == "lora"


@pytest.mark.parametrize("train, select, stop, match", [
    ({"loss": "ppo"}, {}, {}, "train.params.loss: 'ppo' is not one of sft, opsd, sft_then_opsd, srt, grpo"),
    ({}, {"gradient_mode": "full"}, {}, "select.params.gradient_mode: 'full' is not one of none, lora"),
    ({"rounds": 0}, {}, {}, "train.params.rounds: expected an integer >= 1, got 0"),
    ({"steps_per_round": "200"}, {}, {}, "train.params.steps_per_round: expected an integer"),
    ({"rank": 16, "lora_rank": 32}, {}, {}, r"rank \(16\) and lora_rank \(32\) disagree"),
    ({"train_proposer": 1}, {}, {}, "train.params.train_proposer: expected true or false"),
    ({"opsd": [1]}, {}, {}, "train.params.opsd: expected a mapping"),
    ({}, {}, {"patience": 0}, "stop.params.patience: expected an integer >= 1"),
    ({"lambda_len": -1}, {}, {}, "train.params.lambda_len: expected a number >= 0"),
])
def test_bad_strategy_values_are_named(train, select, stop, match):
    with pytest.raises(StageFailure, match=match):
        tr.TrainSettings.from_spec(spec(train, select, stop))


def test_gradient_modes_map_to_plans_the_scorer_accepts():
    from rsi.select.scorer import SelectConfig

    keys = {"lora": "lora@4", "last4_layers": "last_layers@4", "random_projection": "lora_sketch@4"}
    for mode, key in keys.items():
        params = tr.grad_select_params({"gradient_mode": mode, "fraction": 0.3, "w_harm": 0.9, "max_examples": 50,
                                        "include_reasoning": True, "max_similarity": 0.8})
        cfg = SelectConfig.from_params(params)  # raises on a key it does not know
        assert cfg.grad.key == key and cfg.top_fraction == 0.3 and cfg.top_k == 50
        assert cfg.max_train_fraction == tr.SELECT_COST_FRACTION == 0.2  # not a strategy field
        assert (cfg.weights.harm, cfg.weights.align, cfg.weights.novelty) == (0.9, 1.0, 0.5)
    assert tr.grad_select_params({"gradient_mode": "lora"})["top_fraction"] == 1.0


def test_training_time_estimate():
    sft = tr.TrainSettings.from_spec(spec({"epochs": 2}))
    per = tr.STEP_COST_S[0] + tr.STEP_COST_S[1] * 2.0
    assert tr.estimate_train_gpu_s(sft, {"epochs": 2}, [1000, 3000]) == pytest.approx(tr.MODEL_LOAD_S + 4 * per)
    assert tr.estimate_train_gpu_s(sft, {"max_steps": 10, "batch_size": 2}, [2000]) == pytest.approx(
        tr.MODEL_LOAD_S + 20 * per)
    assert tr.estimate_train_gpu_s(sft, {"est_gpu_s": 900}, [2000]) == 900.0
    assert tr.estimate_train_gpu_s(sft, {}, []) == 0.0
    both = tr.TrainSettings.from_spec(spec({"loss": "sft_then_opsd", "rounds": 2, "steps_per_round": 50}))
    assert tr.estimate_train_gpu_s(both, {}, [2000]) == pytest.approx(
        tr.MODEL_LOAD_S + 3 * per + 2 * (tr.MODEL_LOAD_S + 50 * per * tr.OPSD_COST_FACTOR))


def test_calls_fit_the_real_trainers():
    """The trainers are fakes in these tests; the keyword arguments TRAIN passes must exist for real."""
    from rsi.train.grpo import train_grpo
    from rsi.train.opsd import train_opsd
    from rsi.train.sft import train_sft

    common = {"steps", "lr", "seed", "attention_only", "init_adapter", "rank", *tr.SHARED}
    assert common | {"top_k", "teacher_adapter", "teacher_cache_dir"} <= set(inspect.signature(train_opsd).parameters)
    assert common <= set(inspect.signature(train_grpo).parameters)
    assert set(tr.SHARED) <= set(tr.PASS_THROUGH) <= set(inspect.signature(train_sft).parameters)
    select = set(inspect.signature(tr.gradient_select).parameters)
    assert {"select_params", "train_gpu_s", "init_adapter", "previous_path", "seed", "rank", *tr.SHARED} <= select
    for fake in (FakeRoundTrainer.__call__, FakeGradSelect.__call__):
        assert any(p.kind is p.VAR_KEYWORD for p in inspect.signature(fake).parameters.values())


# ------------------------------------------------------------ sft (the default)

def test_sft_needs_the_training_container_and_reports_the_served_hashes(tmp_path):
    w = World(tmp_path)
    with pytest.raises(NeedsContainer) as err:
        w.stage(w.ctx(container="dev"), w.inp())
    assert err.value.container == "train" and not w.sft.calls
    out = w.stage(w.ctx(container="train"), w.inp())
    assert len(w.sft.calls) == 1 and w.sft.calls[0]["n_examples"] == len(w.examples) == 8
    assert w.sft.calls[0]["examples_path"] == str(w.art.get_path(w.sel["output"]["selected_set_ref"]))
    assert w.lora == [] and not w.rounds.calls  # no server is touched, nothing but train_sft runs
    assert w.ctx(container="train").steps.names() == ["sft"]
    # the adapter is already converted: BUILD arrives at the hashes TRAIN reported
    assert (w.rt.adapter_dir(out.adapter_hash) / "vllm" / "convert.json").is_file()
    built = build_stages(w.rt).build(make_ctx(w.root, State.BUILD, parent=w.base, strategy_id=w.sid), BuildInput(
        parent_ckpt=w.base, adapter_hash=out.adapter_hash, adapter_path=out.adapter_path))
    assert (built.master_hash, built.served_hash) == (out.master_hash, out.served_hash) and len(out.served_hash) == 64
    rec = w.record(out)
    assert rec["loss"] == "sft" and rec["substeps"] == ["sft"] and rec["train_gpu_s"] > 0
    assert rec["served_hash"] == out.served_hash and rec["rounds"] is None and rec["selection"] is None
    assert [p["name"] for p in rec["phases"]] == ["sft"]
    # a later call in either container finds everything done
    assert w.stage(w.ctx(container="dev"), w.inp()) == out and len(w.sft.calls) == 1


def test_rank_of_a_new_adapter_and_of_a_continued_one(tmp_path):
    w = World(tmp_path, "strategy.train.params={lora_rank: 8}")
    out = w.stage(w.ctx(), w.inp())
    assert w.sft.calls[0]["rank"] == 8
    # padded tokens per micro-batch are capped by default (4 x 3,792 tokens ran out of memory on a 96 GB card)
    assert w.sft.calls[0]["max_batch_tokens"] == tr.SFT_MAX_BATCH_TOKENS == 8192
    parent = Checkpoint(ckpt_id="g0000-p", parent_id=w.base, track=w.config.track, adapter_hash=out.adapter_hash,
                        master_hash="m", served_hash="s", strategy_id=w.sid, train_budget_gpu_s=1.0,
                        distill_kind="self")
    w.rt.lineage.register_candidate(parent, 0)
    w.stage(w.ctx("next", parent=parent.ckpt_id), w.inp(parent.ckpt_id))
    assert w.sft.calls[1]["rank"] == 8 and w.sft.calls[1]["init_adapter"] == w.rt.adapter_dir(out.adapter_hash) / "peft"

    other = World(tmp_path, "strategy.train.params={lora_rank: 32}", name="other")
    peft = other.rt.adapter_dir(out.adapter_hash) / "peft"
    peft.parent.mkdir(parents=True)
    (w.rt.adapter_dir(out.adapter_hash) / "peft").rename(peft)
    other.rt.lineage.register_candidate(parent.model_copy(update={"parent_id": other.base, "strategy_id": other.sid}), 0)
    with pytest.raises(StageFailure, match="asks for LoRA rank 32, but .* has rank 8; changing the rank"):
        other.stage(other.ctx(parent=parent.ckpt_id), other.inp(parent.ckpt_id))


# ---------------------------------------------------------------- opsd rounds

OPSD = ("strategy.train.params={loss: opsd, rounds: 4, steps_per_round: 7, probe_items_per_template: 1, "
        "opsd: {max_output_tokens: 512}}")


def test_opsd_rounds_alternate_containers_and_go_on_to_the_last_round(tmp_path, monkeypatch):
    """Review of 2026-12-07: a probe plateau stops nothing - probe 0.5, 0.75, 0.6, 0.9: the improvement comes
    in the fourth round, which a stop after the third flat round never reached; the latest weights are the
    result whatever the probe (the next round and the next generation train from them)."""
    w = World(tmp_path, OPSD, "strategy.stop.params={patience: 1}", monkeypatch=monkeypatch)
    n0 = len(w.pool.calls)
    out, trail = w.drive(start="train")
    assert trail == [("train", ["r1.rollouts", "r1.train"]), ("dev", ["r1.probe", "r2.rollouts"]),
                     ("train", ["r2.train"]), ("dev", ["r2.probe", "r3.rollouts"]), ("train", ["r3.train"]),
                     ("dev", ["r3.probe", "r4.rollouts"]), ("train", ["r4.train"]), ("dev", ["r4.probe"])]
    calls = w.rounds.calls
    assert len(calls) == 4 and not w.sft.calls
    assert [c["steps"] for c in calls] == [7, 7, 7, 7] and {c["lr"] for c in calls} == {1e-4}
    assert all(c["top_k"] == 256 and c["teacher_adapter"] is None and c["max_output_tokens"] == 512
               and c["attention_only"] is True for c in calls)
    assert len({c["seed"] for c in calls}) == 4
    shas = [p["adapter_hash"] for p in w.record(out)["phases"]]
    assert calls[0]["init_adapter"] is None  # the parent is the base model
    assert [c["init_adapter"] for c in calls[1:]] == [w.rt.adapter_dir(s) / "peft" for s in shas[:3]]
    assert out.adapter_hash == shas[3] and out.n_steps == 28  # the last round's adapter is the result

    # round 1: the STUDENT stage's own samples, no request; one rollout per selected task
    r1 = calls[0]["rollouts"]
    first_new = requests(w, n0)[0]
    assert first_new["task_id"] in w.probe_answers  # the first request of TRAIN is a probe
    assert len(r1) == 8 and {r["id"].split(":")[0] for r in r1} == {e.id for e in w.examples}
    by_id = {e.id: e for e in w.examples}
    for r in load_rollouts(calls[0]["rollouts_path"]):
        ex = by_id[r.id.split(":")[0]]
        assert r.messages == ex.messages and r.reasoning and r.reasoning_effort == "medium" and r.complete
        (teacher,) = r.teacher_messages
        assert teacher["content"].startswith(ex.messages[0]["content"] + ro.PRIVILEGED_HEADER)
        assert ex.answer in teacher["content"] and ex.reasoning not in teacher["content"]
    # rounds 2 and 3: sampled from the adapter of the round before, loaded into the replica first
    names = [adapter_name(s) for s in shas]
    sampled = [c for c in requests(w, n0) if c["task_id"] not in w.probe_answers]
    assert {c["model"] for c in sampled} == set(names[:3]) and len(sampled) == 24
    assert all(c["config"] == w.rt.standard and c["role"] == Role.student for c in sampled)
    assert {c["ckpt"] for c in sampled} == {f"{w.base}+{n}" for n in names[:3]}
    assert [x for x in w.lora if x[0] == "load"] == [("load", n) for n in names]
    assert w.served == {w.config.base_model, names[3]}  # one adapter of ours at a time
    # the probe: dev-split procedural tasks, the same ones for every round
    probes = [c for c in requests(w, n0) if c["task_id"] in w.probe_answers]
    assert all(c["task_id"].startswith("dev-") for c in probes) and w.probe_models == names
    assert len(probes) == 4 * len(w.probe_answers)
    rec = w.record(out)
    assert rec["rounds"]["probe_scores"] == pytest.approx([0.5, 0.75, 0.6, 0.9], abs=0.05)
    assert rec["rounds"]["stopped"] == "all rounds done"
    assert [r["rollouts"]["source"] for r in rec["rounds"]["rounds"]] == ["student_stage"] + ["sampled"] * 3
    assert rec["rounds"]["last_adapter"] == rec["rounds"]["best_adapter"] == out.adapter_hash and rec["loss"] == "opsd"
    assert rec["rounds"]["best_probe_adapter"] == shas[3] and rec["rounds"]["best_probe_round"] == 3
    assert rec["train_tokens"] > 0  # the rollouts and the probe are charged to the stage
    # nothing sampled by TRAIN is in the registry (the next generation's profile is computed from it)
    assert {a.ckpt for a in w.reg.iter_records(Attempt, 0)} == {w.base}
    # everything is on disk: another call needs nothing
    again, trail = w.drive(start="dev")
    assert again == out and trail == [("dev", [])] and len(w.rounds.calls) == 4


def test_crash_inside_a_round_reruns_only_that_substep(tmp_path, monkeypatch):
    w = World(tmp_path, OPSD.replace("rounds: 4", "rounds: 2"), monkeypatch=monkeypatch)
    w.rounds.fail_at = {2: Crash()}
    with pytest.raises(Crash):
        w.drive()
    assert w.ctx().steps.names() == ["r1.rollouts", "r1.train", "r1.probe", "r2.rollouts"]
    n_requests, n_loads = len(w.pool.calls), len(w.lora)
    w.rounds.fail_at = {}
    out, trail = w.drive(start="dev")
    assert trail == [("dev", []), ("train", ["r2.train"]), ("dev", ["r2.probe"])]
    assert [c["rollouts_path"] for c in w.rounds.calls[1:]] == [w.rounds.calls[1]["rollouts_path"]] * 2
    new = requests(w, n_requests)
    assert new and all(c["task_id"] in w.probe_answers for c in new)  # only round 2 is probed, nothing is resampled
    assert len(w.lora) > n_loads and out.adapter_hash == w.record(out)["phases"][1]["adapter_hash"]


def test_diverged_round_and_a_round_that_is_never_better(tmp_path, monkeypatch):
    w = World(tmp_path, OPSD.replace("rounds: 4", "rounds: 3"), monkeypatch=monkeypatch)
    w.probe_schedule = [0.75, 0.5, 0.6]
    out, _ = w.drive()
    rec = w.record(out)
    # the first round probed best, the last round's weights are the result; the best is recorded beside it
    assert out.adapter_hash == rec["phases"][2]["adapter_hash"] and len(rec["phases"]) == 3
    assert rec["rounds"]["best_probe_adapter"] == rec["phases"][0]["adapter_hash"] and rec["rounds"]["best_probe_round"] == 0
    assert rec["rounds"]["stopped"] == "all rounds done"
    # stopping on a plateau is an explicit choice (stop.params.early_stop); the result is still the latest weights
    e = World(tmp_path, OPSD, "strategy.stop.params={patience: 1, early_stop: true}", monkeypatch=monkeypatch,
              name="early")
    out_e, _ = e.drive()
    rec_e = e.record(out_e)
    assert len(rec_e["phases"]) == 3 and rec_e["rounds"]["stopped"].startswith("round 3: no better probe score")
    assert out_e.adapter_hash == rec_e["phases"][2]["adapter_hash"]

    w2 = World(tmp_path, OPSD, monkeypatch=monkeypatch, name="nan")
    w2.rounds.fail_at = {1: FloatingPointError("non-finite loss at step 3")}
    with pytest.raises(TrainDiverged, match="non-finite"):
        w2.drive()
    assert w2.ctx().budget.spent.gpu_s == 0 and w2.ctx().steps.names() == ["r1.rollouts"]


def test_sft_then_opsd_samples_from_the_sft_adapter_and_teaches_with_the_parent(tmp_path):
    w = World(tmp_path, "strategy.train.params={loss: sft_then_opsd, rounds: 1, steps_per_round: 5, top_k: 64, "
                        "rollouts_per_task: 2, privileged_reasoning: true}")
    n0 = len(w.pool.calls)
    out = w.stage(w.ctx(), w.inp())  # one process that is not bound to a container does everything
    assert w.ctx().steps.names() == ["sft", "r1.rollouts", "r1.train"]  # one round: no probe
    sft_sha = w.record(out)["phases"][0]["adapter_hash"]
    (call,) = w.rounds.calls
    assert call["init_adapter"] == w.rt.adapter_dir(sft_sha) / "peft" and call["top_k"] == 64
    assert call["teacher_adapter"] is None and out.n_steps == 24 + 5 and out.final_loss == 0.25
    sampled = requests(w, n0)
    assert len(sampled) == 16 and {c["model"] for c in sampled} == {adapter_name(sft_sha)}
    (r,) = [x for x in load_rollouts(call["rollouts_path"])][:1]
    assert "Reasoning:\n" in r.teacher_messages[0]["content"]

    # with an adapter as the parent, that adapter is the frozen teacher and round 1 has to sample
    parent = Checkpoint(ckpt_id="g0000-p", parent_id=w.base, track=w.config.track, adapter_hash=out.adapter_hash,
                        master_hash="m", served_hash="s", strategy_id=w.sid, train_budget_gpu_s=1.0,
                        distill_kind="self")
    w.rt.lineage.register_candidate(parent, 0)
    out2 = w.stage(w.ctx("g1", parent=parent.ckpt_id), w.inp(parent.ckpt_id))
    peft = w.rt.adapter_dir(out.adapter_hash) / "peft"
    assert w.sft.calls[1]["init_adapter"] == peft and w.rounds.calls[1]["teacher_adapter"] == peft
    assert w.rounds.calls[1]["rank"] == 16 and out2.adapter_hash != out.adapter_hash


def test_rollouts_that_fail_too_often_fail_the_stage_and_are_resumed(tmp_path):
    w = World(tmp_path, "strategy.train.params={loss: sft_then_opsd, rounds: 1}")
    real, state = w.pool.answer, {"down": True}
    w.pool.answer = lambda call: ConnectionError("refused") if state["down"] else real(call)
    with pytest.raises(StageFailure, match="8 of 8 rollout requests .* failed"):
        w.stage(w.ctx(), w.inp())
    assert w.ctx().steps.names() == ["sft"] and len(w.sft.calls) == 1
    state["down"] = False
    w.stage(w.ctx(), w.inp())
    assert len(w.sft.calls) == 1 and len(w.rounds.calls) == 1


# ----------------------------------------------------------------------- srt

def test_srt_builds_generation_and_revision_examples_from_the_registry(tmp_path, monkeypatch):
    w = World(tmp_path, "strategy.train.params={loss: srt}")
    out = w.stage(w.ctx(container="train"), w.inp())
    (call,) = w.sft.calls
    examples = load_examples(call["examples_path"])
    gen = [e for e in examples if e.id.endswith(":gen")]
    rev = [e for e in examples if e.id.endswith(":rev")]
    assert len(gen) == 8 and len(rev) == 8  # every selected task has a failed student answer
    by_id = {e.id: e for e in w.examples}
    for e in rev:
        src = by_id[e.id.split(":")[0]]
        task, failed, feedback = e.messages
        assert task == src.messages[0] and failed["role"] == "assistant" and failed["content"] != src.answer
        assert feedback["content"].startswith("Your previous answer was checked by an automatic verifier")
        assert (e.answer, e.reasoning, e.reasoning_effort) == (src.answer, src.reasoning, "medium")
        assert not w.rt.verify(w.reg.get(Task, w.experiences()[src.id].task_id), failed["content"]).passed
    rec = w.record(out)
    assert rec["loss"] == "srt" and rec["phases"][0]["name"] == "srt"
    assert rec["metrics"]["data"] == {"n_selected": 8, "n_srt_records": 8, "n_revision": 8, "n_examples": 16}

    monkeypatch.setitem(sys.modules, "rsi.train.srt", None)  # the module is not there
    with pytest.raises(StageFailure, match="the srt_examples trainer cannot be imported"):
        w.stage(w.ctx("again", container="train"), w.inp())
    assert len(w.sft.calls) == 1


# ---------------------------------------------------------------------- grpo

def test_grpo_groups_the_samples_of_a_task_and_rewards_short_verified_answers(tmp_path):
    from rsi.train.grpo import load_grpo_rollouts

    w = World(tmp_path, "strategy.train.params={loss: grpo, rounds: 1, steps_per_round: 3, lambda_len: 0.5, "
                        "grpo: {lr: 2.0e-5, clip_high: 0.3}}")
    n0 = len(w.pool.calls)
    out = w.stage(w.ctx(), w.inp())
    assert len(w.pool.calls) == n0  # round 1 uses the STUDENT stage's samples and their verdicts
    (call,) = w.rounds.calls
    assert (call["steps"], call["lr"], call["clip_high"], call["init_adapter"]) == (3, 2e-5, 0.3, None)
    assert "top_k" not in call and "teacher_adapter" not in call
    lines = call["rollouts"]
    assert len(lines) == 32 and all(set(ln) == {"id", "group", "messages", "answer", "reasoning", "complete",
                                                "reasoning_effort", "reward"} for ln in lines)
    assert len(load_grpo_rollouts(call["rollouts_path"])) == 32  # the real reader accepts them
    by_group: dict = {}
    for ln in lines:
        by_group.setdefault(ln["group"], []).append(ln["reward"])
    kinds = {tid: w.reg.get(Task, tid).kind for tid in by_group}
    assert sorted(kinds.values()) == ["abduction"] * 4 + ["induction"] * 4
    reward = 1 - 0.5 * 40 / 1000  # 40 output tokens, B_std = 1000
    for tid, rewards in by_group.items():
        assert rewards == ([0.0] * 4 if kinds[tid] == "abduction" else [reward, 0.0, reward, 0.0])
    rec = w.record(out)
    assert rec["rounds"]["rounds"][0]["rollouts"]["mixed_groups"] == 4 and rec["rounds"]["trainer"] == "grpo"
    assert ro.grpo_reward(True, 2000, 1000, 0.5) == 0.0 and ro.grpo_reward(False, 1, 1000, 0.5) == 0.0


def test_grpo_round_without_a_learning_signal_is_skipped_and_the_next_one_samples_again(tmp_path, monkeypatch):
    class NoLearningSignal(ValueError):
        pass

    w = World(tmp_path, "strategy.train.params={loss: grpo, rounds: 2, steps_per_round: 3, rollouts_per_task: 2}",
              monkeypatch=monkeypatch)
    w.rounds.fail_at = {1: NoLearningSignal("all 8 groups have equal rewards")}
    n0 = len(w.pool.calls)
    out = w.stage(w.ctx(), w.inp())
    assert w.ctx().steps.names() == ["r1.rollouts", "r1.train", "r2.rollouts", "r2.train", "r2.probe"]
    rounds = w.record(out)["rounds"]["rounds"]
    assert rounds[0]["skipped"] == "all 8 groups have equal rewards" and rounds[0]["rollouts"]["source"] == "student_stage"
    assert rounds[1]["rollouts"]["source"] == "sampled" and rounds[1]["adapter_hash"] == out.adapter_hash
    sampled = [c for c in requests(w, n0) if c["task_id"] not in w.probe_answers]
    assert len(sampled) == 16 and {c["model"] for c in sampled} == {w.config.base_model}  # still the parent
    assert w.rounds.calls[1]["init_adapter"] is None

    # no task with both a verified and a failed sample in any round: there is nothing to return
    lost = World(tmp_path, "strategy.train.params={loss: grpo, rounds: 2}", name="lost")
    lost.rounds.fail_at = {1: NoLearningSignal("all 8 groups have equal rewards")}
    lost.student_always_wrong = True
    with pytest.raises(StageFailure, match="produced no adapter: round 1: all 8 groups have equal rewards; "
                                           "round 2: every task's samples have the same reward"):
        lost.stage(lost.ctx(), lost.inp())
    assert len(lost.rounds.calls) == 1  # round 2 was not even handed to the trainer


# ---------------------------------------------------------- gradient selection

SELECT = "strategy.select.params={gradient_mode: lora, fraction: 0.5, w_harm: 0.25, retain_max: 3}"


def test_gradient_selection_is_the_first_substep_in_the_training_container(tmp_path):
    w = World(tmp_path, SELECT, "strategy.train.params={epochs: 2}")
    assert len(w.examples) == 8  # with a gradient mode SELECT leaves the size cut (fraction 0.5) to TRAIN
    with pytest.raises(NeedsContainer) as err:
        w.stage(w.ctx(container="dev"), w.inp())
    assert err.value.container == "train" and not w.grad.calls
    out = w.stage(w.ctx(container="train"), w.inp())
    assert w.ctx().steps.names() == ["select", "sft"]
    (call,) = w.grad.calls
    assert call["candidates"] == [e.id for e in w.examples]  # the cut is made once, by the gradient score
    # reference: the student failed every sample and the teacher solved; retain: solved every time
    assert {w.kind(i) for i in call["reference"]} == {"abduction"} and len(call["reference"]) == 4
    assert all(w.experiences()[i].scores["p_s"] == 0 for i in call["reference"])
    assert len(call["retain"]) == 3 and all(i.startswith("retain:") for i in call["retain"])
    assert {w.reg.get(Task, i.split(":", 1)[1]).kind for i in call["retain"]} == {"deduction"}
    assert call["select_params"] == {"mode": "a@4", "max_train_fraction": 0.2, "top_fraction": 0.5, "w_align": 1.0,
                                     "w_novelty": 0.5, "w_brevity": 0.25, "w_redundancy": 0.5, "w_harm": 0.25}
    est = tr.estimate_train_gpu_s(tr.TrainSettings.from_spec(w.rt.strategies.get(w.sid)), {"epochs": 2},
                                  [tr._tokens(e) for e in w.examples])
    assert call["train_gpu_s"] == pytest.approx(est) and est > tr.MODEL_LOAD_S
    assert call["init_adapter"] is None and call["seed"] == w.ctx().seed
    assert Path(call["previous_path"]).read_text() == ""  # generation 0: nothing was trained on before
    # the fake scorer aligns the reference experiences best: they are what is trained on
    trained = load_examples(w.sft.calls[0]["examples_path"])
    assert sorted(e.id for e in trained) == sorted(call["reference"]) and w.sft.calls[0]["epochs"] == 2
    # scores and report next to the experiences
    scores = [json.loads(x) for x in
              (w.root / "pipeline" / "gen_0000" / "experience_scores-tr.jsonl").read_text().splitlines()]
    assert len(scores) == 8 and sum(s["selected"] for s in scores) == 4
    assert all(s["scores"]["align"] == float(s["selected"]) and s["task_id"] == w.experiences()[s["exp_id"]].task_id
               and s["gradient_mode"] == "lora" for s in scores)
    report = json.loads((w.root / "pipeline" / "gen_0000" / "experience_scores-tr.report.json").read_text())
    assert report["report"]["used_mode"] == "a@4" and report["budget_gpu_s"] == pytest.approx(0.2 * est)
    assert (report["n_candidates"], report["n_reference"], report["n_retain"], report["n_previous"]) == (8, 4, 3, 0)
    rec = w.record(out)
    assert rec["selection"]["sets"] == "experiences.jsonl of SELECT" and rec["substeps"] == ["select", "sft"]
    assert rec["metrics"]["data"]["n_examples"] == 4 and rec["train_gpu_s"] > 0
    # nothing is scored twice
    assert w.stage(w.ctx(container="dev"), w.inp()) == out and len(w.grad.calls) == 1


def test_novelty_is_measured_against_what_earlier_generations_trained_on(tmp_path):
    w = World(tmp_path)
    assert tr.previous_examples(w.rt, 1, 100) == []  # generation 0 has no completed TRAIN yet
    res = w.runner.run(0, until=State.TRAIN)
    assert res.status == GenStatus.paused, res.detail
    assert [e.id for e in tr.previous_examples(w.rt, 1, 100)] == [e.id for e in w.examples]
    assert len(tr.previous_examples(w.rt, 1, 3)) == 3 and tr.previous_examples(w.rt, 0, 100) == []


def test_gradient_selection_from_the_registry_when_select_left_no_experience_file(tmp_path):
    w = World(tmp_path, "strategy.select.params={gradient_mode: random_projection, fraction: 0.5, retain_max: 2}",
              "strategy.train.params={loss: opsd, rounds: 1}")
    (w.select_dir / tr.EXPERIENCES).unlink()  # as a SELECT of an earlier version of the pipeline
    out = w.stage(w.ctx(container="train"), w.inp())
    (call,) = w.grad.calls
    assert call["select_params"]["mode"] == "c@4" and sorted(call["candidates"]) == sorted(e.id for e in w.examples)
    assert call["reference"] and all(w.experiences()[i].scores["p_s"] == 0 for i in call["reference"])
    assert len(call["retain"]) == 2 and all(i.startswith("retain:") for i in call["retain"])
    assert w.record(out)["selection"]["sets"] == "registry (student failed every sample)"
    # the rounds work on the experiences that were kept
    kept = [i for i in call["candidates"] if i in call["reference"]][:max(1, round(0.5 * len(call["candidates"])))]
    assert {r["id"].split(":")[0] for r in w.rounds.calls[0]["rollouts"]} == set(kept)


def test_gradient_selection_is_skipped_when_there_is_nothing_to_align_with(tmp_path):
    w = World(tmp_path, "strategy.select.params={gradient_mode: last4_layers}")
    lines = [json.loads(x) for x in (w.select_dir / tr.EXPERIENCES).read_text().splitlines()]
    for ln in lines:
        if ln["meta"]["label"] == "student_failed":
            ln["meta"]["solved_by"] = "student"
    (w.select_dir / tr.EXPERIENCES).write_text("".join(json.dumps(ln) + "\n" for ln in lines))
    out = w.stage(w.ctx(container="train"), w.inp())
    assert not w.grad.calls and w.sft.calls[0]["n_examples"] == 8
    assert "gradient selection skipped" in w.record(out)["notes"][0]


# --------------------------------------------------------- proposer examples

def test_proposer_examples_join_the_sft_set_when_the_strategy_says_so(tmp_path):
    w = World(tmp_path, "strategy.train.params={train_proposer: true}")
    proposer = tr._read_with_meta(w.select_dir / tr.PROPOSER_EXAMPLES)
    assert proposer and all(ex.id.startswith("proposal:") for ex, _ in proposer)  # written by the real SELECT
    out = w.stage(w.ctx(container="train"), w.inp())
    trained = load_examples(w.sft.calls[0]["examples_path"])
    assert [e.id for e in trained] == [e.id for e in w.examples] + [ex.id for ex, _ in proposer]
    assert w.record(out)["metrics"]["data"]["proposer_examples"] == {
        "path": str(w.select_dir / tr.PROPOSER_EXAMPLES), "n": len(proposer)}

    off = World(tmp_path, name="off")
    off.stage(off.ctx(container="train"), off.inp())
    assert off.sft.calls[0]["n_examples"] == 8 and (off.select_dir / tr.PROPOSER_EXAMPLES).is_file()

    # a training set that is not this generation's SELECT output has no SELECT directory
    fixed = off.art.put_bytes((off.art.get_path(off.sel["output"]["selected_set_ref"])).read_bytes() + b"\n")
    inp = off.inp().model_copy(update={"selected_set_ref": fixed})
    assert tr.select_work_dir(off.rt, off.ctx(), inp) is None
    assert tr.select_work_dir(off.rt, off.ctx(), off.inp()) == off.select_dir


# ------------------------------------------------ srt_then_opsd, the random-selection control, Track B

def test_srt_then_opsd_is_sd_zero_in_two_phases(tmp_path):
    """Revision-SD first (generation + revision examples), then the on-policy rounds from its result."""
    w = World(tmp_path, "strategy.train.params={loss: srt_then_opsd, rounds: 1, steps_per_round: 5}")
    n0 = len(w.pool.calls)
    out = w.stage(w.ctx(), w.inp())
    assert w.ctx().steps.names() == ["sft", "r1.rollouts", "r1.train"]
    rec = w.record(out)
    assert rec["loss"] == "srt_then_opsd" and [p["name"] for p in rec["phases"]] == ["srt", "r1"]
    examples = load_examples(w.sft.calls[0]["examples_path"])
    assert sum(e.id.endswith(":gen") for e in examples) == sum(e.id.endswith(":rev") for e in examples) == 8
    srt_sha = rec["phases"][0]["adapter_hash"]
    (call,) = w.rounds.calls
    assert call["init_adapter"] == w.rt.adapter_dir(srt_sha) / "peft" and call["teacher_adapter"] is None
    assert {c["model"] for c in requests(w, n0)} == {adapter_name(srt_sha)}  # the rollouts are the srt adapter's
    assert out.adapter_hash == rec["phases"][1]["adapter_hash"] and out.n_steps == 3 * 16 + 5
    # it is a composition a strategy file may name; what the meta-controller searches is unchanged
    assert "srt_then_opsd" in tr.EXTRA_LOSSES and "srt_then_opsd" not in tr.LOSSES
    cfg = tr.TrainSettings.from_spec(spec({"loss": "srt_then_opsd", "rounds": 2, "steps_per_round": 50}))
    per = tr.STEP_COST_S[0] + tr.STEP_COST_S[1] * 2.0
    assert tr.estimate_train_gpu_s(cfg, {}, [2000]) == pytest.approx(
        tr.MODEL_LOAD_S + 3 * per + 2 * (tr.MODEL_LOAD_S + 50 * per * tr.OPSD_COST_FACTOR))


def test_random_selection_is_the_control_of_gradient_selection(tmp_path):
    """gradient_mode random: the same candidates and the same count as a gradient mode, drawn with the
    stage seed; no model is loaded, so the sub-step runs in whichever container comes first."""
    w = World(tmp_path, "strategy.select.params={gradient_mode: random, fraction: 0.5}")
    assert len(w.examples) == 8  # as with a gradient mode, SELECT leaves the size cut to TRAIN
    with pytest.raises(NeedsContainer) as err:
        w.stage(w.ctx(container="dev"), w.inp())
    assert err.value.container == "train" and w.ctx().steps.names() == ["select"] and not w.grad.calls
    out = w.stage(w.ctx(container="train"), w.inp())
    assert w.ctx().steps.names() == ["select", "sft"] and not w.grad.calls
    trained = [e.id for e in load_examples(w.sft.calls[0]["examples_path"])]
    assert len(trained) == 4 and set(trained) < {e.id for e in w.examples}
    scores = [json.loads(x) for x in
              (w.root / "pipeline" / "gen_0000" / "experience_scores-tr.jsonl").read_text().splitlines()]
    assert len(scores) == 8 and [s["exp_id"] for s in scores if s["selected"]] != [] and all(
        s["gradient_mode"] == "random" and 0 <= s["scores"]["random"] < 1
        and s["task_id"] == w.experiences()[s["exp_id"]].task_id for s in scores)
    chosen = sorted((s["rank"], s["exp_id"]) for s in scores if s["selected"])
    assert [i for _, i in chosen] == trained  # in the order of the draw
    assert max(s["scores"]["random"] for s in scores if s["selected"]) < min(
        s["scores"]["random"] for s in scores if not s["selected"])
    rec = w.record(out)
    assert rec["selection"]["report"]["used_mode"] == "random" and rec["selection"]["n_candidates"] == 8
    assert rec["metrics"]["data"]["n_examples"] == 4 and rec["substeps"] == ["select", "sft"]
    # the draw depends on the stage seed and the experience ids only: another execution repeats it
    w.stage(w.ctx("again", container="train"), w.inp())
    assert [e.id for e in load_examples(w.sft.calls[1]["examples_path"])] == trained
    # max_examples caps it, as it caps the gradient modes; the name is no gradient plan of the scorer
    w2 = World(tmp_path / "cap", "strategy.select.params={gradient_mode: random, fraction: 0.5, max_examples: 3}")
    w2.stage(w2.ctx(container="train"), w2.inp())
    assert w2.sft.calls[0]["n_examples"] == 3
    assert tr.RANDOM_MODE not in tr.GRADIENT_MODES
    assert tr.TrainSettings.from_spec(spec(select={"gradient_mode": "random"})).gradient_mode == "random"
    w3 = World(tmp_path / "bad", "strategy.select.params={gradient_mode: random, fraction: 1.5}")
    with pytest.raises(StageFailure, match=r"select.params.fraction: expected a number in \(0, 1\]"):
        w3.stage(w3.ctx(container="train"), w3.inp())


def test_track_b_goes_to_loop_self_distillation_and_track_a_never_does(tmp_path, monkeypatch):
    from rsi.pipeline import trackb
    from rsi.store.schemas import Track

    w = World(tmp_path)
    seen = []
    monkeypatch.setattr(trackb, "train_trackb", lambda rt, ctx, inp, **kw: seen.append((rt, ctx.track, kw)) or "B")
    out = w.stage(w.ctx(container="train"), w.inp())  # Track A: the stage above, as before
    assert not seen and len(w.sft.calls) == 1 and out.adapter_hash
    ctx_b = dataclasses.replace(w.ctx("b", container="train"), track=Track.b)
    assert w.stage(ctx_b, w.inp()) == "B" and len(w.sft.calls) == 1
    assert seen == [(w.rt, Track.b, {"trainers": w.stage.trainers})]


def test_build_records_a_reference_that_the_served_candidate_reproduces(tmp_path, monkeypatch):
    """Dev instruction 1/2 step 6: what the candidate did when it was built is reproduced later from its file,
    nothing reused; a server that answers otherwise does not reproduce it; another domain's adapter is refused."""
    from rsi.serve import binding
    from rsi.serve import reproduce as rp

    w = World(tmp_path, monkeypatch=monkeypatch)
    res = w.runner.run(0, until=State.BUILD)
    assert res.status == GenStatus.paused, res.detail
    d = rp.serve_dir(w.root, 0)
    summary = json.loads((d / "reference_summary.json").read_text())
    assert summary["set"] == "procedural:dev" and summary["n_tasks"] > 0
    assert json.loads((d / "manifest.json").read_text())["reference"] == summary
    rep = rp.reproduce(w.rt, "cand:0")
    assert rep["reproduced"] and rep["agreement"] == 1.0 and rep["missing"] == 0, rep
    assert any(p.name.startswith("reproduced-") for p in d.iterdir())
    name = adapter_name(w.rt.lineage.checkpoint(rep["ckpt"]).adapter_hash)
    w.probe_schedule[w.probe_models.index(name)] = 1.0 - summary["accuracy"]  # now it answers the others right
    other = rp.reproduce(w.rt, "cand:0", tolerance=0.0)
    assert not other["reproduced"] and other["agreement"] < 1.0
    assert len(summary["seeds"]) == rp.REFERENCE_SEEDS
    # a replica that does not serve /reset_prefix_cache (vLLM outside dev mode): said so, nothing answered
    import httpx

    with monkeypatch.context() as m, pytest.raises(StageFailure, match="VLLM_SERVER_DEV_MODE=1"):
        m.setattr(httpx, "post", lambda url, **k: httpx.Response(404, request=httpx.Request("POST", url)))
        rp.reproduce(w.rt, "cand:0", reset_prefix_cache=True)
    # an adapter bound to another domain is refused before anything is loaded
    ck = w.rt.lineage.checkpoint(rep["ckpt"])
    p = w.rt.adapter_dir(ck.adapter_hash) / binding.BINDING_FILE
    b = json.loads(p.read_text())
    p.write_text(json.dumps({**b, "domain": {"id": "other", "profile_hash": "x"}}))
    with pytest.raises(StageFailure, match="trained for domain 'other'"):
        rp.reproduce(w.rt, "cand:0")


def test_reproduction_compares_verdicts_and_tolerates_sampling_noise():
    from rsi.eval.harness import ItemResult
    from rsi.serve import reproduce as rp

    def cells(correct):
        return [ItemResult(task_id=f"t{i}", domain="d", cluster="k", difficulty=None, ckpt="c", seed=1, correct=c,
                           out_tokens=10, wall_s=1.0) for i, c in enumerate(correct)]

    ref = cells([True] * 10 + [False])
    noisy = rp.compare(ref, cells([False, False] + [True] * 9))   # the acceptance run: 2 lost, 1 gained
    assert (noisy["lost"], noisy["gained"], noisy["agreement"]) == (2, 1, round(8 / 11, 6))
    assert noisy["loss_p_value"] == 0.5
    broken = rp.compare(ref, cells([False] * 11))                 # a wrong adapter or template: 10 lost
    assert broken["loss_p_value"] == round(1 / 1024, 6) < 0.05
    assert rp.loss_p_value(0, 0) == 1.0 and rp.loss_p_value(0, 3) == 1.0
