"""Regression tests for Issue #2 MedChem v4 learning fixes."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_all_failed_exploration import CASES, CFG, collection
from test_learning_objectives import TinyProcessor, _case
from test_native_answer_ce import StrictProcessor, sampled
from test_numeric_objective import LowRankBackbone
from test_trace_objective import Processor, trainer  # noqa: F401

from rsi.medchem import (
    blind,
    curriculum_controller,
    exposure_history,
    field_loss,
    live,
    native_distillation,
    native_experiments,
    numeric_objective,
    online,
    outcome_learning,
    reasoning,
    session,
    shadow,
    stream,
    trace_candidates,
    trace_objective,
    train,
    training_rewards,
)
from rsi.medchem.common import digest, dumps
from rsi.medchem.tasks import MedChemFamily


class ContextSensitiveModel(torch.nn.Module):
    """Causal model whose later-position logits genuinely depend on earlier tokens."""

    def __init__(self, vocab=264, dim=8):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, dim)
        self.embed.weight.requires_grad_(False)
        self.lora = torch.nn.Linear(dim, dim, bias=False)
        self.lm_head = torch.nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight.requires_grad_(False)
        self.seen_cols = []
        self.seen_ids = []
        self.disabled = False

    def disable_adapter(self):
        class _Ctx:
            def __enter__(_self):
                self.disabled = True

            def __exit__(_self, *args):
                self.disabled = False

        return _Ctx()

    def forward(self, input_ids, logits_to_keep=None, **kwargs):
        self.seen_ids.append(input_ids.detach().cpu().tolist())
        x = self.embed(input_ids)
        # Running causal mean makes answer logits sensitive to preceding CoT tokens.
        steps = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(
            1, -1, 1
        )
        h = x.cumsum(dim=1) / steps
        if not self.disabled:
            h = h + self.lora(h)
        if logits_to_keep is not None:
            self.seen_cols.append(logits_to_keep.detach().cpu().tolist())
            h = h[logits_to_keep]
        return self.lm_head(h)


def _v4_policy():
    return live.Recipe().v4_policy()


def test_cot_conditioned_answer_ce_masks_thoughts_and_preserves_context(trainer):  # noqa: F811
    thought = "Check functional groups and log scale carefully."
    _, _task, row, _ = collection(
        0,
        generate=lambda i, truth: sampled(dumps(truth), thought=thought, eos=True),
        score=0.95,
    )
    proc = StrictProcessor()
    trainer.proc = proc
    policy = _v4_policy()
    batch, _, used = stream.TrainStream(CFG, CASES, proc=proc).reserve_batch(
        6, 1, {"applied_steps": 1}, [row], policy
    )
    assert used == [row["id"]]
    [ex] = [e for e in batch if e.native]
    encoded = train.encode(proc, session._target(ex), CFG, cot_context=True)
    full_ids = ex.native["trials"][0]["sampled_ids"]
    answer_start = 2 + len(thought.encode()) + 1
    assert encoded["cot_prefix"] == answer_start
    assert encoded["prompt_len"] == encoded["ids"].shape[1] - len(full_ids)
    # Labels contain opening [M, THINK] + final answer turn, never thought body tokens.
    assert encoded["labels"].tolist() == full_ids[:2] + full_ids[answer_start:]
    n = encoded["prompt_len"]
    assert encoded["cols"].tolist() == [
        n - 1,
        n,
        *range(n + answer_start - 1, n + len(full_ids) - 1),
    ]
    # Verify field_loss tags and answer_size understand the CoT-conditioned layout.
    tags = field_loss.target_spans(proc, ex, encoded["labels"], 0, cot_conditioned=True)
    assert tags[:4] == ["opening", "opening", "syntax", "syntax"]
    assert "unmapped" not in tags and "value" in tags and "unit" in tags
    assert field_loss.answer_size(proc, encoded["labels"], cot_conditioned=True) == (
        len(full_ids[answer_start:]) - 4
    )

    # Verify multi-window splits cover every label exactly once with CoT suffix preserved.
    small_limit = n + 14
    windows = list(train.training_windows(encoded, None, small_limit))
    assert len(windows) >= 2
    assert windows[0][0]["labels"].tolist() == full_ids[:2]
    assert [t for w, _ in windows for t in w["labels"].tolist()] == encoded[
        "labels"
    ].tolist()
    assert all(w["ids"].shape[1] <= small_limit for w, _ in windows)

    # Verify causal sensitivity: mutating thinking token IDs changes answer CE loss,
    # even though thinking token positions themselves carry zero loss.
    model = ContextSensitiveModel()
    weights = trace_objective.answer_weights(
        len(encoded["labels"]), 0.0, 0.0, cot_conditioned=True, reference_ce_scale=0.25
    )
    prior = reasoning.opening_policy(model, proc, encoded, 1)
    loss_a, _ = reasoning.window_loss(model, encoded, weights, prior, 0)
    perturbed = {**encoded, "ids": encoded["ids"].clone()}
    perturbed["ids"][0, n + 2 : n + answer_start - 1] = 65  # 'A'
    loss_b, _ = reasoning.window_loss(model, perturbed, weights, prior, 0)
    assert not torch.isclose(loss_a, loss_b)

    # End-to-end TrainerSession step with mixed CoT native + reference example.
    # (Reference example uses standard Processor to render its label.)
    trainer.proc = Processor()
    ref_ex = next(e for e in batch if not e.native)
    meta = {"loss_profile": reasoning.PROFILE, "recipe": asdict(policy)}
    metrics = trainer.train_step(
        [ex, ref_ex],
        policy.actual_lr(),
        key=digest("cot-step"),
        parent="M0",
        metadata=meta,
    )
    assert metrics["cot_conditioned_examples"] == 1
    assert metrics["reference_damped_examples"] == 1
    assert metrics["pair_beta"] == 4.0
    assert metrics["weight_decay"] == 0.01
    # Mass invariant required by scripts/continuous_audit.py.
    for detail in metrics["per_example"]:
        assert sum(f["weight"] for f in detail["fields"].values()) == pytest.approx(
            detail["mass"], abs=1e-6
        )
    assert metrics["per_example"][0]["cot_conditioned"] is True
    assert metrics["per_example"][0]["reference_damped"] is False
    assert metrics["per_example"][1]["cot_conditioned"] is False
    assert metrics["per_example"][1]["reference_damped"] is True
    assert metrics["per_example"][1]["fields"]["damped"]["weight"] > 0


def test_reference_ce_scale_damps_only_unconditioned_answers():
    uncond = trace_objective.answer_weights(
        10, 0.0, 0.0, cot_conditioned=False, reference_ce_scale=0.25
    )
    cond = trace_objective.answer_weights(
        10, 0.0, 0.0, cot_conditioned=True, reference_ce_scale=0.25
    )
    assert float(uncond[:2].sum()) == pytest.approx(reasoning.OPENING)
    assert float(uncond[2:].sum()) == pytest.approx(0.25 * (1 - reasoning.OPENING))
    assert float(cond[:2].sum()) == pytest.approx(reasoning.OPENING)
    assert float(cond[2:].sum()) == pytest.approx(1 - reasoning.OPENING)


def test_estimation_training_threshold_prevents_stage0_hijack_and_enables_kd():
    teacher_key = digest("specialist")
    policy = _v4_policy()

    def near_estimate(i, truth):
        # Within ~0.1 log units of truth (valid=True, exact=False, credit >= 0.70).
        if truth["unit"] == "log10":
            val = round(truth["value"] + 0.12, 4)
        else:
            val = round(truth["value"] * 1.25, 4)
        guess = dict(truth, value=val)
        reply = sampled(dumps(guess), thought=f"estimate-thought-{i}")
        if i == 1:
            reply["confirmed_specialist"] = teacher_key
        return reply

    stats, _task, row, _ = collection(
        0,
        family="prediction",
        score=0.5,
        generate=near_estimate,
        policy=policy,
    )
    assert stats["all_failed"] == 1
    assert stats["training_failed"] == 0
    assert row["recipe"]["native"]["teacher"] == teacher_key
    assert row["recipe"]["estimation_pass_threshold"] == 0.50

    proc = Processor()
    restored = stream._restore(CASES[0], row, strategy=policy, proc=proc, cfg=CFG)
    plan = outcome_learning.plan(proc, restored, policy=asdict(policy))
    assert plan.teacher is not None and plan.teacher["checkpoint"] == teacher_key

    # Near-accurate estimation must NOT trigger foundation drills.
    ts = stream.TrainStream(CFG, CASES, proc=proc)
    _, cursor, _ = ts.reserve_batch(1, 0, {}, [], policy)
    _, cursor, used = ts.reserve_batch(1, 1, cursor, [row], policy)
    assert used == [row["id"]]
    assert not any(
        r.get("foundation_for") == "estimation" for r in cursor["last"]["admissions"]
    )

    # Truly failing estimation triggers at most 1 predictive classification drill
    # (never Stage 0 metadata extraction), and foundation debt caps at 2.
    _, _, bad_row, _ = collection(
        0,
        family="prediction",
        score=0.5,
        generate=lambda i, truth: sampled("{}", thought=f"bad-{i}"),
        policy=policy,
    )
    _, cursor2, _ = ts.reserve_batch(1, 0, {}, [], policy)
    _batch2, cursor2, used2 = ts.reserve_batch(1, 1, cursor2, [bad_row], policy)
    assert used2 == [bad_row["id"]]
    drills = [r for r in cursor2["last"]["admissions"] if r.get("foundation_for")]
    assert len(drills) == 1
    assert drills[0]["foundation_for"] == "estimation"
    assert drills[0]["topic"] == "classification"
    assert drills[0].get("stage") is None

    # Repeated failures across steps cap exposure_history foundations at 2.
    cur = {"applied_steps": 0, "last": {"native_available": [], "admissions": []}}
    for step in range(1, 6):
        cur = {
            **cur,
            "applied_steps": step,
            "last": {
                "native_available": [],
                "admissions": [
                    {
                        "source_id": f"s-{step}-{j}",
                        "topic": "estimation",
                        "all_failed": True,
                        "training_failed": True,
                    }
                    for j in range(3)
                ],
            },
        }
        cur = exposure_history.commit(cur, {"native_learned": []})
    assert cur["native_exposure"]["foundations"]["estimation"] == 2


def test_structure_shaping_credit_and_pair_gate_and_beta_end_message():
    # Real RDKit chiral molecule: (S)-2-butanol
    expected = "CC[C@H](C)O"
    exact_score = training_rewards.structure_credit(
        expected, dumps({"smiles": "CC[C@H](C)O"})
    )
    stereo_score = training_rewards.structure_credit(
        expected, dumps({"smiles": "CC[C@@H](C)O"})
    )
    isomer_score = training_rewards.structure_credit(
        expected, dumps({"smiles": "CCCCO"})
    )
    other_score = training_rewards.structure_credit(
        expected, dumps({"smiles": "c1ccccc1"})
    )
    invalid_score = training_rewards.structure_credit(
        expected, dumps({"smiles": "not-a-smiles"})
    )
    assert exact_score == 1.0
    assert stereo_score == 0.85
    assert 0.35 <= isomer_score <= 0.80
    assert 0.0 <= other_score <= 0.50
    assert invalid_score == 0.0
    assert exact_score > stereo_score > isomer_score > other_score >= invalid_score

    # Create a structure task where BOTH draws have exact=False (credit=0.0)
    # but distinct RDKit shaping credits -> valid preference pair under v4_policy().
    chiral_case = {
        "group": "chiral-case",
        "endpoint": "Solubility",
        "unit": "nM",
        "compounds": [
            {"smiles": "CC[C@H](C)O", "value": 1.0},
            {"smiles": "CC[C@@H](C)N", "value": 2.0},
            {"smiles": "c1ccccc1O", "value": 3.0},
            {"smiles": "CCN(CC)CC", "value": 4.0},
        ],
    }
    task = MedChemFamily().make(
        chiral_case, "structure", 7, target_smiles="CC[C@H](C)O"
    )
    assert task.verifier_spec["expected"]["smiles"] == "CC[C@H](C)O"
    draw_a = sampled(dumps({"smiles": "CC[C@@H](C)O"}), thought="stereo-near")
    draw_b = sampled(dumps({"smiles": "c1ccccc1"}), thought="wrong-ring")
    t_a = blind.sample(task, "M0", "student", 0, draw_a, CFG)
    t_b = blind.sample(task, "M0", "specialist", 1, draw_b, CFG)
    assert not t_a["exact"] and not t_b["exact"]
    assert t_a["credit"] == t_b["credit"] == 0.0
    assert t_a["shaping_credit"] == 0.85
    assert t_b["shaping_credit"] < 0.50
    assert blind.trial_valid(task, t_a) and blind.trial_valid(task, t_b)
    assert not blind.trial_valid(task, dict(t_a, shaping_credit=0.12))

    ex = train.Example(
        task,
        dumps(task.verifier_spec["expected"]),
        native={"trials": [t_a, t_b], "teacher": None, "answer_source": None},
    )
    proc = Processor()
    policy = _v4_policy()
    # Legacy (structure_shaping=False) finds no pair; v4_policy() finds (t_a, t_b).
    assert outcome_learning.plan(proc, ex).winner is None
    plan = outcome_learning.plan(proc, ex, policy=asdict(policy))
    assert plan.winner["seed"] == 0 and plan.loser["seed"] == 1

    # Verify beta scaling and <|end_message|> supervision on reasoning_windows.
    encoded = train.encode(proc, session._target(ex), CFG)
    w_no_end = list(
        outcome_learning.reasoning_windows(encoded, plan.winner, 256, include_end=False)
    )
    w_with_end = list(
        outcome_learning.reasoning_windows(encoded, plan.winner, 256, include_end=True)
    )
    assert sum(len(b["labels"]) for b in w_with_end) == plan.winner["thinking"] + 1
    assert sum(len(b["labels"]) for b in w_no_end) == plan.winner["thinking"]
    assert w_with_end[-1]["labels"][-1].item() == 259  # END_MESSAGE

    # At zero-initialized LoRA (student == reference, margin == 0), gradient scales linearly with beta.
    gap = t_a["shaping_credit"] - t_b["shaping_credit"]
    model1 = ContextSensitiveModel()
    torch.nn.init.zeros_(model1.lora.weight)
    model4 = ContextSensitiveModel()
    model4.load_state_dict(model1.state_dict())
    outcome_learning.backward(
        model1,
        encoded,
        plan.winner,
        plan.loser,
        256,
        0.4,
        beta=1.0,
        gap=gap,
        include_end=True,
    )
    outcome_learning.backward(
        model4,
        encoded,
        plan.winner,
        plan.loser,
        256,
        0.4,
        beta=4.0,
        gap=gap,
        include_end=True,
    )
    assert model4.lora.weight.grad.norm().item() == pytest.approx(
        4.0 * model1.lora.weight.grad.norm().item(), rel=1e-5
    )

    # Native distillation also supports include_end=True.
    model_kd = ContextSensitiveModel()
    kd_loss, kd_wins = native_distillation.backward(
        model_kd,
        encoded,
        plan.winner,
        256,
        0.2,
        top_k=16,
        frozen=False,
        include_end=True,
    )
    assert kd_wins >= 1 and kd_loss >= 0.0


def test_pair_quality_gate_and_kd_best_rollout():
    teacher = digest("spec")
    base = {
        "question_id": "q",
        "inference_config_hash": "h",
        "valid": True,
        "confirmed": False,
        "exact": False,
        "checkpoint": "M0",
    }
    # Wrong-vs-wrong estimation draws (0.25 vs 0.20) must be rejected by quality gate.
    noisy = [
        {**base, "role": "student", "credit": 0.25, "reasoning": "wrong-a"},
        {**base, "role": "specialist", "credit": 0.20, "reasoning": "wrong-b"},
    ]
    assert trace_candidates.select(noisy, None, min_credit=0.0, min_gap=0.0).winner
    assert (
        trace_candidates.select(noisy, None, min_credit=0.50, min_gap=0.15).winner
        is None
    )

    # Small gap (0.70 vs 0.60) rejected when min_gap=0.15.
    small_gap = [
        {**base, "role": "student", "credit": 0.70, "reasoning": "a"},
        {**base, "role": "specialist", "credit": 0.60, "reasoning": "b"},
    ]
    assert (
        trace_candidates.select(small_gap, None, min_credit=0.50, min_gap=0.15).winner
        is None
    )

    # KD best rollout: when student fails and confirmed specialist succeeds, use teacher rollout.
    kd_trials = [
        {**base, "role": "student", "credit": 0.0, "exact": False, "reasoning": "bad"},
        {
            **base,
            "role": "specialist",
            "checkpoint": teacher,
            "confirmed": True,
            "credit": 1.0,
            "exact": True,
            "reasoning": "good",
        },
    ]
    legacy_plan = trace_candidates.select(kd_trials, teacher, prefer_best_rollout=False)
    fixed_plan = trace_candidates.select(kd_trials, teacher, prefer_best_rollout=True)
    assert legacy_plan.rollout["role"] == "student"
    assert fixed_plan.rollout["role"] == "specialist"


def test_numeric_head_separates_endpoints_and_detaches_during_warmup():
    sol_a = _case("sol-a", 1.0, endpoint="Solubility", unit="uM")
    sol_b = _case("sol-b", 10.0, endpoint="Solubility", unit="uM")
    logd_a = _case("logd-a", 1.5, endpoint="LogD", unit="log10")
    logd_b = _case("logd-b", 3.5, endpoint="LogD", unit="log10")
    source = numeric_objective.NumericObjective([sol_a, sol_b, logd_a, logd_b])
    proc = TinyProcessor()

    task_sol = MedChemFamily().make(sol_a, "prediction", 3, difficulty=1, variant=0)
    task_logd = MedChemFamily().make(logd_a, "prediction", 3, difficulty=1, variant=0)
    enc_sol = train.encode(
        proc, train.Example(task_sol, dumps(task_sol.verifier_spec["expected"])), CFG
    )
    enc_logd = train.encode(
        proc, train.Example(task_logd, dumps(task_logd.verifier_spec["expected"])), CFG
    )
    item_sol, status_sol = source.prepare(task_sol, proc, CFG, encoded=enc_sol)
    item_logd, status_logd = source.prepare(task_logd, proc, CFG, encoded=enc_logd)
    assert status_sol == status_logd == "examples"
    assert item_sol.endpoint_index != item_logd.endpoint_index

    model = LowRankBackbone()
    head = numeric_objective.make_head(model)
    sum(item_sol.loss(model, head)).backward()
    sol_base = item_sol.endpoint_index * numeric_objective.BINS
    logd_base = item_logd.endpoint_index * numeric_objective.BINS
    assert head.weight.grad[sol_base : sol_base + numeric_objective.BINS].norm() > 0
    assert head.weight.grad[logd_base : logd_base + numeric_objective.BINS].norm() == 0

    # Detach mode calibrates numeric_head without pushing uncalibrated gradients to LoRA.
    model.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    sum(item_logd.loss(model, head, detach_backbone=True)).backward()
    assert head.weight.grad[logd_base : logd_base + numeric_objective.BINS].norm() > 0
    assert head.weight.grad[sol_base : sol_base + numeric_objective.BINS].norm() == 0
    assert model.lora_A.grad is None and model.lora_B.grad is None

    # Step LR linear warmup helper.
    assert session.step_lr(3e-5, 0, 8) == pytest.approx(3e-5 / 8)
    assert session.step_lr(3e-5, 3, 8) == pytest.approx(3e-5 * 4 / 8)
    assert session.step_lr(3e-5, 7, 8) == pytest.approx(3e-5)
    assert session.step_lr(3e-5, 20, 8) == pytest.approx(3e-5)
    assert session.step_lr(3e-5, 0, 0) == pytest.approx(3e-5)


def test_early_stop_draws_deterministic_replay_and_exploration_exemption():
    policy = _v4_policy()

    def contrast(i, truth):
        # Draw 0 fails (wrong value), Draw 1 solves exactly -> early stop after 2 draws!
        ans = dumps(dict(truth, value=9999)) if i == 0 else dumps(truth)
        return sampled(ans, thought=f"draw-{i}")

    # Low mastery score=0.1, exploration=2 -> budget == 6, stops at 2 draws.
    assert curriculum_controller.budget(0.1, 2) == 6
    stats, task, row, calls = collection(
        0, score=0.1, exploration=2, generate=contrast, policy=policy
    )
    assert len(calls) == 2
    assert stats["early_stopped"] == 1
    assert stats["independent_draws"] == 2
    assert row["attempts"] == 2
    assert row["recipe"]["early_stop_policy"]["budget_draws"] == 6
    restored = stream._restore(
        CASES[0], row, strategy=policy, proc=Processor(), cfg=CFG
    )
    assert len(restored.native["trials"]) == 2

    # Tampering: claiming early stop when stop condition is NOT satisfied fails restore_native.
    bad = json.loads(dumps(row))
    bad["recipe"]["early_stop_policy"]["min_gap"] = 1.0
    # Wait: gap is 1.0 - 0.0 == 1.0; use an unreachable threshold or remove draw 1's exactness
    bad["recipe"]["early_stop_policy"]["budget_draws"] = 5
    with pytest.raises(ValueError, match="early stop"):
        blind.restore_native(task, bad, stream._verified(task, bad["answer"]), CFG)

    # Active exploration_policy disables early stopping so exploration receipts stay valid.
    case = CASES[0]
    slot = {
        "family": "prediction",
        "form": 0,
        "purpose": "anchor",
        "topic": "estimation",
    }
    job = {
        "source": case["group"],
        "gen": 1,
        "slot": slot,
        "seed": 42,
        "level": 1,
        "score": 0.1,
        "mode": "anchor",
        "planned": False,
        "block": 0,
        "native_learning": True,
        "exploration": 2,
        "exploration_policy": digest("probe"),
        "early_stop_draws": True,
        "pair_min_credit": 0.50,
        "pair_min_gap": 0.15,
        "structure_shaping": True,
        "estimation_pass_threshold": 0.50,
        "blind_policy": blind.POLICY,
        "learning_v3": True,
    }
    t = stream._make(
        case,
        stream.sy.Slot(**slot),
        42,
        1,
        "M0",
        level=1,
        native=True,
    )
    draw_calls = []

    def ask(role, skill, query):
        idx = len(draw_calls)
        draw_calls.append((role, query[1]))
        return "M0", contrast(idx, t.verifier_spec["expected"])

    first_key, first_reply = ask(
        "student", "prediction", (blind.view(t), blind.draw_seed(42, 0), "")
    )
    job["student"] = first_key
    job["initial"] = blind.sample(
        t, first_key, "student", blind.draw_seed(42, 0), first_reply, CFG
    )
    published = []
    probe_stats = blind.complete_native(
        t,
        job,
        CFG,
        ask,
        published.append,
        {
            "slot": slot,
            "seed": 42,
            "level": 1,
            "score": 0.1,
            "mode": "anchor",
            "student": first_key,
            "native_learning": True,
            "exploration": 2,
            "exploration_policy": digest("probe"),
        },
    )
    assert len(draw_calls) == 6
    assert probe_stats["independent_draws"] == 6
    assert "early_stop_policy" not in published[0]["recipe"]


def test_gpu_backpressure_meta_cleanup_recipe_compat_and_r12_manifest(tmp_path):
    # 1. GPU 3 (planner) & GPU 4 (selection) backpressure assistance in native schedule.
    work = online.Work(tmp_path / "work")
    for i in range(25):
        work.put("question", {"id": i})
    for i in range(35):
        work.put("blind", {"b": i})
    ready = tmp_path / "ready"
    ready.mkdir()

    def make_worker(replica):
        w = object.__new__(online.Worker)
        w.replica = replica
        w.native_schedule = True
        w.cfg = {"concurrency": 24}
        w.work = work
        w.ready = ready
        w.limit = 128
        w.clock = 0
        return w

    planner = make_worker(3)
    item = planner.next_job(active_plans=0, active_others=10, active=Counter())
    assert item is not None and item[0] == "blind"
    item[2].close()

    selector = make_worker(4)
    sel_item = selector.next_job(active_plans=0, active_others=0, active=Counter())
    assert sel_item is not None and sel_item[0] == "blind"
    sel_item[2].close()
    # While selecting, GPU 4 stays on student questions instead of heavy blind continuations.
    busy_item = selector.next_job(
        active_plans=0, active_others=0, active=Counter(select=1)
    )
    assert busy_item is not None and busy_item[0] == "question"
    busy_item[2].close()

    # 2. Dead v2 switches excluded from META shadow.alternatives() in native mode.
    policy = _v4_policy()
    opts = shadow.alternatives(policy, [])
    dead = {
        "component_recovery",
        "numeric_curriculum",
        "structure_curriculum",
        "structure_practice",
        "numeric_practice",
        "recover_forecasts",
    }
    assert dead.isdisjoint(opts)
    assert "weight_decay" in opts and "reference_ce_scale" in opts

    # 3. Recipe.parse backward compatibility with legacy v4 dicts and rejection of partial dicts.
    full_dict = asdict(policy)
    assert live.Recipe.parse(dumps(full_dict)) == policy
    legacy_v4 = {k: v for k, v in full_dict.items() if k not in live.V4_FIX_FIELDS}
    parsed_legacy = live.Recipe.parse(dumps(legacy_v4))
    assert parsed_legacy.native_learning is True
    assert parsed_legacy.cot_answer_ce is False
    assert parsed_legacy.pair_beta == 1.0
    assert parsed_legacy.weight_decay == 0.0
    partial = dict(legacy_v4, pair_beta=4.0)
    with pytest.raises(ValueError, match="incomplete native policy"):
        live.Recipe.parse(dumps(partial))

    # 4. R12 experiment manifest compiles cleanly on CPU.
    m = native_experiments.manifest(Path("/tmp/medchem-assets"), trial_ids=["R12"])
    r12 = m["comparisons"]["R12"]
    assert r12["control"] == "legacy_v4"
    assert r12["updates"] == 64
    assert len(r12["compare"]) == 4
    for arm in (
        "legacy_v4",
        "joint",
        "no_cot_answer_ce",
        "beta1",
        "no_structure_shaping",
    ):
        assert f"v4-{arm}-417-64" in m["runs"]


def test_verify_metrics_audit_and_vision_adapter_support_v4_fixes(tmp_path):
    from test_continuous_audit import audit as audit_mod
    from test_continuous_audit import fixture as audit_fixture
    from test_verify_metrics import commit as verify_commit

    from rsi.medchem import vision_adapter
    from scripts.medchem_verify_metrics import training_summary

    # 1. medchem_verify_metrics exposes new v4 fix metrics cleanly.
    vroot = tmp_path / "verify"
    vroot.mkdir()
    verify_commit(
        vroot,
        1,
        update={
            "cot_conditioned_examples": 0,
            "reference_damped_examples": 16,
            "pair_beta": 4.0,
            "reference_ce_scale": 0.25,
            "weight_decay": 0.01,
        },
    )
    verify_commit(
        vroot,
        2,
        update={
            "cot_conditioned_examples": 2,
            "reference_damped_examples": 14,
            "pair_beta": 4.0,
            "reference_ce_scale": 0.25,
            "weight_decay": 0.01,
        },
    )
    summary = training_summary(vroot, 2)
    assert summary["cot_conditioned_examples"] == 2
    assert summary["reference_damped_examples"] == 14
    assert summary["pair_beta"] == 4.0
    assert summary["weight_decay"] == 0.01
    assert summary["training_failed"] == 0

    # 2. continuous_audit tracks damped mass without mass_mismatch, plus reasoning/answer ratio.
    aroot = tmp_path / "audit"
    aroot.mkdir()

    def add_v4_fields(row):
        row["metrics"]["cot_conditioned_examples"] = 3
        row["metrics"]["reference_damped_examples"] = 13
        row["metrics"]["gradient_audit"] = {
            "coordinates": 100,
            "norm": 1.0,
            "post_clip_norm": 1.0,
            "parameter_delta_l2": 0.01,
            "loss_norms": {"reasoning": 0.4, "answer": 0.8},
            "reasoning_answer_cosine": 0.25,
            "families": {},
            "pairs": {},
            "formats": {},
            "format_pairs": {},
        }
        row["audit"]["admissions"][0]["training_failed"] = True
        row["audit"]["admissions"][1]["foundation_for"] = "estimation"
        row["metrics"]["per_example"][2]["fields"] = {
            "opening": {"tokens": 2, "weight": 0.1 / 16, "loss": 0.001},
            "primary": {"tokens": 10, "weight": 0.225 / 16, "loss": 0.01},
            "damped": {"tokens": 0, "weight": 0.675 / 16, "loss": 0.0},
        }

    current = audit_fixture(aroot, broken=add_v4_fields)
    snap = audit_mod.snapshot(aroot, current, 2)
    assert "mass_mismatch" not in snap["errors"]
    assert snap["totals"]["cot_conditioned_examples"] == 3
    assert snap["totals"]["reference_damped_examples"] == 13
    assert snap["totals"]["training_failed"] == 1
    assert snap["totals"]["foundation_drills"] == 1
    assert snap["distributions"]["exact_gradient/reasoning_to_answer_ratio"][
        "median"
    ] == pytest.approx(0.5)
    rendered = "\n".join(audit_mod.lines(snap))
    assert "CoT条件付きAnswer CE 3例" in rendered
    assert "推論/回答勾配比" in rendered

    # 3. vision_adapter.train_batch applies step_lr warmup and weight_decay across param groups.
    class FakeVisionTrainer:
        def __init__(self):
            self.model = torch.nn.Linear(4, 4, bias=False)
            self.numeric_head = torch.nn.Linear(4, 16, bias=False)
            self.params = {"weight": self.model.weight}
            self.step = 0
            self.optimizer = torch.optim.AdamW(
                [
                    {"params": [self.model.weight], "lr": 1e-4, "weight_decay": 0.0},
                    {
                        "params": list(self.numeric_head.parameters()),
                        "lr": 1e-3,
                        "weight_decay": 0.0,
                    },
                ]
            )

        def _backward(self, examples, mode, *, profile, recipe):
            loss = (self.model.weight**2).sum() + (
                self.numeric_head.weight**2
            ).sum() * 0.01
            loss.backward()
            return float(loss.detach()), 10, 0, {}

    vt = FakeVisionTrainer()
    policy = _v4_policy()
    out = vision_adapter.train_batch(vt, [], policy)
    assert out["changed"] == ["language"]
    assert vt.optimizer.param_groups[0]["lr"] == pytest.approx(policy.actual_lr() / 8)
    assert vt.optimizer.param_groups[0]["weight_decay"] == 0.01
    assert vt.optimizer.param_groups[1]["lr"] == pytest.approx(
        10.0 * policy.actual_lr() / 8
    )
    assert vt.optimizer.param_groups[1]["weight_decay"] == 0.0
