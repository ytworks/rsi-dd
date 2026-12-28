"""Finite development runs. No access to sealed panels and no production promotion."""

from __future__ import annotations

import hashlib
import json

DEFAULT_PROSE_SHARE = 0.50
SEEDS = (417, 733)
EVAL_SEEDS = (53, 97)
STEPS = (16, 32, 128)
BASE_STEPS = (8, 24, 56, 120, 248)
# The main learner and its full development arm start from the same policy.
# This is an initial choice only, not a constraint on later meta-trials.
FULL_LEARNING = {"numeric_weighting": "value", "self_slots": 8, "thought_slots": 8}
# These knobs operate on the optimizer or loss after selection. Other E8
# proposals must show a change to the examples actually used for training.
CONDITIONAL_FIELDS = {
    "max_grad_norm",
    "trace_mass",
    "pair_share",
    "pair_beta",
    "reference_ce_scale",
    "cot_answer_ce",
    "field_loss",
    "numeric_weighting",
    "numeric_distance",
}
TRAINING_FIELDS = CONDITIONAL_FIELDS | {
    "lr",
    "effective_lr",
    "weight_decay",
    "targets",
    "objective",
}
# E9 has different weights and runtime. It only exists in vision_trial.
ARMS = {
    "E0": {},
    "E1": {"retain_student_turns": True, "retain_teacher_turns": True},
    "E2": {"numeric_curriculum": True, "numeric_weighting": "value"},
    "E3": {"structure_curriculum": True, "component_recovery": True},
    "E4": {"retain_student_turns": True},
    "E5": {"self_slots": 8, "thought_slots": 8, "trace_mass": 0.60},
    "E6": {"freshness_weighting": True},
    "E7": {},
    "E8": {},
    "E10": FULL_LEARNING.copy(),
}


# Paired variants of the new method. Kept disjoint from historical E0..E10.
MEASURED_ONLY = {
    "self_slots": 0,
    "repair_slots": 0,
    "pair_learning": False,
    "kd_learning": False,
    "structure_graph": False,
    "forecast_steps": False,
    "numeric_distance": False,
    "schedule": "uniform",
}
V3_ARMS = {
    "joint": {},
    "legacy_v4": {
        "structure_graph": True,
        "forecast_steps": True,
        "numeric_distance": True,
        "numeric_weighting": "value",
        "cot_answer_ce": False,
        "reference_ce_scale": 1.0,
        "pair_beta": 1.0,
        "pair_min_credit": 0.0,
        "pair_min_gap": 0.0,
        "structure_shaping": False,
        "estimation_pass_threshold": 1.0,
        "kd_prefer_best_rollout": False,
        "early_stop_draws": False,
        "weight_decay": 0.0,
        "lr_warmup_steps": 0,
    },
    "no_cot_answer_ce": {"cot_answer_ce": False, "reference_ce_scale": 1.0},
    "beta1": {"pair_beta": 1.0},
    "no_structure_shaping": {"structure_shaping": False},
    "no_pair_gate": {"pair_min_credit": 0.0, "pair_min_gap": 0.0},
    "no_graph": {"structure_graph": False},
    "no_ordinal": {"numeric_distance": False},
    "no_forecast_steps": {"forecast_steps": False},
    "no_balancing": {"balanced_mix": False},
    "no_evidence": {"component_recovery": False},
    "no_pair": {"pair_learning": False},
    "no_kd": {"kd_learning": False},
    "reference_generation": {"comparison_reference": "generation"},
    "measured": MEASURED_ONLY.copy(),
    "measured_graph": dict(MEASURED_ONLY, structure_graph=True),
    "measured_numeric": dict(MEASURED_ONLY, numeric_distance=True),
    "uniform": {"schedule": "uniform"},
    "by_skill": {"objective": "skill"},
    "clip_half": {"max_grad_norm": 0.5},
    "clip_two": {"max_grad_norm": 2.0},
    "pcgrad": {"gradient_mode": "pcgrad"},
    "target_qv": {"targets": "qv"},
    "target_attention": {"targets": "attention"},
    "lr1": {"effective_lr": "one"},
    "lr2": {"effective_lr": "two"},
    "adaptive": {},
}


def fingerprint(data):
    body = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def recipe_fingerprints(recipe):
    """Accept an earlier decision only when the missing coefficient is implicit."""
    fingerprints = {fingerprint(recipe)}
    if (
        not recipe.get("native_learning")
        and recipe.get("prose_share") == DEFAULT_PROSE_SHARE
    ):
        fingerprints.add(
            fingerprint({k: v for k, v in recipe.items() if k != "prose_share"})
        )
    return fingerprints


def exploration_receipt(config, batch):
    """One verified, consumed native trajectory witnesses the first exposure."""
    for row in batch["cursor"]["last"]["admissions"]:
        if row.get("row_id") not in batch["used"] or "exploration_policy" not in row:
            continue
        receipt = dict(
            config,
            first_step=batch["step"],
            row_ids=[row["row_id"]],
            issued_step=row.get("issued_step"),
            exploration_policy=row["exploration_policy"],
            exploration=row.get("exploration"),
            mastery=row.get("mastery"),
            native_draws=row.get("native_draws"),
        )
        if has_strategy_evidence(receipt, config):
            return receipt
    return None


def _is_digest(key):
    return (
        isinstance(key, str)
        and len(key) == 64
        and all(c in "0123456789abcdef" for c in key)
    )


def has_strategy_evidence(receipt, config):
    """Shared by commit, progress and comparison, including pre-upgrade reports."""
    if not receipt:
        return False
    field = receipt["field"]
    if not config:
        # Legacy reports had no configuration record for optimizer changes.
        return field in {"targets", "effective_lr"}
    if not all(receipt.get(k) == v for k, v in config.items()):
        return False
    if field in TRAINING_FIELDS:
        return field not in CONDITIONAL_FIELDS or receipt.get("observed") is True
    if field == "teacher":
        return bool(receipt.get("row_ids"))
    if field == "exploration":
        from rsi.medchem.curriculum_controller import budget

        try:
            score = receipt["mastery"]
            issued = receipt["issued_step"]
            return (
                isinstance(receipt["row_ids"], list)
                and len(receipt["row_ids"]) == 1
                and _is_digest(receipt["row_ids"][0])
                and receipt["exploration_policy"] == fingerprint(config)
                and type(issued) is int
                and type(receipt["first_step"]) is int
                and type(config["configured_step"]) is int
                and 0 < config["configured_step"] <= issued < receipt["first_step"]
                and type(score) in (int, float)
                and type(receipt["native_draws"]) is int
                and type(receipt["exploration"]) is int
                and receipt["exploration"] == config["limit"]
                and receipt["native_draws"] == budget(score, config["limit"])
                and receipt["native_draws"] != budget(score, config["previous"])
            )
        except (KeyError, TypeError, ValueError):
            return False
    actual, control = receipt.get("batch_ids"), receipt.get("control_ids")
    return actual != control and _is_digest(actual) and _is_digest(control)


def observed_change(config, metrics):
    """The reserved coefficient may be inert after verification or clipping."""
    field = config["field"]
    if field == "max_grad_norm":
        return metrics["grad_norm"] > min(config["limit"], config["previous"])
    if field == "pair_share":
        return metrics.get("strategy_weight_changes", 0) > 0
    if field == "trace_mass":
        return metrics.get("thinking_examples", 0) > 0
    return metrics.get("strategy_weight_changes", 0) > 0


def spec(arm, start_step, parent, updates, seed, *, state_digest=None):
    if (
        (arm not in ARMS and arm not in V3_ARMS)
        or seed not in SEEDS
        or type(start_step) is not int
        or start_step < 0
    ):
        raise ValueError("unsupported development arm or seed")
    if arm in V3_ARMS:
        if (
            start_step
            or parent != "M0"
            or state_digest is not None
            or type(updates) is not int
            or updates not in (32, 64, 128)
            and not (updates >= 256 and arm in ("joint", "adaptive"))
        ):
            raise ValueError(
                "new-method trials require a fresh M0 parent and a declared horizon"
            )
        policy = {
            "format": 2,
            "arm": arm,
            "parent": parent,
            "start_step": 0,
            "updates": updates,
            "seed": seed,
            "eval_seeds": list(EVAL_SEEDS),
            "state_digest": None,
            "overrides": V3_ARMS[arm],
            "teacher_selection": True,
            "meta_trials": arm == "adaptive",
            "split": "skills-dev-v1",
        }
        return dict(policy, experiment=fingerprint(policy))
    # Two updates exercise restoring the parent and then the first new LoRA.
    # This isolated smoke run is not a score comparison or a generation cap.
    smoke = arm == "E10" and start_step > 0 and updates == 2
    # A strategy can take several asynchronous slices to qualify. Allow a
    # longer, predeclared observation window with exactly the same E0 horizon.
    if (
        (parent == "M0") != (start_step == 0)
        or type(updates) is not int
        or (
            updates not in (STEPS if start_step else BASE_STEPS)
            and not smoke
            and not (arm in {"E0", "E8"} and updates >= 128)
        )
    ):
        raise ValueError("wrong parent or development horizon")
    policy = {
        "format": 1,
        "arm": arm,
        "parent": parent,
        "start_step": start_step,
        "updates": updates,
        "seed": seed,
        "eval_seeds": list(EVAL_SEEDS),
        "state_digest": state_digest,
        "overrides": ARMS[arm],
        "teacher_selection": arm in ("E7", "E10"),
        "meta_trials": arm in ("E8", "E10"),
        "split": "train_dev",
    }
    return dict(policy, experiment=fingerprint(policy))


def validate(branch):
    expected = spec(
        *(branch[k] for k in ("arm", "start_step", "parent", "updates", "seed")),
        state_digest=branch["state_digest"],
    )
    if branch != expected:
        raise ValueError("development protocol changed")
    return branch
