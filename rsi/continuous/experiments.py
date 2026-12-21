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
    "prose_share",
    "field_loss",
    "numeric_weighting",
    "numeric_distance",
}
TRAINING_FIELDS = CONDITIONAL_FIELDS | {
    "lr",
    "effective_lr",
    "targets",
    "objective",
    "primary_first",
}
# E9 has different weights and runtime. It only exists in vision_trial.
ARMS = {
    "E0": {},
    "E1": {"retain_student_turns": True, "retain_teacher_turns": True},
    "E2": {"numeric_curriculum": True, "numeric_weighting": "value"},
    "E3": {"structure_curriculum": True, "component_recovery": True},
    "E4": {"retain_revision_context": True},
    "E5": {"self_slots": 8, "thought_slots": 8, "trace_mass": 0.60},
    "E6": {"freshness_weighting": True},
    "E7": {},
    "E8": {},
    "E10": FULL_LEARNING.copy(),
}


# Paired variants of the new method. Kept disjoint from historical E0..E10.
V3_ARMS = {
    "joint": {},
    "no_graph": {"structure_graph": False},
    "no_ordinal": {"numeric_distance": False},
    "no_forecast_steps": {"forecast_steps": False},
    "no_balancing": {"balanced_mix": False},
    "no_evidence": {"partial_evidence": False},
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
    if recipe.get("prose_share") == DEFAULT_PROSE_SHARE:
        fingerprints.add(
            fingerprint({k: v for k, v in recipe.items() if k != "prose_share"})
        )
    return fingerprints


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
    actual, control = receipt.get("batch_ids"), receipt.get("control_ids")
    return actual != control and all(
        isinstance(key, str)
        and len(key) == 64
        and all(c in "0123456789abcdef" for c in key)
        for key in (actual, control)
    )


def observed_change(config, metrics):
    """The reserved coefficient may be inert after verification or clipping."""
    field = config["field"]
    if field == "max_grad_norm":
        return metrics["grad_norm"] > min(config["limit"], config["previous"])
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
