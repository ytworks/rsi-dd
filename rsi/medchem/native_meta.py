"""Training-side policy effects estimated on disjoint development articles."""

from collections import Counter, defaultdict
from statistics import mean

from . import learning_value
from .common import digest
from .development_split import CONFIRMATION, SCREENING, SIZE


def effects(parent, steps, train, sets, challenger, scores_by_arm, trial, *, split):
    """Return group-level associations only for exposures that changed.

    No claim of individual causal attribution. A group must change exposure
    in the same direction on both training seeds. Holdout articles are paired
    *within* topic and each evaluation seed, never repeated observations.
    """
    if split != SCREENING or steps != 64:
        raise ValueError("curriculum feedback requires the 64-update screening panel")
    if trial.validate(scores_by_arm["incumbent"]) != trial.validate(
        scores_by_arm[challenger]
    ):
        raise ValueError("unpaired trial for learning effects")
    endpoints = {row["group"]: row["endpoint"] for row in train}

    def groups(arm, seed):
        counts = Counter()
        for batch in sets[arm, seed]:
            for ex in batch:
                if ex.task.kind == "medchem":
                    topic = ex.task.verifier_spec["topic"]
                    origin = (
                        "self"
                        if ex.native and any(x["exact"] for x in ex.native["trials"])
                        else "reference"
                    )
                    counts[
                        (
                            topic,
                            ex.task.est_difficulty,
                            origin,
                            endpoints[ex.task.group_id],
                        )
                    ] += 1
        return counts

    gains = defaultdict(list)
    differences = []
    for seed in trial.train_seeds:
        delta = groups(challenger, seed)
        delta.subtract(groups("incumbent", seed))
        differences.append(delta)
        for draw in trial.eval_seeds:
            for topic in {k[0] for k in delta if delta[k]}:

                def scores(arm, topic=topic, seed=seed, draw=draw):
                    return {
                        r["group"]: r["primary"]
                        for r in scores_by_arm[arm][seed]
                        if r["topic"] == topic and r["seed"] == draw
                    }

                control = scores("incumbent")
                candidate = scores(challenger)
                if set(endpoints).intersection(control):
                    raise ValueError("development feedback contains training sources")
                if not control:
                    continue
                cell = {
                    "split": split,
                    "parent": parent,
                    "train_seed": seed,
                    "eval_seed": draw,
                    "updates": steps,
                    "group": topic,
                }
                _, gain = learning_value.effect(
                    dict(cell, scores=control), dict(cell, scores=candidate)
                )
                gains[topic].append(gain)
    gain = {
        k: mean(v)
        for k, v in gains.items()
        if len(v) == len(trial.eval_seeds) * len(trial.train_seeds)
    }
    result = {}
    for group in differences[0]:
        topic = group[0]
        changes = [counts[group] for counts in differences]
        if topic in gain and (min(changes) > 0 or max(changes) < 0):
            result[digest(group)] = gain[topic] if min(changes) > 0 else -gain[topic]
    return {"effects": result, "gain": gain}


def screened_history(history):
    """Drop pre-isolation gains, including inherited branch/trial cursors."""
    if history.get("effect_split") == SCREENING:
        return history
    return {
        k: v for k, v in history.items() if k not in {"gain", "effects", "effect_split"}
    }


def transfer(history, decision, screening):
    """Confirmation can authorize the recipe, never supply skill feedback.

    Read the independently persisted predecessor, bound before the first
    confirmation draw. A missing or unrelated receipt costs no training step.
    """
    history = screened_history(history)
    if not (
        witnessed(decision)
        and isinstance(screening, dict)
        and digest(screening) == decision.get("prior_decision")
        and screening.get("status") == "shortlisted"
        and screening.get("steps") == 64
        and screening.get("evaluation_split") == SCREENING
        and screening.get("evaluation_sources") == 64
        and screening.get("shortlist") == decision.get("winner")
        and all(
            field in screening and screening[field] == decision.get(field)
            for field in (
                "strategy_id",
                "parent",
                "generation",
                "train_seeds",
                "eval_seeds",
                "arms",
            )
        )
    ):
        return history
    receipt = screening.get("screening_effects")
    if not isinstance(receipt, dict) or any(
        not isinstance(receipt.get(field), dict)
        or any(
            type(v) not in (int, float) or not -1 <= v <= 1
            for v in receipt[field].values()
        )
        for field in ("effects", "gain")
    ):
        return history
    return dict(
        history,
        effect_split=SCREENING,
        **{
            field: {**history.get(field, {}), **receipt[field]}
            for field in ("effects", "gain")
        },
    )


def adoption_identity(decision):
    """Bind the intervention, not the confirmation scores or their metadata.

    trial_id is issued before scoring and joins the audit-only decision on
    disk. The full report must never enter a reservation hash, exploration
    policy ID or future proposal seed, even as a digest.
    """
    return digest(
        [
            "native-adoption-v1",
            decision["trial_id"],
            decision["generation"],
            decision.get("parent"),
            decision["parent_recipe"],
            decision["intervention"],
            decision["winner"],
        ]
    )


def witnessed(decision):
    """Only a completed, applied, fully crossed native comparison may transfer."""
    arms = decision.get("arms", {})
    result = decision.get("comparison", {}).get("joint_objectives", {})
    return bool(
        decision.get("status") == "adopted"
        and decision.get("steps") == 128
        and decision.get("evaluation_split") == CONFIRMATION
        and decision.get("evaluation_sources") == SIZE
        and decision.get("train_seeds") == [417, 733]
        and decision.get("eval_seeds") == [53, 97]
        and decision.get("intervention")
        and arms.get("proposed") == decision.get("winner")
        and decision.get("parent_recipe") == digest(arms.get("incumbent"))
        and result.get("replicated")
        and result.get("pareto_gain")
        and result.get("paired", {}).get("lower", 0) > 0
    )
