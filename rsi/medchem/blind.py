"""Independent, one-shot forecasts on training data only.

The inference callback sees only the original prompt and drawings. The second
draw is scheduled before scoring the first, even for a correct first answer.
Neither model sees the other answer or receives feedback. The local verifier
reconstructs targets, including a measured numerical reference when both
forecasts miss.
"""

from __future__ import annotations

from rsi.store.schemas import derive_seed

from . import stream as st
from .common import dumps
from .inference import validate_key
from .train import Example

POLICY = "independent-v1"


def view(task):
    """Keep exactly the image renderer inputs, with no rubric or measurements."""
    visible = {k: task.verifier_spec[k] for k in ("draw", "style")}
    return task.model_copy(update={"verifier_spec": visible, "proposer_ckpt": "M0"})


def seeds(seed):
    # Distinct even when both roles resolve to M0.
    first = derive_seed(seed, "draw", 0)
    return [first, first ^ (1 << 30)]


def _parent(role, student, specialist):
    return {"reference": "M0", "student": student, "specialist": specialist}[role]


def _specialist(policy):
    if policy not in ("specialist", "historical"):
        raise ValueError("unknown blind specialist")
    return policy


def _outcome(task, student, specialist):
    """Only exact full answers are eligible as sampled targets."""
    if not st._hidden(task) or not all(
        isinstance(s, str) for s in (student, specialist)
    ):
        raise ValueError("invalid blind pair")
    spec = task.verifier_spec
    first, second = (st._SCORER.score(spec, s) for s in (student, specialist))
    primary = spec["skills"][0]
    agreement = first.component_scores[primary] == second.component_scores[primary] == 1
    if second.passed:
        role, target = "specialist", specialist
    elif first.passed:
        role, target = "student", student
    elif spec["topic"] == "estimation" and task.est_difficulty >= 1:
        # No numerical tolerance and no post-hoc rationalization. Use just the
        # actual reference, in its own quota, never a partial guess as truth.
        role, target = "reference", dumps(spec["expected"])
    else:
        role = target = None
    return first, second, agreement, role, target


def finish(task, job, cfg, ask, publish, recipe):
    """Complete a precommitted pair. The first answer stays outside inference."""
    if not st._hidden(task) or job["blind_policy"] != POLICY or "failed" in job:
        raise ValueError("invalid independent forecast")
    draws = seeds(job["seed"])
    who = _specialist(job.get("blind_specialist", "specialist"))
    key, reply = ask(who, task.verifier_spec["family"], (view(task), draws[1], ""))
    a = job["blind_first"]
    b = reply["answer"] if st._complete(reply) else ""
    first, second, agreement, role, target = _outcome(task, a, b)
    stats = {
        "blind_attempted": 1,
        "blind_passed": int(second.passed),
        "blind_recovered": int(second.passed and not first.passed),
        "blind_agreement": int(agreement),
        "blind_reference": int(role == "reference"),
        "blind_historical": int(who == "historical"),
        "blind_historical_passed": int(who == "historical" and second.passed),
    }
    if role is None:
        return stats
    reference = role == "reference"
    parent = _parent(role, job["student"], key)
    task = task.model_copy(update={"proposer_ckpt": parent})
    clean = st._verified(task, target)
    pair = {
        "policy": POLICY,
        "seeds": draws,
        "student_answer": a,
        "specialist_answer": b,
        "specialist": key,
        "specialist_role": who,
        "reference": reference,
    }
    recipe = dict(recipe, role=who if role == "specialist" else role, blind=pair)
    # The actual specialist turn is never relabelled. Require an independent
    # primary match as well as a full pass before transferring its reasoning.
    if (
        role == "specialist"
        and agreement
        and cfg["effort"] == "low"
        and st._has_reasoning(reply)
    ):
        recipe = st._with_turn(recipe, task, reply, draws[1])
    publish(
        st._record(
            task,
            recipe,
            "reference" if reference else "self",
            clean.answer,
            first,
            2,
            job["blind_tokens"] + reply["tokens"],
            cfg["effort"],
        )
    )
    return stats


def restore(task, row, example, effort):
    """Re-score both answers from the training source before accepting a turn."""
    recipe = row["recipe"]
    pair = recipe["blind"]
    if not isinstance(pair, dict) or set(pair) != {
        "policy",
        "seeds",
        "student_answer",
        "specialist_answer",
        "specialist",
        "specialist_role",
        "reference",
    }:
        raise ValueError("invalid forecast record")
    first, _, agreement, role, target = _outcome(
        task, pair["student_answer"], pair["specialist_answer"]
    )
    reference = role == "reference"
    who = _specialist(pair["specialist_role"])
    validate_key(pair["specialist"])
    validate_key(recipe["student"])
    if (
        role is None
        or recipe["role"] != (who if role == "specialist" else role)
        or pair["reference"] is not reference
        or pair["policy"] != POLICY
        or pair["seeds"] != seeds(recipe["seed"])
        or row["origin"] != ("reference" if reference else "self")
        or type(row["attempts"]) is not int
        or row["attempts"] != 2
        or row["first_credit"] != first.credit
        or row["teacher_key"] != _parent(role, recipe["student"], pair["specialist"])
        or st._verified(task, target).answer != example.answer
    ):
        raise ValueError("forecast provenance mismatch")
    if "turn" not in recipe:
        return example
    turn = recipe["turn"]
    if (
        role != "specialist"
        or not agreement
        or not isinstance(turn, dict)
        or type(turn.get("version")) is not int
        or turn["version"] != 1
        or turn.get("finish_reason") != "stop"
        or not st._complete(turn)
        or turn.get("task_hash") != task.digest()
        or turn.get("seed") != pair["seeds"][1]
        or turn.get("answer") != target
        or not st._has_reasoning(turn)
    ):
        raise ValueError("invalid blind turn")
    if row["effort"] == effort == "low":
        return Example(
            task, target, reasoning=turn["reasoning"], sampled_ids=turn["ids"]
        )
    return example
