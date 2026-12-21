"""Independent, one-shot forecasts on training data only.

The inference callback sees only the original prompt and drawings. The second
draw is scheduled before scoring the first, even for a correct first answer.
Neither model sees the other answer or receives feedback. The local verifier
reconstructs targets from the original training series. A miss may produce
an independently reverified reference, never a sampled reasoning trace.
"""

from __future__ import annotations

import json

from rsi.store.schemas import derive_seed

from . import stream as st
from . import structured_evidence
from .common import digest, dumps
from .inference import validate_key
from .partial_evidence import (
    STEP_VERIFIER,
    project_steps,
    verified_projection,
    verify_steps,
)
from .tasks import unique
from .train import Example
from .turns import (
    EVIDENCE_VERSION,
    evidence_matches,
    forecast_evidence,
    forecast_verdict,
)

POLICY = "independent-v1"
RECOVERY = "forecast-recovery-v2"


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


def _outcome(task, student, specialist, *, recover=False):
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
    elif recover or (spec["topic"] == "estimation" and task.est_difficulty >= 1):
        # No numerical tolerance and no post-hoc rationalization. Use just the
        # actual reference, in its own quota, never a partial guess as truth.
        role, target = "reference", dumps(spec["expected"])
    else:
        role = target = None
    return first, second, agreement, role, target


def _components(task, raw):
    """Grade complete components separately even if the other key was omitted."""
    spec = task.verifier_spec
    try:
        answer = json.loads(raw, object_pairs_hook=unique)
        if (
            type(answer) is not dict
            or answer.keys() - spec["expected"].keys()
            or not dumps(answer)
        ):
            return False, 0.0
    except st._INVALID:
        return False, 0.0
    primary = {k: v for k, v in spec["expected"].items() if k != "smiles"}
    auxiliary = {"smiles": spec["expected"]["smiles"]}

    def passes(skill, expected):
        subset = {k: answer[k] for k in expected if k in answer}
        restricted = dict(spec, skills=[skill], expected=expected)
        return st._SCORER.score(restricted, dumps(subset)).passed

    return passes(spec["family"], primary), float(passes("structure", auxiliary))


def _assessment(task, first, second, components=None):
    primary = task.verifier_spec["skills"][0]
    hit = first.component_scores[primary] == 1
    other = second.component_scores[primary] == 1
    one = first.component_scores.get("structure")
    two = second.component_scores.get("structure")
    if components is not None and one is not None:
        (hit, one), (other, two) = (_components(task, raw) for raw in components)
    recovery = trigger = None
    if not (first.passed or second.passed):
        if hit or other:
            recovery, trigger = "primary_only", "reference_after_aux_miss"
        else:
            recovery = trigger = "reference_after_primary_miss"
    return {
        "version": RECOVERY,
        "student_passed": first.passed,
        "teacher_passed": second.passed,
        "student_primary": hit,
        "teacher_primary": other,
        "student_auxiliary": one,
        "teacher_auxiliary": two,
        "student_invalid": "parse_error" in first.flags,
        "teacher_invalid": "parse_error" in second.flags,
        "recovery": recovery,
        "trigger": trigger,
    }


def _primary_only(task, pair, result):
    """Keep the exact rendered candidate set and observations, even at level 2.

    The on-disk record refers to the original challenge for replay. Create
    the new challenge only after the original pair and source were verified.
    """
    spec = task.verifier_spec
    lines = task.prompt.splitlines()
    kept = [s for s in lines if not s.startswith('Give "smiles" for ')]
    if (
        len(lines) - len(kept) != 1
        or spec["skills"] != [spec["family"], "structure"]
        or "smiles" not in spec["expected"]
    ):
        raise ValueError("invalid auxiliary forecast")
    prompt = "\n".join(kept)
    expected = {k: v for k, v in spec["expected"].items() if k != "smiles"}
    projected = task.model_copy(
        update={
            "task_id": digest([RECOVERY, task.task_id, prompt, task.image_refs]),
            "prompt": prompt,
            "verifier_spec": dict(spec, skills=[spec["family"]], expected=expected),
        }
    )
    # Recheck the sampled primary, but train only on trusted source labels.
    key = "specialist_answer" if result["teacher_primary"] else "student_answer"
    answer = json.loads(pair[key], object_pairs_hook=unique)
    answer.pop("smiles", None)
    st._verified(projected, dumps(answer))
    return st._verified(projected, dumps(expected))


def _structure_only(task, pair, result):
    """Practice the omitted or mistaken drawing separately, never with a mixed trace."""
    spec = task.verifier_spec
    lines = task.prompt.splitlines()
    questions = [s for s in lines if s.startswith('Give "smiles" for ')]
    if (
        not lines[0].startswith("Images in order: ")
        or len(questions) != 1
        or spec["skills"] != [spec["family"], "structure"]
        or not result["trigger"]
    ):
        raise ValueError("invalid structure rescue")
    expected = {"smiles": spec["expected"]["smiles"]}
    prompt = "\n".join((lines[0], questions[0]))
    projected = task.model_copy(
        update={
            "task_id": digest([RECOVERY, task.task_id, prompt, task.image_refs]),
            "prompt": prompt,
            "verifier_spec": dict(
                spec,
                family="structure",
                topic="transcription",
                skills=["structure"],
                expected=expected,
            ),
        }
    )
    for role, key in (("teacher", "specialist_answer"), ("student", "student_answer")):
        if result[role + "_auxiliary"]:
            sampled = json.loads(pair[key], object_pairs_hook=unique)
            st._verified(projected, dumps({"smiles": sampled["smiles"]}))
    return st._verified(projected, dumps(expected))


def _trace_check(task, turn, answer, seed):
    if (
        not isinstance(turn, dict)
        or type(turn.get("version")) is not int
        or turn["version"] != 1
        or turn.get("finish_reason") != "stop"
        or not st._complete(turn)
        or turn.get("task_hash") != task.digest()
        or type(turn.get("seed")) is not int
        or turn["seed"] != seed
        or turn.get("answer") != answer
        or type(turn.get("tokens")) is not int
        or turn["tokens"] < 1
        or not st._has_reasoning(turn)
    ):
        return None, "missing_turn"
    count, reason = forecast_verdict(task, turn["reasoning"])
    return (count, None) if count > 0 else (None, reason)


def _pick_trace(task, job, pair, result, reply, effort, policy):
    """One verified original response per pair. No stitching or relabelling."""
    if effort != "low":
        return None, "effort"
    reason = "unverified"
    eligible = []
    for i, role in enumerate(("student", "teacher")):
        if not result[role + "_passed"] or not policy[role]:
            continue
        source = pair["specialist_role"] if i else "student"
        key = pair["specialist"] if i else job["student"]
        question = task.model_copy(update={"proposer_ckpt": key})
        seed = pair["seeds"][i]
        answer = pair["specialist_answer" if i else "student_answer"]
        turn = job.get("blind_student_turn") if not i else None
        if i and st._has_reasoning(reply):
            turn = st._with_turn({}, question, reply, seed)["turn"]
        count, reason = _trace_check(question, turn, answer, seed)
        if count:
            turn = dict(
                turn,
                source=source,
                evidence_count=count,
                evidence_version=EVIDENCE_VERSION,
            )
            # Receipt counts authenticate the historical record only. Prefer a
            # substantive explanation and grounded operations. Resolve equal
            # utility by a precommitted draw, independent of length or role.
            quality = structured_evidence.comparison_key(question, turn["reasoning"])
            tie = derive_seed(job["seed"], "forecast-pair", i)
            eligible.append((quality, tie, i, turn))
    return (max(eligible)[-1], None) if eligible else (None, reason)


def finish(task, job, cfg, ask, publish, recipe):
    """Complete a precommitted pair. The first answer stays outside inference."""
    if not st._hidden(task) or job["blind_policy"] != POLICY or "failed" in job:
        raise ValueError("invalid independent forecast")
    draws = seeds(job["seed"])
    who = _specialist(job.get("blind_specialist", "specialist"))
    key, reply = ask(who, task.verifier_spec["family"], (view(task), draws[1], ""))
    a = job["blind_first"]
    b = reply["answer"] if st._complete(reply) else ""
    components = job.get("component_recovery", False)
    # The policy recorded on a v3 job takes precedence over process defaults.
    recover = components or (
        job["recover_forecasts"]
        if job.get("learning_v3")
        else job.get("recover_forecasts") or cfg.get("recover_forecasts", False)
    )
    first, second, agreement, role, target = _outcome(task, a, b, recover=recover)
    result = _assessment(task, first, second, (a, b) if components else None)
    stats = {
        "blind_attempted": 1,
        "blind_passed": int(second.passed),
        "blind_recovered": int(second.passed and not first.passed),
        "blind_agreement": int(agreement),
        "blind_reference": int(role == "reference"),
        "blind_historical": int(who == "historical"),
        "blind_historical_passed": int(who == "historical" and second.passed),
    }
    if job.get("learning_v3"):
        primary = task.verifier_spec["skills"][0]
        stats["blind_primary_gain"] = (
            second.component_scores[primary] - first.component_scores[primary]
        )
    structured = "evidence_format" in task.verifier_spec
    if structured:
        stats["blind_structured_attempted"] = 1
    outcome = (
        ("both" if second.passed else "student_only")
        if first.passed
        else ("teacher_only" if second.passed else "neither")
    )
    stats["blind_" + outcome] = 1
    stats["blind_student_passed"] = int(first.passed)
    stats["blind_student_primary"] = int(result["student_primary"])
    stats["blind_teacher_primary"] = int(result["teacher_primary"])
    stats["blind_composite"] = int(result["student_auxiliary"] is not None)
    for role_name in ("student", "teacher"):
        stats[f"blind_{role_name}_auxiliary"] = int(
            result[role_name + "_auxiliary"] or 0
        )
        stats[f"blind_{role_name}_invalid"] = int(result[role_name + "_invalid"])
    if recover and result["trigger"]:
        stats["blind_" + result["trigger"]] = 1
        stats["blind_primary_only"] = int(result["recovery"] == "primary_only")
    if role is None:
        return stats
    reference = role == "reference"
    pair = {
        "policy": POLICY,
        "seeds": draws,
        "student_answer": a,
        "specialist_answer": b,
        "specialist": key,
        "specialist_role": who,
        "reference": reference,
    }
    recipe = dict(recipe, blind=pair)
    if components:
        recipe["component_recovery"] = True
    policy = {
        "student": job.get("retain_student_turns", False),
        "teacher": job.get("retain_teacher_turns", False),
    }
    if recover or any(policy.values()):
        recipe["forecast_result"] = result
    derived = dict(recipe)
    if any(policy.values()):
        recipe["trace_policy"] = policy
        turn, reason = _pick_trace(
            task, job, pair, result, reply, cfg["effort"], policy
        )
        if turn is not None:
            if structured:
                stats["blind_structured_trace"] = 1
            recipe["turn"] = turn
            role = "student" if turn["source"] == "student" else "specialist"
            target = turn["answer"]
            stats["blind_trace_" + turn["source"]] = 1
        else:
            recipe["trace_rejection"] = reason
            stats["blind_trace_rejected_" + reason] = 1
    parent = _parent(role, job["student"], key)
    task = task.model_copy(update={"proposer_ckpt": parent})
    clean = st._verified(task, target)
    recipe["role"] = who if role == "specialist" else role
    # Reproduce the original agreement policy for legacy tasks.
    if (
        not any(policy.values())
        and role == "specialist"
        and agreement
        and cfg["effort"] == "low"
        and st._has_reasoning(reply)
    ):
        recipe = st._with_turn(recipe, task, reply, draws[1])

    def emit(origin, body):
        publish(
            st._record(
                task,
                body,
                origin,
                clean.answer,
                first,
                2,
                job["blind_tokens"] + reply["tokens"],
                cfg["effort"],
            )
        )

    emit("reference" if reference else "self", recipe)
    if components:
        derived["role"] = recipe["role"]
        if reference and job.get("learning_v3") and job.get("partial_evidence"):
            # The task and first answer are already fixed. Never consult a
            # hidden value to decide which intermediate statements to reuse.
            options = []
            for source, raw, enabled in (
                ("student", job.get("blind_student_turn"), policy["student"]),
                (who, reply, policy["teacher"]),
            ):
                if (
                    not enabled
                    or not raw
                    or not st._complete(raw)
                    or not st._has_reasoning(raw)
                ):
                    continue
                steps, payload = verified_projection(task, raw["reasoning"])
                if steps:
                    keys = sorted(s.key for s in steps)
                    skills = structured_evidence.signals_for_keys(keys)
                    quality = structured_evidence.skill_priority(skills)
                    tie = derive_seed(job["seed"], "partial", source)
                    options.append((quality, tie, source, keys, payload))
            if options:
                _, _, source, keys, payload = max(options)
                n = len(keys)
                emit(
                    "reference",
                    dict(
                        derived,
                        projection="visible_steps",
                        step_verifier=STEP_VERIFIER,
                        step_keys=keys,
                        step_source=source,
                        **({"step_proof": payload} if payload is not None else {}),
                    ),
                )
                stats["blind_visible_steps"] = n
                if structured:
                    stats["blind_structured_projection"] = 1
        if reference and result["student_auxiliary"] is not None:
            _structure_only(task, pair, result)
            emit("reference", dict(derived, projection="structure"))
            stats["blind_structure_recovery"] = 1
        if "plan" in recipe and second.passed and not first.passed:
            emit("proposal", derived)
            stats["blind_proposal"] = 1
    return stats


def restore(task, row, example, effort, *, components_enabled=None, forecast=None):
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
    if pair["seeds"] != seeds(recipe["seed"]):
        raise ValueError("invalid forecast seeds")
    recover = "forecast_result" in recipe
    first, second, agreement, role, target = _outcome(
        task, pair["student_answer"], pair["specialist_answer"], recover=recover
    )
    components = recipe.get("component_recovery", False)
    if type(components) is not bool or (components and not recover):
        raise ValueError("invalid forecast component policy")
    result = _assessment(
        task,
        first,
        second,
        (pair["student_answer"], pair["specialist_answer"]) if components else None,
    )
    if recover and dumps(recipe["forecast_result"]) != dumps(result):
        raise ValueError("inconsistent forecast outcome")
    reference = role == "reference"
    who = _specialist(pair["specialist_role"])
    validate_key(pair["specialist"])
    validate_key(recipe["student"])
    traced = "trace_policy" in recipe
    discard_trace = False
    if traced:
        policy = recipe["trace_policy"]
        if (
            not recover
            or not isinstance(policy, dict)
            or set(policy) != {"student", "teacher"}
            or not any(policy.values())
            or any(type(x) is not bool for x in policy.values())
            or ("turn" in recipe) == ("trace_rejection" in recipe)
            or (
                "trace_rejection" in recipe
                and recipe["trace_rejection"]
                not in (
                    "effort",
                    "unverified",
                    "missing_turn",
                    "contradiction",
                    "narrative_format",
                    "invalid_evidence",
                    "unsupported",
                )
            )
        ):
            raise ValueError("invalid trace policy")
        if "turn" in recipe:
            turn = recipe["turn"]
            source = turn.get("source") if isinstance(turn, dict) else None
            if source == "student" and first.passed and policy["student"]:
                role, target = "student", pair["student_answer"]
            elif source == who and second.passed and policy["teacher"]:
                role, target = "specialist", pair["specialist_answer"]
            else:
                raise ValueError("invalid forecast trace source")
            count, reason = _trace_check(
                task, turn, target, pair["seeds"][int(source != "student")]
            )
            # First authenticate the tally under the original format. An
            # authentic old trace can have no support under today's rules.
            # In that case keep only the independently regraded final.
            if reason == "missing_turn" or not evidence_matches(task, turn, count):
                raise ValueError("unverified forecast reasoning")
            discard_trace = not count
    origin = "reference" if reference else "self"
    if row["origin"] == "proposal":
        if (
            not components
            or first.passed
            or not second.passed
            or "turn" in recipe
            or traced
        ):
            raise ValueError("unverified forecast proposal")
        origin = "proposal"
    visible = recipe.get("projection") == "visible_steps"
    if ("step_proof" in recipe) != (
        visible and "evidence_format" in task.verifier_spec
    ):
        raise ValueError("missing or unexpected observation proof")
    if visible != ("step_keys" in recipe or "step_source" in recipe):
        raise ValueError("mismatched visible evidence")
    if "projection" in recipe and (
        not reference
        or recipe["projection"] not in ("structure", "visible_steps")
        or not components
        or traced
        or "turn" in recipe
    ):
        raise ValueError("invalid auxiliary projection")
    if (
        role is None
        or recipe["role"] != (who if role == "specialist" else role)
        or pair["reference"] is not reference
        or pair["policy"] != POLICY
        or row["origin"] != origin
        or type(row["attempts"]) is not int
        or row["attempts"] != 2
        or row["first_credit"] != first.credit
        or row["teacher_key"] != _parent(role, recipe["student"], pair["specialist"])
        or st._verified(task, target).answer != example.answer
    ):
        raise ValueError("forecast provenance mismatch")
    # First authenticate the frozen pair under its original scoring policy.
    # Only then apply the consuming arm's policy, including to the unmarked
    # main row of a split challenge. Never rewrite the queue or its digest.
    if components_enabled is not None:
        if not components_enabled and (
            "projection" in recipe or row["origin"] == "proposal"
        ):
            raise ValueError("forecast component recovery disabled")
        if reference and recover and components_enabled != components:
            answers = (pair["student_answer"], pair["specialist_answer"])
            result = _assessment(
                task, first, second, answers if components_enabled else None
            )
    if forecast is not None and recover:
        forecast.update(result)
    if visible:
        # Old projections retained selectors only. They cannot prove that
        # the original claim used the same unit as the verified measurement.
        if recipe.get("step_verifier") != STEP_VERIFIER:
            raise ValueError("unverified legacy step selectors")
        if recipe["step_source"] not in ("student", who):
            raise ValueError("invalid evidence source")
        projected = project_steps(
            task, recipe["step_keys"], payload=recipe.get("step_proof")
        )
        answer = dumps(projected.verifier_spec["expected"])
        if not verify_steps(projected, answer):
            raise ValueError("invalid visible evidence")
        return Example(projected, answer)
    if "turn" not in recipe or discard_trace:
        if "projection" in recipe:
            return _structure_only(structured_evidence.original(task), pair, result)
        if recover and result["recovery"] == "primary_only":
            return _primary_only(structured_evidence.original(task), pair, result)
        return example
    turn = recipe["turn"]
    if not traced and (
        role != "specialist"
        or not agreement
        or not isinstance(turn, dict)
        or "source" in turn
        or "evidence_count" in turn
        or "evidence_version" in turn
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
    if not traced and forecast_evidence(task, turn["reasoning"]) < 0:
        return example
    if row["effort"] == effort == "low":
        return Example(
            task, target, reasoning=turn["reasoning"], sampled_ids=turn["ids"]
        )
    return example
