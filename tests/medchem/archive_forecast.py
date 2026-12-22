"""Build pre-v4 synthetic receipts only for regression tests of the archive reader."""

from rsi.medchem import stream as st
from rsi.medchem import structured_evidence
from rsi.medchem.blind import (
    POLICY,
    _assessment,
    _outcome,
    _parent,
    _specialist,
    _structure_only,
    _trace_check,
    seeds,
    view,
)
from rsi.medchem.partial_evidence import STEP_VERIFIER, verified_projection
from rsi.medchem.turns import EVIDENCE_VERSION


def _pick_trace(task, job, pair, result, reply, effort, policy):
    """One verified original response per pair. No stitching or relabelling."""
    if effort != "low":
        return None, "effort"
    reason = "unverified"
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
            return turn, None
    return None, reason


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
                    options.append((source, keys, payload))
            if options:
                source, keys, payload = options[0]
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


def build(spec, case, key):
    from rsi.medchem.teacher import build as unassisted

    plain = {k: v for k, v in spec.items() if k != "evidence_format"}
    return structured_evidence.request(unassisted(plain, case, key), spec)


def collect(spec, case, cfg, ask, publish):
    from rsi.medchem.teacher import _recipe

    task = build(spec, case, "M0")
    key, reply = ask(
        "student",
        task.verifier_spec["family"],
        (view(task), seeds(spec["seed"])[0], ""),
    )
    task = task.model_copy(update={"proposer_ckpt": key})
    job = dict(
        spec,
        student=key,
        role="student",
        blind_first=reply["answer"],
        blind_tokens=reply["tokens"],
    )
    if spec.get("retain_student_turns") and st._has_reasoning(reply):
        job["blind_student_turn"] = st._with_turn(
            {}, task, reply, seeds(spec["seed"])[0]
        )["turn"]
    recipe = _recipe(job)
    if "evidence_format" in spec:
        recipe["evidence_format"] = spec["evidence_format"]
    return finish(task, job, cfg, ask, publish, recipe)
