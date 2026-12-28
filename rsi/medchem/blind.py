"""Independent, train-only outcomes with lossless original turns.

For native jobs, sample and complete_native never send a judgment or any
previous draw to the next solver. restore_native reconstructs every outcome
before a learning slot can be spent. The earlier restore reader authenticates
old forecast receipts only and is not used for native collections.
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
    verify_steps,
)
from .tasks import unique
from .train import Example
from .turns import (
    evidence_matches,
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
    if row["effort"] == effort == "low":
        return Example(
            task, target, reasoning=turn["reasoning"], sampled_ids=turn["ids"]
        )
    return example


def _contract(value, expected):
    """Check the answer shape for comparison eligibility, never its prose."""
    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and value.keys() == expected.keys()
            and all(_contract(value[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return isinstance(value, list)
    if type(expected) in (float, int):
        from .tasks import number

        return number(value)
    return type(value) is type(expected)


def _valid_format(spec, raw):
    from .tasks import canonical

    try:
        obj = json.loads(raw, object_pairs_hook=unique)
        if not _contract(obj, spec["expected"]):
            return False
        if "smiles" in obj and canonical(obj["smiles"]) is None:
            return False
        if spec["family"] == "ranking":
            valid = set(spec["labels"])
            if "selected" in obj:
                return (
                    len(set(obj["selected"])) == len(obj["selected"])
                    and set(obj["selected"]) <= valid
                )
            items = obj["order"]
            flat = [
                x
                for group in items
                for x in (group if isinstance(group, list) else [group])
            ]
            return [] not in items and len(flat) == len(valid) and set(flat) == valid
        return True
    except st._INVALID:
        return False


def _grade(task, row):
    from . import native_io

    if task.kind == "medchem_plan":
        from .curriculum import decode_plan

        # A plan can only be a label for its own planning question. Its
        # downstream success is checked separately on the solver trials.
        decode_plan(task, row)
        return 1.0, True, True
    outcome = native_io.score(task.verifier_spec, row)
    valid = native_io.complete(row) and _valid_format(task.verifier_spec, row["answer"])
    return outcome.credit, outcome.exact, valid


def sample(task, checkpoint, role, seed, reply, cfg):
    """Bind the full response before inspecting the result or applying any quota."""
    from . import native_io
    from .training_rewards import structure_credit

    validate_key(checkpoint)
    q = native_io.question(task, native_io.policy_hash(cfg, task.kind))
    # A callback may be local (e.g. CPU tests). Never overwrite a mismatched
    # wire receipt, and never fabricate missing sampling IDs.
    row = {
        "reasoning": "",
        "ids": None,
        "truncated": False,
        "finish_reason": "stop",
        "tool_calls": [],
        **reply,
    }
    binding = native_io.bind(q, checkpoint, seed, row)
    if any(k in row and row[k] != value for k, value in binding.items()):
        raise ValueError("independent draw does not match the fixed question")
    credit, exact, valid = _grade(task, row)
    extra = {}
    if (
        task.kind == "medchem"
        and task.verifier_spec.get("family") == "structure"
        and valid
        and isinstance(task.verifier_spec.get("expected", {}).get("smiles"), str)
    ):
        extra["shaping_credit"] = structure_credit(
            task.verifier_spec["expected"]["smiles"], row["answer"]
        )
    return {
        **binding,
        "role": role,
        "confirmed": role == "specialist"
        and checkpoint != "M0"
        and reply.get("confirmed_specialist") == checkpoint,
        "reasoning": row["reasoning"],
        "answer": row["answer"],
        "sampled_ids": row["ids"],
        "finish_reason": row["finish_reason"],
        "tool_calls": row["tool_calls"],
        "truncated": row["truncated"],
        "tokens": row["tokens"],
        "credit": credit,
        "exact": exact,
        "valid": valid,
        **extra,
    }


def trial_valid(task, trial):
    """Regrade the original turn under the reconstructed verifier, including misses."""
    from . import native_io
    from .training_rewards import structure_credit

    try:
        validate_key(trial["checkpoint"])
        if (
            type(trial["seed"]) is not int
            or type(trial["tokens"]) is not int
            or trial["tokens"] < 0
            or type(trial["truncated"]) is not bool
            or type(trial["exact"]) is not bool
            or type(trial["valid"]) is not bool
            or type(trial["confirmed"]) is not bool
            or (
                trial["confirmed"]
                and (trial["role"] != "specialist" or trial["checkpoint"] == "M0")
            )
            or type(trial["credit"]) not in (float, int)
            or not isinstance(trial["tool_calls"], list)
            or trial["role"]
            not in (
                ("curriculum",)
                if task.kind == "medchem_plan"
                else ("student", "specialist", "historical", "teaching", "general")
            )
        ):
            return False
        row = dict(trial, ids=trial["sampled_ids"])
        q = native_io.question(task, trial["inference_config_hash"])
        native_io.verify(q, trial["checkpoint"], trial["seed"], row)
        if (trial["credit"], trial["exact"], trial["valid"]) != _grade(task, row):
            return False
        if "shaping_credit" in trial:
            shaping = trial["shaping_credit"]
            expected_smiles = (
                task.verifier_spec.get("expected", {}).get("smiles")
                if task.kind == "medchem"
                else None
            )
            if (
                type(shaping) not in (float, int)
                or not 0.0 <= shaping <= 1.0
                or task.kind != "medchem"
                or task.verifier_spec.get("family") != "structure"
                or not trial["valid"]
                or not isinstance(expected_smiles, str)
                or shaping != structure_credit(expected_smiles, trial["answer"])
            ):
                return False
        return True
    except st._INVALID:
        return False


def draw_seed(seed, index):
    """A fixed permutation prefix gives distinct 31-bit seeds even at M0."""
    first = seeds(seed)[0]
    return first ^ ((index % 2) << 30) ^ (index // 2)


def _result(task, samples):
    """Nominate a final verbatim. Admission still requires the pinned tokenizer."""
    from . import native_io

    verdicts = [
        st._SCORER.score(
            task.verifier_spec,
            x["answer"],
            tool_calls=() if native_io.complete(x) else ({"invalid": True},),
        )
        for x in samples
    ]
    chosen = next((i for i, x in enumerate(samples) if x["exact"]), None)
    first = verdicts[0]
    if chosen is None:
        # This is a new supervised example built from the source. None of
        # the failed responses are edited or used as CE targets.
        target = dumps(task.verifier_spec["expected"])
        origin, role, key = "reference", "reference", "M0"
    else:
        result = samples[chosen]
        target = result["answer"]
        origin, role, key = "self", result["role"], result["checkpoint"]
    return verdicts, first, chosen, target, origin, role, key


def _role(i, who, hidden):
    if i % 2 == 0:
        return "student"
    if i == 1:
        return who
    return "specialist" if hidden or who == "historical" else "teaching"


def _early_stop_ready(
    task,
    samples,
    *,
    min_credit=0.50,
    min_gap=0.15,
    structure_shaping=False,
    estimation_threshold=1.0,
):
    """Deterministic check: enough draws to stop without wasting extra rollouts."""
    from .training_rewards import training_passed, trial_training_credit

    if len(samples) < 2:
        return False
    spec = task.verifier_spec
    topic = spec.get("topic")
    family = spec.get("family")
    if not any(
        training_passed(topic, s, estimation_threshold=estimation_threshold)
        for s in samples
    ):
        return False
    eligible = [
        (
            s,
            trial_training_credit(
                s, structure_shaping=structure_shaping, family=family
            ),
        )
        for s in samples
        if s.get("valid")
        and not s.get("truncated")
        and s.get("finish_reason") == "stop"
        and not s.get("tool_calls")
        and isinstance(s.get("reasoning"), str)
        and s["reasoning"].strip()
    ]
    return any(
        sa >= min_credit
        and sa - sb >= min_gap
        and sa > sb
        and a["reasoning"] != b["reasoning"]
        for a, sa in eligible
        for b, sb in eligible
    )


def complete_native(task, job, cfg, ask, publish, recipe):
    """A precommitted draw budget with strictly independent calls and supervision."""
    from . import native_io
    from .curriculum_controller import budget
    from .training_rewards import training_passed

    count = budget(job["score"], job["exploration"])
    samples = [job["initial"]]
    if (
        not trial_valid(task, samples[0])
        or samples[0]["seed"] != draw_seed(job["seed"], 0)
        or samples[0]["role"] != "student"
        or samples[0]["checkpoint"] != job["student"]
        or samples[0]["inference_config_hash"] != native_io.policy_hash(cfg, task.kind)
    ):
        raise ValueError("wrong initial student response")
    hidden = st._hidden(task)
    spec = task.verifier_spec
    skill = spec["skills"][0]
    topic = spec.get("topic")
    teacher_key = None
    who = _specialist(job.get("blind_specialist", "specialist"))
    early_stop = bool(job.get("early_stop_draws")) and "exploration_policy" not in job
    est_threshold = float(job.get("estimation_pass_threshold", 1.0))
    min_credit = float(job.get("pair_min_credit", 0.0))
    min_gap = float(job.get("pair_min_gap", 0.0))
    shaping = bool(job.get("structure_shaping", False))
    recipe = dict(recipe, draw_policy=who)
    if early_stop:
        recipe["early_stop_policy"] = {
            "budget_draws": count,
            "min_credit": min_credit,
            "min_gap": min_gap,
            "structure_shaping": shaping,
            "estimation_pass_threshold": est_threshold,
        }
    if est_threshold != 1.0:
        recipe["estimation_pass_threshold"] = est_threshold
    for i in range(1, count):
        role = _role(i, who, hidden)
        seed = draw_seed(job["seed"], i)
        key, reply = ask(role, skill, (view(task), seed, ""))
        item = sample(task, key, role, seed, reply, cfg)
        samples.append(item)
        if (
            item["confirmed"]
            and item["valid"]
            and training_passed(topic, item, estimation_threshold=est_threshold)
        ):
            teacher_key = key
        if (
            early_stop
            and i + 1 < count
            and _early_stop_ready(
                task,
                samples,
                min_credit=min_credit,
                min_gap=min_gap,
                structure_shaping=shaping,
                estimation_threshold=est_threshold,
            )
        ):
            break
    actual_draws = len(samples)
    judgments, first, picked, target, origin, role, parent = _result(task, samples)
    task = task.model_copy(update={"proposer_ckpt": parent})
    verified = st._verified(task, target)
    recipe = dict(recipe, role=role, native={"teacher": teacher_key, "trials": samples})
    training_failed = int(
        not any(
            training_passed(topic, x, estimation_threshold=est_threshold)
            for x in samples
        )
    )
    stats = {
        "independent_draws": actual_draws,
        "independent_invalid": sum(not x["valid"] for x in samples),
        "all_failed": int(picked is None),
        "training_failed": training_failed,
        "unresolved": int(picked is None),
        "independent_truncated": sum(bool(x["truncated"]) for x in samples),
    }
    if early_stop:
        stats["early_stopped"] = int(actual_draws < count)
    if actual_draws > 1:
        second = judgments[1]
        if hidden:
            recipe["blind"] = {
                "specialist": samples[1]["checkpoint"],
                "specialist_role": who,
                "seeds": [s["seed"] for s in samples[:2]],
            }
            result = recipe["forecast_result"] = _assessment(task, first, second)
            category = (
                ("both" if second.passed else "student_only")
                if first.passed
                else ("teacher_only" if second.passed else "neither")
            )
            stats.update(
                blind_attempted=1,
                blind_passed=int(second.passed),
                blind_recovered=int(second.passed and not first.passed),
                blind_primary_gain=second.component_scores[skill]
                - first.component_scores[skill],
                blind_agreement=int(
                    result["student_primary"] and result["teacher_primary"]
                ),
                blind_reference=int(picked is None),
                blind_historical=int(who == "historical"),
                blind_historical_passed=int(who == "historical" and second.passed),
                blind_composite=int(len(task.verifier_spec["skills"]) > 1),
            )
            stats["blind_" + category] = 1
            for key in (
                "student_passed",
                "student_primary",
                "teacher_primary",
                "student_auxiliary",
                "teacher_auxiliary",
            ):
                stats["blind_" + key] = int(bool(result[key]))
        else:
            stats.update(
                teacher_attempted=1,
                retries=actual_draws - 1,
                recovered=int(
                    not first.passed
                    and any(x["exact"] for x in samples[1:] if x["role"] != "student")
                ),
            )
        # Preserve the two-draw comparison above. Count the full exploration
        # once per problem and distinguish student recovery from teacher-only.
        stats["independent_recovered"] = int(
            not first.passed and any(x["exact"] for x in samples[1:])
        )
        stats["independent_student_recovered"] = int(
            not first.passed
            and any(x["exact"] for x in samples[1:] if x["role"] == "student")
        )
    tokens = sum(x["tokens"] for x in samples)
    publish(
        st._record(
            task,
            recipe,
            origin,
            verified.answer,
            first,
            actual_draws,
            tokens,
            cfg["effort"],
        )
    )
    if "plan" in recipe and picked is not None and picked > 0:
        publish(
            st._record(
                task,
                recipe,
                "proposal",
                verified.answer,
                first,
                actual_draws,
                tokens,
                cfg["effort"],
            )
        )
        stats["blind_proposal" if hidden else "proposal"] = 1
    return stats


def restore_native(task, row, example, cfg):
    from . import native_io
    from .curriculum_controller import budget
    from .training_rewards import training_passed

    recipe = row["recipe"]
    native = recipe["native"]
    trials = native["trials"]
    count = budget(recipe["score"], recipe["exploration"])
    policy_hash = native_io.policy_hash(cfg, task.kind)
    stop_policy = recipe.get("early_stop_policy")
    est_threshold = recipe.get("estimation_pass_threshold", 1.0)
    if type(est_threshold) not in (int, float) or not 0 < est_threshold <= 1.0:
        raise ValueError("invalid native estimation threshold")
    if not isinstance(trials, list) or not trials:
        raise ValueError("native independent response mismatch")
    if stop_policy is None:
        if len(trials) != count:
            raise ValueError("native independent response mismatch")
    else:
        if (
            not isinstance(stop_policy, dict)
            or "exploration_policy" in recipe
            or set(stop_policy)
            != {
                "budget_draws",
                "min_credit",
                "min_gap",
                "structure_shaping",
                "estimation_pass_threshold",
            }
            or stop_policy["budget_draws"] != count
            or type(stop_policy["min_credit"]) not in (int, float)
            or not 0 <= stop_policy["min_credit"] <= 1
            or type(stop_policy["min_gap"]) not in (int, float)
            or not 0 <= stop_policy["min_gap"] <= 1
            or type(stop_policy["structure_shaping"]) is not bool
            or type(stop_policy["estimation_pass_threshold"]) not in (int, float)
            or not 0 < stop_policy["estimation_pass_threshold"] <= 1
            or stop_policy["estimation_pass_threshold"] != est_threshold
            or not (min(2, count) <= len(trials) <= count)
        ):
            raise ValueError("invalid native early stop policy")
    if (
        row["attempts"] != len(trials)
        or trials[0]["role"] != "student"
        or trials[0]["checkpoint"] != recipe["student"]
        or row["effort"] != cfg["effort"]
        or any(
            not trial_valid(task, sample)
            or sample["inference_config_hash"] != policy_hash
            or sample["seed"] != draw_seed(recipe["seed"], i)
            or sample["role"]
            != _role(i, _specialist(recipe["draw_policy"]), st._hidden(task))
            for i, sample in enumerate(trials)
        )
    ):
        raise ValueError("native independent response mismatch")
    if stop_policy is not None:
        stop_args = {
            "min_credit": stop_policy["min_credit"],
            "min_gap": stop_policy["min_gap"],
            "structure_shaping": stop_policy["structure_shaping"],
            "estimation_threshold": stop_policy["estimation_pass_threshold"],
        }
        if any(
            _early_stop_ready(task, trials[:k], **stop_args)
            for k in range(2, len(trials))
        ):
            raise ValueError("native early stop should have triggered earlier")
        if len(trials) < count and not _early_stop_ready(task, trials, **stop_args):
            raise ValueError("unjustified native early stop")
    verdicts, first, picked, target, origin, role, parent = _result(task, trials)
    if row["origin"] == "proposal":
        if "plan" not in recipe or picked in (0, None):
            raise ValueError("unverified planner experience")
        origin = "proposal"
    if (
        parent != row["teacher_key"]
        or target != example.answer
        or role != recipe["role"]
        or row["origin"] != origin
        or row["first_credit"] != first.credit
        or row["tokens"] != sum(t["tokens"] for t in trials)
    ):
        raise ValueError("native source mismatch")
    if st._hidden(task) and len(trials) > 1:
        pair = recipe["blind"]
        if (
            pair["specialist_role"] not in ("historical", "specialist")
            or pair["specialist_role"] != trials[1]["role"]
            or pair["specialist"] != trials[1]["checkpoint"]
            or pair["seeds"] != [t["seed"] for t in trials[:2]]
            or recipe["forecast_result"] != _assessment(task, *verdicts[:2])
        ):
            raise ValueError("native pair mismatch")
    elif "blind" in recipe or "forecast_result" in recipe:
        raise ValueError("unexpected independent pair")
    key = native["teacher"]
    topic = task.verifier_spec.get("topic")
    if key is not None and (
        key == "M0"
        or not any(
            t["role"] == "specialist"
            and t["confirmed"]
            and t["checkpoint"] == key
            and t["valid"]
            and training_passed(topic, t, estimation_threshold=est_threshold)
            for t in trials
        )
    ):
        raise ValueError("ineligible distillation teacher")
    source = trials[picked]["response_hash"] if picked is not None else None
    return Example(task, example.answer, native=dict(native, answer_source=source))


def finish(task, job, cfg, ask, publish, recipe):
    """Compatibility for plain, unassisted pairs, with no prose supervision."""
    if not st._hidden(task) or job["blind_policy"] != POLICY or "failed" in job:
        raise ValueError("invalid independent forecast")
    draws = seeds(job["seed"])
    who = _specialist(job.get("blind_specialist", "specialist"))
    key, reply = ask(who, task.verifier_spec["family"], (view(task), draws[1], ""))
    a, b = job["blind_first"], reply["answer"] if st._complete(reply) else ""
    recover = job.get("recover_forecasts", cfg.get("recover_forecasts", False))
    first, second, agree, role, target = _outcome(task, a, b, recover=recover)
    stats = {
        "blind_attempted": 1,
        "blind_passed": int(second.passed),
        "blind_recovered": int(second.passed and not first.passed),
        "blind_agreement": int(agree),
        "blind_reference": int(role == "reference"),
        "blind_historical": int(who == "historical"),
        "blind_historical_passed": int(who == "historical" and second.passed),
    }
    stats[
        "blind_"
        + (
            ("both" if second.passed else "student_only")
            if first.passed
            else ("teacher_only" if second.passed else "neither")
        )
    ] = 1
    if role is None:
        return stats
    pair = {
        "policy": POLICY,
        "seeds": draws,
        "student_answer": a,
        "specialist_answer": b,
        "specialist": key,
        "specialist_role": who,
        "reference": role == "reference",
    }
    recipe = dict(recipe, blind=pair, role=who if role == "specialist" else role)
    if recover:
        recipe["forecast_result"] = _assessment(task, first, second)
        if trigger := recipe["forecast_result"]["trigger"]:
            stats["blind_" + trigger] = 1
    task = task.model_copy(update={"proposer_ckpt": _parent(role, job["student"], key)})
    clean = st._verified(task, target)
    if (
        role == "specialist"
        and agree
        and cfg["effort"] == "low"
        and st._has_reasoning(reply)
    ):
        recipe = st._with_turn(recipe, task, reply, draws[1])
    publish(
        st._record(
            task,
            recipe,
            "reference" if role == "reference" else "self",
            clean.answer,
            first,
            2,
            job["blind_tokens"] + reply["tokens"],
            cfg["effort"],
        )
    )
    return stats
