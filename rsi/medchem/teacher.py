"""Train-only curriculum and teaching. No checkpoint here controls AdamW or grading."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict

from rsi.store.schemas import derive_seed

from . import blind, curriculum_controller
from . import stream as st
from . import syllabus as sy
from .common import digest
from .curriculum import (
    decode_plan,
    planner_prompt,
)
from .tasks import draw, unique


def review_due(job, bank, *, topic=None):
    """Rotate train anchors through retained specialists, then add weak families."""
    family = job["slot"]["family"]
    past = bank.get(family)
    if not past and topic not in bank:
        return False
    # A registry written by the previous release only measured two sources.
    if past and past.get("probe_sources", 0) >= 4:
        if job.get("adaptive_review") and past.get("mastery") is not None:
            low = past["mastery"] < 0.35 or past.get("zero_tie")
            if low or (past["mastery"] < 0.90 and past.get("gap", 0) > 0):
                return True
        elif past.get("gap", 0) > 0:
            return True
    if job["slot"]["purpose"] != "anchor":
        return False
    block = job["block"]
    # One of two paired anchors per block. Reverse parity every four blocks
    # so a given specialist is not confined to a single task variant.
    paired = ("prediction", "ranking")
    if family in paired:
        return family == paired[(block + block // 4) % 2]
    # Two more anchors per 16 plans. All six families every three blocks.
    visible = [f for f in sy.FAMILIES if f not in paired]
    return family in visible[block % 3 :: 3]


def assignments(records, cfg, state, strategy, weak, block):
    """Preserve all eight MedChem anchors, then adapt practice to recent gains."""
    generation = state["completed"] + 1
    v3 = getattr(strategy, "learning_v3", False)
    estimates = sy.signals(
        weak,
        state["history"],
        strategy=strategy,
        best=(state.get("steer_best") or (state.get("cursor") or {}).get("steer_best"))
        if v3
        else None,
    )
    seed = derive_seed(
        state.get("experiment_seed", cfg["seed"]), "online", generation, block
    )
    cases = sy.window(
        records,
        16,
        block * 16,
        derive_seed(cfg["seed"], "online-order"),
        generation,
        reshuffle=getattr(strategy, "reshuffle_train", False),
    )
    slots = sy.schedule(
        16,
        generation,
        strategy,
        estimates,
        seed,
        panels=any(c.get("panel") for c in cases),
        block_offset=block,
        stagger=getattr(strategy, "stagger_anchors", False),
    )
    cases = sy.assign(
        cases,
        slots,
        generation,
        appearances={
            case["group"]: (block * 16 + i) // len(records)
            for i, case in enumerate(cases)
        },
    )
    rng = random.Random(seed)
    configured = state.get("strategy_configured")
    exposure = {}
    if (
        configured
        and configured["field"] == "exploration"
        and not state.get("strategy_applied")
        and strategy.native_learning
        and strategy.exploration == configured["limit"]
    ):
        # Bind before dispatch. A queued draw can outlive this decision.
        exposure["exploration_policy"] = digest(configured)
    # These proportions guide the discretionary practice slots only. Preserve
    # the domain's hard coverage and never wait on an LLM to produce a label.
    for i, (case, slot) in enumerate(zip(cases, slots, strict=True)):
        metric = estimates[slot.topic]
        p = metric["estimate"]
        mode = slot.purpose
        level = 1 + slot.form // 2
        planned = mode == "planner"
        if i >= 8 and strategy.schedule == "adaptive":
            factors = [
                4 * p * (1 - p),
                1 - p,
                p,
                metric["review"],
                1 / (1 + metric["seen"]),
            ]
            mode = rng.choices(
                ["frontier", "weak", "transfer", "review", "explore"],
                weights=[
                    base * (0.5 + min(1, weight))
                    for base, weight in zip((40, 25, 15, 10, 10), factors, strict=True)
                ],
            )[0]
            level = {
                "frontier": strategy.difficulty,
                "weak": int(p >= 0.35),
                "transfer": 2,
                "review": level,
                "explore": rng.randrange(3),
            }[mode]
        native_opts = {}
        if getattr(strategy, "native_learning", False):
            if getattr(strategy, "early_stop_draws", False):
                native_opts["early_stop_draws"] = True
            threshold = getattr(strategy, "estimation_pass_threshold", 1.0)
            if threshold != 1.0:
                native_opts["estimation_pass_threshold"] = threshold
            min_credit = getattr(strategy, "pair_min_credit", 0.0)
            if min_credit > 0.0:
                native_opts["pair_min_credit"] = min_credit
            min_gap = getattr(strategy, "pair_min_gap", 0.0)
            if min_gap > 0.0:
                native_opts["pair_min_gap"] = min_gap
            if getattr(strategy, "structure_shaping", False):
                native_opts["structure_shaping"] = True
        yield {
            **exposure,
            **native_opts,
            "native_learning": getattr(strategy, "native_learning", False),
            "exploration": getattr(strategy, "exploration", 2),
            "learning_v3": v3,
            **(
                {"blind_policy": blind.POLICY}
                if slot.family in {"ranking", "prediction"}
                else {}
            ),
            "source": case["group"],
            "gen": generation,
            "slot": asdict(slot),
            "seed": derive_seed(seed, i),
            "level": level,
            "score": p,
            "mode": mode,
            "planned": planned,
            "block": block,
            "issued_step": state.get("step", 0),
            "adaptive_review": getattr(strategy, "adaptive_review", False),
            "recover_forecasts": getattr(strategy, "recover_forecasts", False),
            "retain_student_turns": getattr(strategy, "retain_student_turns", False),
            "retain_teacher_turns": getattr(strategy, "retain_teacher_turns", False),
            "component_recovery": getattr(strategy, "component_recovery", False),
            "short_series": not planned
            and slot.family in ("ranking", "prediction")
            and getattr(strategy, "short_series", False)
            and (
                not getattr(strategy, "native_learning", False)
                or derive_seed(seed, i, "short-train-only") % 2 == 0
            ),
        }


def _check_source(job, case):
    if (
        "max_public_similarity" in case
        or job["source"] != case["group"]
        or any(case.get(k, "train") != "train" for k in ("split", "role"))
    ):
        raise ValueError("expected a matching training source")


def planning_panel(draft, case):
    """Show the structural planner a choice of images, never a measured value."""
    _check_source({"source": draft.group_id}, case)
    spec = draft.verifier_spec
    if spec["family"] != "structure":
        raise ValueError("expected a structure draft")
    drawings = [c["smiles"] for c in case["compounds"]]
    random.Random(derive_seed(draft.seed, "structure-panel-v1")).shuffle(drawings)
    refs = tuple(hashlib.sha256(draw(s, spec["style"])).hexdigest() for s in drawings)
    return draft.model_copy(
        update={
            "task_id": digest(["structure-panel-v1", draft.task_id, refs]),
            "image_refs": refs,
            "verifier_spec": dict(spec, draw=drawings),
        }
    )


def prepare(job, case, ask, *, cfg=None):
    """The model chooses bounded parameters. The domain renders and scores."""
    _check_source(job, case)
    job = dict(job)
    slot = sy.Slot(**job["slot"])
    if not job["planned"]:
        return job
    draft = st._make(
        case,
        slot,
        job["seed"],
        job["gen"],
        "M0",
        level=job["level"],
        variant=0,
        native=job.get("native_learning", False),
    )
    if job.get("learning_v3") and slot.family == "structure":
        draft = planning_panel(draft, case)
        job["panel_plan"] = True
    query = planner_prompt(draft, slot, job["score"], job["level"])
    query = blind.view(query)
    key, reply = ask("curriculum", slot.skill, (query, job["seed"], ""))
    try:
        if not st._complete(reply):
            return job
        json.loads(reply["answer"], object_pairs_hook=unique)
        decode_plan(draft, reply)
    except st._INVALID:
        return job
    job.update(plan=reply["answer"], planner=key)
    if job.get("native_learning"):
        from .common import config

        job["plan_trial"] = blind.sample(
            query, key, "curriculum", job["seed"], reply, cfg or config()
        )
    return job


def build(job, case, key):
    _check_source(job, case)
    slot = sy.Slot(**job["slot"])
    args = (case, slot, job["seed"], job["gen"], key)
    options = {}
    if "plan" in job:
        draft = st._make(
            *args,
            level=job["level"],
            variant=0,
            native=job.get("native_learning", False),
        )
        if job.get("panel_plan"):
            draft = planning_panel(draft, case)
        _, target, level, variant = decode_plan(draft, {"answer": job["plan"]})
        options.update(level=level, target=target, variant=variant)
    elif job["mode"] in {"frontier", "weak", "transfer", "review", "explore"}:
        # The recorded override is replayed by TrainStream._restore.
        options.update(level=job["level"])
    if job.get("short_series") and "plan" not in job:
        options["short_series"] = True
    if "evidence_format" in job or "revision_context" in job:
        raise ValueError("retired training input")
    return st._make(*args, native=job.get("native_learning", False), **options)


def _recipe(job):
    return {
        k: job[k]
        for k in (
            "slot",
            "seed",
            "level",
            "score",
            "mode",
            "plan",
            "planner",
            "plan_trial",
            "panel_plan",
            "short_series",
            "student",
            "role",
            "issued_step",
            "retry_exposure",
            "native_learning",
            "exploration",
            "exploration_policy",
        )
        if k in job
    }


def publish_answer(
    job,
    case,
    key,
    reply,
    first,
    attempt,
    tokens,
    effort,
    publish,
    *,
    revision=False,
    review=None,
    prior_answer=None,
):
    task = build(job, case, key)
    hidden = st._hidden(task)
    answer = reply["answer"]
    if (
        not st._complete(reply)
        or not st._SCORER.score(task.verifier_spec, answer).passed
    ):
        raise ValueError("teacher cannot override the domain verifier")
    clean = st._verified(task, answer)
    recipe = _recipe(job)
    if prior_answer is not None or job.get("retain_revision_context"):
        raise ValueError("retired correction context")
    origin = "revision" if revision else "self"
    solution = recipe
    if not hidden and not revision and effort == "low" and st._has_reasoning(reply):
        source = "historical" if recipe.get("role") == "historical" else "draw"
        solution = st._with_turn(
            recipe, task, reply, derive_seed(job["seed"], source, attempt - 1)
        )
    publish(
        st._record(task, solution, origin, clean.answer, first, attempt, tokens, effort)
    )
    if not first.passed and "plan" in recipe:
        publish(
            st._record(
                task, recipe, "proposal", clean.answer, first, attempt, tokens, effort
            )
        )


def student(job, case, cfg, ask, publish, enqueue, *, route=None, on_first=None):
    """Fresh model at each draw. Always publish verified discoveries directly."""
    task = build(job, case, "M0")
    spec = task.verifier_spec
    if route is not None:
        route(spec["topic"])
    slot = sy.Slot(**job["slot"])
    paired = st._hidden(task) and job.get("blind_policy") == blind.POLICY
    query = blind.view(task)
    key, reply = ask(
        "student", slot.skill, (query, derive_seed(job["seed"], "draw", 0), "")
    )
    answer = reply["answer"] if st._complete(reply) else ""
    job = dict(job, student=key, role="student", actual_topic=spec["topic"])
    if job.get("native_learning"):
        initial = blind.sample(
            task, key, "student", blind.draw_seed(job["seed"], 0), reply, cfg
        )
        if on_first is not None:
            on_first(initial)
        pending = dict(job, initial=initial)
        requested = curriculum_controller.budget(job["score"], job["exploration"]) > 1
        kind = "blind" if st._hidden(task) else "rescue"
        queued = requested and enqueue(kind, pending)
        first = st._SCORER.score(spec, answer)
        stats = {
            "tasks": 1,
            "first_correct": int(first.passed),
            "first_truncated": int(bool(reply.get("truncated"))),
            "topic": (
                "visible_"
                if spec["family"] == "ranking" and not st._hidden(task)
                else ""
            )
            + spec["topic"],
            "credit": first.component_scores[spec["skills"][0]],
        }
        if kind == "blind":
            stats.update(blind_requested=int(queued), blind_skipped=0)
        else:
            stats["teacher_requested"] = int(queued)
        if not queued:
            # Local comparison arms and saturated queues complete their own
            # committed budget. Never wait for the review service to train.
            stats.update(
                blind.complete_native(task, pending, cfg, ask, publish, _recipe(job))
            )
        return stats
    # Precommit regardless of correctness. Live workers reserve capacity
    # before starting the student draw, independently of ordinary retries.
    queued = False
    if paired:
        pending = dict(job, blind_first=answer, blind_tokens=reply["tokens"])
        if job.get("retain_student_turns") and answer and st._has_reasoning(reply):
            actual = task.model_copy(update={"proposer_ckpt": key})
            pending["blind_student_turn"] = st._with_turn(
                {}, actual, reply, blind.seeds(job["seed"])[0]
            )["turn"]
        queued = enqueue("blind", pending)
    first = st._SCORER.score(spec, answer)
    stats = {
        "tasks": 1,
        "first_correct": int(first.passed),
        "first_truncated": int(bool(reply.get("truncated"))),
        "topic": (
            "visible_" if spec["family"] == "ranking" and not st._hidden(task) else ""
        )
        + spec["topic"],
        "credit": first.component_scores[spec["skills"][0]],
    }
    if paired:
        stats.update(blind_requested=int(queued), blind_skipped=int(not queued))
        if queued:
            stats["unresolved"] = int(not first.passed)
            return stats
    if first.passed:
        publish_answer(
            job, case, key, reply, first, 1, reply["tokens"], cfg["effort"], publish
        )
        return stats
    if st._hidden(task):
        stats["unresolved"] = 1
        return stats
    # A separate teacher can solve this in parallel. No hint or answer from
    # the teacher enters the independent student draw.
    queued = enqueue("rescue", dict(job, failed=answer))
    stats["teacher_requested"] = int(queued)
    return {
        **stats,
        **retry(
            job,
            case,
            cfg,
            ask,
            publish,
            first,
            answer,
            reply["tokens"],
            "student",
            2 if queued else cfg["student_samples"],
        ),
    }


def retry(job, case, cfg, ask, publish, first, answer, tokens, role, draws):
    task = build(job, case, "M0")
    if st._hidden(task) or first.passed:
        raise ValueError("ineligible for a rescue")
    skill = sy.Slot(**job["slot"]).skill
    stats = {"retries": 0, "revisions": 0}
    offset = cfg["student_samples"] if role != "student" else 0
    policy = job.get("retry_policy") if role == "teacher" else None
    for j in range(draws - 1):
        index = offset + j + 1
        who = role
        if role != "student":
            order = (
                ("specialist", "general", "teaching")
                if job["seed"] % 2
                else ("teaching", "specialist", "general")
            )
            who = order[j % len(order)]
        key, reply = ask(
            who, skill, (blind.view(task), derive_seed(job["seed"], "draw", index), "")
        )
        tokens += reply["tokens"]
        stats["retries"] += 1
        actual = reply["answer"] if st._complete(reply) else ""
        verdict = st._SCORER.score(task.verifier_spec, actual)
        if verdict.passed:
            if (
                policy
                and draws - 1 == policy["limit"]
                and stats["retries"] > policy["previous"]
            ):
                job = dict(
                    job,
                    retry_exposure={
                        "policy": digest(policy),
                        "step": job["retry_step"],
                        "retries": stats["retries"],
                    },
                )
            publish_answer(
                dict(job, role=who),
                case,
                key,
                reply,
                first,
                index + 1,
                tokens,
                cfg["effort"],
                publish,
            )
            stats.update(recovered=1, corrected=0)
            return stats
    stats["unresolved"] = 1
    return stats


def assist(kind, job, case, cfg, ask, publish, strategy, *, route=None):
    task = build(job, case, job["student"])
    if route is not None:
        route(task.verifier_spec["topic"])
    if job.get("native_learning"):
        if kind != ("blind" if st._hidden(task) else "rescue") or "initial" not in job:
            raise ValueError("invalid independent draw job")
        return blind.complete_native(task, job, cfg, ask, publish, _recipe(job))
    if st._hidden(task):
        # A previous release may still have paired work in the rescue queue.
        if kind in ("blind", "rescue") and "blind_first" in job:
            return blind.finish(task, job, cfg, ask, publish, _recipe(job))
        raise ValueError("no teacher retries on hidden labels")
    if kind == "blind":
        raise ValueError("expected a hidden task for independent prediction")
    if kind != "rescue":
        raise ValueError("retired advisory review")
    first = st._SCORER.score(task.verifier_spec, job["failed"])
    result = retry(
        job,
        case,
        cfg,
        ask,
        publish,
        first,
        job["failed"],
        0,
        "teacher",
        strategy.teacher + 1,
    )
    return {"teacher_attempted": 1, **result}


def historical(job, case, cfg, ask, publish, *, route=None):
    """Re-solve a fresh, observable train task with a retained skill specialist."""
    if any(k in job for k in ("student", "failed", "reply", "blind_first")):
        raise ValueError("expected a fresh training question")
    task = build(job, case, "M0")
    if route is not None:
        route(task.verifier_spec["topic"])
    if st._hidden(task):
        return {"historical_skipped": 1}
    slot = sy.Slot(**job["slot"])
    key, reply = ask(
        "historical",
        slot.skill,
        (blind.view(task), derive_seed(job["seed"], "historical", 0), ""),
    )
    answer = reply["answer"] if st._complete(reply) else ""
    verdict = st._SCORER.score(task.verifier_spec, answer)
    if verdict.passed:
        publish_answer(
            dict(job, role="historical"),
            case,
            key,
            reply,
            verdict,
            1,
            reply["tokens"],
            cfg["effort"],
            publish,
        )
    return {"historical_attempted": 1, "historical_passed": int(verdict.passed)}
