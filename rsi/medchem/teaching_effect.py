"""Compare two teaching policies by the gain of matched, disposable students.

Only the tested role differs. For curriculum trials each planner chooses
the question and the training source supplies the answer. For teaching
trials both teachers see identical questions, and only complete native
turns with objectively correct answers can replace a reference.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from rsi.store.schemas import derive_seed
from rsi.train.data import render_target

from . import blind, live, reasoning, stream, syllabus
from .common import digest, dumps
from .curriculum import decode_plan, planner_prompt
from .inference import validate_key
from .partial_evidence import extract_verified_steps, project_steps, verify_steps
from .tasks import unique
from .turns import forecast_evidence, verified_turn

ROLES = ("teaching", "curriculum")
ARMS = ("incumbent", "candidate")


def role_keys(request):
    keys = {arm: request[arm + "_key"] for arm in ARMS}
    for key in keys.values():
        validate_key(key)
    if request["key"] == "M0" or keys["incumbent"] == keys["candidate"]:
        raise ValueError("expected distinct teachers and a trained student")
    return keys


def matched_drafts(records, request, seed, block, recipe, weak):
    """One immutable, identically ordered source group per example."""
    stream._train_only(records)
    if len(records) != 16:
        raise ValueError("expected one 16-example batch")
    gen = request["generation"] + 1
    base_seed = derive_seed(seed, "role-trial", gen, block)
    slots = syllabus.schedule(
        16,
        gen,
        recipe,
        syllabus.signals(weak, request.get("history", []), strategy=recipe),
        base_seed,
        panels=any(c.get("panel") for c in records),
        block_offset=block,
        stagger=recipe.stagger_anchors,
    )
    cases = syllabus.assign(records, slots, gen)
    drafts = []
    for i, (case, slot) in enumerate(zip(cases, slots, strict=True)):
        sub = derive_seed(base_seed, i)
        task = stream._make(case, slot, sub, gen, request["key"])
        reference = stream._verified(task, dumps(task.verifier_spec["expected"]))
        if request["role"] == "curriculum":
            if slot.purpose == "planner":
                draft = stream._make(
                    case,
                    slot,
                    sub,
                    gen,
                    request["key"],
                    level=recipe.difficulty,
                    variant=0,
                )
                if recipe.learning_v3 and slot.family == "structure":
                    from .teacher import planning_panel

                    draft = planning_panel(draft, case)
                query = planner_prompt(draft, slot, weak[slot.skill], recipe.difficulty)
                if recipe.learning_v3:
                    query = blind.view(query)
            else:
                draft = query = None
        else:
            draft = task
            query = None if stream._hidden(task) else task
            if recipe.learning_v3 and stream._hidden(task):
                query = blind.view(task)
        drafts.append((reference, case, slot, sub, draft, query))
    return drafts


def _reference_tokens(proc, ex):
    return len(
        proc.tokenizer.encode(render_target(ex.answer), add_special_tokens=False)
    )


def materialize(
    drafts,
    key,
    role,
    fleet,
    budget,
    proc,
    allowance,
    cost,
    *,
    reorder=False,
    recipe=None,
):
    """Fixed steps, examples and supervised-token ceiling. Never truncate a turn."""
    selected = [i for i, row in enumerate(drafts) if row[-1] is not None]
    v3 = getattr(recipe, "learning_v3", False)
    if role == "teaching" and not v3:
        selected = selected[:8]  # Same source order and attempt count for each arm.
    queries = [(drafts[i][-1], drafts[i][3], "") for i in selected]
    budget.check()
    start = time.monotonic()
    replies = fleet.ask(key, queries, budget.check, fresh=True)
    cost["generation_gpu_seconds"] += time.monotonic() - start
    budget.check()
    examples = [row[0] for row in drafts]
    from .field_loss import primary_first

    # Any prediction slot can become an estimate after planning. Reserve
    # its one possible ordinal token before fitting turns to the budget.
    if v3 and recipe.numeric_distance:
        allowance -= sum(draft[2].family == "prediction" for draft in drafts)

    def tokens(ex):
        return _reference_tokens(proc, primary_first(ex) if reorder else ex)

    lengths = [tokens(x) for x in examples]
    total = sum(lengths)
    if total > allowance:
        raise ValueError("reference batch exceeds trial budget")
    turns = 0
    for i, reply in zip(selected, replies, strict=True):
        cost["generated_tokens"] += reply["tokens"]
        cost["requests"] += 1
        if not stream._complete(reply):
            continue
        ref, case, slot, sub, draft, _ = drafts[i]
        try:
            if role == "curriculum":
                json.loads(reply["answer"], object_pairs_hook=unique)
                _, target, level, variant = decode_plan(draft, reply)
                task = stream._make(
                    case,
                    slot,
                    sub,
                    draft.gen,
                    draft.proposer_ckpt,
                    target=target,
                    level=level,
                    variant=variant,
                )
                proposed = stream._verified(task, dumps(task.verifier_spec["expected"]))
                length = tokens(proposed)
            elif (
                v3
                and stream._hidden(ref.task)
                and not stream._SCORER.score(
                    ref.task.verifier_spec, reply["answer"]
                ).passed
            ):
                if not (
                    recipe.component_recovery
                    and recipe.partial_evidence
                    and stream._has_reasoning(reply)
                ):
                    continue
                steps = extract_verified_steps(ref.task, reply["reasoning"])
                if not steps:
                    continue
                task = project_steps(ref.task, sorted(x.key for x in steps))
                target = dumps(task.verifier_spec["expected"])
                if not verify_steps(task, target):
                    continue
                proposed = stream.Example(task, target)
                length = tokens(proposed)
            else:
                if turns >= (
                    recipe.thought_slots if v3 else 2
                ) or not stream._has_reasoning(reply):
                    continue
                stream._verified(ref.task, reply["answer"])
                if (
                    stream._hidden(ref.task)
                    and forecast_evidence(ref.task, reply["reasoning"]) <= 0
                ):
                    continue
                proposed = replace(
                    ref,
                    answer=reply["answer"],
                    reasoning=reply["reasoning"],
                    sampled_ids=reply["ids"],
                )
                turn = verified_turn(proc, proposed)
                if turn is None:
                    continue
                proposed = replace(proposed, sampled_ids=turn[0])
                length = len(turn[0])
        except (
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
            RecursionError,
            IndexError,
        ):
            continue  # Bad proposals always fall back to the same verified reference.
        if total + length - lengths[i] > allowance:
            cost["over_budget_turns"] += 1
            continue
        if proposed.key() != ref.key():
            total += length - lengths[i]
            examples[i] = proposed
            cost["applied"] += 1
            turns += int(proposed.reasoning is not None)
            if v3 and stream._hidden(ref.task) and role == "teaching":
                cost[
                    "independent_turns" if proposed.reasoning else "visible_exercises"
                ] += 1
    return examples, total


def _check_tokens(metrics, examples, target_tokens, allowance):
    # Numeric labels may be unavailable for sparse endpoints or tokenizer
    # incompatibilities. Only actually applied auxiliary targets are charged.
    extra = metrics.get("numeric_distance_examples", 0)
    eligible = sum(
        ex.task.verifier_spec.get("topic") == "estimation"
        and "value" in ex.task.verifier_spec["expected"]
        for ex in examples
    )
    if (
        type(extra) is not int
        or not 0 <= extra <= eligible
        or metrics["tokens"] > allowance
        or metrics["tokens"] - extra != target_tokens
        or metrics["examples"] != len(examples)
    ):
        raise ValueError("trial supervision accounting mismatch")


def summarize(cost, before, after):
    """Charge material generation and training. Evaluation/setup are in total spend."""
    delta = after - before
    seconds = cost["generation_gpu_seconds"] + cost["training_gpu_seconds"]
    trained = cost["training_tokens"]
    total = trained + cost["generated_tokens"]
    return {
        **cost,
        "before_credit": before,
        "after_credit": after,
        "credit_gain": delta,
        "gain_per_gpu_hour": 3600 * delta / seconds if seconds else None,
        "gain_per_1k_train_tokens": 1000 * delta / trained if trained else None,
        "gain_per_1k_total_tokens": 1000 * delta / total if total else None,
    }


def compare_roles(
    request, cfg, opts, budget, folder, result, fleet, train, dev, teachers, recipe
):
    """Cross both inference seeds with both training seeds on v3."""
    from . import shadow

    role, parent = request["role"], request["key"]
    seeds = opts["train_seeds"]
    tasks = dev[derive_seed(request["generation"], role, "dev-half") % 2]
    allowance = cfg["max_seq_len"] * 4
    result.update(
        train_seeds=seeds,
        eval_seeds=opts["eval_seeds"],
        steps=opts["steps"],
        supervised_token_budget_per_step=allowance,
        trials=[],
    )
    weak = budget.freeze("weak", live.latest_weak)
    budget.phase("loading_parent")
    shadow.stage_cache(Path("/hf"), Path("/tmp/shadow-hf"))
    session = shadow.TrainerSession(folder, cfg, cfg["seed"], lineage="shadow")
    costs = {name: Counter(applied=0, over_budget_turns=0) for name in ARMS}
    scores = {name: {} for name in ARMS}
    fingerprints = {}
    budget.phase("parent_score")
    before_rows = shadow.score(fleet, parent, tasks, opts, budget)
    before = mean(r["score"] for r in before_rows)
    for i, seed in enumerate(seeds):
        eval_seed = opts["eval_seeds"][i]
        batches = [
            matched_drafts(records, request, seed, step, recipe, weak)
            for step, (records, _) in enumerate(
                shadow.shared_batches(
                    train,
                    [],
                    derive_seed(seed, role, request["generation"]),
                    opts["steps"],
                )
            )
        ]
        for arm in ARMS if not i else reversed(ARMS):
            budget.phase("restoring", arm=arm, seed=seed)
            session.start(parent)
            key = parent
            cost = costs[arm]
            budget.phase("material", arm=arm, seed=seed)
            prepared = [
                materialize(
                    drafts,
                    teachers[arm],
                    role,
                    fleet,
                    budget,
                    session.proc,
                    allowance,
                    cost,
                    reorder=recipe.primary_first,
                    recipe=recipe,
                )
                for drafts in batches
            ]
            fingerprints[arm, seed] = shadow.trial_fingerprint(
                [examples for examples, _ in prepared], recipe
            )
            # Generate first, then reset the training RNG for identical optimizer starts.
            shadow.train_runtime_seed(seed)
            for step, (examples, target_tokens) in enumerate(prepared):
                budget.phase("training", arm=arm, seed=seed, step=step)
                child = digest(
                    [
                        "role",
                        role,
                        teachers[arm],
                        seed,
                        step,
                        key,
                        fingerprints[arm, seed],
                        recipe.actual_lr(),
                    ]
                )
                started = time.monotonic()
                metrics = budget.update(
                    session,
                    examples,
                    recipe.actual_lr(),
                    key=child,
                    parent=key,
                    metadata={
                        "loss_profile": reasoning.PROFILE,
                        "recipe": asdict(recipe),
                        "trial": request["generation"],
                        "role": role,
                        "arm": arm,
                        "teacher": teachers[arm],
                        "train_seed": seed,
                    },
                )
                cost["training_gpu_seconds"] += time.monotonic() - started
                _check_tokens(metrics, examples, target_tokens, allowance)
                cost["training_tokens"] += metrics["tokens"]
                cost["examples"] += metrics["examples"]
                shadow.retire_intermediate(folder, parent, key)
                key = child
                budget.check()
            shadow.export_adapter(folder, key, cfg)
            budget.phase("confirmation", arm=arm, seed=seed)
            rows = shadow.score(
                fleet,
                key,
                tasks,
                opts if recipe.learning_v3 else dict(opts, eval_seeds=[eval_seed]),
                budget,
            )
            scores[arm][seed] = rows
            result["trials"].append(
                {
                    "arm": arm,
                    "seed": seed,
                    **(
                        {"eval_seeds": opts["eval_seeds"]}
                        if recipe.learning_v3
                        else {"eval_seed": eval_seed}
                    ),
                    "stage": "B",
                    "score": mean(r["score"] for r in rows),
                    "cells": len(rows),
                    "input_fingerprint": fingerprints[arm, seed],
                }
            )
    if budget.journal:
        for name in ARMS:
            costs[name]["generation_gpu_seconds"] = budget.stage_seconds[
                name, "material"
            ]
            costs[name]["training_gpu_seconds"] = budget.stage_seconds[name, "training"]
    effect = {
        arm: summarize(
            costs[arm],
            before,
            mean(r["score"] for rows in scores[arm].values() for r in rows),
        )
        for arm in ARMS
    }
    comparison, accept = shadow.confirm(scores["incumbent"], scores["candidate"])
    reason = None
    if recipe.enhanced:
        flat = [[r for batch in scores[name].values() for r in batch] for name in ARMS]
        comparison["detailed_deltas"] = shadow.detailed_deltas(*flat)
        comparison["skill_deltas"] = shadow.skill_deltas(*flat)
        reason = shadow.admission_reason(comparison)
        if reason:
            result["reason"] = reason
        result["credit_gain"] = {arm: m["credit_gain"] for arm, m in effect.items()}
    if recipe.learning_v3:
        from .strategy_experiment import PairedTrial, compare_strategies, objectives

        trial = PairedTrial(tuple(seeds), tuple(opts["eval_seeds"]))
        joint = compare_strategies(scores["incumbent"], scores["candidate"], trial)
        comparison["joint_objectives"] = joint
        base = objectives(before_rows)["joint"]
        result["joint_gain"] = {arm: joint[arm]["joint"] - base for arm in ARMS}
        result.pop("reason", None)
        reason = None
        if not joint["pareto_gain"]:
            reason = "tradeoff_or_no_joint_gain"
        elif not joint["replicated"]:
            reason = "seed_disagreement"
        elif joint["changes"]["joint"] + min(0, joint["changes"]["other"]) <= 0:
            reason = "other_skills_regressed"
        elif joint["paired"]["lower"] <= 0:
            reason = "insufficient_evidence"
        if reason:
            result["reason"] = reason
        accept = result["joint_gain"]["candidate"] > 0
    changed = all(
        fingerprints["incumbent", seed] != fingerprints["candidate", seed]
        for seed in seeds
    )
    accept = (
        accept
        and not reason
        and changed
        and (recipe.learning_v3 or effect["candidate"]["credit_gain"] > 0)
        and costs["candidate"]["applied"] > 0
    )
    budget.check()
    result.update(
        comparison=comparison,
        teaching_effect=effect,
        changed_both_seeds=changed,
        status="adopted" if accept else "unchanged",
        winner_key=teachers["candidate" if accept else "incumbent"],
    )
    if reason and reason.startswith("insufficient_"):
        result["status"] = "insufficient"
