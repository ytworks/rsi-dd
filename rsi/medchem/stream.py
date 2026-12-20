"""MedChem training streams with reproducible prompts and reverified final answers."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict

from rsi.store.schemas import derive_seed

from . import syllabus as sy
from .common import SKILLS, VERSION, digest, dumps
from .curriculum import decode_plan, planner_prompt, revision_feedback
from .inference import Fleet
from .tasks import MedChemFamily, MedChemScorer, split_drawing, unique
from .train import Example

_FAMILY = MedChemFamily()
_SCORER = MedChemScorer()
_INVALID = (KeyError, ValueError, IndexError, TypeError, OverflowError, RecursionError)
# Eight measured anchors, one application and a complementary visual exercise.
_QUEUE_CAP = 16 - len(sy.FAMILIES) - 2
_PROTECTED = ("historical", "blind")


def _train_only(records):
    if len(records) < 16 or len({r["group"] for r in records}) != len(records):
        raise ValueError("need at least 16 distinct training sources")
    if any(r.get(k, "train") != "train" for r in records for k in ("split", "role")):
        raise ValueError("cannot use a held-out source for training")


def _order(records, seed):
    """Weighted random permutation without replacement. No measurement values."""
    rng = random.Random(seed)
    pools = defaultdict(list)
    for case in records:
        pools[case["endpoint"]].append(case)
    for pool in pools.values():
        rng.shuffle(pool)
    order = []
    while pools:
        (endpoint,) = rng.choices(
            list(pools), [math.sqrt(len(x)) for x in pools.values()]
        )
        order.append(pools[endpoint].pop())
        if not pools[endpoint]:
            del pools[endpoint]
    return order


def _make(case, slot, seed, gen, key, *, target=None, level=None, variant=None):
    return _FAMILY.make(
        case,
        slot.skill,
        seed,
        gen=gen,
        parent=key,
        extended=slot.extended,
        target_smiles=target,
        difficulty=1 + slot.form // 2 if level is None else level,
        variant=slot.form % 2 if variant is None else variant,
    )


def _reference(case, slot, seed, gen):
    task = _make(case, slot, seed, gen, "M0")
    if slot.topic == "reassembly" and task.verifier_spec["topic"] != slot.topic:
        # Not every drawing has an eligible split. Look within the same
        # training source, without consulting measurements or skipping a case.
        for item in case["compounds"]:
            if len(split_drawing(item["smiles"])) == 2:
                return _make(case, slot, seed, gen, "M0", target=item["smiles"])
    if slot.purpose == "transfer" and not sy.PREREQUISITES[task.verifier_spec["topic"]]:
        # For instance, an unavailable cross-check degrades to observation.
        # Keep the source, switch to a feasible application and log its real topic.
        family = ("analogue", "prediction", "ranking", "physchem")[seed % 4]
        fallback = sy.Slot(family, 3, "transfer", sy.FORMS[family][3])
        return _make(case, fallback, seed, gen, "M0")
    return task


def _verified(task, answer):
    """Return just a complete verified final answer, without a thought transcript."""
    if not _SCORER.score(task.verifier_spec, answer).passed:
        raise ValueError("unverified training example")
    clean = dumps(json.loads(answer, object_pairs_hook=unique))
    if "<|" in clean:
        raise ValueError("special token in target")
    return Example(task, clean)


def _hidden(task):
    family = task.verifier_spec["family"]
    return family == "prediction" or (family == "ranking" and task.est_difficulty >= 1)


def _complete(reply):
    # Fleet returns a nonempty answer only for finish_reason=stop. Other
    # providers can supply the finish reason explicitly.
    return (
        reply.get("finish_reason", "stop") == "stop"
        and not reply.get("truncated")
        and not reply.get("tool_calls")
    )


def _has_reasoning(reply):
    # The trainer checks raw token boundaries with the actual Inkling tokenizer.
    ids = reply.get("ids")
    return (
        all(
            isinstance(reply.get(k), str) and reply[k].strip() and "<|" not in reply[k]
            for k in ("answer", "reasoning")
        )
        and isinstance(ids, list)
        and bool(ids)
        and all(type(t) is int and t >= 0 for t in ids)
    )


def _with_turn(recipe, task, reply, seed):
    # The recipe is covered by the queue ID. Keep the exact final string
    # separately from the canonical JSON and never attach it to a planner.
    turn = {
        "version": 1,
        "task_hash": task.digest(),
        "seed": seed,
        "finish_reason": "stop",
        "answer": reply["answer"],
        "reasoning": reply["reasoning"],
        "ids": reply["ids"],
        "tokens": reply["tokens"],
    }
    return dict(recipe, turn=turn)


def _identity(task, origin):
    # Dedupe cosmetic whitespace, drawing style, answer order and generation ID.
    spec = task.verifier_spec
    return digest(
        [
            task.group_id,
            spec["topic"],
            sorted(spec["draw"]),
            origin == "proposal",
            spec["expected"],
        ]
    )


_FIELDS = (
    "split",
    "version",
    "source_id",
    "task_id",
    "teacher_key",
    "generation",
    "origin",
    "family",
    "topic",
    "recipe",
    "answer",
    "answer_hash",
    "semantic_id",
    "first_credit",
    "attempts",
    "tokens",
    "effort",
)


def _record(task, recipe, origin, answer, first, attempts, tokens, effort):
    spec = task.verifier_spec
    row = {
        "split": "train",
        "version": VERSION,
        "source_id": task.group_id,
        "task_id": task.task_id,
        "teacher_key": task.proposer_ckpt,
        "generation": task.gen,
        "origin": origin,
        "family": spec["family"],
        "topic": spec["topic"],
        "recipe": recipe,
        "answer": answer,
        "answer_hash": digest(answer),
        "semantic_id": _identity(task, origin),
        "first_credit": first.credit,
        "attempts": attempts,
        "tokens": tokens,
        "effort": effort,
    }
    return dict(row, id=digest(row))


def _restore(case, row, *, effort="low"):
    """Rebuild each prompt, image and verifier from the local training source.

    Queued items never supply a verifier, free-form prompt or image. Even a
    recomputed record hash cannot make an incorrect answer a training label.
    """
    recipe = row["recipe"]
    slot = sy.Slot(**recipe["slot"])
    if slot.family not in sy.FORMS or slot.topic != sy.FORMS[slot.family][slot.form]:
        raise ValueError("invalid curriculum slot")
    seed, gen, parent = recipe["seed"], row["generation"], row["teacher_key"]
    options = {}
    proposal = None
    if "plan" in recipe:
        draft = _make(case, slot, seed, gen, parent, level=recipe["level"], variant=0)
        plan, target, level, variant = decode_plan(draft, {"answer": recipe["plan"]})
        options = {"level": level, "target": target, "variant": variant}
        if recipe["level"] not in (0, 1, 2) or not 0 <= recipe["score"] <= 1:
            raise ValueError("invalid planner context")
        proposal = Example(
            planner_prompt(draft, slot, recipe["score"], recipe["level"]), dumps(plan)
        )
    elif recipe.get("mode") in {"frontier", "weak", "transfer", "review", "explore"}:
        if type(recipe.get("level")) is not int or recipe["level"] not in (0, 1, 2):
            raise ValueError("invalid practice level")
        options["level"] = recipe["level"]
    task = _make(case, slot, seed, gen, parent, **options)
    if (
        task.task_id != row["task_id"]
        or task.verifier_spec["topic"] != row["topic"]
        or _identity(task, row["origin"]) != row["semantic_id"]
    ):
        raise ValueError("training source mismatch")
    example = _verified(task, row["answer"])
    if "blind" in recipe:
        from .blind import restore

        return restore(task, row, example, effort)
    if row["origin"] == "reference":
        raise ValueError("only verified blind pairs can queue a measurement")
    if row["origin"] == "proposal":
        if proposal is None or row["first_credit"] == 1:
            raise ValueError("unverified proposal")
        return proposal
    turn = recipe.get("turn")
    if (
        row["origin"] == "self"
        and row["effort"] == effort == "low"
        and not _hidden(task)
        and isinstance(turn, dict)
        and type(turn.get("version")) is int
        and turn["version"] == 1
        and turn.get("finish_reason") == "stop"
        and _complete(turn)
        and turn.get("task_hash") == task.digest()
        and type(row["attempts"]) is int
        and row["attempts"] > 0
        and turn.get("seed")
        == derive_seed(
            seed,
            "historical" if recipe.get("role") == "historical" else "draw",
            row["attempts"] - 1,
        )
        and _has_reasoning(turn)
    ):
        try:
            raw = _verified(task, turn["answer"])
        except _INVALID:
            return example
        if raw.answer == example.answer:
            return Example(
                task,
                turn["answer"],
                reasoning=turn["reasoning"],
                sampled_ids=turn["ids"],
            )
    return example


def _category(row):
    if row["origin"] != "self":
        return row["origin"]
    if row["recipe"].get("role") == "historical":
        return "historical"
    if "blind" in row["recipe"]:
        return "blind"
    return "self"


def _prioritize(candidates, adaptive, admitted, topics):
    """Re-rank after each admission, never after a failed validation."""
    if not adaptive:
        yield from sorted(candidates, key=lambda pair: pair[0], reverse=True)
        return

    def priority(pair):
        (turn, value, generation), row = pair
        kind = _category(row)
        # Spend the first two opportunities on a verified past teacher and
        # an independent forecast before repair, planning or ordinary draws.
        # Re-rank only after successful admission, never on a stale/bad row.
        return (
            kind in _PROTECTED and not admitted[kind],
            kind in ("revision", "proposal") and not admitted[kind],
            turn,
            -families[row["family"]],
            -topics[row["topic"]],
            value,
            generation,
        )

    pending = candidates
    while pending:
        families = Counter()
        for topic, count in topics.items():
            families[sy.FAMILY[topic]] += count
        pending.sort(key=priority, reverse=True)
        # Stable arrival order for identical scores.
        before = sum(admitted.values())
        for i, item in enumerate(pending, 1):
            yield item
            if sum(admitted.values()) != before:
                pending = pending[i:]
                break
        else:
            return


class TrainStream:
    """Immutable source index. Nothing advances until the caller commits the cursor."""

    def __init__(self, cfg, records):
        _train_only(records)
        self.cfg = cfg
        self.by_id = {r["group"]: r for r in records}
        self.order = _order(records, derive_seed(cfg["seed"], "reference-order"))

    def reserve_batch(
        self, gen, step, cursor, ready, strategy, *, weak=None, history=(), exclude=()
    ):
        first = not cursor and gen == 1
        block = cursor.get("block", 0) if cursor.get("gen") == gen else 0
        offset = cursor.get("offset", 0)
        counts = Counter(cursor.get("counts", {}) if block else {})
        appearances = Counter(cursor.get("panels", {}))
        deferred = list(cursor.get("deferred", ()))
        recent = list(cursor.get("recent", ()))
        consumed = set(recent)
        excluded = set(exclude)
        seed = derive_seed(self.cfg["seed"], "batch", gen, step, block)
        weak = weak or dict.fromkeys(SKILLS, 0.5)
        best = dict(cursor.get("steer_best", {}))
        for family, value in weak.get("families", {}).items():
            if family in sy.FAMILIES and weak.get("support", {}).get(family, 4) > 0:
                best[family] = max(best.get(family, value), value)
        estimates = sy.signals(weak, history, best=best)
        live_mix = hasattr(strategy, "thought_slots")
        turn_cap = min(_QUEUE_CAP, getattr(strategy, "thought_slots", 2))
        used, selected, rejected, retired, errors = [], [], [], [], []
        sources, origins = set(), Counter()
        turns = 0

        def blocked(ex):
            return ex.task.task_id in excluded or ex.key() in excluded

        def rank(row):
            topic = row["topic"]
            p = row["first_credit"]
            value = 4 * p * (1 - p) if strategy.select == "frontier" else 0.0
            if strategy.schedule == "adaptive":
                value += estimates[topic]["priority"]
                value += sy.PRIMARY[row["family"]] == strategy.focus
            has_turn = (
                row["origin"] == "self"
                and row["effort"] == self.cfg.get("effort") == "low"
                and "turn" in row["recipe"]
            )
            # A teacher can prefer supported explanations but has no authority
            # to mark an incorrect answer correct or veto a student discovery.
            review = row["recipe"].get("review", {})
            advice = review.get("supported") if isinstance(review, dict) else None
            value += 0.15 * (int(advice is True) - int(advice is False))
            if (
                row["recipe"].get("role") in {"general", "specialist", "teaching"}
                and p < 1
            ):
                value += 0.5
            return has_turn, value, row["generation"]

        candidates, measured = [], []
        for row in () if first else ready:
            try:
                if (
                    row["split"] != "train"
                    or row["version"] != VERSION
                    or row["source_id"] not in self.by_id
                    or row["origin"]
                    not in ("self", "revision", "proposal", "reference")
                    or not isinstance(row["recipe"], dict)
                    or row["semantic_id"] in consumed
                    or row["id"] != digest({k: row[k] for k in _FIELDS})
                    or row["answer_hash"] != digest(row["answer"])
                    or not 0 <= row["first_credit"] <= 1
                    or type(row["generation"]) is not int
                    or row["generation"] > gen
                    or type(row["tokens"]) is not int
                    or sy.FAMILY[row["topic"]] != row["family"]
                ):
                    raise ValueError("invalid queued item")
                if row["origin"] == "reference":
                    if row["topic"] != "estimation" or "blind" not in row["recipe"]:
                        raise ValueError("unverified queued reference")
                    measured.append(row)
                else:
                    candidates.append((rank(row), row))
            except _INVALID:
                if isinstance(row, dict) and isinstance(row.get("id"), str):
                    rejected.append(row["id"])

        slots_left = {
            "self": min(_QUEUE_CAP, getattr(strategy, "self_slots", 4)),
            "revision": min(3, getattr(strategy, "repair_slots", 2)),
            "review": min(2, round(strategy.retention * 16)),
        }
        if live_mix:
            slots_left["proposal"] = int(slots_left["self"] > 0)
        disabled = {k for k, quota in slots_left.items() if not quota}
        admitted, trained = Counter(), Counter()
        historical_blind = 0
        for priority, row in _prioritize(candidates, live_mix, admitted, trained):
            group, origin = row["source_id"], row["origin"]
            kind = _category(row)
            bucket = "self" if origin == "proposal" and not live_mix else origin
            if kind == "historical":
                # A strategy can turn off the ordinary self-answer channel
                # without losing skill-specific retention examples.
                bucket = "review"
            protected = live_mix and kind in _PROTECTED
            reserved = protected and not admitted[kind]
            if bucket in disabled and not reserved:
                if protected:
                    # A trial with no ordinary draws still gets one forecast
                    # per update. Leave further valid pairs for the next batch.
                    continue
                # A disabled category must not fill a replica's bounded inbox.
                retired.append(row["id"])
                continue
            if (
                len(selected) >= _QUEUE_CAP
                or group in sources
                or row["semantic_id"] in consumed
            ):
                continue
            if priority[0] and turns >= turn_cap:
                # Leave the entire verified turn in the queue for a later batch.
                continue
            if origin == "proposal" and origins["proposal"]:
                continue
            signal = estimates[row["topic"]]
            if not slots_left[bucket] and not reserved:
                if origin != "self" or (
                    signal["change"] >= 0 and not signal["deficit"]
                ):
                    continue
                bucket = "review"
                if not slots_left[bucket]:
                    continue
            try:
                ex = _restore(self.by_id[group], row, effort=self.cfg.get("effort"))
                if blocked(ex):
                    raise ValueError("excluded example")
            except _INVALID:
                rejected.append(row["id"])
                continue
            # Reservations count against the normal self/review budgets
            # when available, never as additional sources or reasoning turns.
            slots_left[bucket] = max(0, slots_left[bucket] - 1)
            turns += int(ex.reasoning is not None)
            sources.add(group)
            used.append(row["id"])
            selected.append(ex)
            origins["review" if bucket == "review" else origin] += 1
            admitted[kind] += 1
            historical_blind += int(kind == "historical" and "blind" in row["recipe"])
            if origin != "proposal":
                trained[row["topic"]] += 1
            consumed.add(row["semantic_id"])
            recent.append(row["semantic_id"])

        # A double miss can contribute the actual measurement to the rotating
        # estimation anchor. It is not a solved example or extra reasoning.
        # Keep a small, recent backlog so these never clog the bounded inbox.
        disabled_count = len(retired)
        retired.extend(row["id"] for row in measured[:-8])
        blind_reference = False
        form = sy.anchor_form(gen, block)
        if sy.FORMS["prediction"][form] == "estimation":
            for row in measured[-8:]:
                group = row["source_id"]
                if group in sources or row["semantic_id"] in consumed:
                    continue
                try:
                    ex = _restore(self.by_id[group], row, effort=self.cfg.get("effort"))
                    if blocked(ex):
                        raise ValueError("excluded measured example")
                    if ex.task.est_difficulty != 1 + form // 2:
                        continue
                except _INVALID:
                    rejected.append(row["id"])
                    continue
                selected.append(ex)
                used.append(row["id"])
                sources.add(group)
                recent.append(row["semantic_id"])
                origins["reference"] += 1
                blind_reference = True
                break

        # A self-generated example may occupy a source near the reference
        # cursor. Defer it rather than silently removing it from the rotation.
        def take():
            nonlocal offset
            for index, pos in enumerate(deferred):
                case = self.order[pos % len(self.order)]
                if case["group"] not in sources:
                    deferred.pop(index)
                    break
            else:
                for _ in range(len(self.order)):
                    case = self.order[offset % len(self.order)]
                    offset += 1
                    if case["group"] not in sources:
                        break
                    deferred.append(offset - 1)
                else:
                    raise ValueError("no usable distinct training sources remain")
            sources.add(case["group"])
            return case

        cases = [take() for _ in range(16 - len(selected))]
        random.Random(seed).shuffle(cases)
        slots = sy.schedule(
            16,
            gen,
            strategy,
            estimates,
            seed,
            panels=any(c.get("panel") for c in cases),
            block_offset=block,
            prior_counts=counts + trained,
        )
        if first:
            # Start from two train labels per family, including the eight anchors.
            for i, family in enumerate(sy.FAMILIES):
                slots[8 + i] = sy.Slot(family, 1, "practice", sy.FORMS[family][1])
        else:
            slots = sy.reference_slots(
                slots, len(cases) + blind_reference, estimates, trained
            )
        reference_slots = Counter(slot.purpose for slot in slots)
        if blind_reference:
            matched = next(
                s for s in slots if s.purpose == "anchor" and s.topic == "estimation"
            )
            slots.remove(matched)
        cases = sy.assign(cases, slots, gen, appearances=appearances)
        applications = []
        for i, (case, slot) in enumerate(zip(cases, slots, strict=True)):
            while True:
                try:
                    task = _reference(
                        case, slot, derive_seed(seed, i, case["group"]), gen
                    )
                    ex = _verified(task, dumps(task.verifier_spec["expected"]))
                    if blocked(ex):
                        raise ValueError("excluded example")
                except _INVALID as exc:
                    errors.append({"source": case["group"], "reason": str(exc)[:128]})
                    case = take()
                    continue
                break
            if case.get("panel"):
                appearances[case["group"]] += 1
            origins["reference"] += 1
            if slot.purpose == "transfer":
                applications.append(task.verifier_spec["topic"])
            selected.append(ex)
        random.Random(derive_seed(seed, "mix")).shuffle(selected)
        topics = Counter(
            ex.task.verifier_spec["topic"]
            for ex in selected
            if ex.task.kind == "medchem"
        )
        counts.update(topics)
        last = {
            "origins": dict(origins),
            "reference_slots": dict(reference_slots),
            "transfer_topics": applications,
            "historical_reviews": admitted["historical"],
            "blind_examples": admitted["blind"] + historical_blind,
            "historical_blind": historical_blind,
            "blind_references": int(blind_reference),
            "reasoning_examples": turns,
            "m0_reasoning_examples": sum(
                ex.reasoning is not None and ex.task.proposer_ckpt == "M0"
                for ex in selected
            ),
            "rejected_ids": rejected,
            "retired_ids": retired,
            "retired_disabled": disabled_count,
            "retired_reference_overflow": len(retired) - disabled_count,
            "errors": errors,
            "trained_topics": dict(topics),
            "seed": seed,
        }
        new_cursor = {
            "gen": gen,
            "block": block + 1,
            "offset": offset,
            "counts": dict(counts),
            "steer_best": best,
            "panels": dict(appearances),
            "recent": recent[-256:],
            "deferred": deferred,
            "last": last,
        }
        return selected, new_cursor, used


def rollout(
    cfg,
    records,
    fleet,
    key,
    gen,
    sequence,
    strategy,
    publish,
    check,
    *,
    weak=None,
    history=(),
    on_progress=None,
):
    """Run 16 independent proposal/solve/repair chains on one pinned model.

    The first verified response of each chain is published before any wait for
    its peers. A withheld experimental value is not a target for repeated guesses.
    """
    _train_only(records)
    weak = weak or dict.fromkeys(SKILLS, 0.5)
    seed = derive_seed(cfg["seed"], "rollout", gen, sequence)
    cases = sy.window(
        records, 16, sequence * 16, derive_seed(cfg["seed"], "rollout-order"), gen
    )
    slots = sy.schedule(
        16,
        gen,
        strategy,
        sy.signals(weak, history),
        seed,
        panels=any(c.get("panel") for c in cases),
        block_offset=sequence,
    )
    appearances = {r["group"]: sequence * 16 // len(records) for r in cases}
    cases = sy.assign(cases, slots, gen, appearances=appearances)
    stats = {
        "tasks": 16,
        "started": 0,
        "completed": 0,
        "first_correct": 0,
        "first_truncated": 0,
        "verified_count": 0,
        "recovered": 0,
        "revisions": 0,
        "corrected": 0,
        "published": 0,
        "reasoning_published": 0,
        "calls": 0,
        "tokens": 0,
        "requests": 0,
        "planning": {"requests": 0, "calls": 0, "tokens": 0},
        "proposals": 0,
        "proposal_frontier": 0,
        "stage": sy.phase(gen),
        "by_topic": {},
        "reference_labels": 0,
        "student": 0.0,
        "teacher": 0.0,
        "retries": 0,
    }
    exposure = defaultdict(list)

    def count(reply, destination):
        destination["requests"] += 1
        destination["tokens"] += reply["tokens"]
        destination["calls"] += reply.get("calls", 1)

    def solve(i, case, slot):
        sub = derive_seed(seed, i)
        recipe = {"slot": asdict(slot), "seed": sub}
        options = {}
        if slot.purpose == "planner":
            level, score = strategy.difficulty, weak[slot.skill]
            draft = _make(case, slot, sub, gen, key, level=level, variant=0)
            prompt = planner_prompt(draft, slot, score, level)
            reply = yield prompt, sub, ""
            count(reply, stats["planning"])
            try:
                plan, target, difficulty, variant = decode_plan(draft, reply)
                options = {"target": target, "level": difficulty, "variant": variant}
                recipe.update(plan=dumps(plan), score=score, level=level)
                stats["proposals"] += 1
            except _INVALID:
                pass  # The scheduled topic can still be learnt from train labels.
        task = _make(case, slot, sub, gen, key, **options)
        spec = task.verifier_spec
        stats["started"] += 1
        hidden = _hidden(task)
        draws = 1 if hidden else cfg["student_samples"] + strategy.teacher
        revisions = 0 if hidden else cfg["teacher_revisions"]
        attempts, tokens = 0, 0
        previous = first = best = best_answer = None
        for revision, n in ((False, draws), (True, revisions)):
            if best and best.passed:
                break
            for j in range(n):
                extra, query, effort = "", task, cfg["effort"]
                if revision:
                    stats["revisions"] += 1
                    extra = revision_feedback(best_answer, best)
                    if (sy.phase(gen), j) in {("foundation", 0), ("integration", 1)}:
                        extra += "\nMethod reminder: " + sy.REMINDERS[spec["topic"]]
                elif attempts:
                    stats["retries"] += 1
                    if previous.get("truncated"):
                        query = task.model_copy(update={"kind": "medchem_retry"})
                        effort = cfg["retry_effort"]
                draw_seed = derive_seed(sub, "revision" if revision else "draw", j)
                reply = yield query, draw_seed, extra
                count(reply, stats)
                tokens += reply["tokens"]
                attempts += 1
                answer = reply["answer"] if _complete(reply) else ""
                verdict = _SCORER.score(spec, answer)
                if first is None:
                    first = verdict
                    stats["first_correct"] += int(first.passed)
                    stats["first_truncated"] += int(bool(reply.get("truncated")))
                    stats["student"] += first.credit / 16
                if best is None or verdict.credit > best.credit:
                    best, best_answer = verdict, answer
                if verdict.passed:
                    # A matching value still comes from the experimental record.
                    clean = _verified(
                        task, dumps(spec["expected"]) if hidden else answer
                    )
                    origin = "revision" if revision else "self"
                    solution = recipe
                    if (
                        not hidden
                        and not revision
                        and not extra
                        and query is task
                        and effort == "low"
                        and _has_reasoning(reply)
                    ):
                        solution = _with_turn(recipe, task, reply, draw_seed)
                        stats["reasoning_published"] += 1
                    publish(
                        _record(
                            task,
                            solution,
                            origin,
                            clean.answer,
                            first,
                            attempts,
                            tokens,
                            effort,
                        )
                    )
                    stats["verified_count"] += 1
                    stats["published"] += 1
                    stats["corrected"] += int(revision)
                    if not first.passed:
                        stats["recovered"] += 1
                        if "plan" in recipe:
                            publish(
                                _record(
                                    task,
                                    recipe,
                                    "proposal",
                                    clean.answer,
                                    first,
                                    attempts,
                                    tokens,
                                    cfg["plan_effort"],
                                )
                            )
                            stats["proposal_frontier"] += 1
                            stats["published"] += 1
                    break
                if (
                    previous is not None
                    and not revision
                    and (previous["answer"] == answer or previous.get("truncated"))
                ):
                    break
                previous = reply
        stats["completed"] += 1
        stats["teacher"] += best.credit / 16
        exposure[spec["topic"]].append(
            (
                first.component_scores[spec["skills"][0]],
                best.passed and not first.passed,
                tokens,
            )
        )

    chains = [
        solve(i, case, slot)
        for i, (case, slot) in enumerate(zip(cases, slots, strict=True))
    ]
    initial = [next(chain) for chain in chains]

    def advance(i, query, reply):
        check()
        try:
            next_query = chains[i].send(reply)
        except StopIteration:
            next_query = None
        if on_progress:
            on_progress(dict(stats, planning=stats["planning"].copy()))
        return next_query

    if isinstance(fleet, Fleet):
        fleet.ask(key, initial, check, fresh=True, follow_up=advance)
    else:
        # Preserve the simple synchronous provider API used by offline experiments.
        for i, query in enumerate(initial):
            while query is not None:
                (reply,) = fleet.ask(key, [query], check)
                query = advance(i, query, reply)
    stats["by_topic"] = {
        topic: {
            "n": len(rows),
            "first_primary": sum(r[0] for r in rows) / len(rows),
            "recovered": sum(r[1] for r in rows),
            "tokens": sum(r[2] for r in rows),
        }
        for topic, rows in exposure.items()
    }
    stats["first_pass"] = stats["first_correct"] / 16
    stats["verified"] = stats["verified_count"] / 16
    stats["unresolved"] = 16 - stats["verified_count"]
    return stats
