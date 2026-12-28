"""MedChem training streams with reproducible prompts and reverified final answers."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, replace

from rsi.store.schemas import derive_seed

from . import balanced_stream as balance
from . import (
    curriculum_controller,
    experience_selection,
    exposure_history,
    native_meta,
    practice,
    structured_evidence,
    trace_candidates,
)
from . import syllabus as sy
from .common import SKILLS, VERSION, digest, dumps
from .curriculum import decode_plan, planner_prompt
from .inference import Fleet
from .partial_evidence import STEP_VERIFIER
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
    if any(
        "max_public_similarity" in r
        or any(r.get(k, "train") != "train" for k in ("split", "role"))
        for r in records
    ):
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


def _make(
    case,
    slot,
    seed,
    gen,
    key,
    *,
    target=None,
    level=None,
    variant=None,
    short_series=False,
    native=False,
):
    short = short_series and slot.family in ("prediction", "ranking")
    if short:
        case = practice.short_case(case, seed, target, force=native)
    task = _FAMILY.make(
        case,
        slot.skill,
        seed,
        gen=gen,
        parent=key,
        extended=slot.extended,
        target_smiles=target,
        native_training=native,
        difficulty=1 + slot.form // 2 if level is None else level,
        variant=slot.form % 2 if variant is None else variant,
    )
    return task


def _reference(case, slot, seed, gen, *, short_series=False, native=False):
    task = _make(case, slot, seed, gen, "M0", short_series=short_series, native=native)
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
        return _make(
            case, fallback, seed, gen, "M0", short_series=short_series, native=native
        )
    return task


def _v3_reference(
    case, slot, seed, gen, ledger, estimates, strategy, *, start_pair=False
):
    """Only derive auxiliary labels from a freshly reconstructed train item."""
    short = False
    if strategy.balanced_mix and slot.family in ("prediction", "ranking"):
        hard = slot.form // 2
        short = (
            strategy.short_series
            and ledger.views[f"{slot.topic}/{hard}/1"]
            < ledger.views[f"{slot.topic}/{hard}/0"]
        )
        if short:
            case = practice.short_case(case, seed, None, force=True)
    task = _reference(
        case,
        slot,
        seed,
        gen,
        short_series=strategy.short_series and not strategy.balanced_mix,
        native=getattr(strategy, "native_learning", False),
    )
    spec = task.verifier_spec
    if spec["family"] == "structure" and strategy.structure_graph:
        from .structure_curriculum import project
    elif spec["family"] in ("ranking", "prediction") and strategy.forecast_steps:
        from .forecast_curriculum import project
    else:
        return task, None
    if start_pair and spec["topic"] == "estimation" and "smiles" in spec["expected"]:
        return balance.paired_view(task, "full"), {
            "source": case["group"],
            "seed": seed,
            "gen": gen,
            "short": short,
            "next": "prediction",
        }
    stage = ledger.stage(spec["topic"], estimates)
    if stage is not None:
        if stage == 4 and spec["family"] == "structure" and seed % 4:
            # Otherwise the rare stereo exercise can collapse to empty
            # labels. Keep some unmarked drawings as true negatives.
            for compound in case["compounds"]:
                s = compound["smiles"]
                if not any(mark in s for mark in ("@", "/", "\\", "[")):
                    continue
                candidate = _make(case, slot, seed, gen, "M0", target=s)
                if candidate.verifier_spec["topic"] == spec["topic"]:
                    task = candidate
                    break
        try:
            return project(task, stage, practice.CAUSAL), None
        except (RuntimeError, ValueError):
            # A renderer incapable of resolving a training site can still
            # supply the original, fully verified SMILES problem.
            if spec["family"] != "structure":
                raise
    return task, None


def _verified(task, answer):
    """Return just a complete verified final answer, without a thought transcript."""
    if task.verifier_spec.get("stage_aux"):
        passed = practice.verify_staged(task, answer)
    elif task.verifier_spec.get("graph_aux"):
        passed = practice.verify_structure(task, answer)
    elif task.verifier_spec.get("numeric_aux"):
        passed = practice.verify_numeric(task, answer)
    else:
        passed = _SCORER.score(task.verifier_spec, answer).passed
    if not passed:
        raise ValueError("unverified training example")
    clean = dumps(json.loads(answer, object_pairs_hook=unique))
    if "<|" in clean:
        raise ValueError("special token in target")
    return Example(task, answer)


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


def _identity(task, origin, recipe=None, *, legacy=False):
    # Dedupe cosmetic whitespace, drawing style, answer order and generation ID.
    spec = task.verifier_spec
    base = digest(
        [
            task.group_id,
            spec["topic"],
            sorted(spec["draw"]),
            origin == "proposal",
            spec["expected"],
        ]
    )
    if not legacy and _hidden(task):
        base = digest([practice.forecast_id(task), origin == "proposal"])
    if recipe and "revision_context" in recipe:
        return digest([base, "correction"])
    if recipe and "projection" in recipe:
        if recipe["projection"] == "visible_steps":
            return digest([base, "visible_steps", recipe["step_keys"]])
        return digest([base, recipe["projection"]])
    return base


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
        "semantic_id": _identity(task, origin, recipe),
        "first_credit": first.credit,
        "attempts": attempts,
        "tokens": tokens,
        "effort": effort,
    }
    return dict(row, id=digest(row))


def _keep_context(strategy, recipe):
    # A frozen queue can be replayed by both trial arms. Apply each policy
    # only after validating the original turn, without ever retokenizing it.
    if not getattr(strategy, "learning_v2", False):
        return True
    if "revision_context" in recipe:
        return strategy.retain_revision_context
    if "trace_policy" in recipe and isinstance(recipe.get("turn"), dict):
        if recipe["turn"].get("source") == "student":
            return strategy.retain_student_turns
        return strategy.retain_teacher_turns
    return True


class _Duplicate(ValueError):
    """A reconstructed legacy or current queue key is already in the cursor."""


def _restore(
    case,
    row,
    *,
    effort="low",
    strategy=None,
    forecast=None,
    consumed=(),
    cfg=None,
    proc=None,
):
    """Rebuild each prompt, image and verifier from the local training source.

    Queued items never supply a verifier, free-form prompt or image. Even a
    recomputed record hash cannot make an incorrect answer a training label.
    """
    recipe = row["recipe"]
    native = recipe.get("native_learning", False)
    if (
        "revision_context" in recipe
        or (
            strategy is not None
            and native != getattr(strategy, "native_learning", False)
        )
        or native
        and (
            {
                "turn",
                "trace_policy",
                "review",
                "projection",
                "evidence_format",
                "partial_evidence",
                "privileged",
                "feedback",
            }
            & recipe.keys()
            or "native" not in recipe
        )
    ):
        raise ValueError("retired or incompatible trajectory")
    if (
        "max_public_similarity" in case
        or any(case.get(k, "train") != "train" for k in ("split", "role"))
        or row["split"] != "train"
        or case["group"] != row["source_id"]
        or type(recipe.get("short_series", False)) is not bool
        or (
            {"forecast_result", "projection", "trace_policy"} & recipe.keys()
            and "blind" not in recipe
        )
        or (
            "revision_context" in recipe
            and (row["origin"] != "revision" or "blind" in recipe)
        )
    ):
        raise ValueError("invalid training source or recipe")
    slot = sy.Slot(**recipe["slot"])
    if slot.family not in sy.FORMS or slot.topic != sy.FORMS[slot.family][slot.form]:
        raise ValueError("invalid curriculum slot")
    seed, gen, parent = recipe["seed"], row["generation"], row["teacher_key"]
    options = {}
    proposal = None
    if "plan" in recipe:
        draft = _make(
            case,
            slot,
            seed,
            gen,
            parent,
            level=recipe["level"],
            variant=0,
            native=native,
        )
        if recipe.get("panel_plan"):
            from .teacher import planning_panel

            draft = planning_panel(draft, case)
        json.loads(recipe["plan"], object_pairs_hook=unique)
        _, target, level, variant = decode_plan(draft, {"answer": recipe["plan"]})
        options = {"level": level, "target": target, "variant": variant}
        if recipe["level"] not in (0, 1, 2) or not 0 <= recipe["score"] <= 1:
            raise ValueError("invalid planner context")
        proposal = Example(
            planner_prompt(draft, slot, recipe["score"], recipe["level"]),
            recipe["plan"],
        )
    elif recipe.get("mode") in {"frontier", "weak", "transfer", "review", "explore"}:
        if type(recipe.get("level")) is not int or recipe["level"] not in (0, 1, 2):
            raise ValueError("invalid practice level")
        options["level"] = recipe["level"]
    task = _make(
        case,
        slot,
        seed,
        gen,
        parent,
        short_series=recipe.get("short_series", False),
        native=native,
        **options,
    )
    if not native and "evidence_format" in recipe:
        task = structured_evidence.request(task, recipe)
    identities = {_identity(task, row["origin"], recipe)}
    if not getattr(strategy, "learning_v3", False) and _hidden(task):
        # Pre-v3 cursors and live queues can contain either version of a
        # forecast key. Check both on the original, unprojected task.
        identities.add(_identity(task, row["origin"], recipe, legacy=True))
    if (
        task.task_id != row["task_id"]
        or task.verifier_spec["topic"] != row["topic"]
        or row["semantic_id"] not in identities
    ):
        raise ValueError("training source mismatch")
    if not identities.isdisjoint(consumed):
        raise _Duplicate("already consumed forecast")
    example = _verified(task, row["answer"])
    if native:
        from .blind import restore_native, trial_valid
        from .outcome_learning import admit_answer

        restored = restore_native(
            task, row, example, cfg or {"effort": effort or row["effort"]}
        )
        if proc is not None:
            restored = admit_answer(proc, restored)
        if row["origin"] == "proposal":
            from .common import config
            from .native_io import policy_hash

            trial = recipe.get("plan_trial")
            if (
                proposal is None
                or not isinstance(trial, dict)
                or not trial_valid(proposal.task, trial)
                or trial["answer"] != proposal.answer
                or trial["checkpoint"] != recipe["planner"]
                or trial["seed"] != seed
                or trial["inference_config_hash"]
                != policy_hash(cfg or config(), "medchem_plan")
            ):
                raise ValueError("missing verified planning experience")
            proposal = replace(
                proposal,
                task=proposal.task.model_copy(
                    update={"proposer_ckpt": recipe["planner"]}
                ),
                native={
                    "trials": [trial],
                    "teacher": None,
                    "answer_source": trial["response_hash"],
                    "solver": restored.native,
                },
            )
            return admit_answer(proc, proposal) if proc is not None else proposal
        if "plan_trial" in recipe:
            restored = replace(
                restored, native=dict(restored.native, plan_trial=recipe["plan_trial"])
            )
        return restored
    if "blind" in recipe:
        from .blind import restore

        restored = restore(
            task,
            row,
            example,
            effort,
            components_enabled=strategy.component_recovery
            if getattr(strategy, "learning_v2", False)
            else None,
            forecast=forecast,
        )
        if row["origin"] == "proposal":
            if proposal is None:
                raise ValueError("missing verified forecast proposal")
            return proposal
        if restored.reasoning and not _keep_context(strategy, recipe):
            return replace(restored, reasoning=None, sampled_ids=None)
        return restored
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


def _category(row, role=None):
    if row["origin"] != "self":
        return row["origin"]
    if (role or row["recipe"].get("role")) == "historical":
        return "historical"
    if "blind" in row["recipe"]:
        return "blind"
    return "self"


def _prioritize(candidates, live_mix, admitted, topics, ledger, targets):
    """Re-rank after each admission, never after a failed validation."""
    if not live_mix:
        yield from sorted(candidates, key=lambda pair: pair[0], reverse=True)
        return

    def priority(pair):
        (turn, value, generation, cost), row = pair
        kind = _category(row)
        need = ()
        if targets is not None:
            b = balance.bucket(row["topic"])
            need = (
                ledger.occupied[b] < targets[b],
                -ledger.occupied[b] / targets[b],
            )
        # Spend the first two opportunities on a verified past teacher and
        # an independent forecast before repair, planning or ordinary draws.
        # Re-rank only after successful admission, never on a stale/bad row.
        return (
            kind in _PROTECTED and not admitted[kind],
            kind in ("revision", "proposal") and not admitted[kind],
            *need,
            turn,
            -families[row["family"]],
            -topics[row["topic"]],
            value,
            generation,
            cost,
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

    def __init__(self, cfg, records, *, proc=None):
        _train_only(records)
        self.cfg = cfg
        self.proc = proc
        self.current_key = None
        self.by_id = {r["group"]: r for r in records}
        self.frequencies = Counter(r["endpoint"] for r in records)
        self.order = _order(records, derive_seed(cfg["seed"], "reference-order"))
        self._epoch = None
        self._permutation = None

    def _source(self, offset, reshuffle_from):
        epoch, index = divmod(offset, len(self.order))
        if reshuffle_from is None or epoch < reshuffle_from:
            return self.order[index]
        if epoch != self._epoch:
            seed = derive_seed(self.cfg["seed"], "reference-order", epoch)
            self._permutation = _order(list(self.by_id.values()), seed)
            self._epoch = epoch
        return self._permutation[index]

    def reserve_batch(
        self,
        gen,
        step,
        cursor,
        ready,
        strategy,
        *,
        weak=None,
        history=(),
        exclude=(),
        waiting=None,
    ):
        first = not cursor and gen == 1
        native = getattr(strategy, "native_learning", False)
        persistent = native_meta.screened_history(cursor.get("native_exposure", {}))
        foundations = Counter(persistent.get("foundations", {}))
        v3 = getattr(strategy, "learning_v3", False)
        ledger = balance.ExposureLedger(cursor.get("exposure", {})) if v3 else None
        balanced = v3 and strategy.balanced_mix
        block = cursor.get("block", 0) if cursor.get("gen") == gen else 0
        offset = cursor.get("offset", 0)
        reshuffle_from = cursor.get("reshuffle_from")
        if reshuffle_from is None and getattr(strategy, "reshuffle_train", False):
            # Finish the original permutation, including any deferred positions.
            reshuffle_from = max(1, (offset + len(self.order) - 1) // len(self.order))
        stagger = getattr(strategy, "stagger_anchors", False)
        recover = getattr(strategy, "recover_forecasts", False) or getattr(
            strategy, "component_recovery", False
        )
        sequence = cursor.get("applied_steps", step)
        # Absolute update numbers measure queue age. The curricula can start
        # independently on a mature parent and pause while their switch is off.
        clocks = cursor.get("curriculum_steps", {})
        features = ("numeric_curriculum", "structure_curriculum")
        if not isinstance(clocks, dict) or any(
            type(clocks.get(k, 0)) is not int or clocks.get(k, 0) < 0 for k in features
        ):
            raise ValueError("invalid curriculum progress")
        diversity = getattr(strategy, "freshness_weighting", False)
        drawings = list(cursor.get("recent_drawings", [])) if diversity else []
        seen_drawings = set(drawings)
        short = getattr(strategy, "short_series", False)
        structure = getattr(strategy, "structure_practice", False)
        numeric = getattr(strategy, "numeric_practice", False)
        counts = Counter(cursor.get("counts", {}) if block else {})
        appearances = Counter(cursor.get("panels", {}))
        deferred = list(cursor.get("deferred", ()))
        recent = list(cursor.get("recent", ()))
        consumed = set(recent)
        excluded = set(exclude)
        seed = derive_seed(
            getattr(self, "experiment_seed", self.cfg["seed"]),
            "batch",
            gen,
            step,
            block,
        )
        weak = weak or dict.fromkeys(SKILLS, 0.5)
        best = dict(cursor.get("steer_best", {}))
        for family, value in weak.get("families", {}).items():
            if family in sy.FAMILIES and weak.get("support", {}).get(family, 4) > 0:
                best[family] = max(best.get(family, value), value)
        estimates = sy.signals(weak, history, best=best, strategy=strategy)
        adaptive = strategy.schedule == "adaptive"
        targets = (
            curriculum_controller.demand(ledger, estimates, adaptive, persistent)
            if balanced and native
            else balance.batch_targets(ledger, estimates, adaptive)
            if balanced
            else None
        )
        live_mix = hasattr(strategy, "thought_slots")
        requested_turns = getattr(strategy, "thought_slots", 2)
        queue_cap = 16 - len(sy.FAMILIES) if requested_turns == 8 else _QUEUE_CAP
        turn_cap = min(queue_cap, requested_turns)
        used, selected, rejected, retired, errors = [], [], [], [], []
        sources, origins = set(), Counter()
        turns = 0
        admissions, queue_events = {}, []
        prepared = {}
        learnable = {}
        objectives = {}
        selected_roles = {}

        def event(row, reason):
            if isinstance(row, dict):

                def identifier(key):
                    name = row.get(key)
                    if (
                        isinstance(name, str)
                        and len(name) == 64
                        and all(c in "0123456789abcdef" for c in name)
                    ):
                        return name
                    return None

                queue_events.append(
                    {
                        "row_id": identifier("id"),
                        "task_id": identifier("task_id"),
                        "reason": reason,
                    }
                )

        def remember(ex, row, slot, origin, category, *, forecast=None):
            admissions[ex.task.group_id] = practice.admission(
                ex,
                row,
                slot,
                origin,
                category,
                ex.task.kind == "medchem" and _hidden(ex.task),
                forecast=forecast,
            )
            if native and row and row["origin"] != "proposal":
                from .training_rewards import training_passed

                receipt = admissions[ex.task.group_id]
                trials = row["recipe"]["native"]["trials"]
                if row["id"] in selected_roles:
                    receipt["role"] = selected_roles[row["id"]]
                est_threshold = getattr(strategy, "estimation_pass_threshold", 1.0)
                all_failed = not any(t["exact"] for t in trials)
                training_failed = not any(
                    training_passed(row["topic"], t, estimation_threshold=est_threshold)
                    for t in trials
                )
                receipt.update(
                    native_cost=experience_selection.cost(row),
                    native_skill=learnable.get(row["id"]),
                    turn_candidate=bool(learnable.get(row["id"])),
                    native_draws=len(trials),
                    invalid_draws=sum(not t["valid"] for t in trials),
                    all_failed=all_failed,
                    training_failed=training_failed,
                )
                if "exploration_policy" in row["recipe"]:
                    receipt.update(
                        exploration_policy=row["recipe"]["exploration_policy"],
                        exploration=row["recipe"]["exploration"],
                        mastery=row["recipe"]["score"],
                    )
                if training_failed:
                    foundations[row["topic"]] = min(2, foundations[row["topic"]] + 1)
            if diversity:
                drawing = admissions[ex.task.group_id]["drawing_id"]
                key = (
                    _identity(ex.task, origin)
                    if v3
                    and ex.task.kind == "medchem"
                    and not ex.task.verifier_spec.get("stage_aux")
                    and not ex.task.verifier_spec.get("visible_steps")
                    else digest([drawing, ex.task.verifier_spec["topic"]])
                )
                seen_drawings.add(key)
                drawings.append(key)
            source = self.by_id[ex.task.group_id]
            if native:
                admissions[ex.task.group_id]["scaffold_id"] = (
                    experience_selection.scaffold_id(source)
                )
            admissions[ex.task.group_id].update(
                endpoint=source["endpoint"],
                unit_id=digest(source["unit"]),
            )
            if v3:
                admissions[ex.task.group_id]["composite"] = (
                    len(ex.task.verifier_spec["skills"]) > 1
                )
                ledger.spend(admissions[ex.task.group_id], strategy)
            if row:
                event(row, "admitted")
                if getattr(strategy, "enhanced", False) and origin in (
                    "self",
                    "revision",
                    "review",
                ):
                    from .retention_control import capture

                    try:
                        receipt = capture(source, row, admitted=ex)
                        if receipt:
                            admissions[ex.task.group_id]["receipt"] = receipt
                    except _INVALID:
                        # Optional research controls must never stall the learner.
                        admissions[ex.task.group_id]["receipt_failed"] = True

        def blocked(ex):
            return ex.task.task_id in excluded or ex.key() in excluded

        def reject(row, exc):
            duplicate = isinstance(exc, _Duplicate)
            event(row, "duplicate" if duplicate else "reverification_failed")
            rejected.append(row["id"])

        def restore_candidate(row):
            return _restore(
                self.by_id[row["source_id"]],
                row,
                effort=self.cfg.get("effort"),
                strategy=strategy,
                consumed=consumed,
                cfg=self.cfg,
                proc=self.proc,
            )

        def rank(row):
            topic = row["topic"]
            if native:
                value = (
                    experience_selection.score(
                        row,
                        prepared[row["id"]],
                        estimates[topic],
                        persistent,
                        self.by_id[row["source_id"]],
                        seen_drawings,
                    )
                    if adaptive
                    else 0
                )
                return row["id"] in learnable, value, row["generation"], 0
            p = row["first_credit"]
            value = 4 * p * (1 - p) if strategy.select == "frontier" else 0.0
            if strategy.schedule == "adaptive":
                value += estimates[topic]["priority"]
                value += sy.PRIMARY[row["family"]] == strategy.focus
            has_turn = (
                row["origin"] in ("self", "revision")
                and row["effort"] == self.cfg.get("effort") == "low"
                and "turn" in row["recipe"]
                and _keep_context(strategy, row["recipe"])
                and (
                    row["id"] not in prepared
                    or prepared[row["id"]].reasoning is not None
                )
            )
            if (
                row["recipe"].get("role") in {"general", "specialist", "teaching"}
                and p < 1
            ):
                value += 0.5
            cost = 0
            value += practice.priority(row, strategy, sequence + 1, has_turn)
            return has_turn, value, row["generation"], cost

        candidates, measured = [], []
        for row in ready:
            if first:
                event(row, "first_update")
                continue
            try:
                if (
                    row["split"] != "train"
                    or row["version"] != VERSION
                    or row["source_id"] not in self.by_id
                    or row["origin"]
                    not in ("self", "revision", "proposal", "reference")
                    or not isinstance(row["recipe"], dict)
                    or row["id"] != digest({k: row[k] for k in _FIELDS})
                    or {"evidence_format", "revision_context"} & row["recipe"].keys()
                    or {"turn", "trace_policy"} <= row["recipe"].keys()
                    or row["answer_hash"] != digest(row["answer"])
                    or not 0 <= row["first_credit"] <= 1
                    or type(row["generation"]) is not int
                    or row["generation"] > gen
                    or type(row["tokens"]) is not int
                    or sy.FAMILY[row["topic"]] != row["family"]
                ):
                    raise ValueError("invalid queued item")
                if native:
                    from .outcome_learning import plan

                    if row["id"] in prepared:
                        continue
                    if self.proc is None and row["origin"] != "reference":
                        event(row, "processor_unavailable")
                        continue
                    ex = restore_candidate(row)
                    if blocked(ex):
                        event(row, "excluded")
                        rejected.append(row["id"])
                        continue
                    prepared[row["id"]] = ex
                    if row["origin"] == "self":
                        chosen = next(
                            t
                            for t in ex.native["trials"]
                            if t["response_hash"] == ex.native["answer_source"]
                        )
                        if chosen is not next(
                            t for t in ex.native["trials"] if t["exact"]
                        ):
                            selected_roles[row["id"]] = chosen["role"]
                    # Invalid IDs, equal scores, and format-only failures can
                    # never consume a reasoning slot. CE remains independent.
                    if (
                        self.proc is not None
                        and ex.native
                        and not getattr(strategy, "direct_only", False)
                    ):
                        signal = plan(self.proc, ex, policy=asdict(strategy))
                        has_pair, has_kd = trace_candidates.channels(
                            signal,
                            strategy.pair_learning,
                            strategy.kd_learning,
                            self.current_key,
                        )
                        if has_pair or has_kd:
                            if waiting is not None:
                                objectives[row["id"]] = (
                                    has_pair,
                                    signal.teacher["checkpoint"] if has_kd else None,
                                )
                            learnable[row["id"]] = experience_selection.skill(row)
                    candidates.append((rank(row), row))
                    continue
                if row["recipe"].get("projection") == "visible_steps":
                    # Old selectors must not reserve a topic slot or evict
                    # verified rows from the eight newest references.
                    if row["recipe"].get("step_verifier") != STEP_VERIFIER:
                        event(row, "reverification_failed")
                        rejected.append(row["id"])
                        continue
                    if not (v3 and strategy.partial_evidence):
                        event(row, "component_disabled")
                        retired.append(row["id"])
                        continue
                if (
                    getattr(strategy, "learning_v2", False)
                    and not strategy.component_recovery
                    and row["recipe"].get("component_recovery")
                    and ("projection" in row["recipe"] or row["origin"] == "proposal")
                ):
                    event(row, "component_disabled")
                    retired.append(row["id"])
                    continue
                if row["semantic_id"] in consumed:
                    event(row, "duplicate")
                    rejected.append(row["id"])
                    continue
                if row["origin"] == "reference":
                    if (
                        "blind" not in row["recipe"]
                        or row["family"] not in {"ranking", "prediction"}
                        or (
                            row["topic"] != "estimation"
                            and "forecast_result" not in row["recipe"]
                        )
                    ):
                        raise ValueError("unverified queued reference")
                    measured.append(row)
                else:
                    candidates.append((rank(row), row))
            except _Duplicate as exc:
                reject(row, exc)
            except _INVALID:
                event(row, "invalid")
                if isinstance(row, dict) and isinstance(row.get("id"), str):
                    rejected.append(row["id"])

        # Replay the exact training panel once per view, never twice in one
        # batch. The cursor retains only a recipe; no answer is trusted on replay.
        pairing = balanced and strategy.forecast_steps and len(self.order) > 16
        pair = cursor.get("paired_panel") if pairing else None
        if pair and pair["source"] in self.by_id:
            case = self.by_id[pair["source"]]
            if pair["short"]:
                case = practice.short_case(case, pair["seed"], None, force=True)
            full = _FAMILY.make(
                case, "prediction", pair["seed"], gen=pair["gen"], difficulty=2
            )
            view = pair["next"]
            task = balance.paired_view(full, view)
            ex = _verified(task, dumps(task.verifier_spec["expected"]))
            if not blocked(ex):
                slot = sy.Slot(
                    task.verifier_spec["family"],
                    0,
                    "paired",
                    task.verifier_spec["topic"],
                )
                sources.add(case["group"])
                selected.append(ex)
                origins["reference"] += 1
                remember(ex, None, slot, "reference", "paired")
            following = {
                "prediction": "structure",
                "structure": None,
            }[view]
            pair = dict(pair, next=following) if following else None

        start_panel = pairing and not pair and sequence % 8 == 0
        partial_waiting = {
            balance.bucket(row["topic"])
            for row in measured
            if row["recipe"].get("projection") == "visible_steps"
        }

        def room(topic, *, generated=False):
            if not balanced:
                return True
            b = balance.bucket(topic)
            # Keep an actual measured panel for the scheduled three-view
            # exercise. On alternating updates, let a pending recovery compete
            # for the final slot even when the self-answer inbox is full.
            remaining = targets[b] - ledger.occupied[b]
            if start_panel and b == "estimation":
                remaining -= 1
            if generated and b in partial_waiting and sequence % 2 == 0:
                remaining -= 1
            return remaining > 0

        slots_left = {
            "self": min(queue_cap, getattr(strategy, "self_slots", 4)),
            "revision": min(3, getattr(strategy, "repair_slots", 2)),
            "review": min(2, round(strategy.retention * 16)),
        }
        if native:
            slots_left["reference"] = 2
        if live_mix:
            slots_left["proposal"] = int(slots_left["self"] > 0)
        disabled = {k for k, quota in slots_left.items() if not quota}
        admitted, trained = Counter(), Counter()
        historical_blind = 0
        if native:
            available = sorted(set(learnable.values()))
            debt = exposure_history.deficits(cursor, available)
            ranked = experience_selection.prioritize(
                candidates, admitted, debt, ledger, targets
            )
        else:
            ranked = _prioritize(
                candidates, live_mix, admitted, trained, ledger, targets
            )
        for priority, row in ranked:
            group, origin = row["source_id"], row["origin"]
            kind = _category(row, selected_roles.get(row["id"]))
            bucket = "self" if origin == "proposal" and not live_mix else origin
            if kind == "historical":
                # A strategy can turn off the ordinary self-answer channel
                # without losing skill-specific retention examples.
                bucket = "review"
            protected = live_mix and not native and kind in _PROTECTED
            reserved = protected and not admitted[kind]
            if bucket in disabled and not reserved:
                if protected:
                    # A trial with no ordinary draws still gets one forecast
                    # per update. Leave further valid pairs for the next batch.
                    event(row, "protected_quota")
                    continue
                # A disabled category must not fill a replica's bounded inbox.
                retired.append(row["id"])
                event(row, "disabled")
                continue
            if len(used) >= queue_cap:
                event(row, "capacity")
                continue
            if group in sources or row["semantic_id"] in consumed:
                event(row, "source_collision")
                continue
            if priority[0] and turns >= turn_cap:
                # Leave the entire verified turn in the queue for a later batch.
                event(row, "turn_quota")
                continue
            if origin == "proposal" and origins["proposal"]:
                event(row, "proposal_quota")
                continue
            if origin != "proposal" and not room(row["topic"], generated=True):
                event(row, "skill_quota")
                continue
            signal = estimates[row["topic"]]
            if not slots_left[bucket] and not reserved:
                if origin != "self" or (
                    signal["change"] >= 0 and not signal["deficit"]
                ):
                    event(row, "category_quota")
                    continue
                bucket = "review"
                if not slots_left[bucket]:
                    event(row, "review_quota")
                    continue
            try:
                # V3 has one canonical semantic ID. The live source/consumed
                # checks above still apply after every earlier admission.
                ex = prepared.get(row["id"]) or restore_candidate(row)
                # A planner's input topic can differ from its proposed variant.
                if origin == "proposal" and not room(
                    ex.task.verifier_spec["topic"], generated=True
                ):
                    event(row, "skill_quota")
                    continue
                if diversity and kind not in _PROTECTED and origin == "self":
                    spec = ex.task.verifier_spec
                    # A repeated panel can ask a different question. In v3
                    # require the same visible evidence and target before
                    # discarding a reverified turn for lack of novelty.
                    key = (
                        _identity(ex.task, origin)
                        if v3
                        else digest([digest(sorted(spec["draw"])), spec["topic"]])
                    )
                    if key in seen_drawings:
                        event(row, "recent_drawing")
                        retired.append(row["id"])
                        continue
                if blocked(ex):
                    event(row, "excluded")
                    rejected.append(row["id"])
                    continue
            except _INVALID as exc:
                reject(row, exc)
                continue
            # Reservations count against the normal self/review budgets
            # when available, never as additional sources or reasoning turns.
            slots_left[bucket] = max(0, slots_left[bucket] - 1)
            turns += int(priority[0] if native else ex.reasoning is not None)
            sources.add(group)
            used.append(row["id"])
            selected.append(ex)
            actual = "review" if bucket == "review" else origin
            origins[actual] += 1
            remember(ex, row, sy.Slot(**row["recipe"]["slot"]), actual, kind)
            admitted[kind] += 1
            if native and origin == "reference" and "blind" in row["recipe"]:
                admitted["blind_reference"] += 1
            historical_blind += int(kind == "historical" and "blind" in row["recipe"])
            if origin != "proposal":
                trained[row["topic"]] += 1
            consumed.add(row["semantic_id"])
            recent.append(row["semantic_id"])

        # Full references and verified intermediate observations arrive in
        # pairs. Bound the two queues separately and alternate priority after
        # each actual admission, including across generation boundaries.
        disabled_count = len(retired)
        replacements = set()
        batches = defaultdict(list)
        for row in measured:
            topic = (
                "transcription"
                if row["recipe"].get("projection") == "structure"
                else row["topic"]
            )
            partial = row["recipe"].get("projection") == "visible_steps"
            batches[topic, partial].append(row)
        lanes = list(batches)
        if v3:
            lanes.sort(
                key=lambda x: (
                    x[1] != ledger.next_visible.get(x[0], True),
                    ledger.counts[x[0]],
                )
            )
        for topic, partial in lanes:
            rows = batches[topic, partial]
            family = sy.FAMILY[topic]
            replacement = (topic, partial) if balanced else family
            form = (
                sy.anchor_form(gen, block, family)
                if stagger
                else sy.anchor_form(gen, block)
            )
            for row in rows[:-8]:
                event(row, "reference_overflow")
                retired.append(row["id"])
            for row in rows[-8:]:
                if not recover and "forecast_result" in row["recipe"]:
                    event(row, "recovery_disabled")
                    continue
                if (
                    not balanced and topic != sy.FORMS[family][form]
                ) or replacement in replacements:
                    event(row, "rotation")
                    continue
                if not room(topic):
                    event(row, "skill_quota")
                    continue
                group = row["source_id"]
                if group in sources or row["semantic_id"] in consumed:
                    event(row, "source_collision")
                    continue
                try:
                    forecast = {}
                    ex = _restore(
                        self.by_id[group],
                        row,
                        effort=self.cfg.get("effort"),
                        strategy=strategy,
                        forecast=forecast,
                        consumed=consumed,
                    )
                    if blocked(ex) or row["task_id"] in excluded:
                        event(row, "excluded")
                        rejected.append(row["id"])
                        continue
                    # A projected task no longer teaches SMILES. Reserve hard
                    # anchors for intact multi-component training examples.
                    level = 2 if "structure" in ex.task.verifier_spec["skills"] else 1
                    if (
                        not balanced
                        and family != "structure"
                        and level != 1 + form // 2
                    ):
                        event(row, "difficulty")
                        continue
                except _INVALID as exc:
                    reject(row, exc)
                    continue
                selected.append(ex)
                used.append(row["id"])
                sources.add(group)
                consumed.add(row["semantic_id"])
                recent.append(row["semantic_id"])
                origins["reference"] += 1
                replacements.add(replacement)
                category = (
                    "visible_steps"
                    if partial
                    else "structure_recovery"
                    if family == "structure"
                    else "blind_reference"
                )
                admitted[category] += 1
                remember(
                    ex,
                    row,
                    sy.Slot(
                        family,
                        sy.FORMS[family].index(topic) if balanced else form,
                        "anchor",
                        topic,
                    ),
                    "reference",
                    category,
                    forecast=forecast,
                )

        # A self-generated example may occupy a source near the reference
        # cursor. Defer it rather than silently removing it from the rotation.
        def take():
            nonlocal offset
            for index, pos in enumerate(deferred):
                case = self._source(pos, reshuffle_from)
                if case["group"] not in sources:
                    deferred.pop(index)
                    break
            else:
                for _ in range(2 * len(self.order)):
                    case = self._source(offset, reshuffle_from)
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
            **({"stagger": True} if stagger else {}),
        )
        if balanced:
            slots = balance.allocate_batch(
                len(cases), ledger, slots, estimates, adaptive, targets=targets
            )
            if start_panel and not any(
                s.topic == "estimation" and s.form == 2 for s in slots
            ):
                # Queue admissions may leave just a single easy value slot.
                i = next(i for i, s in enumerate(slots) if s.topic == "estimation")
                slots[i] = replace(slots[i], form=2)
        elif first:
            # Start from two train labels per family, including the eight anchors.
            for i, family in enumerate(sy.FAMILIES):
                slots[8 + i] = sy.Slot(family, 1, "practice", sy.FORMS[family][1])
        else:
            size = len(cases) + len(replacements)
            # At 8/9 retain all anchors, then the application if space permits.
            slots = sy.reference_slots(slots, size, estimates, trained)
        reference_slots = Counter(slot.purpose for slot in slots)
        if not balanced:
            slots = [
                s
                for s in slots
                if s.purpose != "anchor" or s.family not in replacements
            ]
        cases = sy.assign(cases, slots, gen, appearances=appearances)
        if balanced:
            cases = balance.balance_properties(cases, slots, ledger, self.frequencies)
        drills = {}
        if native:
            # Substitute at most one independent source per batch so failed
            # applications trigger focused practice without hijacking the batch.
            for topic, pressure in foundations.most_common():
                if pressure <= 0 or len(drills) >= 1:
                    break
                family, form = curriculum_controller.foundation(topic)
                for i, slot in enumerate(slots):
                    if i in drills or balance.bucket(slot.topic) != balance.bucket(
                        topic
                    ):
                        continue
                    if start_panel and slot.topic == "estimation" and slot.form == 2:
                        continue
                    slots[i] = sy.Slot(family, form, "practice", sy.FORMS[family][form])
                    drills[i] = topic
                    break
        applications = []
        for i, (case, slot) in enumerate(zip(cases, slots, strict=True)):
            while True:
                try:
                    item_seed = derive_seed(seed, i, case["group"])
                    if i in drills:
                        task, pending = (
                            _reference(case, slot, item_seed, gen, native=True),
                            None,
                        )
                        if (
                            slot.family in ("prediction", "ranking")
                            and strategy.forecast_steps
                        ):
                            from .forecast_curriculum import project

                            task = project(
                                task,
                                6 if drills[i] == "estimation" else 2,
                                practice.CAUSAL,
                            )
                        elif slot.family == "structure" and strategy.structure_graph:
                            from .structure_curriculum import project

                            task = project(task, 0, practice.CAUSAL)
                    elif v3:
                        task, pending = _v3_reference(
                            case,
                            slot,
                            item_seed,
                            gen,
                            ledger,
                            estimates,
                            strategy,
                            start_pair=start_panel and not pair,
                        )
                    else:
                        task = _reference(
                            case, slot, item_seed, gen, short_series=short
                        )
                    if not v3 and practice.use_stages(task, strategy):
                        feature = (
                            "structure_curriculum"
                            if task.verifier_spec["family"] == "structure"
                            else "numeric_curriculum"
                        )
                        task = practice.staged(task, clocks.get(feature, 0), strategy)
                    elif (
                        not v3
                        and structure
                        and task.verifier_spec["family"] == "structure"
                        and derive_seed(task.seed, "practice-graph") % 3 == 0
                    ):
                        task = practice.structures(task)
                    elif (
                        numeric
                        and not (v3 and task.verifier_spec["topic"] == "estimation")
                        and (
                            task.verifier_spec["topic"] == "estimation"
                            or "audit" in task.verifier_spec["expected"]
                        )
                        and derive_seed(task.seed, "practice-numeric") % 3 == 0
                    ):
                        task = practice.numeric(task)
                    ex = _verified(task, dumps(task.verifier_spec["expected"]))
                    if blocked(ex):
                        raise ValueError("excluded example")
                    if v3 and pending:
                        pair = pending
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
            remember(ex, None, slot, "reference", slot.purpose)
            if i in drills:
                admissions[case["group"]]["foundation_for"] = drills[i]
        random.Random(derive_seed(seed, "mix")).shuffle(selected)
        if getattr(strategy, "direct_only", False) and not native:
            # Keep exactly the same examples and verified final strings across
            # ablation arms. Reserve using the original turn budget above.
            selected = [
                replace(ex, reasoning=None, sampled_ids=None, native=None)
                for ex in selected
            ]
            turns = 0
        topics = Counter(
            ex.task.verifier_spec["topic"]
            for ex in selected
            if ex.task.kind in {"medchem", "medchem_revision"}
        )
        counts.update(topics)
        last = {
            "origins": dict(origins),
            "reference_slots": dict(reference_slots),
            "transfer_topics": applications,
            "historical_reviews": admitted["historical"],
            "blind_examples": admitted["blind"] + historical_blind,
            "historical_blind": historical_blind,
            "blind_references": admitted["blind_reference"],
            **({"visible_steps": admitted["visible_steps"]} if v3 else {}),
            "structure_recoveries": admitted["structure_recovery"],
            "admissions": [admissions[x.task.group_id] for x in selected],
            "queue_events": queue_events,
            "queue_reasons": dict(Counter(e["reason"] for e in queue_events)),
            "reasoning_examples": turns,
            "m0_reasoning_examples": sum(
                ex.reasoning is not None and ex.task.proposer_ckpt == "M0"
                for ex in selected
            ),
            "rejected_ids": rejected,
            "retired_ids": retired,
            "retired_disabled": disabled_count
            - sum(e["reason"] == "recent_drawing" for e in queue_events),
            "retired_similar": sum(
                e["reason"] == "recent_drawing" for e in queue_events
            ),
            "retired_reference_overflow": len(retired) - disabled_count,
            "errors": errors,
            "trained_topics": dict(topics),
            "seed": seed,
        }
        if native:
            last["native_available"] = available
        new_cursor = {
            **({"native_exposure": persistent} if native else {}),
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
        if getattr(strategy, "learning_v2", False):
            new_cursor.update(
                applied_steps=sequence + 1, recent_drawings=drawings[-128:]
            )
        if (
            clocks
            or getattr(strategy, "learning_v2", False)
            or any(getattr(strategy, k, False) for k in features)
        ):
            new_cursor["curriculum_steps"] = {
                k: clocks.get(k, 0) + int(getattr(strategy, k, False)) for k in features
            }
        if reshuffle_from is not None:
            new_cursor["reshuffle_from"] = reshuffle_from
        if v3:
            new_cursor["exposure"] = ledger.snapshot()
            if pair:
                new_cursor["paired_panel"] = pair
            # The original compatibility counters used to advance during an
            # update even when the batch did not exercise the corresponding skill.
            new_cursor["curriculum_steps"] = {
                "structure_curriculum": clocks.get("structure_curriculum", 0)
                + int(strategy.structure_graph) * ledger.batch["structure"],
                "numeric_curriculum": clocks.get("numeric_curriculum", 0)
                + int(strategy.forecast_steps)
                * (ledger.batch["estimation"] - ledger.visible["estimation"]),
            }
        if native and waiting is not None:
            # The backlog is an observation only. Never insert it into the
            # cursor, the batch identity or the counterfactual policy's inputs.
            unavailable = set(used + rejected + retired)
            for _, row in candidates:
                rid = row["id"]
                if (
                    rid not in objectives
                    or rid in unavailable
                    or row["semantic_id"] in consumed
                ):
                    continue
                if (
                    diversity
                    and row["origin"] == "self"
                    and _category(row, selected_roles.get(rid)) not in _PROTECTED
                    and _identity(prepared[rid].task, row["origin"]) in seen_drawings
                ):
                    continue
                waiting[rid] = (row, *objectives[rid])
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
    """Run 16 independent proposal and solution chains on one pinned model.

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
                _, target, difficulty, variant = decode_plan(draft, reply)
                options = {"target": target, "level": difficulty, "variant": variant}
                recipe.update(plan=reply["answer"], score=score, level=level)
                stats["proposals"] += 1
            except _INVALID:
                pass  # The scheduled topic can still be learnt from train labels.
        task = _make(case, slot, sub, gen, key, **options)
        spec = task.verifier_spec
        stats["started"] += 1
        hidden = _hidden(task)
        draws = 1 if hidden else cfg["student_samples"] + strategy.teacher
        tokens = 0
        previous = first = best = None
        for j in range(draws):
            if j:
                stats["retries"] += 1
            draw_seed = derive_seed(sub, "draw", j)
            reply = yield task, draw_seed, ""
            count(reply, stats)
            tokens += reply["tokens"]
            answer = reply["answer"] if _complete(reply) else ""
            verdict = _SCORER.score(spec, answer)
            if first is None:
                first = verdict
                stats["first_correct"] += int(first.passed)
                stats["first_truncated"] += int(bool(reply.get("truncated")))
                stats["student"] += first.credit / 16
            if best is None or verdict.credit > best.credit:
                best = verdict
            if verdict.passed:
                _verified(task, answer)
                solution = recipe
                if not hidden and cfg["effort"] == "low" and _has_reasoning(reply):
                    solution = _with_turn(recipe, task, reply, draw_seed)
                    stats["reasoning_published"] += 1
                publish(
                    _record(
                        task,
                        solution,
                        "self",
                        answer,
                        first,
                        j + 1,
                        tokens,
                        cfg["effort"],
                    )
                )
                stats["verified_count"] += 1
                stats["published"] += 1
                if not first.passed:
                    stats["recovered"] += 1
                    if "plan" in recipe:
                        publish(
                            _record(
                                task,
                                recipe,
                                "proposal",
                                answer,
                                first,
                                j + 1,
                                tokens,
                                cfg["plan_effort"],
                            )
                        )
                        stats["proposal_frontier"] += 1
                        stats["published"] += 1
                break
            if previous is not None and (
                previous["answer"] == answer or previous.get("truncated")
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
