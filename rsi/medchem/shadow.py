"""Bounded paired trials on GPU 4 with a dedicated development replica on GPU 3.

Strategy trials select a recipe. Role trials select a teacher or planner.
Neither the trial adapters nor the development replies enter the stream.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path
from statistics import mean

from rsi.continuous.serving import export_valid, replay_lease, selection_folder
from rsi.store.schemas import derive_seed

from . import contrasts, development_split, live, strategy_experiment, teacher
from .common import SKILLS, config, digest, dumps, read, write
from .curriculum import proposal_task
from .data import keys, load
from .evaluation import measure, paired, task_set
from .inference import Fleet, validate_key, wait_for_servers
from .prepare import stage_cache
from .session import TrainerSession, export_adapter
from .stream import TrainStream, _complete, _hidden
from .syllabus import PRIMARY
from .tasks import MedChemFamily, MedChemScorer, unique
from .teaching_effect import ROLES, compare_roles, role_keys
from .trace_candidates import checked, confirmed
from .trial_resume import IncompatibleTrial, Journal, ReplayFleet

TRIALS = Path("/trials")


class ArmBudgetExhausted(Exception):
    """A fresh slice cannot replenish the lifetime limit of an arm and seed."""


class Budget:
    """Charge both dedicated cards for the entire time, including setup and errors."""

    def __init__(self, request, opts):
        self.generation = request["generation"]
        self.role = request.get("role", "strategy")
        self.start = time.monotonic()
        self.limit = float(request["budget"])
        self.journal = None
        self.previous = 0
        self.startup = 0
        self.arm_cost_complete = True
        self.ids = {}
        if request.get("trial_id"):
            self.ids = {k: request[k] for k in ("trial_id", "slice_id")}
            active = live.optional(live.META / "active.json", {})
            now = time.time()
            self.startup = 2 * max(0, now - active.get("start", now))
        self.per_arm = opts["max_gpu_hours_per_seed"] * 3600
        self.spent = defaultdict(float)
        self.stage_seconds = defaultdict(float)
        self.current = None
        self.since = self.start

    def cost(self):
        return self.startup + 2 * (time.monotonic() - self.start)

    def resume(self, journal):
        # The host settles a slice after the worker exits. Its receipt includes
        # setup, teardown and slices that never returned a worker result.
        previous = live.optional(live.META / "cost.json", {}).get("trial", {})
        if previous.get("trial_id") != self.ids["trial_id"]:
            previous = live.optional(journal.path / "cost.json", {})
        self.previous = previous.get("total_gpu_seconds", 0)
        self.arm_cost_complete = previous.get("arm_cost_complete", True)
        self.per_arm = journal.once(
            "arm_limit_gpu_seconds",
            lambda: previous.get("arm_limit_gpu_seconds", self.per_arm),
        )
        for row in previous.get("arm_gpu_seconds", []):
            self.spent[row["arm"], row["seed"]] += row["seconds"]
        for row in previous.get("stage_seconds", []):
            self.stage_seconds[row["arm"], row["stage"]] += row["seconds"]
        self.journal = journal

    def snapshot(self):
        return {
            "arm_limit_gpu_seconds": self.per_arm,
            "arm_cost_complete": self.arm_cost_complete,
            "arm_gpu_seconds": [
                {"arm": arm, "seed": seed, "seconds": cost}
                for (arm, seed), cost in self.spent.items()
            ],
            "stage_seconds": [
                {"arm": arm, "stage": stage, "seconds": cost}
                for (arm, stage), cost in self.stage_seconds.items()
            ],
        }

    def freeze(self, field, producer):
        return self.journal.once(field, producer) if self.journal else producer()

    def update(self, session, *args, **kwargs):
        if self.journal:
            return self.journal.train_step(session, *args, **kwargs)
        return session.train_step(*args, **kwargs)

    def charge(self):
        if self.current:
            elapsed = time.monotonic() - self.since
            self.spent[self.current] += 2 * elapsed
            self.stage_seconds[self.current[0], self.stage] += elapsed
            self.current = None

    def arm_exhausted(self):
        return any(value >= self.per_arm for value in self.spent.values())

    def check(self):
        if self.arm_exhausted():
            raise ArmBudgetExhausted
        remaining = self.limit - self.cost()
        if self.current:
            left = self.per_arm - self.spent[self.current]
            left -= 2 * (time.monotonic() - self.since)
            if left <= 0:
                raise ArmBudgetExhausted
            remaining = min(remaining, left)
        if (
            not math.isfinite(remaining)
            or remaining <= 0
            or (live.STATE / "stop").exists()
            or (live.META / "yield.json").exists()
        ):
            raise TimeoutError("shadow trial interrupted or exhausted")
        return time.time() + remaining / 2

    def phase(self, stage, *, arm=None, seed=None, **detail):
        if self.current:
            self.check()
            self.charge()
        self.stage = stage
        self.current = (arm, seed) if arm else None
        self.since = time.monotonic()
        write(
            live.META / "progress.json",
            dict(
                generation=self.generation,
                role=self.role,
                stage=stage,
                arm=arm,
                seed=seed,
                gpu_seconds=self.cost(),
                budget=self.limit,
                time=time.time(),
                **self.ids,
                **(self.snapshot() if self.journal else {}),
                **detail,
            ),
        )
        self.check()


def split_dev(records, seed):
    """Keep the original 64 tasks and split paired forms across A and B."""
    if len(records) != 64 or len({x["group"] for x in records}) != 64:
        raise ValueError("incomplete development cohort")
    tasks = task_set(records, "meta_dev", seed)
    # task_set's skill, family, variant and difficulty repeat after 32 slots.
    rng = random.Random(derive_seed(seed, "meta-stratification"))
    a, b = [], []
    for left, right in zip(tasks[:32], tasks[32:], strict=True):
        if rng.randrange(2):
            left, right = right, left
        a.append(left)
        b.append(right)
    return a, b


def alternatives(recipe, ready, *, current_key=None, verified=None, parent_peft=None):
    available = {row.get("origin") for row in ready}
    if recipe.native_learning:
        policy = asdict(recipe)
        # A teacher distinct from the live learner may be a second key for
        # the trial's parent. Unproven KD must not select a KD-dependent knob.
        if current_key != "M0" and not parent_peft:
            policy["kd_learning"] = False
        signals = {
            confirmed(row, verified or {}, policy, current_key, parent_peft)
            for row in ready
        }
        has_turn = any(pair or kd for pair, kd in signals)
        has_pair = any(pair for pair, _ in signals)
        # The coefficient only changes the loss when both objectives
        # actually compete for the reasoning mass on the same example.
        has_teacher = (True, True) in signals
    else:
        has_turn = any(
            row.get("recipe", {}).get("native", {}).get("trials") for row in ready
        )
        has_pair = False
        has_teacher = False
    options = {
        k: [x for x in recipe.choices()[k] if x != getattr(recipe, k)]
        for k in live.ONLINE_FIELDS
        if not (
            (k == "pair_share" and (not has_teacher or not recipe.native_learning))
            or (k == "pair_beta" and (not has_pair or not recipe.native_learning))
            or (
                k in ("reference_ce_scale", "weight_decay")
                and not recipe.native_learning
            )
            or (k == "exploration" and not recipe.native_learning)
            or (
                recipe.native_learning
                and k
                in {
                    "teacher",
                    "repair_slots",
                    "retain_student_turns",
                    "retain_teacher_turns",
                    "component_recovery",
                    "numeric_curriculum",
                    "structure_curriculum",
                    "structure_practice",
                    "numeric_practice",
                    "recover_forecasts",
                }
            )
            or (k in live.V2_FIELDS and not recipe.learning_v2)
            or (k in live.V3_FIELDS and not recipe.learning_v3)
            or (recipe.learning_v3 and k == "field_loss")
            or (k == "recover_forecasts" and recipe.component_recovery)
            or (k == "teacher" and not recipe.learning_v2)
            or (k == "numeric_weighting" and not recipe.field_loss)
            or (k == "lr" and recipe.effective_lr != "scaled")
            or (
                k == "recover_forecasts"
                and not any("forecast_result" in x.get("recipe", {}) for x in ready)
            )
            or (k == "repair_slots" and "revision" not in available)
            or (k in ("thought_slots", "trace_mass") and not has_turn)
            or (k == "self_slots" and not ({"self", "proposal"} & available))
            or (k == "select" and not available)
            or (k == "focus" and recipe.schedule != "adaptive")
        )
    }
    if "effective_lr" in options:
        options["effective_lr"] = [
            v
            for v in options["effective_lr"]
            if (not recipe.learning_v3 or v in ("one", "two", "standard"))
            and not math.isclose(
                replace(recipe, effective_lr=v).actual_lr(), recipe.actual_lr()
            )
        ]
    return options


def candidates(recipe, options, reply, seed):
    if not _complete(reply):
        raise ValueError("incomplete strategy proposal")
    change = json.loads(reply["answer"], object_pairs_hook=unique)
    if not isinstance(change, dict) or len(change) != 1:
        raise ValueError("expected one recipe change")
    field, value = next(iter(change.items()))
    if field not in options or value not in options[field]:
        raise ValueError("proposal outside the permitted strategy space")
    proposed = live.Recipe.parse(dumps({**asdict(recipe), field: value}))
    arms = {"incumbent": recipe, "proposed": proposed}
    # Uniform over other distinct one-factor alternatives. A binary field
    # already has both values covered by incumbent and proposal.
    other = [x for x in options[field] if x != value]
    if other:
        arms["random"] = replace(recipe, **{field: random.Random(seed).choice(other)})
    return arms


def experiment_options(
    recipe, ready, previous, *, current_key=None, verified=None, parent_peft=None
):
    """Interleave targeted one-factor trials with free model proposals."""
    options = alternatives(
        recipe,
        ready,
        current_key=current_key,
        verified=verified,
        parent_peft=parent_peft,
    )
    rotation = ("trace_mass", "thought_slots", "objective", "targets", None)
    if recipe.enhanced:
        rotation = (
            "field_loss",
            "stagger_anchors",
            "recover_forecasts",
            "structure_practice",
            "short_series",
            "numeric_practice",
            "targets",
            None,
            "cost_weight",
            "recovery_weight",
            "max_grad_norm",
            "effective_lr" if recipe.learning_v2 else "lr",
            "numeric_weighting",
            "teacher",
            *live.LEARNING_SWITCHES,
            "repair_slots",
            "trace_mass",
            "objective",
            None,
        )
    if recipe.learning_v3:
        rotation = (
            *live.V3_SWITCHES,
            "effective_lr",
            "trace_mass",
            "pair_share",
            "exploration",
            *(
                ("pair_beta", "reference_ce_scale", "weight_decay")
                if recipe.native_learning
                else ()
            ),
            "max_grad_norm",
            "objective",
            "targets",
            "teacher",
            None,
        )
    start = previous.get("experiment_index", -1) + 1
    for index in range(start, start + len(rotation)):
        field = rotation[index % len(rotation)]
        if field is None:
            return index, options
        if field in options:
            return index, {field: options[field]}
    raise AssertionError("missing free proposal")


def _trial_weights(parent, ready, verified, budget):
    """Use the immutable trial checkpoint, even when the main tip has moved."""
    # Use the same per-row proof at parent lookup and option selection.
    # A stale digest or malformed frozen receipt cannot trigger a weight read.
    if parent == "M0" or not any(
        confirmed(row, verified, {"pair_learning": False}, parent)[1] for row in ready
    ):
        return None
    validate_key(parent)
    try:
        peft = live.verify_checkpoint(live.CKPT, parent, config(), optimizer=False)[
            "peft"
        ]
    except FileNotFoundError:
        # No KD proposal without proof. Other objectives are independent.
        peft = None
    if budget.freeze("parent-peft", lambda: peft) != peft:
        raise IncompatibleTrial("trial parent weights changed on resume")
    return peft


def propose(fleet, request, incumbent, train, ready, weak, budget, result):
    generation = request["generation"]
    seed = derive_seed("propose", generation, request["key"])
    scores = {k: weak[k] for k in SKILLS}
    # Only approved knobs and aggregate results of earlier completed comparisons.
    previous = budget.freeze(
        "previous", lambda: live.optional(live.META / "decision.json", {})
    )
    eligibility = {"current_key": request["key"]}
    if incumbent.native_learning:
        eligibility["verified"] = budget.freeze(
            "trace-supply",
            lambda: checked(
                live.STATE, live.optional(live.STATE / "current.json", {}), read
            ),
        )
        eligibility["parent_peft"] = _trial_weights(
            request["key"], ready, eligibility["verified"], budget
        )
    if "strategy_experiment" in request:
        # A single E8 campaign cannot cycle through the mainline rotation.
        # Let the parent choose one deployable change, not always field_loss.
        options = {
            k: values
            for k, values in alternatives(incumbent, ready, **eligibility).items()
            if k in live.ONLINE_FIELDS and values
        }
        result.update(experiment_index=0, fields=sorted(options))
    elif "trace_mass" in request["recipe"]:
        index, options = experiment_options(incumbent, ready, previous, **eligibility)
        result.update(experiment_index=index, fields=list(options))
    else:
        options = alternatives(incumbent, ready, **eligibility)
    history = []
    if previous.get("status") in ("adopted", "unchanged") and (
        not incumbent.native_learning
        or previous.get("evaluation_split") == development_split.SCREENING
    ):
        for name, raw in previous.get("arms", {}).items():
            recipe = live.Recipe.parse(dumps(raw))
            results = [
                row["score"]
                for row in previous.get("trials", [])
                if row["arm"] == name and row["stage"] == "A"
            ]
            if results:
                history.append(
                    {
                        "policy": {k: getattr(recipe, k) for k in live.ONLINE_FIELDS},
                        "mean_credit": round(mean(results), 4),
                    }
                )
    task = proposal_task(
        MedChemFamily().make(train[0], "structure", seed),
        "Propose one change to improve the model's medicinal chemistry skills. "
        "Return one JSON object with exactly one key from the alternatives and "
        "one of that key's listed values. No other keys. Current recipe: "
        + dumps({k: getattr(incumbent, k) for k in live.ONLINE_FIELDS})
        + ". trace_mass controls verified reasoning loss per native turn. "
        "pair_share divides reasoning weight between independent outcome comparisons and frozen teacher KL. "
        "thought_slots bounds such turns per 16 sources. objective mixes uniform "
        "example and group weighting. targets selects LoRA projections to update."
        + ". Skill scores: "
        + dumps(scores)
        + ". Previous development results: "
        + dumps(history)
        + ". Alternatives: "
        + dumps(options),
    )
    (reply,) = fleet.ask(request["key"], [(task, seed, "")], budget.check, fresh=True)
    return candidates(incumbent, options, reply, seed)


def shared_batches(train, ready, seed, n):
    """Match source order. Reuse only after exhausting the full training set."""
    rng = random.Random(seed)
    sources = {x["group"]: x for x in train}
    queued = {row["source_id"] for row in ready if row.get("source_id") in sources}
    # Only a snapshot of the queue is used. Do not consume items on the mainline.
    preferred = sorted(queued)
    fallback = sorted(set(sources) - queued)
    rng.shuffle(preferred)
    rng.shuffle(fallback)
    groups = (preferred + fallback)[: 16 * n]
    if len(groups) < 16:
        raise ValueError("insufficient distinct training sources for the trial")
    rng.shuffle(groups)
    while len(groups) < 16 * n:
        tail = set(groups[-(len(groups) % 16) :]) if len(groups) % 16 else set()
        more = sorted(sources)
        rng.shuffle(more)
        groups.extend(sorted(more, key=tail.__contains__))
    for i in range(n):
        selected = groups[16 * i : 16 * (i + 1)]
        yield (
            [sources[k] for k in selected],
            [
                x
                for x in ready
                if x["source_id"] in selected and not x.get("receipt_only")
            ],
        )


def retry_material(
    request, cfg, records, seed, block, weak, recipe, fleet, budget, stats
):
    """Measure the actual teacher retry policy on a shared, observable train task.

    Pin all roles to the same parent to isolate the draw count. ReplayFleet shares
    the common prefix. The fitter still verifies and selects these rows normally.
    """
    parent = request["key"]
    state = {
        "completed": request["generation"],
        "step": request.get("applied_steps", 0) + block,
        "experiment_seed": seed,
        "history": request.get("history", []),
    }
    jobs = teacher.assignments(records, cfg, state, recipe, weak, block)
    job = next(
        x
        for x in jobs
        if not x["planned"] and x["slot"]["family"] not in ("prediction", "ranking")
    )
    case = next(x for x in records if x["group"] == job["source"])
    task = teacher.build(job, case, "M0")
    if _hidden(task):
        raise ValueError("cannot retry a hidden forecast")

    def ask(_role, _skill, query):
        budget.check()
        (reply,) = fleet.ask(parent, [query], budget.check, fresh=True)
        stats["calls"] += reply.get("calls", 1)
        stats["tokens"] += reply["tokens"]
        return parent, reply

    if recipe.native_learning:
        rows = []
        teacher.student(job, case, cfg, ask, rows.append, lambda *_: False)
        stats["rescued"] += len(rows)
        return rows
    _, first = ask("student", None, (task, derive_seed(job["seed"], "draw", 0), ""))
    answer = first["answer"] if _complete(first) else ""
    if MedChemScorer().score(task.verifier_spec, answer).passed:
        return []
    rows = []
    teacher.assist(
        "rescue",
        dict(job, student=parent, failed=answer),
        case,
        cfg,
        ask,
        rows.append,
        recipe,
    )
    stats["rescued"] += len(rows)
    return rows


def training_sets(request, cfg, opts, train, ready, weak, arms, *, rollout=None):
    """Materialize A/B training plans before measuring any of their scores."""
    result = {}
    frequencies = Counter(r["endpoint"] for r in train)
    proc = None
    if any(arm.native_learning for arm in arms.values()):
        from .train import load_processor

        proc = load_processor()
    for seed in opts["train_seeds"]:
        # Shuffle one fixed-length schedule. Changing the size of a shuffled
        # sample would silently change even the first batch of a longer trial.
        horizon = 128 if request.get("strategy_id") else opts["steps"]
        batches = list(
            islice(shared_batches(train, ready, seed, horizon), opts["steps"])
        )
        for name, recipe in arms.items():
            steps = []
            cursor = {}
            if "applied_steps" in request:
                cursor = {
                    "applied_steps": request["applied_steps"],
                    "curriculum_steps": dict(request.get("curriculum_steps", {})),
                    "recent_drawings": list(request.get("recent_drawings", [])),
                    "exposure": dict(request.get("exposure", {})),
                    "native_exposure": dict(request.get("native_exposure", {})),
                }
            for i, (records, items) in enumerate(batches):
                stream = TrainStream(dict(cfg, seed=seed), records)
                if proc is not None:
                    stream.proc = proc
                    stream.current_key = request["key"]
                if recipe.learning_v3:
                    stream.frequencies = frequencies
                if rollout and i % 4 == 0:
                    items = [*items, *rollout(name, records, seed, i, recipe)]
                examples, cursor, _ = stream.reserve_batch(
                    request["generation"] + 1,
                    i,
                    cursor,
                    items,
                    recipe,
                    weak=weak,
                    history=request.get("history", []),
                )
                if {x.task.group_id for x in examples} != {x["group"] for x in records}:
                    raise ValueError("trial training sources diverged")
                # Match order as well as source sets across treatments.
                if recipe.enhanced:
                    position = {r["group"]: j for j, r in enumerate(records)}
                    examples.sort(key=lambda ex: position[ex.task.group_id])
                steps.append(examples)
            result[name, seed] = steps
    return result


def trial_fingerprint(steps, recipe):
    # A nominal change in quotas is insufficient if both arms consume the
    # same examples. Likewise a trace coefficient is inert without a turn.
    return digest(
        [
            recipe.actual_lr(),
            recipe.numeric_distance
            if recipe.learning_v3
            and any(
                x.task.kind == "medchem"
                and x.task.verifier_spec.get("topic") == "estimation"
                and "value" in x.task.verifier_spec.get("expected", {})
                for batch in steps
                for x in batch
            )
            else None,
            recipe.targets,
            recipe.numeric_weighting if recipe.field_loss else None,
            recipe.max_grad_norm,
            recipe.field_loss,
            recipe.pair_learning,
            recipe.kd_learning,
            recipe.long_window,
            recipe.weight_decay,
            recipe.lr_warmup_steps,
            recipe.reference_ce_scale,
            recipe.cot_answer_ce
            if any(
                x.native and x.native.get("answer_source") is not None
                for batch in steps
                for x in batch
            )
            else None,
            recipe.pair_beta
            if recipe.pair_learning and any(x.native for batch in steps for x in batch)
            else None,
            [
                [
                    [x.key() for x in batch],
                    live.reasoning.example_masses(batch, recipe.objective),
                    recipe.trace_mass if any(x.native for x in batch) else None,
                    recipe.pair_share
                    if any(x.native and x.native.get("teacher") for x in batch)
                    else None,
                ]
                for batch in steps
            ],
        ]
    )


def skill_deltas(incumbent, candidate):
    """Penalize regressions per primary skill on the paired development panel."""

    def means(rows):
        by_skill = defaultdict(list)
        for row in rows:
            by_skill[PRIMARY[row["family"]]].append(row["primary"])
        return {skill: mean(values) for skill, values in by_skill.items()}

    a, b = means(incumbent), means(candidate)
    if set(a) != set(SKILLS) or set(b) != set(SKILLS):
        raise ValueError("incomplete skill coverage")
    return {skill: b[skill] - a[skill] for skill in SKILLS}


def detailed_deltas(incumbent, candidate):
    """Equal weight for the eight forms, with separate hidden and secondary scores."""

    def groups(rows):
        out = defaultdict(list)
        for item in rows:
            out["family/" + item["family"]].append(item["primary"])
            if item.get("topic") in {
                "estimation",
                "classification",
                "ordering",
                "subset",
                "transcription",
                "reassembly",
                "identity",
                "local_pairs",
            }:
                out["topic/" + item["topic"]].append(item["primary"])
            if item["family"] not in {
                "structure",
                "analogue",
            } and "structure" in item.get("components", {}):
                out["secondary/structure"].append(item["components"]["structure"])
        return out

    a, b = groups(incumbent), groups(candidate)
    if a.keys() != b.keys() or any(len(a[k]) != len(b[k]) for k in a):
        raise ValueError("unpaired development rows")
    return {k: mean(b[k]) - mean(a[k]) for k in a}


def retire_intermediate(folder, parent, key):
    # Only trial-owned, non-final products can be discarded. Never traverse
    # any of the symlinks to main checkpoints or educator adapters.
    if key == parent:
        return
    validate_key(key)
    path = folder / key
    if (
        not path.is_symlink()
        and path.is_dir()
        and (path / "train_binding.json").is_file()
    ):
        shutil.rmtree(path)


def regression_cost(deltas):
    return mean(max(0.0, -v) for v in deltas.values())


def confirm(baseline, challenger):
    """Cluster repeated inference and training seeds by article, never by cell."""
    if len(baseline) != 2 or baseline.keys() != challenger.keys():
        raise ValueError("both training seeds are required")

    def pool(rows):
        return [
            dict(row, seed=(seed, row["seed"]))
            for seed, items in rows.items()
            for row in items
        ]

    comparison = paired(pool(challenger), pool(baseline), alpha=0.05)
    comparison["seed_deltas"] = {
        str(seed): mean(x["score"] for x in challenger[seed])
        - mean(x["score"] for x in baseline[seed])
        for seed in baseline
    }
    return comparison, comparison["lower"] > 0 and min(
        comparison["seed_deltas"].values()
    ) > 0


def admission_reason(comparison):
    """Assess primary answers separately. Secondary structure cannot mask a loss."""
    details = comparison["detailed_deltas"]
    required = ("topic/transcription", "topic/reassembly", "topic/estimation")
    skills = comparison["skill_deltas"]
    if not set(required) <= details.keys() or set(skills) != set(SKILLS):
        return "insufficient_coverage"
    if any(details[k] < 0 for k in required):
        return "primary_regression"
    if comparison["delta"] <= 0 or max(skills.values()) <= 0:
        return "no_primary_gain"
    if min(comparison["seed_deltas"].values()) <= 0:
        return "seed_disagreement"
    if comparison["lower"] <= 0:
        return "insufficient_evidence"
    return None


def _ready(train):
    sources = {r["group"] for r in train}
    for path in sorted(live.QUEUE.glob("*/ready/*.json")):
        try:
            row = read(path)
            if (
                row["id"] == path.stem
                and row["split"] == "train"
                and row["source_id"] in sources
            ):
                yield row
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            continue


def score(fleet, key, tasks, opts, budget):
    rows = measure(fleet, key, tasks, opts["eval_seeds"], budget.check, fresh=True)
    expected = {(x.task_id, s) for x in tasks for s in opts["eval_seeds"]}
    if len(rows) != len(expected) or {(r["t"], r["seed"]) for r in rows} != expected:
        raise ValueError("incomplete shadow evaluation")
    if isinstance(fleet, ReplayFleet):
        fleet.record_scores(key, tasks, rows)
    return rows


def _strategy_prefix(request, cfg, opts, train, ready, weak, arms, sets, previous):
    """Bind the exact ordered examples of both treatments across horizons."""
    inputs = {
        name: request[name]
        for name in (
            "strategy_id",
            "key",
            "generation",
            "code",
            "history",
            "applied_steps",
            "curriculum_steps",
            "recent_drawings",
            "exposure",
            "native_exposure",
        )
    }
    signature = digest(
        [
            inputs,
            cfg,
            opts["eval_seeds"],
            digest(train),
            digest(ready),
            weak,
            {name: asdict(arm) for name, arm in arms.items()},
        ]
    )

    def prefix(n):
        return digest(
            [
                signature,
                [
                    [
                        name,
                        seed,
                        [[ex.key() for ex in batch] for batch in sets[name, seed][:n]],
                    ]
                    for name in arms
                    for seed in opts["train_seeds"]
                ],
            ]
        )

    if opts["steps"] > 32 and previous.get("training_digest") != prefix(
        previous["steps"]
    ):
        raise IncompatibleTrial("shortlisted training prefix changed")
    return prefix(opts["steps"])


def _panels(cfg, incumbent, role, steps):
    """Only a terminal native strategy comparison may query META confirmation."""
    train = load(live.INPUT, "train", cfg)
    dev = load(live.INPUT, "meta_dev", cfg)
    if {x["group"] for x in train} & {x["group"] for x in dev}:
        raise ValueError("development cohort overlaps training data")
    if incumbent.native_learning:
        seen = {marker for record in train for marker in keys(record)}
        for row in dev:
            markers = keys(row)
            if (
                markers & seen
                or any(row.get(k, "meta_dev") != "meta_dev" for k in ("split", "role"))
                or "max_public_similarity" in row
            ):
                raise ValueError("invalid or overlapping META development source")
            seen.update(markers)
        train, held, confirmation = development_split.partition(train)
        if read(live.STATE / "skills-dev.json") != development_split.manifest(
            train, held, confirmation
        ):
            raise ValueError("native trial development panel changed")
        if role == "strategy":
            if steps == 128:
                tasks = task_set(
                    confirmation, development_split.CONFIRMATION, cfg["seed"]
                )
                return train, tasks, None, "B"
            a, b = split_dev(dev, cfg["seed"])
            return train, a + b, None, "A"
    elif incumbent.learning_v3:
        train = development_split.training(train)
    dev_a, dev_b = split_dev(dev, cfg["seed"])
    return train, dev_a, dev_b, "A"


def _run(request, cfg, opts, budget, folder, result):
    parent = request["key"]
    validate_key(parent)
    incumbent = live.Recipe.parse(dumps(request["recipe"]))
    budget.phase("preparing")
    if any(
        len(s) != 2 or len(set(s)) != 2
        for s in (opts["train_seeds"], opts["eval_seeds"])
    ):
        raise ValueError("expected two distinct training and evaluation seeds")
    role = request.get("role", "strategy")
    if role not in (*ROLES, "strategy"):
        raise ValueError("unknown trial role")
    if incumbent.learning_v3 and role == "strategy" and not request.get("control"):
        previous = budget.freeze(
            "previous", lambda: live.optional(live.META / "decision.json", {})
        )
        steps = opts["steps"]
        if (
            not budget.journal
            or not request.get("strategy_id")
            or steps not in (32, 64, 128)
            or ("shortlist" in request) != (steps > 32)
            or steps > 32
            and (
                request.get("prior_decision") != digest(previous)
                or previous.get("status") != "shortlisted"
                or previous.get("steps") != steps // 2
                or previous.get("parent") != parent
                or previous.get("generation") != request["generation"]
                or previous.get("strategy_id") != request["strategy_id"]
                or previous.get("shortlist") != request["shortlist"]
                or previous.get("arms", {}).get("incumbent") != request["recipe"]
                or previous.get("train_seeds") != opts["train_seeds"]
                or previous.get("eval_seeds") != opts["eval_seeds"]
            )
        ):
            raise IncompatibleTrial("missing or incompatible strategy predecessor")
        if steps > 32:
            result["prior_decision"] = request["prior_decision"]
    train, dev_a, dev_b, stage = _panels(cfg, incumbent, role, opts["steps"])
    if incumbent.native_learning and role == "strategy":
        result.update(
            evaluation_split=development_split.CONFIRMATION
            if stage == "B"
            else "meta_dev",
            evaluation_sources=len(dev_a),
        )
    teachers = role_keys(request) if role in ROLES else {}
    for key in {parent, *teachers.values()} - {"M0"}:
        link = folder / key
        target = live.CKPT / key if key == parent else selection_folder(live.CKPT, key)
        if link.is_symlink():
            if link.readlink() != target:
                raise ValueError("wrong trial parent")
        else:
            link.symlink_to(target, target_is_directory=True)
    fleet = Fleet(cfg, folder, Path("/tmp/shadow"))
    fleet.urls = ["http://vllm3:8000/v1"]
    fleet.limit = cfg["eval_concurrency"]
    wait_for_servers(fleet, timeout=1500, check=budget.check)
    material_fleet = fleet
    if budget.journal:
        material_fleet = ReplayFleet(fleet, budget.journal, material=True)
        fleet = ReplayFleet(fleet, budget.journal)
    if teachers:
        with ExitStack() as leases:
            for key in set(teachers.values()) - {"M0", parent}:
                target = (folder / key).readlink()
                if target.parent != live.CKPT:
                    leases.enter_context(replay_lease(target))
                    if not export_valid(target, key):
                        raise ValueError("invalid cached trial teacher")
            return compare_roles(
                request,
                cfg,
                opts,
                budget,
                folder,
                result,
                fleet,
                train,
                (dev_a, dev_b),
                teachers,
                incumbent,
            )
    ready = budget.freeze("ready", lambda: list(_ready(train)))
    weak = budget.freeze("weak", live.latest_weak)
    budget.phase("proposal")
    previous = budget.freeze(
        "previous", lambda: live.optional(live.META / "decision.json", {})
    )
    control = request.get("control")
    if incumbent.enhanced:
        result["control_cycle"] = request.get(
            "control_cycle", previous.get("control_cycle", -1)
        )
    if control:
        arms = contrasts.design(incumbent, control)
        result.update(
            control=control, experiment_index=previous.get("experiment_index", -1)
        )
        if control == "review":
            # Prioritize usable records, not answers, for all four paired controls.
            ready = [
                {"source_id": x["source_id"], "receipt_only": True}
                for x in contrasts.receipts(
                    live.STATE / "ledger.db", request["generation"]
                )
            ]
    elif "shortlist" in request:
        candidate = live.Recipe.parse(dumps(request["shortlist"]))
        changes = [
            k for k, v in asdict(candidate).items() if getattr(incumbent, k) != v
        ]
        if len(changes) != 1 or changes[0] not in live.ONLINE_FIELDS:
            raise ValueError("invalid shortlisted strategy")
        arms = {"incumbent": incumbent, "proposed": candidate}
        result.update(
            prior_trial=request["prior_trial"],
            fields=changes,
            experiment_index=previous["experiment_index"],
        )
    else:
        arms = propose(fleet, request, incumbent, train, ready, weak, budget, result)
        if incumbent.enhanced:
            arms.pop("random", None)
    rollout = None
    if len({(x.teacher, x.exploration) for x in arms.values()}) > 1:
        result["retry_trials"] = {}

        def rollout(name, records, seed, block, recipe):
            budget.phase("retry_material", arm=name, seed=seed, step=block)
            stats = result["retry_trials"].setdefault(
                f"{name}/{seed}", {"calls": 0, "tokens": 0, "rescued": 0}
            )
            return retry_material(
                request,
                cfg,
                records,
                seed,
                block,
                weak,
                recipe,
                material_fleet,
                budget,
                stats,
            )

    if incumbent.native_learning:
        stage_cache(Path("/hf"), Path("/tmp/shadow-hf"))
        # Native admission needs AutoProcessor before TrainerSession._load.
        # Use the same patch order and GC policy as the training runtime.
        os.environ["UNSLOTH_GC_KEEP_LAYERS"] = "0"
        import unsloth  # noqa: F401

    sets = training_sets(request, cfg, opts, train, ready, weak, arms, rollout=rollout)
    if "strategy_id" in request:
        result["training_digest"] = _strategy_prefix(
            request, cfg, opts, train, ready, weak, arms, sets, previous
        )
    if control == "review":
        contrasts.compare_review(
            request,
            train,
            opts,
            fleet,
            budget,
            sets,
            live.STATE,
            result,
            native_cfg=cfg if incumbent.native_learning else None,
        )
    seeds = opts["train_seeds"]
    result.update(
        arms={k: asdict(v) for k, v in arms.items()},
        effective_learning_rates={k: v.actual_lr() for k, v in arms.items()},
        train_seeds=seeds,
        eval_seeds=opts["eval_seeds"],
        paired_eval_seeds={
            str(seed): (
                opts["eval_seeds"] if incumbent.learning_v3 else opts["eval_seeds"][i]
            )
            for i, seed in enumerate(seeds)
        },
        steps=opts["steps"],
        trials=[],
    )
    # A changed policy must actually affect both training seeds.
    if control:
        for seed in seeds:
            if len(
                {trial_fingerprint(sets[name, seed], arm) for name, arm in arms.items()}
            ) != len(arms):
                result.update(status="diagnostic", reason="proposal_has_no_effect")
                return
    for name in list(arms):
        if name != "incumbent" and any(
            trial_fingerprint(sets[name, seed], arms[name])
            == trial_fingerprint(sets["incumbent", seed], incumbent)
            for seed in seeds
        ):
            del arms[name]
    if not control and "proposed" not in arms:
        result.update(status="unchanged", reason="proposal_has_no_effect")
        return
    budget.phase("loading_parent")
    if not incumbent.native_learning:
        stage_cache(Path("/hf"), Path("/tmp/shadow-hf"))
    session = TrainerSession(folder, cfg, cfg["seed"], lineage="shadow")
    if incumbent.native_learning:
        from .numeric_objective import NumericObjective

        session.numeric_objective = NumericObjective(train)
    session.long_window_enabled = any(arm.long_window for arm in arms.values())
    checkpoints = {}
    if incumbent.enhanced:
        budget.phase("parent_score")
        parent_rows = score(fleet, parent, dev_b or dev_a, opts, budget)
        result["parent_credit"] = mean(r["score"] for r in parent_rows)
        result["observed"] = {}
    costs, scores = defaultdict(float), defaultdict(list)
    paired_rows = defaultdict(dict)
    for i, seed in enumerate(seeds):
        # Reverse the order on the second seed to reduce warm-up bias.
        for name in list(arms) if not i else list(reversed(arms)):
            recipe = arms[name]
            budget.phase("training", arm=name, seed=seed)
            if not budget.journal:
                session.start(parent)
                train_runtime_seed(seed)
            key = parent
            for step, examples in enumerate(sets[name, seed], 1):
                budget.phase("training", arm=name, seed=seed, step=step)
                child = digest(
                    [
                        "shadow",
                        key,
                        name,
                        seed,
                        step,
                        asdict(recipe),
                        [x.key() for x in examples],
                    ]
                )
                if (
                    budget.journal
                    and step == 1
                    and not (budget.journal.path / "steps" / f"{child}.json").exists()
                ):
                    session.start(parent)
                    train_runtime_seed(seed)
                metrics = budget.update(
                    session,
                    examples,
                    recipe.actual_lr(),
                    key=child,
                    parent=key,
                    metadata={
                        "loss_profile": live.reasoning.PROFILE,
                        "recipe": asdict(recipe),
                        "trial": request["generation"],
                        "reference_key": parent,
                        **(
                            {
                                "strategy_probe": {
                                    "field": factor,
                                    "previous": getattr(incumbent, factor),
                                }
                            }
                            if name != "incumbent"
                            and not control
                            and (
                                factor := next(
                                    (
                                        k
                                        for k in live.ONLINE_FIELDS
                                        if getattr(recipe, k) != getattr(incumbent, k)
                                    ),
                                    None,
                                )
                            )
                            in live.CONDITIONAL_FIELDS
                            else {}
                        ),
                        "arm": name,
                        "train_seed": seed,
                    },
                )
                if incumbent.enhanced:
                    observed = result["observed"].setdefault(f"{name}/{seed}", {})
                    for field in (
                        "tokens",
                        "windowed_examples",
                        "field_loss_examples",
                        "numeric_distance_examples",
                        "pair_examples",
                        "kd_examples",
                        "strategy_weight_changes",
                        "thinking_examples",
                        "long_window_examples",
                        "long_window_fallback",
                        "clipped",
                    ):
                        observed[field] = observed.get(field, 0) + (metrics or {}).get(
                            field, 0
                        )
                retire_intermediate(folder, parent, key)
                key = child
                budget.check()
            export_adapter(folder, key, cfg)
            checkpoints[name, seed] = key
            budget.phase(
                "confirmation" if stage == "B" else "screening", arm=name, seed=seed
            )
            paired_opts = (
                opts
                if incumbent.learning_v3
                else dict(opts, eval_seeds=[opts["eval_seeds"][i]])
            )
            rows = score(fleet, key, dev_a, paired_opts, budget)
            if dev_b is None:
                paired_rows[name][seed] = rows
            scores[name].extend(rows)
            costs[name] += sum(row["tokens"] for row in rows)
            result["trials"].append(
                {
                    "arm": name,
                    "seed": seed,
                    "stage": stage,
                    "key": key,
                    "score": mean(r["score"] for r in rows),
                    "cells": len(rows),
                }
            )
    if (
        incumbent.learning_v3
        and not control
        and len({r.numeric_distance for r in arms.values()}) > 1
    ) and any(
        not result["observed"][f"{name}/{seed}"]["numeric_distance_examples"]
        for name, arm in arms.items()
        if arm.numeric_distance
        for seed in seeds
    ):
        result.update(status="unchanged", reason="numeric_objective_unobserved")
        return
    if incumbent.native_learning and not control:
        changed = [
            k
            for k in live.ONLINE_FIELDS
            if getattr(incumbent, k) != getattr(arms["proposed"], k)
        ]
        if len(changed) != 1:
            raise ValueError("expected a single observed intervention")
        field = changed[0]
        result["intervention"] = field
        if field in live.CONDITIONAL_FIELDS:
            for seed in seeds:
                seen = result["observed"][f"proposed/{seed}"]
                if field == "max_grad_norm":
                    observed = any(
                        result["observed"][f"{name}/{seed}"]["clipped"]
                        for name in ("incumbent", "proposed")
                    )
                else:
                    observed = seen["strategy_weight_changes"] > 0
                if not observed:
                    result.update(status="unchanged", reason="intervention_unobserved")
                    return
    if stage == "B":
        # The challenger was chosen at 64 updates. No ranking, tie-break,
        # or selection among treatments may inspect confirmation scores.
        challenger = "proposed"
    else:
        ranking = {}
        for name in arms:
            changes = (detailed_deltas if incumbent.enhanced else skill_deltas)(
                scores["incumbent"], scores[name]
            )
            utility = (
                strategy_experiment.objectives(scores[name])["joint"]
                if incumbent.learning_v3
                else mean(row["score"] for row in scores[name])
            )
            ranking[name] = utility - regression_cost(changes)
        result["screening_utility"] = ranking
        if control:
            result.update(
                status="diagnostic",
                control_means={
                    k: mean(r["score"] for r in rows) for k, rows in scores.items()
                },
                control_deltas={
                    k: detailed_deltas(scores["incumbent"], rows)
                    for k, rows in scores.items()
                },
            )
            if control in contrasts.FACTORS:
                result["interaction"] = contrasts.interaction(scores)
            return
        challenger = max(
            (n for n in arms if n != "incumbent"), key=lambda n: (ranking[n], -costs[n])
        )
        result["screened"] = challenger
    # Native proposals have a single crossed panel at each horizon. Only
    # legacy comparisons perform a second pass on the other 32 tasks.
    for i, seed in enumerate(seeds if dev_b is not None else ()):
        for name in ("incumbent", challenger):
            budget.phase("confirmation", arm=name, seed=seed)
            key = checkpoints[name, seed]
            rows = score(
                fleet,
                key,
                dev_b,
                opts
                if incumbent.learning_v3
                else dict(opts, eval_seeds=[opts["eval_seeds"][i]]),
                budget,
            )
            paired_rows[name][seed] = rows
            result["trials"].append(
                {
                    "arm": name,
                    "seed": seed,
                    "stage": "B",
                    "key": key,
                    "score": mean(r["score"] for r in rows),
                    "cells": len(rows),
                }
            )
    comparison, accept = confirm(paired_rows["incumbent"], paired_rows[challenger])
    changes = skill_deltas(
        [r for rows in paired_rows["incumbent"].values() for r in rows],
        [r for rows in paired_rows[challenger].values() for r in rows],
    )
    comparison.update(
        skill_deltas=changes,
        retained_gain=comparison["delta"] - regression_cost(changes),
    )
    if incumbent.enhanced:
        details = detailed_deltas(
            *(
                [r for batch in paired_rows[name].values() for r in batch]
                for name in ("incumbent", challenger)
            )
        )
        comparison.update(
            detailed_deltas=details,
            retained_gain=comparison["delta"] - regression_cost(details),
        )
        result["credit_gain"] = {
            name: mean(r["score"] for rows in paired_rows[name].values() for r in rows)
            - result["parent_credit"]
            for name in paired_rows
        }
    reason = admission_reason(comparison) if incumbent.enhanced else None
    if reason:
        result["reason"] = reason
    accept = accept and comparison["retained_gain"] > 0 and not reason
    if incumbent.learning_v3:
        trial = strategy_experiment.PairedTrial(tuple(seeds), tuple(opts["eval_seeds"]))
        assessment = strategy_experiment.compare_strategies(
            paired_rows["incumbent"], paired_rows[challenger], trial
        )
        comparison["joint_objectives"] = assessment
        if incumbent.native_learning and stage == "A" and opts["steps"] == 64:
            from .native_meta import effects

            result["screening_effects"] = effects(
                parent,
                opts["steps"],
                train,
                sets,
                challenger,
                paired_rows,
                trial,
                split=result["evaluation_split"],
            )
        # Reject or defer only the proposed policy. The online learner never waits.
        result.pop("reason", None)
        delta = assessment["changes"]
        reason = None
        if not assessment["pareto_gain"]:
            reason = "tradeoff_or_no_joint_gain"
        elif not assessment["replicated"]:
            reason = "seed_disagreement"
        elif delta["joint"] + min(0, delta["other"]) <= 0:
            reason = "other_skills_regressed"
        elif opts["steps"] >= 128 and assessment["paired"]["lower"] <= 0:
            reason = "insufficient_evidence"
        if reason:
            result["reason"] = reason
        accept = reason is None
        result["joint_gain"] = {
            name: assessment["candidate" if name == challenger else "incumbent"][
                "joint"
            ]
            - strategy_experiment.objectives(parent_rows)["joint"]
            for name in paired_rows
        }
    budget.check()
    result.update(
        comparison=comparison,
        status="adopted" if accept else "unchanged",
        winner=asdict(arms[challenger] if accept else incumbent),
    )

    if incumbent.enhanced:
        treatment = arms[challenger]
        if reason and reason.startswith("insufficient_"):
            result["status"] = "insufficient"
        if treatment.long_window or treatment.direct_only:
            # Diagnostic controls cannot remove reasoning or expand live VRAM.
            result.update(status="diagnostic", winner=asdict(incumbent))
        elif accept and opts["steps"] < 128:
            result.update(
                status="shortlisted",
                shortlist=asdict(treatment),
                winner=asdict(incumbent),
            )


def train_runtime_seed(seed):
    # The optimizer and RNG are restored as a unit. Only the experiment seed changes.
    from rsi.train._runtime import seed_everything

    seed_everything(seed)


def compare():
    """One request, one isolated trial. A failure has no authority on the mainline."""
    request = read(live.META / "request.json")
    opts = live.settings()["meta"]
    if request["recipe"].get("enhanced"):
        role = request.get("role", "strategy")
        steps = request.get("steps", 16 if role == "strategy" else 4)
        if steps not in (
            (16, 32, 64, 128)
            if role == "strategy" and not request.get("control")
            else (4,)
        ):
            raise ValueError("invalid trial horizon")
        opts = dict(
            opts,
            steps=steps,
            max_gpu_hours_per_seed=max(
                opts["max_gpu_hours_per_seed"],
                request.get("initial_budget", request["budget"]) / 3600 * 0.35,
            ),
        )
    budget = Budget(request, opts)
    generation = request["generation"]
    role = request.get("role", "strategy")
    is_strategy = role == "strategy"
    decision = {
        "generation": generation,
        "parent_recipe": digest(request["recipe"]),
        "parent": request["key"],
        "winner": request["recipe"],
        "status": "incomplete",
        "budget": budget.limit,
        "role": role,
    }
    if not is_strategy:
        decision.pop("winner")
        decision.update(
            candidate_key=request.get("candidate_key"),
            incumbent_key=request.get("incumbent_key"),
            winner_key=request.get("incumbent_key"),
        )
    if "strategy_experiment" in request:
        decision.update(
            strategy_experiment=request["strategy_experiment"], steps=request["steps"]
        )
    if "strategy_id" in request:
        decision.update(strategy_id=request["strategy_id"], steps=request["steps"])
    decision.update(budget.ids)
    try:
        if request.get("code") != live.version():
            raise IncompatibleTrial("unidentified or incompatible trial build")
        if request.get("trial_id"):
            budget.resume(Journal(TRIALS, request, opts))
            workspace = nullcontext(budget.journal.folder)
        else:
            workspace = tempfile.TemporaryDirectory(dir=TRIALS, prefix="trial-")
        with workspace as tmp:
            budget.check()
            _run(request, config(), opts, budget, Path(tmp), decision)
        budget.charge()
        budget.check()
    except Exception as exc:  # noqa: BLE001 - record every failed trial, including GPU errors
        traceback.print_exc()
        budget.charge()
        decision.update(status="incomplete", reason=type(exc).__name__)
        # An in-flight call may report its own timeout before check() runs.
        if isinstance(exc, ArmBudgetExhausted) or budget.arm_exhausted():
            decision.update(status="insufficient", reason="arm_budget_exhausted")
        elif budget.journal and (
            isinstance(exc, TimeoutError)
            or budget.cost() >= budget.limit
            or (live.STATE / "stop").exists()
            or (live.META / "yield.json").exists()
        ):
            decision["status"] = "paused"
        if is_strategy:
            decision["winner"] = request["recipe"]
        else:
            decision["winner_key"] = request.get("incumbent_key")
    cost = budget.cost()
    receipt = dict(budget.snapshot(), total_gpu_seconds=budget.previous + cost)
    decision.update(
        gpu_seconds=cost,
        **receipt,
        time=time.time(),
    )
    if budget.journal:
        write(budget.journal.path / "cost.json", receipt)
    if not budget.arm_cost_complete:
        for effect in decision.get("teaching_effect", {}).values():
            effect["gain_per_gpu_hour"] = None
    if decision.get("credit_gain"):
        decision["gain_per_gpu_hour"] = {}
        decision["gain_objective"] = "joint" if "joint_gain" in decision else "mean"
        for arm, gain in decision.get("joint_gain", decision["credit_gain"]).items():
            seconds = sum(t for (name, _), t in budget.spent.items() if name == arm)
            decision["gain_per_gpu_hour"][arm] = (
                gain * 3600 / seconds if budget.arm_cost_complete and seconds else None
            )
    prefix = "" if is_strategy else f"{role}-" if role in ROLES else "invalid-"
    if "strategy_experiment" in request:
        prefix = f"e8-{request['steps']}-"
    elif "strategy_id" in request:
        prefix = f"strategy-{request['steps']}-"
    write(live.META / f"trial-{prefix}{generation:09}.json", decision)
    if read(live.META / "request.json") == request:
        name = "decision.json" if is_strategy else "role-decision.json"
        if "trial_id" in request:
            name = "slice-result.json"
        write(live.META / name, decision)
        write(
            live.META / "progress.json",
            {
                "generation": generation,
                "role": role,
                "stage": decision["status"],
                "gpu_seconds": decision["gpu_seconds"],
                "total_gpu_seconds": decision["total_gpu_seconds"],
                "arm_cost_complete": decision["arm_cost_complete"],
                **budget.ids,
                "time": time.time(),
            },
        )
    return decision
