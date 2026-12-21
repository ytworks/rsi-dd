"""Bounded paired trials on GPU 4 with a dedicated development replica on GPU 3.

Strategy trials select a recipe. Role trials select a teacher or planner.
Neither the trial adapters nor the development replies enter the stream.
"""

from __future__ import annotations

import json
import math
import random
import shutil
import tempfile
import time
import traceback
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from rsi.store.schemas import derive_seed

from . import contrasts, live
from .common import SKILLS, config, digest, dumps, read, write
from .curriculum import proposal_task
from .data import load
from .evaluation import measure, paired, task_set
from .inference import Fleet, validate_key, wait_for_servers
from .prepare import stage_cache
from .session import TrainerSession, export_adapter
from .stream import TrainStream
from .syllabus import PRIMARY
from .tasks import MedChemFamily, unique
from .teaching_effect import ROLES, compare_roles, role_keys

TRIALS = Path("/trials")


class Budget:
    """Charge both dedicated cards for the entire time, including setup and errors."""

    def __init__(self, request, opts):
        self.generation = request["generation"]
        self.role = request.get("role", "strategy")
        self.start = time.monotonic()
        self.limit = float(request["budget"])
        self.per_arm = opts["max_gpu_hours_per_seed"] * 3600
        self.spent = defaultdict(float)
        self.current = None
        self.since = self.start

    def cost(self):
        return 2 * (time.monotonic() - self.start)

    def check(self):
        remaining = self.limit - self.cost()
        if self.current:
            left = self.per_arm - self.spent[self.current]
            remaining = min(remaining, left - 2 * (time.monotonic() - self.since))
        if (
            not math.isfinite(remaining)
            or remaining <= 0
            or (live.STATE / "stop").exists()
        ):
            raise TimeoutError("shadow trial interrupted or exhausted")
        return time.time() + remaining / 2

    def phase(self, stage, *, arm=None, seed=None, **detail):
        if self.current:
            self.check()
            self.spent[self.current] += 2 * (time.monotonic() - self.since)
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


def alternatives(recipe, ready):
    available = {row.get("origin") for row in ready}
    has_turn = any("turn" in row.get("recipe", {}) for row in ready)
    return {
        k: [x for x in recipe.choices()[k] if x != getattr(recipe, k)]
        for k in (*live.ONLINE_FIELDS, "long_window", "direct_only")
        if not (
            (k in ("direct_only", "long_window") and not (recipe.enhanced and has_turn))
            or (
                k == "critic"
                and not any("review" in x.get("recipe", {}) for x in ready)
            )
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


def candidates(recipe, options, reply, seed):
    if reply.get("truncated"):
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


def experiment_options(recipe, ready, previous):
    """Interleave targeted one-factor trials with free model proposals."""
    options = alternatives(recipe, ready)
    rotation = ("trace_mass", "thought_slots", "objective", "targets", None)
    if recipe.enhanced:
        rotation = (
            "field_loss",
            "primary_first",
            "stagger_anchors",
            "recover_forecasts",
            "structure_practice",
            "short_series",
            "numeric_practice",
            "targets",
            None,
            "critic",
            "direct_only",
            "long_window",
            "cost_weight",
            "recovery_weight",
            "max_grad_norm",
            "lr",
            "trace_mass",
            "objective",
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


def propose(fleet, request, incumbent, train, ready, weak, budget, result):
    generation = request["generation"]
    seed = derive_seed("propose", generation, request["key"])
    scores = {k: weak[k] for k in SKILLS}
    # Only approved knobs and aggregate results of earlier completed comparisons.
    previous = live.optional(live.META / "decision.json", {})
    if "trace_mass" in request["recipe"]:
        index, options = experiment_options(incumbent, ready, previous)
        result.update(experiment_index=index, fields=list(options))
    else:
        options = alternatives(incumbent, ready)
    history = []
    if previous.get("status") in ("adopted", "unchanged"):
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
        + dumps(asdict(incumbent))
        + ". trace_mass controls verified reasoning loss per native turn. "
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
    """Use the same 16 source groups per step across policies, without replacement."""
    rng = random.Random(seed)
    sources = {x["group"]: x for x in train}
    queued = {row["source_id"] for row in ready if row.get("source_id") in sources}
    # Only a snapshot of the queue is used. Do not consume items on the mainline.
    preferred = sorted(queued)
    fallback = sorted(set(sources) - queued)
    rng.shuffle(preferred)
    rng.shuffle(fallback)
    groups = (preferred + fallback)[: 16 * n]
    if len(groups) != 16 * n:
        raise ValueError("insufficient distinct training sources for the trial")
    rng.shuffle(groups)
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


def training_sets(request, cfg, opts, train, ready, weak, arms):
    """Materialize A/B training plans before measuring any of their scores."""
    result = {}
    for seed in opts["train_seeds"]:
        batches = list(shared_batches(train, ready, seed, opts["steps"]))
        for name, recipe in arms.items():
            steps = []
            cursor = {}
            for i, (records, items) in enumerate(batches):
                stream = TrainStream(dict(cfg, seed=seed), records)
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
            recipe.lr,
            recipe.targets,
            recipe.max_grad_norm,
            recipe.field_loss,
            recipe.primary_first,
            recipe.long_window,
            [
                [
                    [x.key() for x in batch],
                    live.reasoning.example_masses(batch, recipe.objective),
                    recipe.trace_mass if any(x.sampled_ids for x in batch) else None,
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
    return rows


def _run(request, cfg, opts, budget, folder, result):
    parent = request["key"]
    validate_key(parent)
    incumbent = live.Recipe.parse(dumps(request["recipe"]))
    budget.phase("preparing")
    train = load(live.INPUT, "train", cfg)
    dev = load(live.INPUT, "meta_dev", cfg)
    if {x["group"] for x in train} & {x["group"] for x in dev}:
        raise ValueError("development cohort overlaps training data")
    dev_a, dev_b = split_dev(dev, cfg["seed"])
    if len(set(opts["train_seeds"])) != 2 or len(set(opts["eval_seeds"])) != 2:
        raise ValueError("expected two distinct training and evaluation seeds")
    role = request.get("role", "strategy")
    if role not in (*ROLES, "strategy"):
        raise ValueError("unknown trial role")
    teachers = role_keys(request) if role in ROLES else {}
    for key in {parent, *teachers.values()} - {"M0"}:
        (folder / key).symlink_to(live.CKPT / key, target_is_directory=True)
    fleet = Fleet(cfg, folder, Path("/tmp/shadow"))
    fleet.urls = ["http://vllm3:8000/v1"]
    fleet.limit = cfg["eval_concurrency"]
    wait_for_servers(fleet, timeout=min(1500, budget.check() - time.time()))
    if teachers:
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
    ready = list(_ready(train))
    weak = live.latest_weak()
    budget.phase("proposal")
    previous = live.optional(live.META / "decision.json", {})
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
            experiment_index=read(live.META / "decision.json")["experiment_index"],
        )
    else:
        arms = propose(fleet, request, incumbent, train, ready, weak, budget, result)
        if incumbent.enhanced:
            arms.pop("random", None)
    sets = training_sets(request, cfg, opts, train, ready, weak, arms)
    if control == "review":
        contrasts.compare_review(
            request, train, opts, fleet, budget, sets, live.STATE, result
        )
    seeds = opts["train_seeds"]
    result.update(
        arms={k: asdict(v) for k, v in arms.items()},
        train_seeds=seeds,
        eval_seeds=opts["eval_seeds"],
        paired_eval_seeds={
            str(seed): opts["eval_seeds"][i] for i, seed in enumerate(seeds)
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
    stage_cache(Path("/hf"), Path("/tmp/shadow-hf"))
    session = TrainerSession(folder, cfg, cfg["seed"], lineage="shadow")
    session.long_window_enabled = any(arm.long_window for arm in arms.values())
    checkpoints = {}
    if incumbent.enhanced:
        budget.phase("parent_score")
        parent_rows = score(fleet, parent, dev_b, opts, budget)
        result["parent_credit"] = mean(r["score"] for r in parent_rows)
        result["observed"] = {}
    costs, scores = defaultdict(float), defaultdict(list)
    for i, seed in enumerate(seeds):
        # Reverse the order on the second seed to reduce warm-up bias.
        for name in list(arms) if not i else list(reversed(arms)):
            recipe = arms[name]
            budget.phase("training", arm=name, seed=seed)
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
                metrics = session.train_step(
                    examples,
                    live.reasoning.learning_rate(recipe.lr),
                    key=child,
                    parent=key,
                    metadata={
                        "loss_profile": live.reasoning.PROFILE,
                        "recipe": asdict(recipe),
                        "trial": request["generation"],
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
                        "primary_first_examples",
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
            budget.phase("screening", arm=name, seed=seed)
            paired_opts = dict(opts, eval_seeds=[opts["eval_seeds"][i]])
            rows = score(fleet, key, dev_a, paired_opts, budget)
            scores[name].extend(rows)
            costs[name] += sum(row["tokens"] for row in rows)
            result["trials"].append(
                {
                    "arm": name,
                    "seed": seed,
                    "stage": "A",
                    "key": key,
                    "score": mean(r["score"] for r in rows),
                    "cells": len(rows),
                }
            )
    ranking = {}
    for name in arms:
        changes = (detailed_deltas if incumbent.enhanced else skill_deltas)(
            scores["incumbent"], scores[name]
        )
        ranking[name] = mean(row["score"] for row in scores[name]) - regression_cost(
            changes
        )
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
    on_b = defaultdict(dict)
    for i, seed in enumerate(seeds):
        for name in ("incumbent", challenger):
            budget.phase("confirmation", arm=name, seed=seed)
            key = checkpoints[name, seed]
            rows = score(
                fleet,
                key,
                dev_b,
                dict(opts, eval_seeds=[opts["eval_seeds"][i]]),
                budget,
            )
            on_b[name][seed] = rows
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
    comparison, accept = confirm(on_b["incumbent"], on_b[challenger])
    changes = skill_deltas(
        [r for rows in on_b["incumbent"].values() for r in rows],
        [r for rows in on_b[challenger].values() for r in rows],
    )
    comparison.update(
        skill_deltas=changes,
        retained_gain=comparison["delta"] - regression_cost(changes),
    )
    if incumbent.enhanced:
        details = detailed_deltas(
            *(
                [r for batch in on_b[name].values() for r in batch]
                for name in ("incumbent", challenger)
            )
        )
        comparison.update(
            detailed_deltas=details,
            retained_gain=comparison["delta"] - regression_cost(details),
        )
        result["credit_gain"] = {
            name: mean(r["score"] for rows in on_b[name].values() for r in rows)
            - result["parent_credit"]
            for name in on_b
        }
    accept = accept and comparison["retained_gain"] > 0
    budget.check()
    result.update(
        comparison=comparison,
        status="adopted" if accept else "unchanged",
        winner=asdict(arms[challenger] if accept else incumbent),
    )

    if incumbent.enhanced:
        treatment = arms[challenger]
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
            (16, 32, 128) if role == "strategy" and not request.get("control") else (4,)
        ):
            raise ValueError("invalid trial horizon")
        opts = dict(
            opts,
            steps=steps,
            max_gpu_hours_per_seed=max(
                opts["max_gpu_hours_per_seed"], request["budget"] / 3600 * 0.35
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
    try:
        with tempfile.TemporaryDirectory(dir=TRIALS, prefix="trial-") as tmp:
            _run(request, config(), opts, budget, Path(tmp), decision)
        budget.check()
    except Exception as exc:  # noqa: BLE001 - record every failed trial, including GPU errors
        traceback.print_exc()
        decision.update(status="incomplete", reason=type(exc).__name__)
        if is_strategy:
            decision["winner"] = request["recipe"]
        else:
            decision["winner_key"] = request.get("incumbent_key")
    if budget.current:
        budget.spent[budget.current] += 2 * (time.monotonic() - budget.since)
    decision.update(
        gpu_seconds=budget.cost(),
        arm_gpu_seconds=[
            {"arm": arm, "seed": seed, "seconds": cost}
            for (arm, seed), cost in budget.spent.items()
        ],
        time=time.time(),
    )
    if decision.get("credit_gain"):
        decision["gain_per_gpu_hour"] = {
            arm: gain
            * 3600
            / max(
                1,
                sum(
                    seconds
                    for (name, _), seconds in budget.spent.items()
                    if name == arm
                ),
            )
            for arm, gain in decision["credit_gain"].items()
        }
    prefix = "" if is_strategy else f"{role}-" if role in ROLES else "invalid-"
    write(live.META / f"trial-{prefix}{generation:09}.json", decision)
    if read(live.META / "request.json") == request:
        name = "decision.json" if is_strategy else "role-decision.json"
        write(live.META / name, decision)
        write(
            live.META / "progress.json",
            {
                "generation": generation,
                "role": role,
                "stage": decision["status"],
                "gpu_seconds": decision["gpu_seconds"],
                "time": time.time(),
            },
        )
    return decision
