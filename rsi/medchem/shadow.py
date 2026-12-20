"""Bounded paired trials on GPU 4 with a dedicated development replica on GPU 3.

Strategy trials select a recipe. Role trials select a teacher or planner.
Neither the trial adapters nor the development replies enter the stream.
"""

from __future__ import annotations

import json
import math
import random
import tempfile
import time
import traceback
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from rsi.store.schemas import derive_seed

from . import live
from .common import SKILLS, config, digest, dumps, read, write
from .curriculum import proposal_task
from .data import load
from .evaluation import measure, paired, task_set
from .inference import Fleet, validate_key, wait_for_servers
from .prepare import stage_cache
from .session import TrainerSession, export_adapter
from .stream import TrainStream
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
    return {
        k: [x for x in recipe.choices()[k] if x != getattr(recipe, k)]
        for k in live.ONLINE_FIELDS
        if not (
            (k == "repair_slots" and "revision" not in available)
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


def propose(fleet, request, incumbent, train, ready, weak, budget):
    generation = request["generation"]
    seed = derive_seed("propose", generation, request["key"])
    options = alternatives(incumbent, ready)
    scores = {k: weak[k] for k in SKILLS}
    # Only approved knobs and aggregate results of earlier completed comparisons.
    previous = live.optional(live.META / "decision.json", {})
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
            [x for x in ready if x["source_id"] in selected],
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
                steps.append(examples)
            result[name, seed] = steps
    return result


def trial_fingerprint(steps, recipe):
    return digest([recipe.lr, [[x.key() for x in batch] for batch in steps]])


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
    arms = propose(fleet, request, incumbent, train, ready, weak, budget)
    sets = training_sets(request, cfg, opts, train, ready, weak, arms)
    seeds = opts["train_seeds"]
    result.update(
        arms={k: asdict(v) for k, v in arms.items()},
        train_seeds=seeds,
        eval_seeds=opts["eval_seeds"],
        steps=opts["steps"],
        trials=[],
    )
    # A changed policy must actually change the data or learning rate for both seeds.
    for name in list(arms):
        if name != "incumbent" and any(
            trial_fingerprint(sets[name, seed], arms[name])
            == trial_fingerprint(sets["incumbent", seed], incumbent)
            for seed in seeds
        ):
            del arms[name]
    if "proposed" not in arms:
        result.update(status="unchanged", reason="proposal_has_no_effect")
        return
    budget.phase("loading_parent")
    stage_cache(Path("/hf"), Path("/tmp/shadow-hf"))
    session = TrainerSession(folder, cfg, cfg["seed"], lineage="shadow")
    checkpoints = {}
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
                session.train_step(
                    examples,
                    live.reasoning.learning_rate(recipe.lr),
                    key=child,
                    parent=key,
                    metadata={
                        "loss_profile": live.reasoning.PROFILE,
                        "trial": request["generation"],
                        "arm": name,
                        "train_seed": seed,
                    },
                )
                key = child
                budget.check()
            export_adapter(folder, key, cfg)
            checkpoints[name, seed] = key
            budget.phase("screening", arm=name, seed=seed)
            rows = score(fleet, key, dev_a, opts, budget)
            scores[name].extend(row["score"] for row in rows)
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
    challenger = max(
        (name for name in arms if name != "incumbent"),
        key=lambda name: (mean(scores[name]), -costs[name]),
    )
    result["screened"] = challenger
    on_b = defaultdict(dict)
    for seed in seeds:
        for name in ("incumbent", challenger):
            budget.phase("confirmation", arm=name, seed=seed)
            key = checkpoints[name, seed]
            rows = score(fleet, key, dev_b, opts, budget)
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
    budget.check()
    result.update(
        comparison=comparison,
        status="adopted" if accept else "unchanged",
        winner=asdict(arms[challenger] if accept else incumbent),
    )


def train_runtime_seed(seed):
    # The optimizer and RNG are restored as a unit. Only the experiment seed changes.
    from rsi.train._runtime import seed_everything

    seed_everything(seed)


def compare():
    """One request, one isolated trial. A failure has no authority on the mainline."""
    request = read(live.META / "request.json")
    opts = live.settings()["meta"]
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
