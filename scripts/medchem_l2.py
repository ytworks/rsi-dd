"""Offline, evaluator-side analysis of the predeclared MedChem Level 2 experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

PRIMARY = {
    "l2a": "gain_G6_minus_gain_M0",
    "l2b": "G6_minus_matched_M0",
    "l2c": "evolved_minus_fixed_depth3",
}
OBSERVE = (0, 3, 6)
BRANCH = range(1, 7)
SKILLS = {"structure", "rationale", "ranking", "prediction"}
COSTS = ("train", "rollout", "search", "overhead", "extra_match")
DRAWS = 4000


def template():
    return {
        "schema": "MedChem-Local-v3/l2_holdout/1",
        "primary": PRIMARY,
        "parents": {str(g): "" for g in range(7)},
        "policies": {"fixed": "", "evolved": "", "random": ""},
        "suite": "",
        "cohort": [],
        "inference_seeds": [],
        "train_seeds": {"l2a": [1, 2, 3], "l2b": [1, 2, 3], "l2c": [1, 2]},
        "budget_gpu_s": 90000,
        "tolerance_gpu_s": 60,
        "bootstrap_seed": 12345,
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(x):
    return type(x) is int and x >= 0


def amount(x):
    require(type(x) in (int, float) and math.isfinite(x) and x >= 0, "invalid amount")
    return x


def label(x):
    return isinstance(x, str) and bool(x.strip())


def digest(spec):
    raw = json.dumps(spec, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def register(spec):
    defaults = template()
    require(set(spec) == set(defaults), "unknown or missing plan fields")
    require(
        spec["schema"] == defaults["schema"] and spec["primary"] == PRIMARY,
        "wrong protocol",
    )
    for field in ("parents", "policies", "train_seeds"):
        values = spec[field]
        require(values.keys() == defaults[field].keys(), f"incomplete {field}")
        if field != "train_seeds":
            require(
                all(map(label, values.values()))
                and len(set(values.values())) == len(values),
                field,
            )
    require(label(spec["suite"]) and integer(spec["bootstrap_seed"]), "suite or RNG")
    require(
        0 <= amount(spec["tolerance_gpu_s"]) <= 0.05 * amount(spec["budget_gpu_s"])
        and spec["budget_gpu_s"] > 0,
        "budget tolerance must be at most 5%",
    )
    for seeds in [spec["inference_seeds"], *spec["train_seeds"].values()]:
        require(
            isinstance(seeds, list)
            and seeds
            and all(map(integer, seeds))
            and len(seeds) == len(set(seeds)),
            "invalid or duplicate seed",
        )
    tasks = spec["cohort"]
    require(len(tasks) >= 2, "need at least two independent sources")
    for task in tasks:
        require(
            set(task) == {"t", "group", "skills"}
            and label(task["t"])
            and label(task["group"])
            and task["skills"]
            and set(task["skills"]) <= SKILLS
            and len(task["skills"]) == len(set(task["skills"])),
            "invalid cohort",
        )
    for name in ("t", "group"):
        require(
            len({task[name] for task in tasks}) == len(tasks),
            "duplicate task or source",
        )
    return {"sha256": digest(spec), "spec": spec}


class Key(NamedTuple):
    measure: str
    generation: int
    seed: int | None
    arm: str
    depth: int = 1


def trials(spec):
    for g in OBSERVE:
        yield Key("base", g, None, "before", 0)
        for seed in spec["train_seeds"]["l2a"]:
            yield Key("l2a", g, seed, "after")
        for seed in spec["train_seeds"]["l2b"]:
            yield Key("l2b", g, seed, "student")
            if g:
                yield Key("l2b", g, seed, "matched")
    for g in BRANCH:
        for seed in spec["train_seeds"]["l2c"]:
            for depth in (1, 3):
                for arm in ("evolved", "fixed", "random"):
                    yield Key("l2c", g, seed, arm, depth)


def header(plan, k):
    spec = plan["spec"]
    parent = spec["parents"][str(k.generation)]
    base = spec["parents"]["0"]
    policy = {"l2a": "evolved", "l2b": "fixed"}.get(k.measure, k.arm)
    return {
        **k._asdict(),
        "plan": plan["sha256"],
        "suite": spec["suite"],
        "parent": base if k.measure == "l2b" else parent,
        "policy": spec["policies"].get(policy),
        "teacher": parent
        if k.arm == "student"
        else base
        if k.arm == "matched"
        else None,
    }


def evaluate_cells(cells, tasks, seeds):
    """Accept score_reply records. Never export private task or source identifiers."""
    cost, data = Counter(), {}
    for cell in cells:
        key = group, seed = cell["group"], cell["seed"]
        require(
            group in tasks
            and integer(seed)
            and seed in seeds
            and cell["t"] == tasks[group]["t"]
            and key not in data,
            "unpaired or duplicate cell",
        )
        scores = cell["components"]
        require(
            set(scores) == set(tasks[group]["skills"])
            and all(amount(x) <= 1 for x in scores.values())
            and math.isclose(
                amount(cell["score"]), fmean(scores.values()), abs_tol=1e-12
            ),
            "invalid score",
        )
        require(
            integer(cell["calls"]) and cell["calls"] > 0 and integer(cell["tokens"]),
            "invalid counters",
        )
        cost.update(
            {
                name: amount(cell[name])
                for name in ("calls", "tokens", "seconds", "gpu_seconds")
            }
        )
        data[key] = {"overall": cell["score"], **scores}
    return data, dict(cost)


def inspect(plan, rows):
    spec = plan["spec"]
    tasks = {task["group"]: task for task in spec["cohort"]}
    seeds = spec["inference_seeds"]
    expected = dict.fromkeys(trials(spec))
    results, costs, issues, steps = {}, [], {}, {}
    seen = set()
    tolerance, budget = spec["tolerance_gpu_s"], spec["budget_gpu_s"]
    for row in rows:
        k = Key(*(row[field] for field in Key._fields))
        require(
            integer(k.generation)
            and integer(k.depth)
            and (k.seed is None or integer(k.seed))
            and k in expected
            and k not in seen,
            "unplanned or duplicate trial",
        )
        seen.add(k)
        require(
            all(row[name] == val for name, val in header(plan, k).items()),
            "wrong plan, parent, policy, teacher or suite",
        )
        require(len(row["steps"]) == k.depth, "wrong depth")
        for i, step in enumerate(row["steps"], 1):
            step_id = k._replace(depth=i)
            require(
                steps.setdefault(step_id, step) == step, "conflicting branch prefix"
            )
            require(
                label(step["model"]) and label(step["sources"]),
                "missing checkpoint or training source set",
            )
            cost = step["gpu_s"]
            require(
                set(cost) == set(COSTS)
                and all(amount(cost[name]) >= 0 for name in COSTS),
                "training cost",
            )
            require(
                k.arm == "matched" or cost["extra_match"] == 0,
                "unexpected extra search",
            )
            total = math.fsum(cost[f] for f in COSTS if f != "extra_match")
            if not budget - tolerance <= total <= budget or cost["train"] == 0:
                issues[k] = "unmatched budget"
            if k.measure == "l2b":
                hist = step["difficulty"]
                require(
                    hist
                    and all(
                        label(d)
                        and len(v) == 2
                        and all(integer(n) and n > 0 for n in v)
                        for d, v in hist.items()
                    ),
                    "difficulty histogram",
                )
        data, inference = evaluate_cells(row["cells"], tasks, seeds)
        if len(data) != len(tasks) * len(seeds):
            issues[k] = "missing inference cells"
        results[k] = data
        costs.append(
            dict(
                **k._asdict(),
                inference=inference,
                cells=len(data),
                score=fmean(x["overall"] for x in data.values())
                if k not in issues
                else None,
            )
        )
    for k in expected.keys() - seen:
        issues[k] = "missing trial"
    # A missing pair or a mismatch invalidates the affected comparison, never the trainer.
    for k, step in steps.items():
        if k.measure == "l2b" and k.arm == "student":
            baseline = steps.get(k._replace(generation=0))
            matched = steps.get(k._replace(arm="matched"))
            if (
                baseline
                and abs(step["gpu_s"]["train"] - baseline["gpu_s"]["train"]) > tolerance
            ):
                issues[k] = "student training cost"
            if matched and (
                step["difficulty"] != matched["difficulty"]
                or abs(step["gpu_s"]["train"] - matched["gpu_s"]["train"]) > tolerance
            ):
                issues[k._replace(arm="matched")] = (
                    "difficulty, verified tokens or training cost"
                )
        if k.measure == "l2c" and k.arm == "evolved":
            for arm in ("fixed", "random"):
                other = steps.get(k._replace(arm=arm))
                if other and (
                    step["sources"] != other["sources"]
                    or (
                        arm == "random"
                        and abs(step["gpu_s"]["search"] - other["gpu_s"]["search"])
                        > tolerance
                    )
                ):
                    # The second step is visible only as part of the depth-three endpoint.
                    issues[
                        k._replace(arm=arm, depth=3 if k.depth == 2 else k.depth)
                    ] = "training sources or search cost"
    training = [{**k._asdict(), "gpu_s": s["gpu_s"]} for k, s in steps.items()]
    return (
        results,
        issues,
        {
            "training": training,
            "evaluation": costs,
            "training_gpu_s": {
                name: math.fsum(s["gpu_s"][name] for s in steps.values())
                for name in COSTS
            },
            "evaluation_gpu_s": math.fsum(
                c["inference"].get("gpu_seconds", 0) for c in costs
            ),
        },
    )


def bounds(deltas, seed, *, primary=False):
    """Paired cluster bootstrap and centered one-sided null test."""
    n = len(deltas)
    point = fmean(deltas)
    out = {"sources": n, "estimate": point, "lower95": None}
    if n > 1:
        rng = random.Random(seed)
        draws = sorted(fmean(rng.choices(deltas, k=n)) for _ in range(DRAWS))
        out["lower95"] = draws[int(0.05 * DRAWS)]
        if primary:
            out["p"] = (1 + sum(d - point >= point for d in draws)) / (DRAWS + 1)
    return out


def holm(pvalues):
    adjusted, running = {}, 0
    for rank, key in enumerate(sorted(pvalues, key=pvalues.get)):
        running = max(running, pvalues[key] * (len(pvalues) - rank))
        adjusted[key] = min(1, running)
    return adjusted


def contrast(spec, results, measure, terms, primary):
    """Collapse paired parents and seeds inside sources before resampling."""
    by_source = defaultdict(list)
    by_seed = {}
    for seed in spec["train_seeds"][measure]:
        rows = [
            (factor, results[k if k.measure == "base" else k._replace(seed=seed)])
            for factor, k in terms
        ]
        by_seed[seed] = {}
        for rep in spec["inference_seeds"]:
            scores = []
            for task in spec["cohort"]:
                group = task["group"]
                for skill in ["overall", *task["skills"]]:
                    delta = math.fsum(f * data[group, rep][skill] for f, data in rows)
                    by_source[skill, group].append(delta)
                    if skill == "overall":
                        scores.append(delta)
            by_seed[seed][rep] = fmean(scores)
    groups = defaultdict(list)
    for (skill, _), values in by_source.items():
        groups[skill].append(fmean(values))
    return {
        "by_seed": by_seed,
        **{
            name: bounds(
                values, spec["bootstrap_seed"], primary=primary and name == "overall"
            )
            for name, values in groups.items()
        },
    }


def comparisons(measure, spec):
    """Each term is (coefficient, trial). Fill in each training seed jointly."""
    if measure == "l2a":
        factor = 3600 / spec["budget_gpu_s"]

        def gain(g, sign=1):
            return [
                (factor * sign, Key(measure, g, None, "after")),
                (-factor * sign, Key("base", g, None, "before", 0)),
            ]

        for g in OBSERVE:
            yield f"gain_{g}", gain(g)
        yield PRIMARY[measure], gain(6) + gain(0, -1)
    elif measure == "l2b":
        for g in OBSERVE:
            student = Key(measure, g, None, "student")
            yield f"I_{g}", [(1, student), (-1, Key("base", 0, None, "before", 0))]
            if g:
                yield (
                    f"G{g}_minus_matched_M0",
                    [(1, student), (-1, student._replace(arm="matched"))],
                )
        yield (
            "G6_minus_M0",
            [
                (1, Key(measure, 6, None, "student")),
                (-1, Key(measure, 0, None, "student")),
            ],
        )
    else:
        for depth in (1, 3):
            for arm in ("fixed", "random"):
                yield (
                    f"evolved_minus_{arm}_depth{depth}",
                    [
                        (sign / len(BRANCH), Key(measure, g, None, name, depth))
                        for g in BRANCH
                        for sign, name in [(1, "evolved"), (-1, arm)]
                    ],
                )


def analyze(plan, rows):
    spec = plan["spec"]
    require(register(spec) == plan, "preregistration digest mismatch")
    results, issues, costs = inspect(plan, rows)
    report = {
        "plan": plan["sha256"],
        "costs": costs,
        "issues": [
            {**k._asdict(), "reason": issues[k]} for k in trials(spec) if k in issues
        ],
        "inference": "Conditional on the observed training seeds. Two or three seeds cannot establish training-seed robustness.",
    }
    pvalues = dict.fromkeys(PRIMARY, 1.0)
    for measure, main in PRIMARY.items():
        deps = {
            k
            for k in trials(spec)
            if k.measure == measure
            or (
                k.measure == "base"
                and (measure == "l2a" or (measure == "l2b" and not k.generation))
            )
        }
        missing = len(deps & issues.keys())
        out = report[measure] = {
            "primary": main,
            "status": "incomplete",
            "missing_or_unmatched": missing,
        }
        if missing:
            continue
        pilot = (
            len(spec["cohort"]) != 99
            or len(spec["inference_seeds"]) != 10
            or len(spec["train_seeds"][measure]) < (2 if measure == "l2c" else 3)
            or {skill for t in spec["cohort"] for skill in t["skills"]} != SKILLS
        )
        out["status"] = "descriptive" if pilot else "complete"
        out["comparisons"] = {
            name: contrast(spec, results, measure, terms, name == main and not pilot)
            for name, terms in comparisons(measure, spec)
        }
        if measure == "l2a":
            out["parent"] = {}
            for g in OBSERVE:
                score = fmean(
                    x["overall"]
                    for x in results[Key("base", g, None, "before", 0)].values()
                )
                out["parent"][g] = {"score": score, "headroom": 1 - score}
        if not pilot:
            pvalues[measure] = out["comparisons"][main]["overall"]["p"]
    for measure, adjusted in holm(pvalues).items():
        out = report[measure]
        if out["status"] == "complete":
            stats = out["comparisons"][out["primary"]]["overall"]
            stats["p_holm"] = adjusted
            out["supported"] = adjusted <= 0.05 and stats["lower95"] > 0
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("template")
    register_cmd = subs.add_parser("register")
    register_cmd.add_argument("spec", type=Path)
    register_cmd.add_argument("plan", type=Path)
    subs.add_parser("inventory").add_argument("plan", type=Path)
    analysis = subs.add_parser("analyze")
    analysis.add_argument("plan", type=Path)
    analysis.add_argument("results", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "template":
            print(json.dumps(template(), indent=2))
        elif args.command == "register":
            plan = register(json.loads(args.spec.read_text()))
            args.plan.parent.mkdir(exist_ok=True, parents=True)
            with args.plan.open("x") as stream:
                json.dump(plan, stream, indent=2)
            print(plan["sha256"])
        else:
            plan = json.loads(args.plan.read_text())
            if args.command == "inventory":
                require(
                    register(plan["spec"]) == plan, "preregistration digest mismatch"
                )
                for k in trials(plan["spec"]):
                    print(json.dumps(header(plan, k)))
            else:
                with args.results.open() as stream:
                    result = analyze(
                        plan, (json.loads(line) for line in stream if line.strip())
                    )
                print(json.dumps(result, indent=2, allow_nan=False))
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        AttributeError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
