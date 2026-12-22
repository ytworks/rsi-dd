"""Compare public development branches, pairing each source within a training seed.

Read only aggregate development scores and the committed training statistics.
Neither a selection signal for the mainline nor an independent test.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from rsi.continuous.experiments import (
    SEEDS,
    has_strategy_evidence,
    recipe_fingerprints,
    validate,
)
from rsi.medchem.common import digest, read
from rsi.medchem.evaluation import paired, summary
from rsi.medchem.strategy_experiment import PairedTrial, compare_strategies
from scripts.continuous_reader import ledger_reader


def _strategy_exposure(root, policy, current):
    """A shortlist or even a published winner alone is not a trained update."""
    path = root / "meta/decision.json"
    decision = read(path) if path.is_file() else {}
    receipt = current.get("strategy_applied")
    if not receipt:
        return {"updates": 0, "decision": decision.get("status", "not_completed")}
    first = receipt["first_step"]
    config = current.get("strategy_configured")
    if not has_strategy_evidence(receipt, config):
        # Older branches recorded the switch even when nothing changed.
        missing = (
            "teacher_material" if receipt["field"] == "teacher" else "batch_change"
        )
        return {"updates": 0, "decision": "unverified_" + missing}
    if config and (
        not all(receipt.get(k) == v for k, v in config.items())
        or not policy["start_step"] < config["configured_step"] <= first
        or (receipt["field"] == "teacher" and config["configured_step"] == first)
        or config["limit"] != current["recipe"][receipt["field"]]
        or config["limit"] == config["previous"]
        or decision.get("parent_recipe")
        not in recipe_fingerprints(
            dict(current["recipe"], **{config["field"]: config["previous"]})
        )
    ):
        raise ValueError("inconsistent committed E8 configuration")
    if (
        type(first) is not int
        or not policy["start_step"] < first <= current["step"]
        or receipt.get("decision") != digest(decision)
        or decision.get("strategy_experiment") != policy["experiment"]
        or decision.get("parent") != policy["parent"]
        or decision.get("trial_id") != receipt["trial_id"]
        or decision.get("status") != "adopted"
        or decision.get("steps") != 128
        or digest(decision.get("winner")) not in recipe_fingerprints(current["recipe"])
    ):
        raise ValueError("inconsistent committed E8 strategy")
    return {
        "decision": "adopted",
        "field": receipt["field"],
        "first_step": first,
        "updates": current["step"] - first + 1,
    }


def _exposure(root, policy, tip):
    """Measure applied treatments from the committed prefix, never a queue."""
    ledger = root / "state/ledger.db"
    if not ledger.is_file():
        return None
    counts = Counter()
    previous = policy["parent"]
    with ledger_reader(ledger) as db:
        steps = db.execute("SELECT step,key,parent,body FROM steps ORDER BY step")
        for step, key, parent, body in steps:
            row = json.loads(body)
            if (
                step != counts["updates"] + 1
                or row["step"] != step
                or row["key"] != key
                or parent != previous
                or row["parent"] != parent
                or row["experiment"] != policy["experiment"]
            ):
                raise ValueError("training treatment ledger mismatch")
            previous = key
            counts["updates"] += 1
            metrics = row["metrics"]
            for field in (
                "numeric_distance_examples",
                "pair_examples",
                "kd_examples",
                "pcgrad",
            ):
                counts[field] += metrics.get(field, 0)
            for admission in row.get("audit", {}).get("admissions", []):
                counts["graph"] += int(
                    admission.get("curriculum") == "causal-skills-v4"
                    and admission["family"] == "structure"
                )
                counts["generated"] += int(
                    admission.get("origin") != "reference"
                    or admission.get("row_id") is not None
                )
    if previous != tip or counts["updates"] != policy["updates"]:
        raise ValueError("treatment exposure missing committed updates")
    if (
        policy["arm"] in ("measured", "measured_graph", "measured_numeric")
        and counts["generated"]
    ):
        raise ValueError("generated examples in measured-only branch")
    return dict(counts)


def _load(root, *, parent=False):
    folder = root / "incoming/branch-eval"
    report = read(folder / "summary.json")
    rows = read(folder / "rows.json")
    policy = validate(read(root / "state/branch.json"))
    current = read(root / "state/current.json")
    if (
        report["branch"] != policy
        or not report.get("scorer")
        or report["split"] != policy["split"]
        or report["experiment"] != policy["experiment"]
        or current["experiment"] != policy["experiment"]
        or report["step"] != policy["start_step"] + policy["updates"]
        or report["step"] != current["step"]
        or report["latest"] != current["latest"]
        or report["parent"] != policy["parent"]
        or digest(rows) != report["rows_digest"]
    ):
        raise ValueError("development result does not belong to this branch")
    size = 256 if policy["format"] == 2 else 64
    for samples in rows.values():
        if (
            len(samples) != size * 2
            or len({row["group"] for row in samples}) != size
            or {row["seed"] for row in samples} != set(policy["eval_seeds"])
        ):
            raise ValueError("expected both draws on the complete development cohort")
    proxies = [
        read(path)["gpu_seconds"]
        for path in (root / "incoming").glob("*/counter.json")
        if "gpu_seconds" in read(path)
    ]
    meta = root / "meta/cost.json"
    cost = {
        "training_s": current["gpu_seconds"],
        "rollout_gpu_s": sum(proxies) if proxies else None,
        "trial_gpu_s": read(meta)["spent"] if meta.is_file() else None,
        "rollout_workers_reporting": len(proxies),
    }
    if policy["format"] == 2:
        cost["strategy_decisions"] = current.get("strategy_decisions", 0)
        cost["strategy_changes"] = current.get("strategy_changes", 0)
        cost["baseline_joint"] = report["diagnostics"]["parent"]["objectives"]["joint"]
        cost["latest_joint"] = report["diagnostics"]["latest"]["objectives"]["joint"]
        total = (
            cost["training_s"]
            + (cost["rollout_gpu_s"] or 0)
            + (cost["trial_gpu_s"] or 0)
        )
        cost["joint_gain_per_gpu_hour"] = (
            (cost["latest_joint"] - cost["baseline_joint"]) * 3600 / total
            if total
            and len(proxies) == 5
            and (not policy["meta_trials"] or cost["trial_gpu_s"] is not None)
            else None
        )
    if policy["arm"] == "E8":
        cost["strategy"] = _strategy_exposure(root, policy, current)
    protocol = (report["suite"], report["scorer"], current["experiment_code"])
    identity = current.get("identity")
    # Older E-series summaries predate this receipt. Their stopped training
    # ledger still has an asset identity, which must match across all arms.
    if not identity or (
        (policy["format"] == 2 or "training_identity" in report)
        and report.get("training_identity") != identity
    ):
        raise ValueError("missing or changed training identity")
    protocol += (identity,)
    if parent:
        if (
            policy["format"] != 2
            or policy["parent"] != "M0"
            or policy["arm"] != "measured"
        ):
            raise ValueError("expected native M0 measured branch")
        return (
            dict(policy, arm="M0"),
            protocol,
            rows["parent"],
            {
                "training_s": 0,
                "joint_gain_per_gpu_hour": None,
            },
        )
    if policy["format"] == 2:
        cost["exposure"] = _exposure(root, policy, current["latest"])
    return policy, protocol, rows["latest"], cost


def _contrast(a, b):
    result = {"overall": paired(a, b, two_sided=True)}
    for role in (
        "structure",
        "prediction",
        "ranking",
        "transcription",
        "reassembly",
        "estimation",
        "unknown",
    ):

        def group(rows, role=role):
            return [
                dict(r, score=r["primary"])
                for r in rows
                if (
                    r["family"] in ("prediction", "ranking")
                    if role == "unknown"
                    else role in (r["family"], r["topic"])
                )
            ]

        left, right = group(a), group(b)
        if left and right:
            result[role] = dict(
                paired(left, right, two_sided=True),
                sources=len({r["group"] for r in left}),
            )
    return result


def compare(controls, candidates):
    loaded = {}
    use_parent = controls is None
    for role, paths in (
        ("control", candidates if use_parent else controls),
        ("candidate", candidates),
    ):
        for path in paths:
            item = _load(path, parent=use_parent and role == "control")
            policy = item[0]
            key = role, policy["seed"]
            if key in loaded or (
                policy["format"] == 1 and (role == "control") != (policy["arm"] == "E0")
            ):
                raise ValueError("expected one matching control and candidate per seed")
            loaded[key] = item
    if (
        len(loaded) != 4
        or len({v[0]["format"] for v in loaded.values()}) != 1
        or len(
            {
                (p["parent"], p["start_step"], p["state_digest"], p["updates"], s)
                for p, s, _, _ in loaded.values()
            }
        )
        != 1
        or len({v[0]["arm"] for v in loaded.values()}) != 2
        or any(
            len({loaded[role, seed][0]["arm"] for seed in SEEDS}) != 1
            for role in ("control", "candidate")
        )
    ):
        raise ValueError(
            "match parent, seeds, update count, arms, suite and scorer before comparing"
        )
    control_arm = loaded["control", SEEDS[0]][0]["arm"]
    candidate_arm = loaded["candidate", SEEDS[0]][0]["arm"]
    if not (
        control_arm in ("joint", "E0")
        or (control_arm == "M0" and candidate_arm == "measured")
        or (
            control_arm == "measured"
            and candidate_arm in {"measured_graph", "measured_numeric", "joint"}
        )
        or (control_arm in {"no_pair", "no_kd", "uniform"} and candidate_arm == "joint")
    ):
        raise ValueError("unsupported paired control")
    by_seed = {}
    for seed in SEEDS:
        _, _, control, cost0 = loaded["control", seed]
        branch, _, candidate, cost1 = loaded["candidate", seed]
        by_seed[str(seed)] = {
            "paired": _contrast(candidate, control)
            if branch["arm"] != "E8" or cost1["strategy"]["updates"]
            else None,
            "control": summary(control),
            "candidate": summary(candidate),
            "control_cost": cost0,
            "candidate_cost": cost1,
        }
    changes = [
        item["paired"]["overall"]["delta"]
        for item in by_seed.values()
        if item["paired"] is not None
    ]
    measured = len(changes) == len(SEEDS)
    extra = {}
    if branch["format"] == 2:
        extra["objectives"] = compare_strategies(
            {s: loaded["control", s][2] for s in SEEDS},
            {s: loaded["candidate", s][2] for s in SEEDS},
            PairedTrial(SEEDS, tuple(branch["eval_seeds"])),
        )
        extra["cost_normalized_gain"] = {}
        for s in SEEDS:
            c, d = [
                loaded[k, s][3]["joint_gain_per_gpu_hour"]
                for k in ("control", "candidate")
            ]
            extra["cost_normalized_gain"][str(s)] = (
                d - c if None not in (c, d) else None
            )
        # A comparison with no applied treatment has no measured effect.
        for disabled, metric in (
            ("no_pair", "pair_examples"),
            ("no_kd", "kd_examples"),
        ):
            if disabled in (control_arm, candidate_arm):
                role = "candidate" if control_arm == disabled else "control"
                measured &= all(
                    (loaded[role, s][3].get("exposure") or {}).get(metric, 0) > 0
                    for s in SEEDS
                )
        marker = {
            "measured_graph": "graph",
            "measured_numeric": "numeric_distance_examples",
            "pcgrad": "pcgrad",
        }.get(candidate_arm)
        if marker:
            measured &= all(
                (loaded["candidate", s][3].get("exposure") or {}).get(marker, 0) > 0
                for s in SEEDS
            )
        if branch["arm"] == "adaptive":
            measured = all(
                loaded["candidate", s][3]["strategy_changes"] > 0 for s in SEEDS
            )
    return {
        **extra,
        "split": branch["split"],
        "descriptive_only": True,
        "auto_promote": False,
        "arm": branch["arm"],
        "control_arm": control_arm,
        "updates": branch["updates"],
        "parent": branch["parent"],
        "seeds": by_seed,
        "status": "measured" if measured else "strategy_not_applied",
        "mean_delta": mean(changes) if measured else None,
        "both_positive": min(changes) > 0 if measured else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--control", nargs=2, type=Path)
    source.add_argument(
        "--parent",
        action="store_true",
        help="read the matching M0 cells in each measured branch",
    )
    parser.add_argument("--candidate", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.control, args.candidate), allow_nan=False, sort_keys=True
        )
    )
