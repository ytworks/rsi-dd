"""Isolated, optional supplementary evidence check. Never a v3 grade.

Prepare in an offline cohort environment after registering a future sealed
generation, before issuing its request. Only private/transfer-qa-v1 receives
the cases and questions. Its queries.jsonl contains prompt, image renderer
inputs, seed and task ID, never the expected answer. To summarize an isolated
evaluator's one-shot replies (model, task_id, seed, answer, truncated), place
answers.jsonl in the same private folder. No engine or training process is
started by this tool. Keep this separate from the reusable train_dev probes.
"""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean

from rsi.medchem.common import digest, dumps, read, sha, write
from rsi.medchem.data import keys
from rsi.medchem.dev_diagnostics import cell
from rsi.medchem.forecast import SUITE as FORECAST
from rsi.medchem.tasks import MedChemFamily, MedChemScorer, unique
from rsi.store.schemas import derive_seed
from scripts.medchem_final_plan import _plan
from scripts.medchem_forecast_cohort import normalized, occupied_keys

NAME = "transfer-qa-v1"


def pairs(cases):
    """Same annotations, report order, render and sampling seed under both phrasings."""
    for i, case in enumerate(cases):
        seed = derive_seed(NAME, case["group"])
        t = MedChemFamily().make(
            case,
            "rationale",
            seed,
            role=NAME,
            extended=True,
            difficulty=1 + i % 2,
            variant=1,
        )
        old = "Reporting limits and metadata below are hypothetical teaching annotations. Reason from the displayed reports alone."
        new = "Use only the reports shown here. Treat their reporting limits and contextual details as hypothetical annotations."
        if old not in t.prompt:
            raise ValueError("evidence protocol changed")
        yield "original", t
        yield (
            "rephrased",
            t.model_copy(
                update={
                    "prompt": t.prompt.replace(old, new),
                    "task_id": digest([NAME, t.task_id, new]),
                }
            ),
        )


def reserve(candidates, occupied, count):
    if count < 2 or count % 2:
        raise ValueError("expected equal sized forms")
    seen = set(occupied)
    selected = []
    for case in sorted(
        candidates, key=lambda c: digest([NAME, c["group"], c["assay"]])
    ):
        if seen & keys(case):
            continue
        seen.update(keys(case))
        selected.append(case)
        if len(selected) == count:
            return selected
    raise ValueError("insufficient disjoint sources")


def _rows(path):
    if path.is_symlink():
        raise ValueError("unexpected symlink")
    with path.open() as f:
        return [json.loads(x, object_pairs_hook=unique) for x in f if x.strip()]


def build(assets, candidates, receipt, count):
    private = assets / "private"
    root = assets / "continuous/main"
    target = private / NAME
    plan = read(root / "precommit/sealed.json")
    if (
        private.is_symlink()
        or target.exists()
        or target.is_symlink()
        or digest(plan) != receipt
        or _plan(assets, "sealed", plan["generation"])
        != {k: v for k, v in plan.items() if k != "registered_at_step"}
        or any((root / "requests/continuous").glob("sealed-*.json"))
        or read(root / "state/current.json")["completed"] >= plan["generation"]
    ):
        raise ValueError("require a future, unused sealed plan")
    if digest(read(private / "manifest.json")) != plan["manifest"]:
        raise ValueError("private manifest changed")
    occupied = occupied_keys(assets)
    forecast = private / FORECAST
    manifest = read(forecast / "manifest.json")
    if (
        not manifest["complete"]
        or manifest["parent"] != plan["manifest"]
        or sha(forecast / "cases.jsonl") != manifest["cases_sha256"]
    ):
        raise ValueError("unknown forecast sources")
    for row in _rows(forecast / "cases.jsonl"):
        occupied.update(keys(row["case"]))
    cases = reserve([normalized(row) for row in _rows(candidates)], occupied, count)
    with tempfile.TemporaryDirectory(dir=private) as tmp:
        folder = Path(tmp)
        write(folder / "cases.json", cases)
        with (folder / "queries.jsonl").open("x") as stream:
            for _, task in pairs(cases):
                spec = task.verifier_spec
                stream.write(
                    dumps(
                        {
                            "task_id": task.task_id,
                            "seed": task.seed,
                            "prompt": task.prompt,
                            "draw": spec["draw"],
                            "style": spec["style"],
                        }
                    )
                    + "\n"
                )
        manifest = {
            "suite": NAME,
            "sources": count,
            "receipt": receipt,
            "generation": plan["generation"],
            "cases_sha": digest(cases),
            "queries_sha": sha(folder / "queries.jsonl"),
        }
        write(folder / "manifest.json", manifest)
        os.rename(folder, target)
    return {"sources": count, "sha256": digest(manifest)}


def summarize(cases, answers, model):
    pending = {}
    for row in answers:
        k = (row["model"], row["task_id"], row["seed"])
        if (
            k in pending
            or type(row["truncated"]) is not bool
            or not isinstance(row["answer"], str)
        ):
            raise ValueError("invalid or duplicate response")
        pending[k] = row
    corrections = {}
    totals = {}
    for name, key in (("base", "M0"), ("candidate", model)):
        scores = {"original": [], "rephrased": []}
        reasons = {"original": Counter(), "rephrased": Counter()}
        for arm, t in pairs(cases):
            row = pending.pop((key, t.task_id, t.seed), None)
            if row is None:
                raise ValueError("missing paired response")
            answer = "" if row["truncated"] else row["answer"]
            scores[arm].append(MedChemScorer().score(t.verifier_spec, answer).credit)
            reasons[arm].update(cell(t, answer)["abstention"])
        totals[name] = {
            arm: {"credit": mean(s), "judgments": dict(reasons[arm])}
            for arm, s in scores.items()
        }
        corrections[name] = mean(
            abs(a - b)
            for a, b in zip(scores["original"], scores["rephrased"], strict=True)
        )
    if pending:
        raise ValueError("unplanned responses")
    return {
        "descriptive_only": True,
        "sources": len(cases),
        "results": totals,
        "mean_abs_rephrasing_change": corrections,
    }


def report(assets, receipt):
    folder = assets / "private" / NAME
    manifest = read(folder / "manifest.json")
    cases = read(folder / "cases.json")
    if (
        digest(manifest) != receipt
        or folder.is_symlink()
        or manifest["cases_sha"] != digest(cases)
        or manifest["queries_sha"] != sha(folder / "queries.jsonl")
    ):
        raise ValueError("changed supplementary cohort")
    root = assets / "continuous/main"
    final = read(
        root / "reports/continuous" / f"sealed-{manifest['generation']:09d}.json"
    )
    if (
        final["role"] != "sealed"
        or final["generation"] != manifest["generation"]
        or digest(read(root / "precommit/sealed.json")) != manifest["receipt"]
        or read(root / "state/generations" / f"{manifest['generation']:09d}.json")[
            "key"
        ]
        != final["key"]
    ):
        raise ValueError("missing sealed comparison")
    result = summarize(cases, _rows(folder / "answers.jsonl"), final["key"])
    with (folder / "summary.json").open("x") as f:
        f.write(dumps(result) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "report"))
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--sources", type=int, default=64)
    parser.add_argument(
        "--sha256",
        required=True,
        help="sealed plan digest for prepare, cohort digest for report",
    )
    args = parser.parse_args()
    if args.action == "prepare":
        if args.candidates is None:
            parser.error("new candidate records required")
        print(dumps(build(args.assets, args.candidates, args.sha256, args.sources)))
    else:
        print(dumps(report(args.assets, args.sha256)))
