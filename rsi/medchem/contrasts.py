"""Development controls. Descriptive experiments cannot modify the running policy."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from statistics import mean

from rsi.store.schemas import derive_seed

from . import retention_control
from .common import digest

FACTORS = {
    "forecast": ("recover_forecasts", "short_series"),
    "answer": ("component_recovery", "field_loss"),
}


def design(recipe, experiment):
    if experiment == "review":
        return dict.fromkeys(("incumbent", "replay", "M0", "latest"), recipe)
    x, y = FACTORS[experiment]
    return {
        name: replace(recipe, **{x: a, y: b})
        for name, a, b in (
            ("incumbent", False, False),
            ("x", True, False),
            ("y", False, True),
            ("both", True, True),
        )
    }


def interaction(rows):
    """One paired difference per source, then average across paired seed cells."""

    def index(items):
        return {(r["group"], r["seed"]): r["score"] for r in items}

    a, x, y, b = [index(rows[k]) for k in ("incumbent", "x", "y", "both")]
    if not a or a.keys() != x.keys() or a.keys() != y.keys() or a.keys() != b.keys():
        raise ValueError("unpaired factorial cells")
    return mean(b[k] - x[k] - y[k] + a[k] for k in a)


def receipts(path, generation):
    """Only past, committed train admissions. Never deserialize target batches."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for (body,) in db.execute(
            "SELECT body FROM steps WHERE generation<=? ORDER BY step DESC LIMIT 384",
            (generation,),
        ):
            for item in json.loads(body).get("audit", {}).get("admissions", []):
                record = item.get("receipt")
                if record and record["row_id"] == item["row_id"]:
                    yield record


def compare_review(
    request, train, opts, fleet, budget, sets, state, result, *, native_cfg=None
):
    """Match one question per batch. Unusable pairs leave all arms unchanged."""
    from .train import load_processor

    proc = load_processor() if native_cfg is not None else None
    cases = {c["group"]: c for c in train}
    generation = request["generation"] + 1
    pool = {}
    for r in receipts(state / "ledger.db", generation - 1):
        if r["source_id"] in cases:
            pool.setdefault(r["source_id"], r)
    stats = result["review_pairs"] = {
        "eligible": len(pool),
        "queried": 0,
        "matched": 0,
        "skipped": 0,
    }

    def ask(key, query):
        stats["queried"] += 1
        return fleet.ask(key, [query], budget.check, fresh=True)[0]

    for seed in opts["train_seeds"]:
        # Restrict replacements to the same 16 source documents and position.
        for i, batch in enumerate(sets["incumbent", seed]):
            for j, ex in enumerate(batch):
                group = ex.task.group_id
                if group not in pool:
                    continue
                fresh = derive_seed(seed, i, j, "new-review")
                matches = {}
                for arm, key in (("M0", "M0"), ("latest", request["key"])):
                    try:
                        pair = retention_control.paired(
                            cases[group],
                            pool[group],
                            generation=generation,
                            teacher_key=key,
                            seed=fresh,
                            ask=ask,
                            proc=proc,
                            cfg=native_cfg,
                        )
                    except (ValueError, KeyError, IndexError):
                        pair = None
                    if pair is None:
                        break
                    matches[arm] = pair["historical_teacher"]
                    matches["replay"] = pair["past_verified"]
                if len(matches) == 3:
                    for arm, example in matches.items():
                        sets[arm, seed][i][j] = example
                    stats["matched"] += 1
                    break
                stats["skipped"] += 1
    stats["cohort"] = digest(sorted(pool))
