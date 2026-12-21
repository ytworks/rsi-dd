"""Report-only diagnostics. Persist error classes, never raw answers or molecules."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from statistics import mean, median

from rsi.store.schemas import derive_seed

from .common import dumps
from .dev_diagnostics import structure_breakdown
from .strategy_experiment import objectives
from .tasks import unique

VERSION = 1


def classify(task, reply):
    """First contract fault and chemically meaningful failures on valid objects."""
    if reply.get("truncated"):
        return {"format": "truncated"}
    spec = task.verifier_spec
    ref = spec["expected"]
    text = reply["answer"]
    try:
        a = json.loads(text, object_pairs_hook=unique)
        dumps(a)
    except (ValueError, TypeError, OverflowError, RecursionError):
        return {"format": "json"}
    if not isinstance(a, dict):
        return {"format": "object"}
    if set(ref) - a.keys():
        return {"format": "missing_key"}
    if set(a) - ref.keys():
        return {"format": "extra_key"}
    result = {"format": "valid"}
    for k, v in ref.items():
        if type(v) in (int, float) and k in ("difference", "value"):
            ok = type(a[k]) in (int, float)
        else:
            ok = type(a[k]) is type(v)
        if not ok:
            result["format"] = "type"
    if "unit" in ref and isinstance(a["unit"], str):
        result["unit_error"] = a["unit"] != ref["unit"]
    if "smiles" in ref or spec["family"] == "analogue":
        result["structure"] = structure_breakdown(spec, text)["error"]
    if spec["topic"] == "subset" and type(a["selected"]) is list:
        xs = a["selected"]
        if (
            all(type(x) is str for x in xs)
            and len(set(xs)) == len(xs)
            and set(xs) <= set(spec["labels"])
        ):
            tp = len(set(xs) & set(ref["selected"]))
            result.update(
                tp=tp, guessed=len(xs), required=len(ref["selected"]), empty=not xs
            )
        else:
            result["format"] = "candidate_set"
    if spec["topic"] == "ordering" and isinstance(a["order"], list):
        result["tie"] = any(type(x) is list and len(x) > 1 for x in a["order"])
    if spec["topic"] == "estimation" and type(a["value"]) in (int, float):
        v = a["value"]
        result["nonpositive"] = not spec["log"] and v <= 0
        if (
            result["format"] == "valid"
            and not result["nonpositive"]
            and not result.get("unit_error")
        ):
            result["side"] = (v > ref["value"]) - (v < ref["value"])
    return result


class GenerationDiagnostics:
    """Keep only a private side table. A missing observation is never a zero."""

    def __init__(self, db):
        self.db = db
        db.execute(
            "CREATE TABLE IF NOT EXISTS response_diagnostic(model TEXT, task TEXT, seed INTEGER, version INTEGER, detail TEXT NOT NULL, PRIMARY KEY(model,task,seed,version)) WITHOUT ROWID"
        )

    def record(self, model, task, seed, reply):
        try:
            result = classify(task, reply)
        except (
            ValueError,
            KeyError,
            TypeError,
            ArithmeticError,
            RuntimeError,
            RecursionError,
        ):
            result = {"format": "unclassified"}
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO response_diagnostic VALUES(?,?,?,?,?)",
                (model, task.task_id, seed, VERSION, dumps(result)),
            )

    def collect(self, models, rows):
        data = {}
        for model in models:
            for task, seed, detail in self.db.execute(
                "SELECT task,seed,detail FROM response_diagnostic WHERE model=? AND version=?",
                (model, VERSION),
            ):
                data[task, seed] = json.loads(detail)
        return aggregate_failures(rows, data)


class ObservedFleet:
    """Forward the original generated reply to the frozen evaluator unchanged."""

    def __init__(self, fleet, diagnostics, model, seeds):
        self.fleet, self.diagnostics, self.model = fleet, diagnostics, model
        self.seeds = seeds

    def __getattr__(self, name):
        return getattr(self.fleet, name)

    def ask(self, key, queries, check, *, fresh, on_reply):
        def observed(index, query, reply):
            task, issued, _ = query
            seed = next(
                s
                for s in self.seeds
                if derive_seed("medchem-inference", task.task_id, s) == issued
            )
            self.diagnostics.record(self.model, task, seed, reply)
            on_reply(index, query, reply)

        return self.fleet.ask(key, queries, check, fresh=fresh, on_reply=observed)


def aggregate_failures(rows, data):
    """Aggregate only cells with committed scores. Denominators are explicit."""
    pairs = [
        (r, data[(r["t"], r["seed"])]) for r in rows if (r["t"], r["seed"]) in data
    ]
    errors = [
        r["abs_log10_error"]
        for r in rows
        if "abs_log10_error" in r and math.isfinite(r["abs_log10_error"])
    ]
    rates = []
    for positive in (False, True):
        group = [r["primary"] for r in rows if r.get("positive") is positive]
        rates.append(mean(group) if group else None)
    sets = [d for _, d in pairs if "tp" in d]

    def rate(field):
        values = [d[field] for _, d in pairs if field in d]
        return mean(values) if values else None

    def ratio(field):
        denom = sum(d[field] for d in sets)
        return sum(d["tp"] for d in sets) / denom if denom else None

    numeric = [r for r in rows if r["topic"] == "estimation"]
    # Fraction of complete replicate ranges bracketing the observation.
    # A descriptive statistic only, never a calibrated prediction interval.
    groups = Counter(r["t"] for r in numeric)
    positions = defaultdict(list)
    for r, d in pairs:
        if "side" in d and not r["invalid"]:
            positions[r["t"]].append(d["side"])
    bracket = [
        min(v) <= 0 <= max(v)
        for t, v in positions.items()
        if len(v) == groups[t] and len(v) > 1
    ]
    checked_units = [
        d
        for r, d in pairs
        if r["topic"] == "estimation"
        and "unit_error" in d
        and d["format"] == "valid"
        and not r["invalid"]
    ]
    other = [r["score"] for r in rows if r["family"] != "evidence"]
    return {
        "version": VERSION,
        "responses": len(rows),
        "observed": len(pairs),
        "objectives": objectives(rows),
        "excluding_evidence": mean(other) if other else None,
        "format": dict(Counter(d["format"] for _, d in pairs)),
        "structure_errors": dict(
            Counter(d["structure"] for _, d in pairs if "structure" in d)
        ),
        "numeric": {
            "responses": len(numeric),
            "valid": len(errors),
            "log_mae": mean(errors) if errors else None,
            "log_median": median(errors) if errors else None,
            "order_of_magnitude_errors": sum(x >= 1 for x in errors),
            "invalid": sum(r["invalid"] for r in numeric),
            "replicate_ranges": len(bracket),
            "replicate_bracket_rate": mean(bracket) if bracket else None,
            "unit_mismatch": sum(d["unit_error"] for d in checked_units),
            "unit_checked": len(checked_units),
        },
        "ordering_tie_rate": rate("tie"),
        "subset": {
            "valid_sets": len(sets),
            "precision": ratio("guessed"),
            "recall": ratio("required"),
            "empty_rate": rate("empty"),
        },
        "classification": {
            "specificity": rates[0],
            "sensitivity": rates[1],
            "balanced_accuracy": mean(rates) if None not in rates else None,
        },
    }
