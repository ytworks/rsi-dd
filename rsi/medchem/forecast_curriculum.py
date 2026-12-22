"""Training-only subproblems. Every prompt depends exclusively on visible information."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from .common import digest, dumps
from .data import LOGS
from .tasks import feature_counts, images
from .turns import forecast_drawings


@dataclass(frozen=True)
class ForecastExercise:
    prompt: str
    calculation: dict


@lru_cache(maxsize=8192)
def _scaffold(smiles):
    return MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)


def build_forecast_tasks(task, endpoint, unit, limit=None):
    """Retain original image order and visible table, never the completed parent answer."""
    spec = task.verifier_spec
    drawings = forecast_drawings(task)
    target = spec["labels"]
    if (
        spec["family"] not in ("ranking", "prediction")
        or spec.get("max_public_similarity") is not None
        or spec["log"] != (endpoint in LOGS)
        or not images(task)
        or len(set(target)) != len(target)
        or not 1 <= len(target) < len(drawings)
        or not set(target) <= drawings.keys()
    ):
        raise ValueError("invalid forecast source")
    values = spec["values"]
    known = [k for k in drawings if k not in target]
    prefix = (
        "Images in order: " + ", ".join(drawings) + ". "
        'Return only JSON with key "calculation" containing '
    )
    table = (
        f"\nSame assay. Recorded {endpoint} ({unit}): "
        + "; ".join(f"{k} = {values[k]}" for k in known)
        + "."
    )
    first, last = known[0], known[-1]
    y = target[task.seed % len(target)]
    other = target[(task.seed + 1) % len(target)] if len(target) > 1 else first
    ref = values[other]
    counts = {k: feature_counts(s)["heavy_atoms"] for k, s in drawings.items()}
    delta = {k: abs(counts[y] - counts[k]) for k in known}
    threshold = values[first]
    # A subset question uses the original panel's visible threshold and size
    # limit. For other topics this is an independent decision against row 1.
    if limit is not None:
        threshold, cutoff = limit
        if (
            threshold not in (values[k] for k in known)
            or type(cutoff) is not int
            or cutoff < 1
        ):
            raise ValueError("invalid candidate limits")
    else:
        # A fixed exercise constraint, independent of any measured response
        # and of the hidden molecule's size.
        cutoff = 25
    lo, hi = min(values[k] for k in known), max(values[k] for k in known)
    ordered = sorted({values[k] for k in target}, reverse=True)
    ranks = [sorted(k for k in target if values[k] == v) for v in ordered]
    selected = sorted(
        k for k in target if values[k] >= threshold and counts[k] <= cutoff
    )
    same = sorted(k for k in known if _scaffold(drawings[k]) == _scaffold(drawings[y]))
    sparse = f"\nSame assay. Recorded {endpoint} ({unit}): {first} = {values[first]}."
    known_exercise = (
        ForecastExercise(
            prefix
            + '"difference" (first minus last visible value), "order" (visible IDs ascending, ties by ID) '
            'and "ratio" (first divided by last, rounded to six decimal places, null on a log scale or zero denominator).'
            + table,
            {
                "difference": float(
                    Decimal(str(values[first])) - Decimal(str(values[last]))
                ),
                "order": sorted(known, key=lambda k: (values[k], k)),
                "ratio": None
                if spec["log"] or not values[last]
                else float(
                    round(Decimal(str(values[first])) / Decimal(str(values[last])), 6)
                ),
            },
        )
        if len(known) > 1
        else ForecastExercise(
            prefix
            + '"observation" (the visible value) and "id" (its drawing ID).'
            + table,
            {"observation": values[first], "id": first},
        )
    )
    return (
        ForecastExercise(
            prefix
            + '"endpoint", "unit" and "logarithmic" (boolean for whether values are reported on a log scale).'
            + table,
            {"endpoint": endpoint, "unit": unit, "logarithmic": spec["log"]},
        ),
        known_exercise,
        ForecastExercise(
            prefix
            + f'"nearest", the sorted visible IDs closest to {y} by absolute difference in non-hydrogen atom count, '
            f'and "delta", signed non-hydrogen atom count difference between {y} and {first} ({y} minus {first}).'
            + table,
            {
                "nearest": sorted(k for k in known if delta[k] == min(delta.values())),
                "delta": counts[y] - counts[first],
            },
        ),
        ForecastExercise(
            prefix
            + f'"relation" (higher, lower or equal). Predict {y} relative to {other}.'
            + table,
            {
                "relation": "higher"
                if values[y] > ref
                else "lower"
                if values[y] < ref
                else "equal"
            },
        ),
        ForecastExercise(
            prefix
            + f'"above" (predict whether {y} reaches {threshold} {unit}), "size" (whether {y} has at most {cutoff} non-hydrogen atoms) and "selected" (both hold). Use booleans.'
            + table,
            {
                "above": values[y] >= threshold,
                "size": counts[y] <= cutoff,
                "selected": values[y] >= threshold and counts[y] <= cutoff,
            },
        ),
        ForecastExercise(
            prefix
            + f'"order" (predicted descending ranks for {", ".join(target)} as arrays of IDs, even singletons, '
            'ties sorted alphabetically), and "selected" (sorted candidate IDs predicted to reach '
            f"{threshold} {unit} with at most {cutoff} non-hydrogen atoms, empty array if none)."
            + table,
            {"order": ranks, "selected": selected},
        ),
        ForecastExercise(
            prefix
            + f'"range" (predict {y} below, inside including equality, or above the visible range) and "magnitude" (floor on a log scale, otherwise floor of log10).'
            + table,
            {
                "range": "below"
                if values[y] < lo
                else "above"
                if values[y] > hi
                else "inside",
                "magnitude": math.floor(values[y])
                if spec["log"]
                else Decimal(str(values[y])).adjusted(),
            },
        ),
        ForecastExercise(
            prefix
            + f'"estimate" (predict the numerical {endpoint} of {y} in {unit} from one observation) '
            f'and "above" (whether {y} is at least as high as {first}).' + sparse,
            {"estimate": values[y], "above": values[y] >= values[first]},
        ),
        ForecastExercise(
            prefix
            + f'"same_core" (sorted visible IDs with the same Bemis-Murcko scaffold as {y}, '
            "ignoring stereochemistry and grouping acyclic compounds together), "
            '"sparse" (fewer than two observations on this scaffold), '
            f'and "outside" (predict whether {y} falls strictly outside the visible measurement range).'
            + table,
            {
                "same_core": same,
                "sparse": len(same) < 2,
                "outside": not lo <= values[y] <= hi,
            },
        ),
    )


def project(task, stage, version):
    if type(stage) is not int or not 0 <= stage < 9:
        raise ValueError("invalid forecast stage")
    spec = task.verifier_spec
    # Decode only the fixed source format at curriculum construction.
    # No generated text, answer, or reasoning is read.
    _, found, assay = task.prompt.partition("\nSame assay. Recorded ")
    description, sep, _ = assay.partition("): ")
    endpoint, left, unit = description.partition(" (")
    if not (found and sep and left and endpoint and unit):
        raise ValueError("missing visible assay")
    context = {"endpoint": endpoint, "unit": unit}
    if spec["topic"] == "subset":
        _, found, limits = task.prompt.partition(
            'Give "selected", all candidate IDs at or above '
        )
        threshold, sep, rest = limits.partition(f" {unit} and with at most ")
        cutoff, end, _ = rest.partition(" non-hydrogen atoms")
        if not (found and sep and end):
            raise ValueError("missing subset criteria")
        context["limit"] = [float(threshold), int(cutoff)]
    item = build_forecast_tasks(task, **context)[stage]
    spec = dict(
        spec,
        expected={"calculation": item.calculation},
        skills=[spec["family"]],
        stage=stage,
        stage_aux=version,
        forecast_context=context,
    )
    return task.model_copy(
        update={
            "prompt": item.prompt,
            "task_id": digest([version, task.task_id, stage, item.prompt]),
            "verifier_spec": spec,
        }
    )


def verify_forecast(task, answer):
    spec = task.verifier_spec
    if (
        type(spec["stage"]) is not int
        or not 0 <= spec["stage"] < 9
        or spec["skills"] != [spec["family"]]
    ):
        return False
    item = build_forecast_tasks(task, **spec["forecast_context"])[spec["stage"]]
    return task.prompt == item.prompt and dumps(
        {"calculation": item.calculation}
    ) == dumps(spec["expected"]) == dumps(answer)
