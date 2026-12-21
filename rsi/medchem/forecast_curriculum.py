"""Training-only subproblems. Every prompt depends exclusively on visible information."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal

from .common import digest, dumps
from .data import LOGS
from .tasks import feature_counts, images
from .turns import forecast_drawings


@dataclass(frozen=True)
class ForecastExercise:
    prompt: str
    calculation: dict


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
        cutoff = counts[first]
    lo, hi = min(values[k] for k in known), max(values[k] for k in known)
    known_exercise = (
        ForecastExercise(
            prefix
            + '"difference" (first minus last visible value) and "order" (visible IDs ascending, ties by ID).'
            + table,
            {
                "difference": float(
                    Decimal(str(values[first])) - Decimal(str(values[last]))
                ),
                "order": sorted(known, key=lambda k: (values[k], k)),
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
            + '"endpoint", "unit" and "logarithmic" (true for LogD, LogP or LogS).'
            + table,
            {"endpoint": endpoint, "unit": unit, "logarithmic": spec["log"]},
        ),
        known_exercise,
        ForecastExercise(
            prefix
            + f'"nearest", the sorted visible IDs closest to {y} by absolute difference in non-hydrogen atom count.'
            + table,
            {"nearest": sorted(k for k in known if delta[k] == min(delta.values()))},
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
            + f'"range" (predict {y} below, inside including equality, or above the visible range) and "magnitude" (floor of logarithmic value as reported for LogD, LogP, LogS, otherwise floor of log10).'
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
    )


def project(task, stage, version):
    if type(stage) is not int or not 0 <= stage < 6:
        raise ValueError("invalid forecast stage")
    spec = task.verifier_spec
    assay = re.search(
        r"^Same assay\. Recorded (\S+) \((.+)\): ", task.prompt, re.MULTILINE
    )
    if not assay:
        raise ValueError("missing visible assay")
    context = {"endpoint": assay[1], "unit": assay[2]}
    if spec["topic"] == "subset":
        limit = re.search(
            r"at or above (\S+) .+ and with at most (\d+) non-hydrogen atoms",
            task.prompt,
        )
        if not limit:
            raise ValueError("missing subset criteria")
        context["limit"] = [float(limit[1]), int(limit[2])]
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
        or not 0 <= spec["stage"] < 6
        or spec["skills"] != [spec["family"]]
    ):
        return False
    item = build_forecast_tasks(task, **spec["forecast_context"])[spec["stage"]]
    return task.prompt == item.prompt and dumps(
        {"calculation": item.calculation}
    ) == dumps(spec["expected"]) == dumps(answer)
