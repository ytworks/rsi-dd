"""Train-only ordinal supervision for scalar predictions.

The ordinary answer retains exact measurement supervision. A second, causal
input reads only the visible series and held-source-out bin centres. Its label
is never in the model input. No changes to the tokenizer, head or inference.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from . import train
from .common import digest
from .data import LOGS
from .turns import forecast_drawings

BINS = 8
# Fraction of the *value* budget, not of the example or of the whole batch.
AUX_SHARE = 0.25


def log_value(y, endpoint):
    if type(y) not in (float, int) or not math.isfinite(y):
        raise ValueError("invalid training measurement")
    return y if endpoint in LOGS else math.log10(y)


def ordinal_loss(probability, centers, target):
    """Ranked probability score with thresholds halfway between adjacent centres."""
    boundaries = (centers[1:] + centers[:-1]) / 2
    above = (boundaries >= target).to(probability.dtype)
    return (probability.cumsum(-1)[..., :-1] - above).square().mean(-1)


def distance_loss(probability, centers, target):
    """Expected absolute log error in the original endpoint's log units."""
    return (probability * (centers - target).abs()).sum(-1)


@dataclass(frozen=True)
class NumericInput:
    batch: dict
    candidates: tuple[int, ...]
    centers: tuple[float, ...]
    target: float

    def loss(self, model):

        def losses(logits):
            # Restrict to the legal one-token ordinal choices. This position
            # alone has a conditional objective, not an auxiliary opening CE.
            probability = logits[:, list(self.candidates)].float().softmax(-1)
            c = probability.new_tensor(self.centers)
            return (
                ordinal_loss(probability, c, self.target),
                distance_loss(probability, c, self.target),
            )

        ordinal, distance = train.positions(model, self.batch, losses, ())
        return ordinal.sum(), distance.sum()


def _codes(tokenizer, size):
    """The same two framing tokens must precede each distinct digit."""
    turns = [
        tokenizer.encode(train.render_target(str(i)), add_special_tokens=False)
        for i in range(size)
    ]
    if any(
        len(t) != 5 or t[:2] != turns[0][:2] or t[3:] != turns[0][3:] for t in turns
    ):
        return None
    ids = tuple(t[2] for t in turns)
    if len(set(ids)) != size or any(
        i < 0 or i >= len(tokenizer) or i in turns[0][:2] + turns[0][3:] for i in ids
    ):
        return None
    return ids


class NumericObjective:
    """Per-endpoint, per-unit centres from the filtered training partition only."""

    def __init__(self, records):
        self.series = {}
        self.pools = defaultdict(list)
        for row in records:
            group, endpoint, unit = row["group"], row["endpoint"], row["unit"]
            if (
                any(row.get(k, "train") != "train" for k in ("role", "split"))
                or "max_public_similarity" in row
                or group in self.series
            ):
                raise ValueError("expected distinct training sources")
            values = {x["smiles"]: x["value"] for x in row["compounds"]}
            if not values or len(values) != len(row["compounds"]):
                raise ValueError("invalid measurement series")
            self.series[group] = (endpoint, unit, values)
            self.pools[endpoint, unit].extend(
                (log_value(y, endpoint), group) for y in values.values()
            )
        for pool in self.pools.values():
            pool.sort()
        self.identity = digest(self.series)

    @classmethod
    def from_public(cls, directory, cfg):
        from .data import load
        from .development_split import training

        return cls(training(load(directory, "train", cfg)))

    def centers(self, group):
        endpoint, unit, _ = self.series[group]
        # Exclude the entire current article, even for sparsely represented
        # endpoints where its hidden measurement could be a bin centre.
        values = [v for v, g in self.pools[endpoint, unit] if g != group]
        if not values:
            return ()
        return tuple(
            sorted(
                {values[round(i * (len(values) - 1) / (BINS - 1))] for i in range(BINS)}
            )
        )

    def question(self, task):
        spec = task.verifier_spec
        if task.group_id not in self.series:
            raise ValueError("numeric task outside training split")
        endpoint, unit, source = self.series[task.group_id]
        drawings = forecast_drawings(task)
        (label,) = spec["labels"]
        observed = spec["values"]
        if (
            label not in drawings
            or spec["log"] is not (endpoint in LOGS)
            or spec["expected"]["unit"] != unit
            or spec["expected"]["value"] != observed[label]
            or any(source.get(smiles) != observed[k] for k, smiles in drawings.items())
            or len(set(drawings.values())) != len(drawings)
        ):
            raise ValueError("numeric objective does not match training source")
        centers = self.centers(task.group_id)
        visible = ", ".join(f"{k}={observed[k]}" for k in drawings if k != label)
        choices = ", ".join(f"{i}={v!r}" for i, v in enumerate(centers))
        scale = "reported" if endpoint in LOGS else "base-10 logarithm of"
        prompt = (
            f"Images in order: {', '.join(drawings)}. "
            f"Same assay. Recorded {endpoint} ({unit}): {visible}. "
            f"Estimate the {scale} {endpoint} for {label}. "
            f"Choose the nearest centre. Choices: {choices}. "
            "Reply with one digit giving the choice index."
        )
        query = task.model_copy(
            update={
                "task_id": digest(["numeric-distance-v1", prompt, task.image_refs]),
                "prompt": prompt,
                "verifier_spec": {k: spec[k] for k in ("draw", "style")},
            }
        )
        return query, centers, log_value(observed[label], endpoint)

    def prepare(self, task, proc, cfg):
        query, centers, target = self.question(task)
        if len(centers) < 2:
            return None, "insufficient_centers"
        candidates = _codes(proc.tokenizer, len(centers))
        if candidates is None:
            return None, "unsupported_tokenizer"
        try:
            encoded = train.encode(
                proc, train.Example(query, "0"), cfg, allow_windows=True
            )
        except train.TooLong:
            return None, "prompt_overflow"
        # Reuse the ordinary image + assistant framing. Discard the fixed
        # placeholder and all subsequent tokens before the forward pass.
        end = encoded["ids"].shape[1] - len(encoded["labels"]) + 2
        if end > cfg["max_seq_len"]:
            return None, "prompt_overflow"
        batch = {
            "ids": encoded["ids"][:, :end],
            "cols": encoded["cols"][2:3],
            "pixel_values": encoded["pixel_values"],
            "image_grid_thw": encoded["image_grid_thw"],
        }
        return NumericInput(batch, candidates, centers, target), "examples"


def reserve(weights, tags):
    """Keep KL, thought, syntax, unit and structure coefficients untouched."""
    import torch

    chosen = torch.tensor([tag == "value" for tag in tags], device=weights.device)
    share = float(weights[chosen].sum()) * AUX_SHARE
    result = weights.clone()
    result[chosen] *= 1.0 - AUX_SHARE
    return result, share
