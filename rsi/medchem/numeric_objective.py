"""Training-only numerical supervision at the last *original prompt* position.

Only the model's actual multimodal prompt reaches the backbone. Measurements,
quantile centres and per-candidate labels remain local arguments to the loss.
The small projection belongs to trainer state, never to a served model.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from rsi.train import heads

from . import train
from .common import digest
from .data import ENDPOINTS, LOGS
from .turns import forecast_drawings

BINS = 8
ENDPOINT_SLOTS = len(ENDPOINTS) + 1
MAX_CANDIDATES = 8  # MedChemFamily's A-H panel capacity
AUX_SHARE = 0.25


def endpoint_slot(endpoint: str | None) -> int:
    """Assign each known assay endpoint its own quantile-bin logits."""
    if endpoint in ENDPOINTS:
        return ENDPOINTS.index(endpoint)
    return len(ENDPOINTS)


_FIELDS = {
    "estimation": "value",
    "classification": "above",
    "ordering": "order",
    "subset": "selected",
}


def supports(task):
    spec = task.verifier_spec
    return (
        task.kind == "medchem"
        and spec.get("family") in ("prediction", "ranking")
        and _FIELDS.get(spec.get("topic")) in spec.get("expected", {})
        and not spec.get("stage_aux")
        and not spec.get("visible_steps")
    )


def has_tags(tags):
    return "value" in tags or "primary" in tags


def reserve(weights, tags):
    """Fund only from the value, order, selection or classification objective."""
    import torch

    tag = "value" if "value" in tags else "primary"
    chosen = torch.tensor([item == tag for item in tags], device=weights.device)
    share = float(weights[chosen].sum()) * AUX_SHARE
    result = weights.clone()
    result[chosen] *= 1.0 - AUX_SHARE
    return result, share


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


def ranking_loss(logits, values):
    """Pairwise logistic ranking with ties targeting equal propensity."""
    import torch
    from torch.nn import functional as F

    i, j = torch.triu_indices(len(values), len(values), 1, device=logits.device)
    target = 0.5 + 0.5 * (values[i] - values[j]).sign()
    return F.binary_cross_entropy_with_logits(logits[i] - logits[j], target)


def selection_loss(logits, labels):
    """Candidate BCE plus a set-level soft Jaccard loss, including empty sets."""
    from torch.nn import functional as F

    bce = F.binary_cross_entropy_with_logits(logits, labels)
    probability = logits.sigmoid()
    intersection = (probability * labels).sum()
    union = (labels + probability * (1 - labels)).sum()
    # One unit of smoothing gives the exactly empty prediction full credit
    # on empty targets and provides a penalty for any false positive.
    return bce, 1 - (1 + intersection) / (1 + union)


def make_head(model):
    """Stable initial projection across restarts, same-parent arms and OOM replay."""
    import torch

    try:
        weight = heads.find_head(model).lm_head.weight
    except TypeError:
        return None  # pure optimizer fixtures with no language head
    # Separate rows keep each assay endpoint's bins and ranking/subset logits distinct.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(417)
        head = torch.nn.Linear(
            weight.shape[-1],
            ENDPOINT_SLOTS * BINS + 2 * MAX_CANDIDATES + 1,
            device="cpu",
            dtype=torch.float32,
        )
    return head.to(weight.device)


@dataclass(frozen=True)
class NumericInput:
    batch: dict
    topic: str
    targets: tuple[float, ...]
    centers: tuple[float, ...]
    endpoint_index: int = len(ENDPOINTS)

    @property
    def metrics(self):
        return {
            "estimation": ("ordinal_loss", "distance_loss"),
            "classification": ("classification_loss", "classification_loss"),
            "ordering": ("ranking_loss", "ranking_loss"),
            "subset": ("membership_loss", "set_loss"),
        }[self.topic]

    def loss(self, model, head, *, detach_backbone=False):
        import torch
        from torch.nn import functional as F

        if head is None:
            raise TypeError("training-only numeric projection missing")
        device = next(model.parameters()).device
        ids = self.batch["ids"].to(device)
        cols = self.batch["cols"].to(device)
        hidden = heads.hidden_at(
            model,
            ids,
            torch.ones_like(ids),
            torch.zeros_like(cols),
            cols,
            pixel_values=self.batch["pixel_values"].to(device),
            image_grid_thw=self.batch["image_grid_thw"].to(device),
            use_cache=False,
        )
        if torch.is_grad_enabled() and not hidden.requires_grad:
            raise RuntimeError("numeric objective disconnected from backbone")
        features = hidden.detach().float() if detach_backbone else hidden.float()
        logits = head(features)[0]
        if self.topic == "estimation":
            base = self.endpoint_index * BINS
            p = logits[base : base + len(self.centers)].softmax(-1)
            centers = logits.new_tensor(self.centers)
            return ordinal_loss(p, centers, self.targets[0]), distance_loss(
                p, centers, self.targets[0]
            )
        n = len(self.targets)
        labels = logits.new_tensor(self.targets)
        rank_base = ENDPOINT_SLOTS * BINS
        if self.topic == "ordering":
            value = ranking_loss(logits[rank_base : rank_base + n], labels)
        elif self.topic == "subset":
            start = rank_base + MAX_CANDIDATES
            return selection_loss(logits[start : start + n], labels)
        elif self.topic == "classification":
            value = F.binary_cross_entropy_with_logits(logits[-1:], labels)
        else:
            raise ValueError("unknown numeric objective")
        # The caller averages both components. A lone objective gets all of
        # the reserved mass and the same metric key on each half.
        return value, value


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
        self.identity = digest(["pre-answer-numeric-v4-per-endpoint", self.series])

    @classmethod
    def from_public(cls, directory, cfg):
        from .data import load
        from .development_split import training

        return cls(training(load(directory, "train", cfg)))

    def centers(self, group):
        endpoint, unit, _ = self.series[group]
        values = [v for v, g in self.pools[endpoint, unit] if g != group]
        if not values:
            return ()
        return tuple(
            sorted(
                {values[round(i * (len(values) - 1) / (BINS - 1))] for i in range(BINS)}
            )
        )

    def targets(self, task):
        """Bind labels to train sources and keep the panel's candidate order."""
        if task.group_id not in self.series:
            raise ValueError("numeric task outside training split")
        endpoint, unit, source = self.series[task.group_id]
        spec = task.verifier_spec
        drawings = forecast_drawings(task)
        labels = spec["labels"]
        values = spec["values"]
        expected = spec["expected"]
        if (
            not supports(task)
            or spec.get("max_public_similarity") is not None
            or spec["log"] is not (endpoint in LOGS)
            or f"Same assay. Recorded {endpoint} ({unit}): " not in task.prompt
            or any(source.get(s) != values[k] for k, s in drawings.items())
            or len(set(drawings.values())) != len(drawings)
            or not 1 <= len(labels) <= MAX_CANDIDATES
            or labels != [k for k in drawings if k in labels]
        ):
            raise ValueError("numeric objective does not match training source")
        topic = spec["topic"]
        if topic == "estimation":
            (label,) = labels
            if expected["unit"] != unit or expected["value"] != values[label]:
                raise ValueError("invalid numeric measurement")
            return (log_value(values[label], endpoint),)
        if topic == "classification":
            (label,) = labels
            expected_above = values[label] >= spec["threshold"]
            if expected["above"] is not expected_above:
                raise ValueError("invalid threshold label")
            return (float(expected_above),)
        if len(labels) < 2:
            raise ValueError("insufficient candidates")
        if topic == "ordering":
            # Keep comparison in Python precision before transfer to float32.
            order = sorted({values[k] for k in labels})
            return tuple(float(order.index(values[k])) for k in labels)
        selected = expected["selected"]
        if not set(selected) <= set(labels) or len(set(selected)) != len(selected):
            raise ValueError("invalid candidate set")
        return tuple(float(k in selected) for k in labels)

    def prepare(self, task, proc, cfg, *, encoded):
        """Slice before the first generated ID. Never build an auxiliary prompt."""
        targets = self.targets(task)
        topic = task.verifier_spec["topic"]
        centers = self.centers(task.group_id) if topic == "estimation" else ()
        if topic == "estimation" and len(centers) < 2:
            return None, "insufficient_centers"
        end = train.prompt_length(encoded)
        if end < 1 or int(encoded["cols"][0]) != end - 1:
            raise ValueError("inconsistent causal prompt boundary")
        if end > cfg["max_seq_len"]:
            return None, "prompt_overflow"
        batch = {
            "ids": encoded["ids"][:, :end].clone(),
            "cols": encoded["cols"][:1].clone(),
            "pixel_values": encoded["pixel_values"],
            "image_grid_thw": encoded["image_grid_thw"],
        }
        endpoint = self.series[task.group_id][0]
        return (
            NumericInput(batch, topic, targets, centers, endpoint_slot(endpoint)),
            "examples",
        )
