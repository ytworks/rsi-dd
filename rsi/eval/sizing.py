"""How many evaluation items a decision needs (dev instruction 2/2 item 7).

A paired comparison of two models on n items, where they disagree on a share d of the items (the
discordance), has a standard error of about sqrt(d / n) for the accuracy difference (PLAN §7). To find a
true difference of `mde_pp` with probability `power` in a one-sided test at `alpha`:

    n = (z(1 - alpha) + z(power))^2 * d / mde^2 * design_effect

`design_effect` = 1 + (m - 1) * icc for clusters of m correlated items (templates, documents, cases) with
intra-cluster correlation icc; inference seeds per item are replicates that add little when their answers
agree (`seed_correlation` 1: none, the conservative default). `discordance` comes from measured paired
results where there are some (`measured_discordance`: E0's re-runs, an earlier generation's gate), else
the planning value 0.15.

`items_needed` gives n, `mde_for` the detectable difference of a given n. The gate (`gate.power`) and an
experiment's common evaluation (`common_eval.power`) size themselves from this instead of a fixed count,
so the evaluation is as large as the claim needs and no larger; `rsi experiment ID --estimate` shows the
design next to the whole pipeline's estimated GPU time before anything runs.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_DISCORDANCE = 0.15


class PowerDesign(BaseModel):
    """What an evaluation must be able to show (a configuration section)."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    mde_pp: float = Field(gt=0, le=50)  # smallest true difference (percentage points) it must detect
    power: float = Field(default=0.8, ge=0.5, lt=1)
    alpha: float = Field(default=0.05, gt=0, lt=0.5)  # one-sided, of one comparison (corrections included)
    discordance: float = Field(default=DEFAULT_DISCORDANCE, gt=0, le=1)  # planning value without measurements
    design_effect: float = Field(default=1.0, ge=1.0)  # 1 + (m - 1) * icc of the item clusters
    seed_correlation: float = Field(default=1.0, ge=0.0, le=1.0)  # of answers to one item under several seeds
    min_items: int = Field(default=50, ge=1)  # per group (domain / skill) whatever the formula says
    discordance_file: str | None = None  # measured values (`measured_discordance` output): used when present


def _z(p: float) -> float:
    return NormalDist().inv_cdf(p)


def effective_discordance(design: PowerDesign, seeds: int, discordance: float | None = None) -> float:
    """The discordance of the per-item mean over `seeds` inference seeds (fewer disagreements when seeds
    of one item are not perfectly correlated)."""
    d = design.discordance if discordance is None else discordance
    s = max(1, int(seeds))
    return d * (1 + (s - 1) * design.seed_correlation) / s


def items_needed(design: PowerDesign, *, seeds: int = 1, discordance: float | None = None) -> int:
    """Paired items (in all) the design needs."""
    d = effective_discordance(design, seeds, discordance)
    n = (_z(1 - design.alpha) + _z(design.power)) ** 2 * d / (design.mde_pp / 100) ** 2 * design.design_effect
    return max(design.min_items, math.ceil(n))


def mde_for(n_items: int, design: PowerDesign, *, seeds: int = 1, discordance: float | None = None) -> float:
    """The smallest true difference (pp) `n_items` paired items detect under the design."""
    if n_items < 1:
        raise ValueError("n_items must be >= 1")
    d = effective_discordance(design, seeds, discordance)
    return round(100 * (_z(1 - design.alpha) + _z(design.power)) * math.sqrt(d * design.design_effect / n_items), 3)


def per_group(total: int, groups: int, minimum: int = 1) -> int:
    """Items per group (domain) for `total` items macro-averaged over `groups` groups."""
    return max(minimum, math.ceil(total / max(1, groups)))


def measured_discordance(pairs: Mapping[str, Sequence[tuple[bool, bool]]]) -> dict[str, float]:
    """Per group, the share of paired cells on which two models disagree (from results on the same items
    and seeds, e.g. two runs of E0's baseline or candidate and parent of a gate)."""
    return {g: round(sum(a != b for a, b in v) / len(v), 6) for g, v in sorted(pairs.items()) if v}


def discordance_of(design: PowerDesign, group: str | None = None) -> float:
    """The design's discordance: the measured value of `group` (or the largest measured one) from
    `discordance_file` when it exists, else the planning value."""
    if design.discordance_file:
        p = Path(design.discordance_file)
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            vals = data.get("discordance", data)
            if group is not None and group in vals:
                return float(vals[group])
            if vals:
                return float(max(vals.values()))
    return design.discordance


def plan(design: PowerDesign, *, groups: Sequence[str], seeds: int, requests_per_item: int = 1,
         n_models: int = 2, tokens_per_request: float = 0.0, tok_per_s: float = 1.0) -> dict[str, Any]:
    """The evaluation the design asks for over `groups` (macro average): items in all and per group (the
    largest measured discordance decides), the detectable difference it reaches, requests and GPU seconds."""
    d = max(discordance_of(design, g) for g in groups) if groups else design.discordance
    total = items_needed(design, seeds=seeds, discordance=d)
    each = per_group(total, len(groups), design.min_items)
    n = each * max(1, len(groups))
    requests = n * seeds * requests_per_item * n_models
    return {"mde_pp": design.mde_pp, "power": design.power, "alpha": design.alpha, "discordance": d,
            "design_effect": design.design_effect, "items": n, "items_per_group": each, "groups": len(groups),
            "seeds": seeds, "reached_mde_pp": mde_for(n, design, seeds=seeds, discordance=d),
            "requests": requests, "gpu_s": requests * tokens_per_request / tok_per_s}
