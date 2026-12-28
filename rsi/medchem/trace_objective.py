"""Allocate only as much trajectory loss as the available comparisons justify."""

from __future__ import annotations

from . import reasoning


def coefficients(recipe, *, pair, kd):
    mass = recipe.get("trace_mass", reasoning.TRACE)
    pair_share = recipe.get("pair_share", 0.50)
    if not 0 < mass < 1 - reasoning.OPENING or not 0 < pair_share < 1:
        raise ValueError("invalid native learning coefficients")
    if pair and kd:
        return mass * pair_share, mass * (1 - pair_share)
    return mass if pair else 0.0, mass if kd else 0.0


def answer_weights(size, pair, kd, *, cot_conditioned=False, reference_ce_scale=1.0):
    if not 0 < reference_ce_scale <= 1:
        raise ValueError("invalid reference CE scale")
    weights = reasoning.partition(size, 0)
    scale = 1.0 if cot_conditioned else reference_ce_scale
    weights[2:] *= scale * (1 - reasoning.OPENING - pair - kd) / (1 - reasoning.OPENING)
    return weights
