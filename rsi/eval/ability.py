"""Ability scale for reporting (docs/PLAN.md §4.9, L1 and L2a). Pure Python.

Accuracy saturates; a logit scale built from the frozen generator's difficulty parameters
does not. The model is Rasch:

    P(item of cell j is solved by a model of ability theta) = sigmoid(theta - b_j)

where a cell is a (generator template, difficulty level) pair.

1. `fit_difficulty(base_results)`: the cell difficulties b_j, estimated ONCE on the base
   model, whose ability defines the origin (theta = 0): b_j = -logit(p_j), with p_j the
   base model's smoothed solve rate in the cell ((k + 1/2) / (n + 1), so that cells the
   base model always or never solves stay finite), then shifted by a common constant so
   that the base model's own estimate on those results is exactly 0.
2. `estimate_ability(results, table)`: the maximum-likelihood theta of any model on that
   scale (Newton's method on the Rasch likelihood with the b_j fixed), with a percentile
   bootstrap interval. `ability_gain` is the difference of two models on the same items,
   which is what L2a tracks over generations.

The bootstrap resamples generator templates within each domain, the same clusters as the
gate's hierarchical bootstrap (`rsi.eval.stats`): items of one template are correlated, so
templates are the independent units. The difficulty table is treated as fixed; its own
sampling error is common to all models compared on it and is not in the interval.

Requests that failed (nothing was generated) are left out; a truncated answer counts as
not solved, as in the gate. Cells without a difficulty (a template the base model was not
measured on) cannot be placed on the scale: they are left out and counted in `n_unscaled`.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from rsi.eval.harness import ItemResult

THETA_MAX = 8.0  # |theta| is clamped here: a model that solves everything (or nothing) has no finite MLE
SCALE_VERSION = "rasch-v1"

Cell = tuple[str, int]  # (template id, difficulty level)


def _cell(r: ItemResult) -> Cell:
    return (r.cluster, -1 if r.difficulty is None else int(r.difficulty))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass(frozen=True)
class DifficultyTable:
    base_ckpt: str
    cells: dict[Cell, tuple[float, int, int]]  # cell -> (difficulty b, n results, n solved) of the base model
    version: str = SCALE_VERSION

    def to_json(self) -> dict:
        return {"version": self.version, "base_ckpt": self.base_ckpt,
                "cells": [{"template": t, "level": lv, "b": b, "n": n, "k": k}
                          for (t, lv), (b, n, k) in sorted(self.cells.items())]}

    @classmethod
    def from_json(cls, d: dict) -> DifficultyTable:
        if d.get("version") != SCALE_VERSION:
            raise ValueError(f"difficulty table has version {d.get('version')!r}, expected {SCALE_VERSION}")
        return cls(d["base_ckpt"], {(c["template"], int(c["level"])): (float(c["b"]), int(c["n"]), int(c["k"]))
                                    for c in d["cells"]})


@dataclass(frozen=True)
class Ability:
    theta: float
    lower: float
    upper: float
    conf: float
    n_results: int  # results placed on the scale
    n_unscaled: int  # results in cells without a difficulty
    clamped: bool  # the estimate sits at +-THETA_MAX: everything (or nothing) was solved


@dataclass(frozen=True)
class Gain:
    estimate: float  # theta(candidate) - theta(reference)
    lower: float
    upper: float
    conf: float


def fit_difficulty(base_results: Iterable[ItemResult]) -> DifficultyTable:
    """Cell difficulties from the base model's results (its ability is the origin of the scale)."""
    n: dict[Cell, int] = defaultdict(int)
    k: dict[Cell, int] = defaultdict(int)
    ckpts = set()
    for r in base_results:
        if r.failed:
            continue
        n[_cell(r)] += 1
        k[_cell(r)] += int(r.correct)
        ckpts.add(r.ckpt)
    if not n:
        raise ValueError("no usable results to fit difficulties on")
    if len(ckpts) != 1:
        raise ValueError(f"difficulties are fitted on one model, got results of {sorted(ckpts)}")
    cells = {c: (math.log((n[c] - k[c] + 0.5) / (k[c] + 0.5)), n[c], k[c]) for c in n}
    # The smoothing pulls small cells towards 0; shift all difficulties so that the base model's own
    # maximum-likelihood ability on these results is exactly 0 (a shift does not change differences).
    origin, clamped = _mle([(b, nj, kj) for b, nj, kj in cells.values()])
    if not clamped:
        cells = {c: (b - origin, nj, kj) for c, (b, nj, kj) in cells.items()}
    return DifficultyTable(ckpts.pop(), cells)


# Sufficient statistics of a model on the scale: per cell (b, n, k), grouped by (domain, template).
_Groups = dict[tuple[str, str], dict[Cell, list]]


def _groups(results: Iterable[ItemResult], table: DifficultyTable) -> tuple[_Groups, int, int]:
    groups: _Groups = defaultdict(dict)
    used = unscaled = 0
    for r in results:
        if r.failed:
            continue
        c = _cell(r)
        if c not in table.cells:
            unscaled += 1
            continue
        acc = groups[(r.domain, r.cluster)].setdefault(c, [table.cells[c][0], 0, 0])
        acc[1] += 1
        acc[2] += int(r.correct)
        used += 1
    return groups, used, unscaled


def _mle(cells: Sequence[tuple[float, float, float]]) -> tuple[float, bool]:
    """theta maximising sum_j [k_j log s(theta - b_j) + (n_j - k_j) log(1 - s(theta - b_j))]; (theta, clamped)."""
    n = sum(c[1] for c in cells)
    k = sum(c[2] for c in cells)
    if n <= 0:
        raise ValueError("no results on the scale")
    if k <= 0:
        return -THETA_MAX, True
    if k >= n:
        return THETA_MAX, True
    theta = 0.0
    for _ in range(100):
        grad = hess = 0.0
        for b, nj, kj in cells:
            p = _sigmoid(theta - b)
            grad += kj - nj * p
            hess += nj * p * (1.0 - p)
        if hess < 1e-12:
            break
        step = max(-2.0, min(2.0, grad / hess))  # the likelihood is concave; the cap only tames far starts
        theta += step
        if abs(theta) >= THETA_MAX:
            return math.copysign(THETA_MAX, theta), True
        if abs(step) < 1e-10:
            break
    return theta, False


def _flat(groups: _Groups, weights: dict[tuple[str, str], int] | None = None) -> list[tuple[float, float, float]]:
    out = []
    for key, cells in groups.items():
        w = 1 if weights is None else weights.get(key, 0)
        if w:
            out.extend((b, n * w, k * w) for b, n, k in cells.values())
    return out


def _resample(keys_by_domain: dict[str, list[tuple[str, str]]], rng: random.Random) -> dict[tuple[str, str], int]:
    weights: dict[tuple[str, str], int] = defaultdict(int)
    for keys in keys_by_domain.values():
        for _ in keys:
            weights[rng.choice(keys)] += 1
    return weights


def _by_domain(keys: Iterable[tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in sorted(keys):
        out[key[0]].append(key)
    return out


def _interval(draws: list[float], conf: float) -> tuple[float, float]:
    xs = sorted(draws)
    a = (1.0 - conf) / 2.0
    return xs[int(a * len(xs))], xs[min(len(xs) - 1, int((1.0 - a) * len(xs)))]


def _check(conf: float, n_boot: int) -> None:
    if not 0.5 <= conf < 1.0 or n_boot < 1:
        raise ValueError("need conf in [0.5, 1) and n_boot >= 1")


def estimate_ability(results: Iterable[ItemResult], table: DifficultyTable, *, n_boot: int = 1000,
                     seed: int = 0, conf: float = 0.95) -> Ability:
    """Ability of the model that produced `results`, in logits relative to the base model."""
    _check(conf, n_boot)
    groups, used, unscaled = _groups(results, table)
    if not used:
        raise ValueError("none of the results lies in a cell with a fitted difficulty")
    theta, clamped = _mle(_flat(groups))
    rng = random.Random(seed)
    keys = _by_domain(groups)
    draws = []
    for _ in range(n_boot):
        cells = _flat(groups, _resample(keys, rng))
        draws.append(_mle(cells)[0])
    lo, hi = _interval(draws, conf)
    return Ability(theta, lo, hi, conf, used, unscaled, clamped)


def ability_gain(cand: Iterable[ItemResult], ref: Iterable[ItemResult], table: DifficultyTable, *,
                 n_boot: int = 1000, seed: int = 0, conf: float = 0.95) -> Gain:
    """theta(cand) - theta(ref) with a paired bootstrap interval (the same templates are drawn for both).

    Both result sets should cover the same items and seeds (as the gate's do); templates
    present for only one of the models are left out.
    """
    _check(conf, n_boot)
    gc, _, _ = _groups(cand, table)
    gr, _, _ = _groups(ref, table)
    common = set(gc) & set(gr)
    if not common:
        raise ValueError("the two result sets share no template on the scale")
    gc = {key: gc[key] for key in common}
    gr = {key: gr[key] for key in common}
    point = _mle(_flat(gc))[0] - _mle(_flat(gr))[0]
    rng = random.Random(seed)
    keys = _by_domain(common)
    draws = []
    for _ in range(n_boot):
        w = _resample(keys, rng)
        draws.append(_mle(_flat(gc, w))[0] - _mle(_flat(gr, w))[0])
    lo, hi = _interval(draws, conf)
    return Gain(point, lo, hi, conf)
