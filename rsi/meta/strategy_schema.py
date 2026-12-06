"""The space of training strategies the Meta-Improvement Controller may search (docs/PLAN.md §4.8).

`WHITELIST` is the complete list of tunable fields. A strategy is one value per field;
`StrategySpace` validates full assignments and partial changes against it and rejects
everything else with a `SchemaError` that names the field and the rule it broke.

Deliberately NOT representable (PLAN §4.8 "不可侵"): evaluation data and the seeds used to
draw or run it, verifiers, promotion thresholds (owned by `rsi.eval.promote`), generation
and stage budgets, the inference settings of the evaluation, file paths and model names.
The LoRA rank is not a field either: it belongs to the lineage. Every generation continues
the adapter of its parent, and TRAIN cannot change the rank of an adapter that exists
(`rsi.pipeline.train`), so a trial that drew another rank would fail in every generation but
the first. It is set once in the strategy file (`train.params.rank`) and carried along.
There is no free-form string and no nested value anywhere: every field is a bounded number
or one of a fixed set of choices, so a value that passes validation cannot carry text or
code. The only token limit in here is the teacher's per-task cap, and it is bounded.

Canonical form: integer fields are `int`, float fields are `float` rounded to 6 significant
digits, the task-kind mix is divided by its greatest common divisor. `Strategy.strategy_id`
is a hash of the canonical form, so equal strategies always get the same id.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from rsi.store.schemas import content_hash

SCHEMA_VERSION = 2  # 2: train.lora_rank removed, select.gradient_mode "none", five losses, ladder level 4
SECTIONS: tuple[str, ...] = ("curriculum", "teacher", "select", "train", "stop")
TASK_KINDS: tuple[str, ...] = ("deduction", "abduction", "induction")  # rsi.curriculum.azr_tasks.KINDS
MIN_BAND_WIDTH = 0.1
_MAX_SAMPLE_TRIES = 1000


class SchemaError(ValueError):
    """A value or a change that is outside the strategy space."""

    def __init__(self, field: str, rule: str):
        super().__init__(f"{field}: {rule}")
        self.field, self.rule = field, rule


def _show(value: Any, limit: int = 48) -> str:
    """Short printable form of an untrusted value for an error message."""
    try:
        text = repr(value)
    except Exception:  # noqa: BLE001 - e.g. an integer too long to print
        text = f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass(frozen=True)
class Field:
    kind: str  # "int", "float" or "choice"
    default: Any
    lo: float | None = None
    hi: float | None = None
    choices: tuple = ()
    log: bool = False  # sampled uniformly in log space
    doc: str = ""

    def allowed(self) -> str:
        if self.kind == "choice":
            return "one of " + ", ".join(json.dumps(c) for c in self.choices)
        return f"{self.lo:g} to {self.hi:g}"

    def values(self) -> tuple | None:
        """Every allowed value when there are at most 16 of them, else None."""
        if self.kind == "choice":
            return self.choices
        if self.kind == "int" and self.hi - self.lo < 16:
            return tuple(range(int(self.lo), int(self.hi) + 1))
        return None


def _int(lo: int, hi: int, default: int, doc: str) -> Field:
    return Field("int", default, lo, hi, doc=doc)


def _float(lo: float, hi: float, default: float, doc: str, log: bool = False) -> Field:
    return Field("float", default, lo, hi, log=log, doc=doc)


def _choice(choices: tuple, default: Any, doc: str) -> Field:
    return Field("choice", default, choices=choices, doc=doc)


# Defaults are the initial strategy pi_0, and they are what the stages use when a strategy file
# says nothing about a field (`rsi.pipeline.{analyze,propose,teach,select,train}` read every
# field below; TRAIN takes its defaults from this table). The values are those of
# configs/strategy/default.yaml where it has one, else the guide values of docs/PLAN.md;
# placeholders until Phase 0, like the rest of the default strategy file.
# Fields that only act together with another one: select.w_* need a gradient mode other than
# "none"; train.rounds, train.steps_per_round and stop.patience need a loss with on-policy rounds
# (opsd, sft_then_opsd, grpo); train.top_k needs OPSD; curriculum.mix_* is the AZR family's mix.
WHITELIST: dict[str, Field] = {
    # ---- curriculum (PLAN §4.3)
    **{f"curriculum.mix_{k}": _int(0, 10, 1, f"relative weight of {k} tasks in the proposal mix")
       for k in TASK_KINDS},
    "curriculum.pass_rate_low": _float(0.05, 0.60, 0.2, "lower edge of the target student pass-rate band"),
    "curriculum.pass_rate_high": _float(0.20, 0.95, 0.6, "upper edge of the target student pass-rate band"),
    "curriculum.n_proposals": _int(250, 16000, 4000, "task proposals per generation"),
    # ---- teacher (PLAN §4.4): 1 single sample, 2 k samples, 3 revision, 4 verifier-guided search.
    # L5 is Track B only.
    "teacher.start_level": _int(1, 3, 2, "first ladder level tried"),
    "teacher.max_level": _int(1, 4, 3, "last ladder level tried (4 = verifier-guided search)"),
    "teacher.l2_samples": _choice((4, 8, 16, 32), 16, "L2: largest cumulative number of samples (4, 8, ... up to this)"),
    "teacher.l3_revisions": _int(1, 5, 3, "L3: revision rounds"),
    "teacher.max_tokens_per_task": _int(20_000, 400_000, 200_000, "teacher output-token cap per task (B_max)"),
    # ---- selection (PLAN §4.6): S = w_align*align + w_novelty*novelty + w_brevity*brevity
    #                                  - w_redundancy*redundancy - w_harm*harm, computed by TRAIN
    #      when gradient_mode is not "none"; with "none" SELECT's frontier ranking alone decides.
    "select.w_align": _float(0.0, 1.0, 1.0, "weight of gradient alignment"),
    "select.w_novelty": _float(0.0, 1.0, 0.5, "weight of novelty"),
    "select.w_brevity": _float(0.0, 1.0, 0.25, "weight of brevity"),
    "select.w_redundancy": _float(0.0, 1.0, 0.5, "penalty weight of redundancy"),
    "select.w_harm": _float(0.0, 1.0, 0.5, "penalty weight of harm to already solved tasks"),
    "select.fraction": _float(0.05, 1.0, 1.0, "fraction of the scored experiences that is kept"),
    "select.gradient_mode": _choice(("none", "lora", "last4_layers", "random_projection"), "none",
                                    "which gradient the alignment score uses (none: no gradient selection)"),
    # ---- training (PLAN §4.7)
    "train.loss": _choice(("sft", "opsd", "sft_then_opsd", "srt", "grpo"), "sft",
                          "training loss (rsi.pipeline.train.LOSSES)"),
    "train.learning_rate": _float(1e-6, 1e-3, 1e-4, "peak learning rate", log=True),
    "train.steps_per_round": _int(50, 1000, 200, "optimiser steps per on-policy round"),
    "train.rounds": _int(1, 16, 3, "on-policy rounds (total steps = rounds * steps_per_round)"),
    "train.top_k": _choice((64, 128, 256, 512), 256, "OPSD: teacher tokens kept before the tail bucket"),
    # ---- stopping
    "stop.patience": _int(1, 10, 2, "rounds without improvement on the dev probe before training stops"),
}

_MIX = tuple(f"curriculum.mix_{k}" for k in TASK_KINDS)


def _check_constraints(v: Mapping[str, Any]) -> None:
    if sum(v[m] for m in _MIX) < 1:
        raise SchemaError("curriculum.mix_*", "at least one task kind needs a weight above 0")
    lo, hi = v["curriculum.pass_rate_low"], v["curriculum.pass_rate_high"]
    if hi - lo < MIN_BAND_WIDTH - 1e-9:
        raise SchemaError("curriculum.pass_rate_high",
                          f"the band [{lo:g}, {hi:g}] is narrower than {MIN_BAND_WIDTH:g}")
    if v["teacher.start_level"] > v["teacher.max_level"]:
        raise SchemaError("teacher.start_level",
                          f"{v['teacher.start_level']} is above teacher.max_level {v['teacher.max_level']}")
    if v["select.w_align"] + v["select.w_novelty"] + v["select.w_brevity"] <= 0:
        raise SchemaError("select.w_*", "w_align, w_novelty and w_brevity cannot all be 0")


@dataclass(frozen=True)
class Strategy:
    """A complete point of the strategy space in canonical form. Build one with `StrategySpace`."""

    items: tuple[tuple[str, Any], ...]  # sorted by field name

    @property
    def values(self) -> dict[str, Any]:
        return dict(self.items)

    @cached_property
    def strategy_id(self) -> str:
        return content_hash({"schema": SCHEMA_VERSION, "values": dict(self.items)})

    def __getitem__(self, name: str) -> Any:
        return self._lookup[name]

    @cached_property
    def _lookup(self) -> dict[str, Any]:
        return dict(self.items)

    def diff_from(self, base: Strategy) -> dict[str, Any]:
        """The fields in which this strategy differs from `base`, with this strategy's values."""
        other = base.values
        return {k: v for k, v in self.items if k not in other or other[k] != v or type(other[k]) is not type(v)}


class StrategySpace:
    """Strict schema over `WHITELIST`: validation, canonical form, uniform sampling."""

    def __init__(self, fields: Mapping[str, Field] = WHITELIST):
        self.fields: dict[str, Field] = dict(fields)

    # ------------------------------------------------------------ validation

    def check_value(self, name: Any, value: Any) -> Any:
        """Canonical form of one field value. Raises `SchemaError` for an unknown field, a wrong
        type (no coercion: "16", 16.0 and True are not the integer 16) or a value out of range."""
        if not isinstance(name, str) or name not in self.fields:
            raise SchemaError(_show(name), "unknown field (not in the strategy whitelist)")
        f = self.fields[name]
        if f.kind == "choice":
            for c in f.choices:
                if type(value) is type(c) and value == c:
                    return c
            raise SchemaError(name, f"{_show(value)} is not one of {list(f.choices)}")
        if f.kind == "int":
            if type(value) is not int:
                raise SchemaError(name, f"expected an integer, got {type(value).__name__}")
        elif type(value) not in (int, float):
            raise SchemaError(name, f"expected a number, got {type(value).__name__}")
        elif isinstance(value, float) and not math.isfinite(value):
            raise SchemaError(name, "not a finite number")
        if value < f.lo:
            raise SchemaError(name, f"{_show(value)} is below the minimum {f.lo:g}")
        if value > f.hi:
            raise SchemaError(name, f"{_show(value)} is above the maximum {f.hi:g}")
        return value if f.kind == "int" else float(f"{float(value):.6g}")

    def _finish(self, values: dict[str, Any]) -> Strategy:
        _check_constraints(values)
        g = math.gcd(*(values[m] for m in _MIX))
        for m in _MIX:
            values[m] //= g
        return Strategy(tuple(sorted(values.items())))

    def validate(self, values: Any) -> Strategy:
        """A full assignment `{field: value}`: every whitelisted field, and nothing else."""
        if not isinstance(values, Mapping):
            raise SchemaError("<strategy>", f"expected an object, got {type(values).__name__}")
        out = {name: self.check_value(name, value) for name, value in values.items()}
        missing = sorted(set(self.fields) - set(out))
        if missing:
            raise SchemaError(missing[0], "missing field")
        return self._finish(out)

    def apply(self, base: Strategy, changes: Any) -> Strategy:
        """`base` with `changes` (`{field: new value}`, whitelisted fields only) applied."""
        if not isinstance(changes, Mapping):
            raise SchemaError("changes", f"expected an object, got {type(changes).__name__}")
        if not changes:
            raise SchemaError("changes", "empty")
        if len(changes) > len(self.fields):
            raise SchemaError("changes", f"{len(changes)} entries, the schema has {len(self.fields)} fields")
        out = dict(self.validate(base.values).items)
        out.update({name: self.check_value(name, value) for name, value in changes.items()})
        return self._finish(out)

    def default(self) -> Strategy:
        return self.validate({name: f.default for name, f in self.fields.items()})

    # -------------------------------------------------------------- sampling

    def discrete_fields(self) -> dict[str, tuple]:
        """Fields with at most 16 allowed values, and those values."""
        return {name: vals for name, f in self.fields.items() if (vals := f.values()) is not None}

    def sample(self, rng: random.Random,
               choose: Callable[[str, tuple, random.Random], Any] | None = None) -> Strategy:
        """One strategy with every field drawn independently and uniformly over its allowed
        values (floats: uniform, or log-uniform where the field says so, rounded to 3
        significant digits), redrawn until the cross-field rules hold. `choose(name, values,
        rng)` replaces the uniform draw for fields with at most 16 values."""
        discrete = self.discrete_fields()
        pick = choose or (lambda _name, vals, r: r.choice(vals))
        for _ in range(_MAX_SAMPLE_TRIES):
            v: dict[str, Any] = {}
            for name in sorted(self.fields):
                f = self.fields[name]
                if name in discrete:
                    v[name] = pick(name, discrete[name], rng)
                elif f.kind == "int":
                    v[name] = rng.randint(int(f.lo), int(f.hi))
                elif f.log:
                    v[name] = float(f"{math.exp(rng.uniform(math.log(f.lo), math.log(f.hi))):.3g}")
                else:
                    v[name] = float(f"{rng.uniform(f.lo, f.hi):.3g}")
            try:
                return self.validate(v)
            except SchemaError:
                continue
        raise RuntimeError("could not draw a valid strategy")  # the rules reject a small share of draws

    # --------------------------------------------------------------- display

    def table(self, current: Strategy | None = None) -> list[dict[str, Any]]:
        """One row per field: name, type, allowed values, default (and the current value)."""
        rows = []
        for name, f in self.fields.items():
            row = {"field": name, "type": f.kind, "allowed": f.allowed(), "default": f.default, "doc": f.doc}
            if current is not None:
                row["current"] = current[name]
            rows.append(row)
        return rows


SPACE = StrategySpace()
