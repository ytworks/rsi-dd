"""Optional cross-generation memory that biases the random-search baseline (docs/PLAN.md §4.8).

One Beta-Bernoulli arm per (field, value), for the strategy fields that have few allowed
values. A trial is a success for the values it *changed* when it scored above the incumbent
of its generation on meta_dev (rounded aggregates from the guard, nothing per-item). A draw
is Thompson sampling, so with no observations it is exactly the uniform draw it replaces.

The state is the list of observations, each with its generation, and a draw for generation g
uses only the observations of earlier generations. The random-search strategy of a generation
is therefore the same when its META stage is run again after it has already recorded results.

    bandit = ChoiceBandit(SPACE.discrete_fields())
    strategy = SPACE.sample(rng, choose=bandit.chooser(before_gen=gen))
"""
from __future__ import annotations

import json
import os
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

MAX_OBSERVATIONS = 512  # the oldest are dropped; about 6 trials are observed per generation


class ChoiceBandit:
    def __init__(self, arms: Mapping[str, Sequence[Any]], *, prior: float = 1.0):
        if prior <= 0:
            raise ValueError("prior must be positive")
        self.prior = prior
        self.arms: dict[str, tuple] = {name: tuple(values) for name, values in arms.items()}
        self._obs: dict[str, tuple[int, bool, dict[str, Any]]] = {}  # key -> (gen, improved, changes)

    def _index(self, name: str, value: Any) -> int | None:
        for i, v in enumerate(self.arms.get(name, ())):
            if type(v) is type(value) and v == value:
                return i
        return None

    def observe(self, key: str, gen: int, changes: Mapping[str, Any], improved: bool) -> bool:
        """Record one trial of generation `gen`. `key` identifies it (the trial id): a repeated
        key is ignored, so a rerun stage does not count twice. Only fields and values the bandit
        has an arm for are kept. Returns whether the observation was new."""
        if key in self._obs:
            return False
        kept = {name: value for name, value in changes.items() if self._index(name, value) is not None}
        self._obs[key] = (int(gen), bool(improved), kept)
        for old in list(self._obs)[: max(0, len(self._obs) - MAX_OBSERVATIONS)]:
            del self._obs[old]
        return True

    def counts(self, name: str, before_gen: int | None = None) -> dict[Any, tuple[int, int]]:
        """value -> (successes, failures), from the observations of generations before `before_gen`."""
        out = [[0, 0] for _ in self.arms[name]]
        for gen, improved, changes in self._obs.values():
            if name in changes and (before_gen is None or gen < before_gen):
                i = self._index(name, changes[name])
                if i is not None:
                    out[i][0 if improved else 1] += 1
        return {v: (c[0], c[1]) for v, c in zip(self.arms[name], out, strict=True)}

    def chooser(self, before_gen: int | None = None) -> Callable[[str, Sequence[Any], random.Random], Any]:
        """A `choose(name, values, rng)` for `StrategySpace.sample`: Thompson sampling - draw a
        success rate per value and take the largest."""
        cache: dict[str, dict[Any, tuple[int, int]]] = {}

        def choose(name: str, values: Sequence[Any], rng: random.Random) -> Any:
            if name not in self.arms:
                return rng.choice(values)
            counts = cache.setdefault(name, self.counts(name, before_gen))
            draws = [rng.betavariate(self.prior + counts.get(v, (0, 0))[0], self.prior + counts.get(v, (0, 0))[1])
                     for v in values]
            return values[max(range(len(values)), key=draws.__getitem__)]

        return choose

    def __len__(self) -> int:
        return len(self._obs)

    # ---------------------------------------------------------- serialisation

    def to_dict(self) -> dict[str, Any]:
        return {"v": 1, "prior": self.prior,
                "observations": [[key, gen, improved, changes] for key, (gen, improved, changes) in self._obs.items()]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], arms: Mapping[str, Sequence[Any]]) -> ChoiceBandit:
        """The observations restricted to the arms that still exist in `arms`."""
        if data.get("v") != 1:
            raise ValueError(f"unknown bandit format {data.get('v')!r}")
        out = cls(arms, prior=float(data["prior"]))
        for row in data.get("observations", ()):
            key, gen, improved, changes = row
            if type(key) is not str or type(gen) is not int or type(improved) is not bool \
                    or not isinstance(changes, dict):
                raise ValueError("bad bandit observation")
            out.observe(key, gen, changes, improved)
        return out

    def save(self, path: str | os.PathLike[str]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

    @classmethod
    def load(cls, path: str | os.PathLike[str], arms: Mapping[str, Sequence[Any]]) -> ChoiceBandit:
        """The stored bandit, or an empty one if the file does not exist."""
        p = Path(path)
        if not p.is_file():
            return cls(arms)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")), arms)
