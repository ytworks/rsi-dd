"""Choice of the ladder's starting level (docs/PLAN.md §4.4, "適応制御").

One bandit per (domain, difficulty band); the arms are the starting levels.
The objective is verified solves per output token. Each arm keeps

    solve probability  theta ~ Beta(a0 + solved, b0 + failed)
    mean token cost    1/lam, lam ~ Gamma(n0 + n, rate = n0 * c0 + tokens)

and ``choose`` draws one sample of ``theta * lam`` per arm (Thompson sampling)
and returns the arm with the largest draw. The "cost" of starting at level L
is the total the ladder spent from L upwards, so a cheap level that usually
fails and escalates is charged for the escalation.

Deterministic: draws use ``random.Random(derive_seed(policy seed, key, call seed))``.
With an explicit ``seed`` (e.g. the task's seed) the choice does not depend on
call order; without one an internal counter per key is used.

Cold start: ``choose(..., default=L, min_runs=n)`` returns ``L`` while fewer than ``n``
ladder runs are recorded for the key, so a band without evidence starts where the strategy
says instead of at a level drawn from the priors. The pipeline keys the bandits by task
family (``domain`` is any string) and carries the policy from generation to generation
(``to_dict`` / ``from_dict``); ``with_levels`` keeps the statistics when a strategy changes
the range of levels.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.store.schemas import derive_seed

DEFAULT_LEVELS: tuple[int, ...] = (1, 2, 3)


@dataclass
class ArmStats:
    n: int = 0
    solved: int = 0
    tokens: float = 0.0


class CostPolicy:
    def __init__(self, levels: tuple[int, ...] = DEFAULT_LEVELS, *, seed: int = 0, n_bands: int = 3,
                 prior_solved: float = 1.0, prior_failed: float = 1.0,
                 prior_tokens: float = 4000.0, prior_n: float = 1.0):
        if not levels or len(set(levels)) != len(levels):
            raise ValueError("levels must be non-empty and distinct")
        if n_bands < 1 or min(prior_solved, prior_failed, prior_tokens, prior_n) <= 0:
            raise ValueError("n_bands must be >= 1 and priors positive")
        self.levels = tuple(sorted(levels))
        self.seed = seed
        self.n_bands = n_bands
        self.prior_solved = prior_solved
        self.prior_failed = prior_failed
        self.prior_tokens = prior_tokens
        self.prior_n = prior_n
        self._arms: dict[str, dict[int, ArmStats]] = {}
        self._n_choices: dict[str, int] = {}

    # -- keys -------------------------------------------------------------

    def band(self, difficulty: float | None) -> str:
        if difficulty is None:
            return "na"
        d = min(1.0, max(0.0, float(difficulty)))
        return str(min(self.n_bands - 1, int(d * self.n_bands)))

    def key(self, domain: str, difficulty: float | None) -> str:
        return f"{domain}|{self.band(difficulty)}"

    def _stats(self, key: str) -> dict[int, ArmStats]:
        return self._arms.setdefault(key, {lv: ArmStats() for lv in self.levels})

    # -- bandit -----------------------------------------------------------

    def n_runs(self, domain: str, difficulty: float | None = None) -> int:
        """Ladder runs recorded for this domain and difficulty band, over all starting levels."""
        return sum(a.n for a in self._arms.get(self.key(domain, difficulty), {}).values())

    def choose(self, domain: str, difficulty: float | None = None, *, seed: int | None = None,
               default: int | None = None, min_runs: int = 1) -> int:
        """Starting level for a task of this domain and difficulty.

        With ``default`` (one of the levels), that level is returned while the band has fewer
        than ``min_runs`` recorded runs.
        """
        if default is not None:
            if default not in self.levels:
                raise ValueError(f"default level {default} is not one of {self.levels}")
            if self.n_runs(domain, difficulty) < min_runs:
                return default
        key = self.key(domain, difficulty)
        if seed is None:
            count = self._n_choices.get(key, 0)
            self._n_choices[key] = count + 1
            rng = random.Random(derive_seed(self.seed, key, "auto", count))
        else:
            rng = random.Random(derive_seed(self.seed, key, "seed", seed))
        arms = self._stats(key)
        best_level, best_draw = self.levels[0], -1.0
        for lv in self.levels:      # fixed order: one beta and one gamma draw per arm
            a = arms[lv]
            theta = rng.betavariate(self.prior_solved + a.solved, self.prior_failed + a.n - a.solved)
            lam = rng.gammavariate(self.prior_n + a.n, 1.0 / (self.prior_n * self.prior_tokens + a.tokens))
            draw = theta * lam
            if draw > best_draw:
                best_level, best_draw = lv, draw
        return best_level

    def update(self, domain: str, difficulty: float | None, level: int, *, solved: bool, tokens: float) -> None:
        """Record one ladder run that started at ``level``."""
        if level not in self.levels:
            raise ValueError(f"unknown level {level}")
        if tokens < 0:
            raise ValueError("tokens must be >= 0")
        arm = self._stats(self.key(domain, difficulty))[level]
        arm.n += 1
        arm.solved += bool(solved)
        arm.tokens += float(tokens)

    def update_from_result(self, task: Any, result: Any) -> None:
        """``task`` is a ``Task``; ``result`` a ``TeacherResult`` (needs start_level, solved, total_tokens)."""
        self.update(task.domain, task.est_difficulty, result.start_level,
                    solved=result.solved, tokens=result.total_tokens)

    def expected_rate(self, domain: str, difficulty: float | None = None) -> dict[int, float]:
        """Posterior-mean solves per token of each arm."""
        out = {}
        for lv, a in self._stats(self.key(domain, difficulty)).items():
            p = (self.prior_solved + a.solved) / (self.prior_solved + self.prior_failed + a.n)
            cost = (self.prior_n * self.prior_tokens + a.tokens) / (self.prior_n + a.n)
            out[lv] = p / cost
        return out

    def best(self, domain: str, difficulty: float | None = None) -> int:
        """Greedy choice (no exploration); ties go to the lower level."""
        rates = self.expected_rate(domain, difficulty)
        return max(self.levels, key=lambda lv: (rates[lv], -lv))

    def stats(self, domain: str, difficulty: float | None = None) -> dict[int, ArmStats]:
        return {lv: ArmStats(a.n, a.solved, a.tokens) for lv, a in self._stats(self.key(domain, difficulty)).items()}

    def with_levels(self, levels: tuple[int, ...]) -> CostPolicy:
        """A policy over ``levels`` with the same settings; statistics of the levels both have are kept."""
        pol = CostPolicy(tuple(levels), seed=self.seed, n_bands=self.n_bands, prior_solved=self.prior_solved,
                         prior_failed=self.prior_failed, prior_tokens=self.prior_tokens, prior_n=self.prior_n)
        for key, arms in self._arms.items():
            stats = pol._stats(key)
            for lv, a in arms.items():
                if lv in stats:
                    stats[lv] = ArmStats(a.n, a.solved, a.tokens)
        pol._n_choices = dict(self._n_choices)
        return pol

    # -- persistence ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "levels": list(self.levels), "seed": self.seed, "n_bands": self.n_bands,
            "prior_solved": self.prior_solved, "prior_failed": self.prior_failed,
            "prior_tokens": self.prior_tokens, "prior_n": self.prior_n,
            "arms": {k: {str(lv): [a.n, a.solved, a.tokens] for lv, a in sorted(arms.items())}
                     for k, arms in sorted(self._arms.items())},
            "n_choices": dict(sorted(self._n_choices.items())),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CostPolicy:
        pol = cls(tuple(d["levels"]), seed=d["seed"], n_bands=d["n_bands"], prior_solved=d["prior_solved"],
                  prior_failed=d["prior_failed"], prior_tokens=d["prior_tokens"], prior_n=d["prior_n"])
        for key, arms in d.get("arms", {}).items():
            stats = pol._stats(key)
            for lv, (n, solved, tokens) in arms.items():
                stats[int(lv)] = ArmStats(int(n), int(solved), float(tokens))
        pol._n_choices = {k: int(v) for k, v in d.get("n_choices", {}).items()}
        return pol

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> CostPolicy:
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CostPolicy:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
