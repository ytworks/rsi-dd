"""GPU-free stand-ins for tests of the meta controller and of code that wires it up."""
from __future__ import annotations

import random
from collections.abc import Callable, Sequence

from rsi.eval.harness import ItemResult
from rsi.meta.controller import Budget
from rsi.meta.strategy_schema import Strategy
from rsi.serve.client import attempt_id_for
from rsi.store.schemas import Attempt, Role


class ScriptedClient:
    """Stands in for `rsi.serve.client.Client`: call i answers `script[i]` (the last entry
    repeats). An entry is the answer text or an exception to raise."""

    def __init__(self, *script: str | Exception):
        self.script = list(script)
        self.calls: list[dict] = []
        self.closed = False

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                       messages=None, tools=None) -> Attempt:
        item = self.script[min(len(self.calls), len(self.script) - 1)]
        self.calls.append(dict(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role, ckpt=ckpt))
        if isinstance(item, Exception):
            raise item
        return Attempt(
            attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=item, n_api_calls=1,
            out_tokens=min(len(item) // 4 + 1, config.max_tokens - 1), wall_s=0.01, gpu_s=0.01, seed=seed)

    async def aclose(self) -> None:
        self.closed = True


class SyntheticRunner:
    """Trial runner with a known accuracy per strategy on a fixed synthetic meta_dev.

    `coupled=True`: item i is solved iff its fixed difficulty u_i < accuracy(strategy), so a
    better strategy solves a superset (a clean paired signal). `coupled=False`: every strategy
    gets independent noise, as two unrelated training runs would."""

    def __init__(self, accuracy: Callable[[Strategy], float], *, n_items: int = 400,
                 domains: Sequence[str] = ("alpha", "beta"), clusters: int = 20, seeds: Sequence[int] = (1,),
                 noise_seed: int = 0, coupled: bool = True, fail: Callable[[Strategy], bool] | None = None):
        self.accuracy, self.n_items, self.domains, self.clusters = accuracy, n_items, tuple(domains), clusters
        self.seeds, self.noise_seed, self.coupled, self.fail = tuple(seeds), noise_seed, coupled, fail
        self.calls: list[tuple[Strategy, Budget]] = []

    def __call__(self, strategy: Strategy, budget: Budget) -> list[ItemResult]:
        self.calls.append((strategy, budget))
        if self.fail is not None and self.fail(strategy):
            raise RuntimeError("synthetic trial failure")
        p = self.accuracy(strategy)
        shared = random.Random(self.noise_seed)
        own = random.Random(f"{self.noise_seed}:{strategy.strategy_id}")
        out = []
        for d in self.domains:
            for i in range(self.n_items // len(self.domains)):
                for s in self.seeds:
                    u = shared.random()
                    if not self.coupled:
                        u = own.random()
                    out.append(ItemResult(task_id=f"metadev-{d}-{i:05d}", domain=d, cluster=f"{d}.t{i % self.clusters}",
                                          difficulty=None, ckpt="trial", seed=s, correct=u < p, out_tokens=100,
                                          wall_s=1.0))
        return out
