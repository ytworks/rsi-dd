"""Public-benchmark veto of the promotion rule (docs/PLAN.md §4.9, condition 5).

Candidate and best ancestor answer the GATE halves of the fetched public benchmarks with the
same items and inference seeds; `rsi.eval.benchmarks.runner.public_bench_bound` turns the
two result sets into the `PublicBenchBound` that `rsi.eval.promote.decide` takes: the
macro-averaged difference over strata (AIME, ARC-AGI-2 and GPQA pooled into one) with a
one-sided upper bound. The veto fires only when the candidate is significantly worse; public
results are never evidence FOR a promotion.

Opt-in (`eval.public_veto` in the run configuration) and bounded by a request budget per
generation: when the gate halves need more requests than `max_requests`, the same stable
subset of every benchmark is used in every generation. A benchmark that is not on disk
(GPQA is gated), or that needs the sandbox where there is none, is skipped and named in the
report; with nothing left there is no bound and the promotion rule records the veto as
"not provided".

This module keeps no per-item data: the caller decides where results are cached (the
protected store when the evaluation is isolated).
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from rsi.eval.harness import ItemResult, Solver
from rsi.eval.promote import PublicBenchBound
from rsi.store.schemas import InferenceConfig

HALF = "gate"
SAMPLE_SALT = "public-veto"
MAX_FAILED_FRACTION = 0.02  # of one model's results; above it there is no verdict, the run must be repeated
MODELS = 2  # candidate and best ancestor


class VetoIncomplete(RuntimeError):
    """Too many requests failed for a fair comparison. Nothing was cached for that model."""


def _benchmarks():
    """The adapter package, imported on use: it pulls in every benchmark module and the sandbox."""
    from rsi.eval import benchmarks
    from rsi.eval.benchmarks import base, runner

    return benchmarks, base, runner


@dataclass(frozen=True)
class VetoPlan:
    items: dict[str, list]  # benchmark -> the gate-half items that will be asked
    skipped: dict[str, str]  # benchmark -> why it is not part of the veto
    seeds_per_item: int
    n_requests: int  # of all models together
    available_requests: int  # what the full gate halves would have needed
    half: str = HALF

    @property
    def all_items(self) -> list:
        return [it for name in self.items for it in self.items[name]]


def _cost(items: Sequence[Any], seeds_per_item: int, n_models: int = MODELS) -> int:
    return sum(it.n_attempts for it in items) * seeds_per_item * n_models


def plan(root: str | None = None, *, names: Sequence[str] | None = None, seeds_per_item: int = 1,
         max_requests: int, half: str = HALF, sandbox_ok: bool | None = None,
         n_models: int = MODELS) -> VetoPlan:
    """Choose the items: every fetched benchmark's `half`, thinned to fit `max_requests` (the requests of
    `n_models` models together)."""
    benchmarks, base, _ = _benchmarks()
    unknown = sorted(set(names or ()) - set(benchmarks.BENCHMARKS))
    if unknown:
        raise ValueError(f"unknown benchmark(s) {unknown}; known: {sorted(benchmarks.BENCHMARKS)}")
    if seeds_per_item < 1 or max_requests < 1:
        raise ValueError("seeds_per_item and max_requests must be positive")
    loaded: dict[str, list] = {}
    skipped: dict[str, str] = {}
    for name in names or list(benchmarks.BENCHMARKS):
        bench = benchmarks.BENCHMARKS[name]
        if bench.uses_sandbox:
            if sandbox_ok is None:
                from rsi.verify.sandbox import sandbox_available

                sandbox_ok = sandbox_available()
            if not sandbox_ok:
                skipped[name] = "the sandbox is not available here"
                continue
        try:
            items = base.select_half(bench.load(root), half)
        except FileNotFoundError:
            skipped[name] = "not fetched"
            continue
        if items:
            loaded[name] = items
        else:
            skipped[name] = f"no items in the {half} half"
    total = sum(_cost(v, seeds_per_item, n_models) for v in loaded.values())
    chosen = loaded
    if total > max_requests:
        share = max_requests / total
        chosen = {}
        for name, items in loaded.items():
            keep = base.stable_sample(items, int(share * len(items)), salt=SAMPLE_SALT)
            if keep:
                chosen[name] = keep
            else:
                skipped[name] = "the request budget leaves no item for it"
    return VetoPlan(chosen, skipped, seeds_per_item,
                    sum(_cost(v, seeds_per_item, n_models) for v in chosen.values()), total, half)


@dataclass(frozen=True)
class VetoOutcome:
    bound: PublicBenchBound | None
    reason: str  # why there is no bound; "" when there is one
    plan: VetoPlan
    cand: list[ItemResult] = field(default_factory=list, repr=False)
    ancestor: list[ItemResult] = field(default_factory=list, repr=False)

    def bound_json(self) -> dict | None:
        """The JSON `PromoteInput.public_bench_ref` points to."""
        return None if self.bound is None else {"estimate": self.bound.estimate, "upper": self.bound.upper}

    def public(self) -> dict:
        """Aggregates for a report: nothing per item."""
        def per_bench(results: list[ItemResult]) -> dict:
            by: dict[str, list[ItemResult]] = {}
            for r in results:
                by.setdefault(r.domain, []).append(r)
            return {name: {"results": len(v), "accuracy": round(sum(r.correct for r in v) / len(v), 6),
                           "truncated": sum(r.truncated for r in v), "failed": sum(r.failed for r in v),
                           "format_violation": sum(r.format_violation for r in v)}
                    for name, v in sorted(by.items())}

        return {"bound": self.bound_json(), "reason": self.reason, "half": self.plan.half,
                "items": {name: len(v) for name, v in sorted(self.plan.items.items())},
                "skipped": dict(sorted(self.plan.skipped.items())), "seeds_per_item": self.plan.seeds_per_item,
                "n_requests": self.plan.n_requests, "available_requests": self.plan.available_requests,
                "candidate": per_bench(self.cand), "ancestor": per_bench(self.ancestor)}


def _covers(results: list[ItemResult] | None, want: set[tuple[str, int]], ckpt: str) -> bool:
    return (results is not None and len(results) == len(want)
            and {(r.task_id, r.seed) for r in results} == want and all(r.ckpt == ckpt for r in results))


async def run(cand_solver: Solver, ancestor_solver: Solver, veto_plan: VetoPlan, *, config: InferenceConfig,
              seeds: Sequence[int], cand_ckpt: str, ancestor_ckpt: str, alpha: float, n_boot: int = 2000,
              boot_seed: int = 0, concurrency: int = 32, sandbox_workers: int = 8,
              load: Callable[[str], list[ItemResult] | None] = lambda label: None,
              save: Callable[[str, list[ItemResult]], None] = lambda label, results: None) -> VetoOutcome:
    """Evaluate both models on the plan's items (interleaved, same seeds) and compute the bound.

    `load(label)` / `save(label, results)` with label "cand" / "ancestor" let the caller
    keep finished result sets; a stored set is reused when it covers exactly the planned
    items and seeds for the same checkpoint.
    """
    _, _, runner = _benchmarks()
    items = veto_plan.all_items
    if len(seeds) != veto_plan.seeds_per_item:
        raise ValueError("the number of seeds differs from the plan")
    if not items:
        return VetoOutcome(None, "no public benchmark is available", veto_plan)
    want = {(it.item_id, s) for it in items for s in seeds}

    async def side(label: str, solver: Solver, ckpt: str) -> list[ItemResult]:
        done = load(label)
        if _covers(done, want, ckpt):
            return done
        res = await runner.evaluate_bench(solver, items, config, list(seeds), ckpt, concurrency=concurrency,
                                          sandbox_workers=sandbox_workers)
        n_failed = sum(r.failed for r in res)
        if n_failed > MAX_FAILED_FRACTION * len(res):
            raise VetoIncomplete(f"{n_failed} of {len(res)} public-benchmark results of the {label} model failed, "
                                 f"e.g. {next(r.error for r in res if r.failed)!r}; rerun to repeat them")
        save(label, res)
        return res

    cand, anc = await asyncio.gather(side("cand", cand_solver, cand_ckpt),
                                     side("ancestor", ancestor_solver, ancestor_ckpt))
    bound = runner.public_bench_bound(cand, anc, alpha=alpha, n_boot=n_boot, seed=boot_seed)
    return VetoOutcome(bound, "", veto_plan, cand, anc)
