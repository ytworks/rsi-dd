"""Evaluate a solver on public-benchmark items and express the outcome as ``ItemResult``.

``evaluate_bench`` mirrors ``rsi.eval.harness.evaluate``: one result per
(item, inference seed), failures of single requests recorded instead of raised,
and the same result type, so ``harness.pair`` / ``stats.paired_draws`` apply
unchanged. ``public_bench_bound`` turns two such result sets into the veto
input of ``promote.decide``.

Prompts, model outputs and answers are never logged here. A caller that wants
the outputs passes ``on_output`` and is then responsible for where they go.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from rsi.eval.benchmarks import BENCHMARKS
from rsi.eval.benchmarks.base import BenchItem, Score
from rsi.eval.harness import ItemResult, Solver, pair
from rsi.eval.promote import PublicBenchBound
from rsi.eval.stats import PairedItem, paired_draws
from rsi.store.schemas import InferenceConfig, Role, derive_seed
from rsi.verify.sandbox import SandboxUnavailable


@dataclass(frozen=True)
class Scored:
    """An ``ItemResult`` plus what the scorer reported (statuses and counts only)."""

    result: ItemResult
    half: str
    flags: tuple[str, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)


def attempt_seed(seed: int, item_id: str, k: int) -> int:
    """Inference seed of the k-th attempt at an item: attempt 0 uses the run's seed itself."""
    return seed if k == 0 else derive_seed("public-bench-attempt", seed, item_id, k)


async def run_bench(
    solver: Solver,
    items: Sequence[BenchItem],
    config: InferenceConfig,
    seeds: Sequence[int],
    ckpt: str,
    *,
    concurrency: int = 32,
    sandbox_workers: int = 8,
    on_output: Callable[[BenchItem, int, list[str], Score | None], None] | None = None,
) -> list[Scored]:
    """Score ``solver`` on every (item, seed). Results are ordered by item, then seed.

    An item with ``n_attempts`` > 1 gets that many independent completions per
    seed, scored together. A completion that hit the token cap is not scored.
    Sandbox-based scoring runs in worker threads, at most ``sandbox_workers``
    at a time. ``SandboxUnavailable`` aborts the run; any other scoring error
    is recorded on the item.
    """
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and distinct")
    if len({it.item_id for it in items}) != len(items):
        raise ValueError("duplicate item_id")
    unknown = sorted({it.benchmark for it in items} - set(BENCHMARKS))
    if unknown:
        raise ValueError(f"unknown benchmark(s): {unknown}")
    gen_sem = asyncio.Semaphore(concurrency)
    box_sem = asyncio.Semaphore(sandbox_workers)

    async def complete(item: BenchItem, seed: int, k: int):
        task_id = item.item_id if k == 0 else f"{item.item_id}#attempt{k}"
        bench = BENCHMARKS[item.benchmark]
        async with gen_sem:
            if bench.solve is not None:  # an episode (e.g. a tool loop) the benchmark runs itself
                return await bench.solve(solver, item, task_id=task_id, config=config,
                                         seed=attempt_seed(seed, item.item_id, k), ckpt=ckpt)
            return await solver.complete(task_id=task_id, prompt=item.prompt, config=config,
                                         seed=attempt_seed(seed, item.item_id, k), role=Role.student, level=0,
                                         ckpt=ckpt)

    async def one(item: BenchItem, seed: int) -> Scored:
        bench = BENCHMARKS[item.benchmark]
        base = dict(task_id=item.item_id, domain=item.benchmark, cluster=item.cluster, difficulty=item.difficulty,
                    ckpt=ckpt, seed=seed)
        try:
            attempts = await asyncio.gather(*[complete(item, seed, k) for k in range(item.n_attempts)])
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - one bad request must not sink the run
            return Scored(ItemResult(**base, correct=False, out_tokens=0, wall_s=0.0, failed=True,
                                     error=f"{type(e).__name__}: {e}"[:300]), item.half)
        out_tokens = sum(a.out_tokens for a in attempts)
        wall_s = sum(a.wall_s for a in attempts)
        n_api = sum(int(getattr(a, "n_api_calls", 1) or 1) for a in attempts)
        n_tools = sum(len(getattr(a, "tool_calls", ()) or ()) for a in attempts)
        kept = [a for a in attempts if a.out_tokens < config.max_tokens]
        usable = [a.text for a in kept]
        truncated = len(usable) < len(attempts)
        if not usable:
            if on_output is not None:
                on_output(item, seed, [a.text for a in attempts], None)
            return Scored(ItemResult(**base, correct=False, out_tokens=out_tokens, wall_s=wall_s, truncated=True,
                                     n_api_calls=n_api, n_tool_calls=n_tools, flags=("truncated",)),
                          item.half, ("truncated",))
        # a benchmark that scores whole attempts (its answer includes the tool-call trace) gets them
        score = (lambda it, _texts: bench.score_attempts(it, kept)) if bench.score_attempts is not None \
            else bench.score
        try:
            if bench.uses_sandbox:
                async with box_sem:
                    sc = await asyncio.to_thread(score, item, usable)
            else:
                sc = score(item, usable)
        except (asyncio.CancelledError, SandboxUnavailable):
            raise
        except Exception as e:  # noqa: BLE001 - a scorer fault on one item is recorded, not fatal
            return Scored(ItemResult(**base, correct=False, out_tokens=out_tokens, wall_s=wall_s, truncated=truncated,
                                     failed=True, error=f"scorer {type(e).__name__}: {e}"[:300]), item.half)
        if on_output is not None:
            on_output(item, seed, [a.text for a in attempts], sc)
        return Scored(
            ItemResult(**base, correct=sc.correct, credit=sc.credit, component_scores=dict(sc.component_scores), out_tokens=out_tokens, wall_s=wall_s, truncated=truncated,
                       format_violation=sc.format_violation and not truncated, n_api_calls=n_api,
                       n_tool_calls=n_tools, flags=tuple(sc.flags)),
            item.half, tuple(sc.flags), dict(sc.detail),
        )

    return list(await asyncio.gather(*[one(it, s) for it in items for s in seeds]))


async def evaluate_bench(
    solver: Solver, items: Sequence[BenchItem], config: InferenceConfig, seeds: Sequence[int], ckpt: str,
    *, concurrency: int = 32, sandbox_workers: int = 8,
) -> list[ItemResult]:
    """``run_bench`` reduced to the ``ItemResult`` list that the paired statistics consume."""
    scored = await run_bench(solver, items, config, seeds, ckpt, concurrency=concurrency,
                             sandbox_workers=sandbox_workers)
    return [s.result for s in scored]


def stratum_of(domain: str) -> str:
    bench = BENCHMARKS.get(domain)
    return bench.stratum if bench is not None and bench.stratum else domain


def public_bench_bound(
    cand: list[ItemResult], best_ancestor: list[ItemResult], *, alpha: float, n_boot: int = 2000, seed: int = 0,
) -> PublicBenchBound:
    """Macro-averaged accuracy difference (candidate - best ancestor) with a one-sided upper bound.

    Strata are the benchmarks, with AIME, ARC-AGI-2 and GPQA pooled into one
    (PLAN §4.9-5); the difference is averaged over strata. The bound is the
    (1 - alpha) quantile of the hierarchical bootstrap of ``stats.paired_draws``
    (clusters within a stratum, then seeds), so ``upper < 0`` means the
    candidate is significantly worse and the veto fires. Both result sets must
    cover the same items and seeds.
    """
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    items = [
        PairedItem(stratum_of(it.domain), f"{it.domain}:{it.cluster}", it.cand, it.parent)
        for it in pair(cand, best_ancestor)
    ]
    macro, _ = paired_draws(items, n_boot, seed)
    per: dict[str, list[float]] = {}
    for it in items:
        per.setdefault(it.domain, []).append(sum(it.cand) / len(it.cand) - sum(it.parent) / len(it.parent))
    estimate = sum(sum(v) / len(v) for v in per.values()) / len(per)
    ordered = sorted(macro)
    return PublicBenchBound(estimate=estimate, upper=ordered[len(ordered) - 1 - int(alpha * len(ordered))])


def summarize(scored: Sequence[Scored], items: Sequence[BenchItem] | None = None) -> dict[str, Any]:
    """Per-benchmark accuracy and quality counts; adds the ARC leaderboard metric when ``items`` is given."""
    from rsi.eval.benchmarks import arc_agi2

    by: dict[str, list[Scored]] = {}
    for s in scored:
        by.setdefault(s.result.domain, []).append(s)
    out: dict[str, Any] = {}
    for name, rows in sorted(by.items()):
        n = len(rows)
        rec: dict[str, Any] = {
            "results": n, "items": len({r.result.task_id for r in rows}),
            "correct": sum(r.result.correct for r in rows),
            "acc": round(sum(r.result.correct for r in rows) / n, 4),
            "truncated": sum(r.result.truncated for r in rows),
            "format_violation": sum(r.result.format_violation for r in rows),
            "failed": sum(r.result.failed for r in rows),
            "mean_out_tokens": round(sum(r.result.out_tokens for r in rows) / n),
        }
        for key in ("base_pass", "public_pass"):
            vals = [r.detail[key] for r in rows if key in r.detail]
            if vals:
                rec[key] = sum(bool(v) for v in vals)
        if name == arc_agi2.NAME and items is not None:
            arc_items = [it for it in items if it.benchmark == name]
            seeds = sorted({r.result.seed for r in rows})
            per_seed = [
                arc_agi2.official_score({r.result.task_id: r.result.correct for r in rows if r.result.seed == sd},
                                        arc_items)
                for sd in seeds
            ]
            rec["official_score"] = round(sum(per_seed) / len(per_seed), 4)
        out[name] = rec
    return out
