"""Sealed evaluation: report-only, at most four times per lineage (docs/PLAN.md §4.9).

The sealed set is the sealed halves of the fetched public benchmarks plus procedural items
of the generator's `sealed` split, drawn with a seed that is an HMAC under the box secret
and fixed per lineage, so every milestone (G0, G3, G6, final) is measured on the same items.
It exists to report where a lineage stands on data that no decision has ever looked at:

* REPORT-ONLY. Nothing here computes or feeds a promotion decision; the report says so and
  the gate never reads it. A design change made after looking at a sealed result ends the
  set's usefulness, which is why uses are counted.
* AT MOST `MAX_SEALED_USES` USES PER LINEAGE. A use is entered in the ledger inside the
  protected store before any sealed item is generated or sent to a model, and it stays used
  if the run then fails. Rerunning the same milestone for the same model continues that use
  (finished chunks are reused); anything else is a new use, and the fifth is refused. The
  limit is a constant of this module, not a setting.

Runs inside the eval box. scripts/run_lineage.sh calls it at the configured milestones as
`scripts/eval_isolation.sh sealed` with exactly these arguments:

    python -m rsi.eval.sealed --lineage NAME --milestone G3 --config PATH (--base | --adapter DIR)

NAME is the run name (the key of the usage counter), PATH the run's base.yaml, DIR the
checkpoint's SERVED adapter directory (`.../adapters/<hash16>/vllm`): the adapter is admitted
like a gate candidate (`rsi.eval.adapter_check`), so trainer-side (PEFT) names are refused.

Per-item results and model outputs stay in the protected store; the outbox gets aggregates.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rsi.eval import ability, public_veto
from rsi.eval.adapter_check import AdapterSpec, Admitted
from rsi.eval.holdout_gen import DOMAINS, GENERATOR_VERSION, generate, templates_for
from rsi.eval.isolation import (
    BoxBudget,
    BoxServing,
    IsolationError,
    ProtectedStore,
    RecordingSolver,
    _prf,
    bench_root_for_box,
    box_adapter_name,
    check_name,
    dump_results,
    load_results,
    rates,
    run_chunks,
)
from rsi.store.schemas import InferenceConfig, Task

MAX_SEALED_USES = 4  # PLAN §4.9: G0, G3, G6 and the final model
SPLIT = "sealed"


class SealedExhausted(IsolationError):
    """The lineage has used its sealed set as often as it may."""


# ------------------------------------------------------------- usage counter

def _files(store: ProtectedStore, lineage: str) -> tuple[Path, Path]:
    d = store.dir("sealed", check_name(lineage, "lineage"))
    return d / "usage.jsonl", d / "usage.count"


def uses(store: ProtectedStore, lineage: str) -> tuple[list[dict], int]:
    """(ledger rows, number of uses consumed). The count never goes down: it is the larger of the
    ledger length and a separately stored high-water mark, so a lost ledger line is still a used use."""
    ledger, counter = _files(store, lineage)
    rows = store.read_jsonl(ledger)
    mark = 0
    if counter.is_file():
        try:
            mark = int(counter.read_text().strip())
        except ValueError:
            raise IsolationError("the sealed-use counter is damaged; refusing to guess") from None
    return rows, max(len(rows), mark)


def use_key(milestone: str, model_id: str) -> str:
    return hashlib.sha256(f"{milestone}\0{model_id}".encode()).hexdigest()[:16]


def claim_use(store: ProtectedStore, lineage: str, *, milestone: str, model_id: str) -> dict:
    """Enter a sealed use, or return the entry of the same (milestone, model) to continue it.

    Raises `SealedExhausted` when the lineage has no use left.
    """
    check_name(milestone, "milestone")
    ledger, counter = _files(store, lineage)
    key = use_key(milestone, model_id)
    with store.locked(ledger.with_name(".usage.lock")):
        rows, used = uses(store, lineage)
        for r in rows:
            if r["key"] == key:
                return r
        if used >= MAX_SEALED_USES:
            raise SealedExhausted(f"lineage {lineage} has used its sealed set {used} times; the limit is "
                                  f"{MAX_SEALED_USES} (PLAN §4.9) and there is no way to raise it")
        row = {"n": used + 1, "key": key, "milestone": milestone, "model": model_id, "at": time.time()}
        store.append_jsonl(ledger, row)
        store.write_bytes(counter, str(used + 1).encode())
    return row


# ------------------------------------------------------------------ the run

def sealed_seed(store: ProtectedStore, lineage: str) -> int:
    """Seed of the lineage's procedural sealed items: fixed, and unknowable without the box secret."""
    return int.from_bytes(_prf(store.secret(), "sealed-seed", {"lineage": check_name(lineage, "lineage"),
                                                                "generator": GENERATOR_VERSION})[:16], "big")


def sealed_tasks(seed: int, items_per_domain: int) -> list[Task]:
    """At least `items_per_domain` sealed-split tasks per domain, the same number from each template."""
    tasks: list[Task] = []
    for d in DOMAINS:
        n_tpl = len(templates_for(SPLIT, [d]))
        if n_tpl:
            tasks += generate(SPLIT, seed, math.ceil(items_per_domain / n_tpl), [d])
    return tasks


def _thin(tasks: list[Task], limit: int | None) -> list[Task]:
    if limit is None or limit >= len(tasks):
        return tasks
    keep = {t.task_id for t in sorted(tasks, key=lambda t: hashlib.sha256(t.task_id.encode()).digest())[:limit]}
    return [t for t in tasks if t.task_id in keep]


def run_sealed(store: ProtectedStore, *, lineage: str, milestone: str, ckpt: str, base_model: str,
               adapter: Admitted | None, inference: InferenceConfig, seeds: Sequence[int], items_per_domain: int,
               serving: BoxServing, client_factory: Callable[[str], Any], public: bool = True,
               max_public_requests: int = 4000, public_benchmarks: Sequence[str] | None = None,
               budget: BoxBudget | None = None, limit: int | None = None, concurrency: int = 256,
               bench_root: str | None = None, sandbox_ok: bool | None = None) -> dict:
    """One sealed use for one model (`adapter=None`: the base model). Returns the exported report."""
    model_id = f"base:{base_model}" if adapter is None else adapter.sha256
    use = claim_use(store, lineage, milestone=milestone, model_id=model_id)  # before anything sealed exists
    out_dir = store.dir("sealed", lineage, f"use{use['n']}-{use['key']}")
    tasks = _thin(sealed_tasks(sealed_seed(store, lineage), items_per_domain), limit)
    items_file = out_dir / "items.jsonl"
    if not items_file.is_file():
        store.write_bytes(items_file, "".join(t.model_dump_json() + "\n" for t in tasks).encode())
    name = base_model if adapter is None else box_adapter_name(adapter.sha256)
    limits = budget or BoxBudget()
    budget = BoxBudget.resume(store, out_dir / "usage.json", tokens=limits.tokens, gpu_s=limits.gpu_s,
                              requests=limits.requests)
    solver = RecordingSolver(client_factory(name), budget)
    bench_root = bench_root or bench_root_for_box(store)
    plan = public_veto.plan(bench_root, names=public_benchmarks, seeds_per_item=len(seeds),
                            max_requests=max_public_requests, half=SPLIT, sandbox_ok=sandbox_ok, n_models=1) \
        if public else None
    public_file = out_dir / "public.jsonl"

    async def main() -> tuple[list, list]:
        try:
            got = await run_chunks(store, out_dir, {"model": solver}, {"model": ckpt}, tasks, inference, seeds,
                                   concurrency=concurrency, after_chunk=lambda: budget.save(store, out_dir / "usage.json"))
            pub: list = []
            if plan is not None and plan.all_items:
                want = {(it.item_id, s) for it in plan.all_items for s in seeds}
                if public_file.is_file():
                    pub = load_results(public_file.read_bytes())
                if {(r.task_id, r.seed) for r in pub} != want:
                    from rsi.eval.benchmarks import runner

                    pub = await runner.evaluate_bench(solver, plan.all_items, inference, list(seeds), ckpt,
                                                      concurrency=min(concurrency, 64))
                    solver.drain()  # outputs on public items are not kept (GPQA text must not be stored)
                    solver.raise_if_exceeded()
                    store.write_bytes(public_file, dump_results(pub))
            return got["model"], pub
        finally:
            await solver.aclose()

    try:
        serving.ensure([] if adapter is None else [adapter], base_model if adapter is None else None)
        results, pub = asyncio.run(main())
    finally:
        budget.save(store, out_dir / "usage.json")
        serving.release()

    table_file = store.path("ability", lineage, "sealed-difficulty.json")
    scale = None
    if not table_file.is_file() and adapter is None and limit is None:
        store.write_json(table_file, ability.fit_difficulty(results).to_json())
    if table_file.is_file():
        a = ability.estimate_ability(results, ability.DifficultyTable.from_json(json.loads(table_file.read_text())))
        scale = {"theta": round(a.theta, 4), "lower": round(a.lower, 4), "upper": round(a.upper, 4),
                 "conf": a.conf, "n_results": a.n_results, "n_unscaled": a.n_unscaled, "clamped": a.clamped,
                 "origin": "the base model on the sealed procedural items"}
    by_bench: dict[str, list] = {}
    for r in pub:
        by_bench.setdefault(r.domain, []).append(r)
    _, used = uses(store, lineage)
    report = {
        "v": 1, "kind": "sealed", "report_only": True,
        "note": "Sealed results are for reporting. They are not an input of any promotion decision.",
        "lineage": lineage, "milestone": milestone, "use": use["n"], "uses_consumed": used,
        "uses_left": MAX_SEALED_USES - used, "model": {"ckpt": ckpt, "served_as": name,
                                                       "adapter_sha256": None if adapter is None else adapter.sha256},
        "generator": GENERATOR_VERSION, "inference": inference.model_dump(mode="json"), "seeds": list(seeds),
        "limited_to": limit, "n_tasks": len(tasks), "procedural": rates(results), "ability": scale,
        "public": None if plan is None else {
            "half": SPLIT, "skipped": dict(sorted(plan.skipped.items())),
            "items": {k: len(v) for k, v in sorted(plan.items.items())},
            "benchmarks": {k: {kk: vv for kk, vv in rates(v).items() if kk != "accuracy_by_domain"}
                           for k, v in sorted(by_bench.items())}},
        "usage": budget.usage(),
    }
    store.write_json(out_dir / "report.json", report)
    store.export(f"{lineage}/sealed-use{use['n']}.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    from rsi.eval.isolation import config_from_pin, result_config

    ap = argparse.ArgumentParser(prog="python -m rsi.eval.sealed", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", default=None)
    ap.add_argument("--lineage", required=True)
    ap.add_argument("--milestone", required=True, help="e.g. G0, G3, G6, final")
    ap.add_argument("--config", required=True, help="run configuration (compared with the evaluator's pinned copy)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--base", action="store_true", help="evaluate the base model")
    g.add_argument("--adapter", default=None, help="directory holding the adapter's safetensors file")
    ap.add_argument("--ckpt", default=None, help="label written into the results (default: base / the adapter hash)")
    ap.add_argument("--urls", default=os.environ.get("RSI_EVAL_REPLICA_URLS") or os.environ.get("RSI_REPLICA_URLS"))
    ap.add_argument("--no-public", action="store_true", help="procedural items only")
    ap.add_argument("--max-public-requests", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=None, help="smoke runs: only this many procedural items "
                                                            "(the use is consumed all the same)")
    ap.add_argument("--accept-config", action="store_true")
    a = ap.parse_args(argv)
    old_umask = os.umask(0o077)
    try:
        from rsi.orchestrator.config import load_config
        from rsi.serve.client import Client

        store = ProtectedStore.open(a.home)
        run_cfg = load_config(a.config)[0]
        cfg = config_from_pin(store.pin(f"config/{check_name(a.lineage, 'lineage')}", result_config(run_cfg),
                                        accept_change=a.accept_config))
        urls = tuple(u.strip() for u in (a.urls or "").split(",") if u.strip()) \
            or tuple(run_cfg.eval.isolation.replica_urls or run_cfg.replicas.urls)
        conc = int(os.environ.get("RSI_MAX_CONCURRENCY") or 256)
        serve_dir = Path(os.environ.get("RSI_EVAL_SERVE_DIR") or store.home / "serve")
        serving = BoxServing(urls, serve_dir, os.environ.get("RSI_EVAL_SERVE_PREFIX") or str(serve_dir),
                             max_loras=int(os.environ.get("RSI_MAX_LORAS") or 2))
        adapter = None
        if a.adapter:
            ad = cfg.eval.adapter
            adapter = serving.admit(a.adapter, AdapterSpec(rank=ad.rank, lora_alpha=ad.lora_alpha,
                                                           max_bytes=ad.max_bytes), cfg.base_model)
        stage = run_cfg.budgets.stages.get("EVAL")
        report = run_sealed(
            store, lineage=a.lineage, milestone=a.milestone,
            ckpt=a.ckpt or ("base" if adapter is None else adapter.sha256[:16]), base_model=cfg.base_model,
            adapter=adapter, inference=cfg.inference.standard.to_inference_config(),
            seeds=list(range(cfg.gate.seeds_per_item)), items_per_domain=cfg.gate.items_per_domain,
            serving=serving, client_factory=lambda model: Client(list(urls), max_concurrency=conc, model=model),
            public=not a.no_public, max_public_requests=a.max_public_requests,
            budget=BoxBudget(tokens=stage.tokens if stage else None, gpu_s=stage.gpu_s if stage else None),
            limit=a.limit, concurrency=conc)
    except (IsolationError, ValueError, OSError) as e:
        print(f"sealed: {e}", file=sys.stderr)
        return 1
    finally:
        os.umask(old_umask)
    print(json.dumps({k: report[k] for k in ("lineage", "milestone", "use", "uses_left", "n_tasks", "procedural",
                                             "ability", "usage")}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
