"""Reproduce a served checkpoint's behaviour with nothing cached (dev instruction 1/2, step 6).

BUILD records, for every candidate it serves, a reference: the candidate's answers on a small fixed
set of training-side tasks at the run's standard inference config (`record_reference`), in
`<data root>/serve/gen_NNNN/reference.jsonl` (per (task, seed): correct, tokens, calls) with the
tasks in `reference_tasks.jsonl` - with a target domain its train_dev held-out set
(`rsi.pipeline.domain_dev`: the TRAIN stage's set when there is one, else the operator's train_dev
items, else a few proposals from train_dev material), without one procedural dev tasks.

    python -m rsi.serve.reproduce --config C [--data-root D] [--ckpt current] [--alpha 0.05]
                                  [--tolerance T] [--reset-prefix-cache]

takes a checkpoint (default the promoted one in force), checks that its adapter belongs to this
run (`rsi.serve.binding`: another domain or base model is refused), unloads it from every replica of
`replicas.urls` (a local OpenAI-compatible vLLM) and loads it again from its file, optionally empties
the replicas' prefix cache (POST /reset_prefix_cache; vLLM serves it in dev mode), answers the same
tasks with the same seeds without reusing any stored response, and compares with the reference:
accuracy of both, the share of (task, seed) cells with the same verdict, and the cells it lost (right
then, wrong now) and gained. Sampling on these servers is not reproducible even with the same seed
(measured: 2 of 11 outputs identical sent one at a time, none under concurrent batching; docs/compat.md),
so we require a paired non-inferiority lower bound above -10 pp at `--alpha`, at least 30 independent
clusters and complete results. McNemar's p-value is diagnostic only. `--tolerance T`
also requires at least 1 - T of the cells to have the same verdict (for servers that sample reproducibly).
Exit 0 when reproduced, 1 otherwise, 2 on an error. The report goes to stdout (JSON) and to
`serve/gen_NNNN/reproduced-<time>.json`.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from rsi.eval.harness import ItemResult
from rsi.orchestrator.stages import StageContext, StageFailure
from rsi.pipeline.runtime import (
    RecordingClient,
    Runtime,
    adapter_name,
    write_json_atomic,
)
from rsi.store.schemas import Task, derive_seed

REFERENCE = "reference.jsonl"
REFERENCE_TASKS = "reference_tasks.jsonl"
MAX_TASKS = 32
PROPOSAL_CALLS = 16
REFERENCE_SEEDS = 3  # inference seeds per reference task: the verdicts are compared, so more cells than tasks
MIN_CLUSTERS = 30
MARGIN = 0.10  # smoke check for a broken reload, independent of stricter promotion tests


def serve_dir(root: Path, gen: int) -> Path:
    return Path(root) / "serve" / f"gen_{gen:04d}"


def _domain_tasks(rt: Runtime, ctx: StageContext, out: Path) -> list[Task]:
    from rsi.pipeline import domain_dev

    work = Path(rt.root) / "work" / f"gen_{ctx.gen:04d}"
    trained = sorted(work.glob("TRAIN-*/domain_dev/train_dev_tasks.jsonl"))
    if trained:  # the set TRAIN picked its rounds on
        tasks = domain_dev.load_tasks(trained[-1])
    else:
        built = domain_dev.build_tasks(rt, ctx, "train_dev", n_calls=0, proposer_ckpt=ctx.parent_ckpt, path=out,
                                       seed=derive_seed(ctx.gen, "reference"))
        if not built["n_tasks"]:
            out.unlink(missing_ok=True)
            domain_dev.build_tasks(rt, ctx, "train_dev", n_calls=PROPOSAL_CALLS, proposer_ckpt=ctx.parent_ckpt,
                                   path=out, seed=derive_seed(ctx.gen, "reference"))
        tasks = domain_dev.load_tasks(out)
    return _independent_domain_tasks(tasks, rt.domain_materials("train_dev"))


def _independent_domain_tasks(tasks: Sequence[Task], materials: Sequence) -> list[Task]:
    """At most one question per imported source component, even across copies and revisions."""
    components = {m.id: m.meta["_component"] for m in materials if m.meta.get("_component")}
    seen = set()
    kept = []
    for task in sorted(tasks, key=lambda t: t.task_id):
        spec = task.verifier_spec
        ids = ([spec["operator_item"]] if spec.get("operator_item") else
               spec.get("material_ids") or [row["material_id"] for row in spec.get("shown", [])])
        groups = {components.get(mid, "unknown") for mid in ids} or {"unknown"}
        # A source of unknown provenance counts at most once across the entire reference.
        if seen.isdisjoint(groups):
            seen.update(groups)
            kept.append(task)
            if len(kept) == MAX_TASKS:
                break
    return kept


def _procedural_tasks(gen: int) -> list[Task]:
    from rsi.pipeline import rollout as ro

    return sorted(ro.probe_tasks(derive_seed(gen, "reference"), 1), key=lambda t: t.task_id)[:MAX_TASKS]


def answer(rt: Runtime, ctx: StageContext | None, *, model: str, ckpt: str, tasks: Sequence[Task],
           seeds: Sequence[int]) -> list[ItemResult]:
    """The served `model` on (task, seed) at the standard config, nothing reused or stored: domain tasks
    through their family (`rsi.pipeline.domain_dev.evaluate`), procedural ones through the harness."""
    if tasks and tasks[0].verifier_spec.get("held_out"):
        from rsi.pipeline import domain_dev

        return domain_dev.evaluate(rt, ctx, model=model, ckpt=ckpt, tasks=tasks, seeds=seeds)
    from rsi.eval.harness import evaluate

    async def main() -> list[ItemResult]:
        client = (RecordingClient(rt, ctx, rt.client_factory(model), store=False) if ctx is not None
                  else rt.client_factory(model))
        try:
            return await evaluate(client, list(tasks), rt.standard, list(seeds), ckpt,
                                  concurrency=rt.max_concurrency)
        finally:
            if (close := getattr(client, "aclose", None)) is not None:
                await close()

    return asyncio.run(main())


def record_reference(rt: Runtime, ctx: StageContext, adapter_hash: str) -> dict:
    """BUILD: the served candidate's answers on the reference set (kept when already recorded)."""
    d = serve_dir(rt.root, ctx.gen)
    ref = d / REFERENCE
    if ref.is_file():
        return json.loads((d / "reference_summary.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    tasks_path = d / REFERENCE_TASKS
    if rt.domain() is not None:
        tasks = _domain_tasks(rt, ctx, d / "reference_candidates.jsonl")
    else:
        tasks = _procedural_tasks(ctx.gen)
    tasks_path.write_text("".join(t.model_dump_json() + "\n" for t in tasks), encoding="utf-8")
    rt.ensure_served([ctx.parent_ckpt], adapter_hashes=[adapter_hash])  # a proposal round may have unloaded it
    seeds = [derive_seed(ctx.gen, "reference", "infer")] + [derive_seed(ctx.gen, "reference", "infer", i)
                                                           for i in range(1, REFERENCE_SEEDS)]
    res = answer(rt, ctx, model=adapter_name(adapter_hash), ckpt=adapter_hash, tasks=tasks, seeds=seeds)
    summary = {"adapter_hash": adapter_hash, "n_tasks": len(tasks), "seeds": seeds,
               "min_clusters": MIN_CLUSTERS, "noninferiority_margin": MARGIN,
               "accuracy": round(sum(r.correct for r in res) / max(len(res), 1), 6),
               "standard_inference": rt.standard.model_dump(mode="json"), "set": "domain:train_dev"
               if rt.domain() is not None else "procedural:dev"}
    write_json_atomic(d / "reference_summary.json", summary)
    ref.write_text("".join(json.dumps(dataclasses.asdict(r), sort_keys=True) + "\n" for r in res), encoding="utf-8")
    return summary


def loss_p_value(lost: int, gained: int) -> float:
    """One-sided exact McNemar test: P(at least `lost` of the lost + gained discordant cells are losses)
    when losing and gaining a cell are equally likely (no change but sampling noise)."""
    from math import comb

    n = lost + gained
    return 1.0 if n == 0 else round(sum(comb(n, k) for k in range(lost, n + 1)) / 2 ** n, 6)


def _paired_bounds(deltas: Sequence[float], alpha: float) -> tuple[float, float]:
    """One-sided bounds for independent cluster differences in [-1, 1], including all ties.

    For mean <= m, E[prod(1 + b*D_i)] <= (1 + b*m)**n by independence and AM-GM.
    Invert Markov's inequality at alpha. Reflect D for the upper bound. Fix b in advance,
    just below 1 so a single complete loss cannot zero the whole product.
    """
    b = 0.98

    def lower(sign: int) -> float:
        log_product = math.fsum(math.log1p(sign * b * d) for d in deltas)
        return max(-1.0, math.expm1((math.log(alpha) + log_product) / len(deltas)) / b)

    return lower(1), -lower(-1)


def compare(reference: Sequence[ItemResult], again: Sequence[ItemResult], *, alpha: float = 0.05,
            tolerance: float | None = None) -> dict:
    """Accuracy of both, the share of (task, seed) cells with the same verdict, and the cells lost (right
    in the reference, wrong now) and gained, with the p-value of losing that many by chance."""
    if not 0 < alpha < 0.5 or (tolerance is not None and not 0 <= tolerance <= 1):
        raise ValueError("alpha must be in (0, 0.5) and tolerance in [0, 1]")
    ref = {(r.task_id, r.seed): r for r in reference}
    now = {(r.task_id, r.seed): r for r in again}
    cells = sorted(set(ref) & set(now))
    same = sum(ref[c].correct == now[c].correct for c in cells)
    lost = sum(ref[c].correct and not now[c].correct for c in cells)
    gained = sum(now[c].correct and not ref[c].correct for c in cells)
    failed = sum(ref[c].failed or now[c].failed for c in cells)
    complete = (bool(cells) and len(cells) == len(reference) == len(again) and not failed
                and len({(r.task_id, r.cluster) for r in reference}) == len({r.task_id for r in reference})
                and all(ref[c].cluster == now[c].cluster and ref[c].domain == now[c].domain for c in cells))
    clusters = defaultdict(list)
    for c in cells:
        clusters[ref[c].cluster].append(int(now[c].correct) - int(ref[c].correct))
    deltas = [sum(ds) / len(ds) for ds in clusters.values()]
    lower, upper = _paired_bounds(deltas, alpha) if complete and deltas else (None, None)
    status = "inconclusive"
    if complete and len(clusters) >= MIN_CLUSTERS:
        if upper < -MARGIN:
            status = "degraded"
        elif lower > -MARGIN and (tolerance is None or same / len(cells) >= 1 - tolerance):
            status = "reproduced"

    def acc(rs: Sequence[ItemResult]) -> float | None:
        return round(sum(r.correct for r in rs) / len(rs), 6) if rs else None

    return {"status": status, "reproduced": status == "reproduced", "complete": complete, "failed": failed,
            "clusters": len(clusters), "min_clusters": MIN_CLUSTERS, "noninferiority_margin": MARGIN,
            "lower": lower, "upper": upper, "delta": sum(deltas) / len(deltas) if deltas else None,
            "cells": len(cells), "missing": len(set(ref) - set(now)), "agreement": round(same / len(cells), 6)
            if cells else None, "accuracy_reference": acc(list(reference)), "accuracy_now": acc(list(again)),
            "mean_tokens_reference": round(sum(r.out_tokens for r in reference) / max(len(reference), 1), 2),
            "mean_tokens_now": round(sum(r.out_tokens for r in again) / max(len(again), 1), 2),
            "lost": lost, "gained": gained, "loss_p_value": loss_p_value(lost, gained)}


def gen_of(rt: Runtime, served_hash: str) -> int | None:
    """The generation whose serve manifest names this served hash."""
    for p in sorted((Path(rt.root) / "serve").glob("gen_*/manifest.json"), reverse=True):
        try:
            if json.loads(p.read_text()).get("served_hash") == served_hash:
                return int(p.parent.name.split("_")[1])
        except (OSError, ValueError):
            continue
    return None


def reproduce(rt: Runtime, ckpt_spec: str = "current", *, alpha: float = 0.05, tolerance: float | None = None,
              reset_prefix_cache: bool = False) -> dict:
    from rsi.pipeline.build import checkpoint_hashes
    from rsi.pipeline.meta import resolve_ckpt

    ckpt = resolve_ckpt(rt, ckpt_spec)
    ck = rt.lineage.checkpoint(ckpt)
    if ck.adapter_hash is None:
        raise StageFailure(f"{ckpt} is the base model; there is no adapter to reproduce")
    rt.check_bindings([ck.adapter_hash])
    gen = gen_of(rt, ck.served_hash)
    if gen is None:
        raise StageFailure(f"no serve manifest names the served hash of {ckpt}; it was not built in this run")
    d = serve_dir(rt.root, gen)
    if not (d / REFERENCE).is_file():
        raise StageFailure(f"generation {gen} recorded no reference behaviour ({d / REFERENCE})")
    tasks = [Task.model_validate_json(x) for x in (d / REFERENCE_TASKS).read_text(encoding="utf-8").splitlines()
             if x.strip()]
    reference = [ItemResult(**json.loads(x)) for x in (d / REFERENCE).read_text(encoding="utf-8").splitlines()
                 if x.strip()]
    summary = json.loads((d / "reference_summary.json").read_text())
    seeds = summary["seeds"]
    if (summary.get("min_clusters") != MIN_CLUSTERS or summary.get("noninferiority_margin") != MARGIN):
        raise StageFailure("the BUILD reference does not pin these non-inferiority criteria")
    if (summary["adapter_hash"] != ck.adapter_hash or summary["standard_inference"] != rt.standard.model_dump(mode="json")
            or len(tasks) != summary["n_tasks"] or len(reference) != len(tasks) * len(seeds)
            or {(r.task_id, r.seed) for r in reference} != {(t.task_id, s) for t in tasks for s in seeds}):
        raise StageFailure("reference does not match the checkpoint, inference settings or planned cells")
    if not rt.urls:
        raise StageFailure("no replicas to reload")
    _, served_hash = checkpoint_hashes(rt.config.base_model, ck.adapter_hash, rt.adapter_dir(ck.adapter_hash) / "vllm")
    if served_hash != ck.served_hash:
        raise StageFailure("the adapter file changed after BUILD")
    name = adapter_name(ck.adapter_hash)
    for url in rt.urls:  # load it again from its file
        try:
            if name in rt.list_models(url):
                rt.unload_adapter(url, name)
                if name in rt.list_models(url):
                    raise StageFailure(f"{name} is still listed after unload")
            rt.load_adapter(url, name, rt.serve_path(ck.adapter_hash))
            if name not in rt.list_models(url):
                raise StageFailure(f"{name} is missing after load")
        except Exception as e:
            raise StageFailure(f"{url} failed to reload {name} from disk: {e}") from e
        if reset_prefix_cache:
            import httpx

            r = httpx.post(url.removesuffix("/v1") + "/reset_prefix_cache", timeout=30)
            if r.status_code == 404:
                raise StageFailure(f"{url} does not serve POST /reset_prefix_cache: vLLM serves it only in dev mode "
                                   "(start the replica with VLLM_SERVER_DEV_MODE=1), or leave out --reset-prefix-cache")
            r.raise_for_status()
    again = answer(rt, None, model=name, ckpt=ck.adapter_hash, tasks=tasks, seeds=seeds)
    report = {"ckpt": ckpt, "gen": gen, "served_hash": ck.served_hash, "alpha": alpha, "tolerance": tolerance,
              **compare(reference, again, alpha=alpha, tolerance=tolerance)}
    write_json_atomic(d / f"reproduced-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.serve.reproduce", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--ckpt", default="current")
    ap.add_argument("--alpha", type=float, default=0.05, help="one-sided level for the paired bounds")
    ap.add_argument("--tolerance", type=float, default=None,
                    help="also require this share of cells at most to change verdict (reproducible samplers)")
    ap.add_argument("--reset-prefix-cache", action="store_true")
    a = ap.parse_args(argv)
    from rsi.pipeline.build import _runtime

    rt = _runtime(a.config, a.data_root)
    try:
        report = reproduce(rt, a.ckpt, alpha=a.alpha, tolerance=a.tolerance,
                           reset_prefix_cache=a.reset_prefix_cache)
    except (StageFailure, LookupError, ValueError, OSError) as e:
        print(f"rsi.serve.reproduce: {e}", file=sys.stderr)
        return 2
    finally:
        rt.registry.close()
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if report["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
