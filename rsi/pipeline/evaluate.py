"""EVAL: candidate, parent and best ancestor on a fresh procedurally generated gate.

The gate seed arrives in `EvalInput.gate_seed`; the state machine derives it from the
served hash of the candidate, i.e. after the candidate's weights are fixed. All models
answer the same tasks with the same inference seeds at the standard config, interleaved on
the same servers so that they see the same load.

The replicas hold at most `Runtime.max_loras` adapters at once (vLLM --max-loras). Candidate
and parent are always evaluated together. If the best ancestor is a third adapter it is
evaluated in a second pass after the parent's adapter has been swapped for it, so it is
not interleaved with the other two.

Resume: tasks are evaluated in chunks and each finished (model, chunk) is a JSONL file in
the stage's work directory; a rerun only evaluates the missing ones. Gate attempts are not
written to the registry (per-item results are the record; they go to the artifact store).

Not included: public benchmarks (`public_bench_ref` is None, so the public veto of the
promotion rule is "not provided").
"""
from __future__ import annotations

import asyncio
import math
import os
from collections import defaultdict
from pathlib import Path

from rsi.eval.harness import ItemResult, evaluate
from rsi.eval.holdout_gen import DOMAINS, generate, templates_for
from rsi.orchestrator.promoter import dump_results, load_results
from rsi.orchestrator.stages import EvalInput, EvalOutput, StageContext, StageFailure
from rsi.pipeline.runtime import RecordingClient, Runtime
from rsi.store.schemas import Task

SPLIT = "gate"
CHUNK_TASKS = 200
MAX_FAILED_FRACTION = 0.02  # of one model's requests in a chunk; above it the chunk is not kept


def gate_tasks(seed: int, items_per_domain: int) -> list[Task]:
    """At least `items_per_domain` tasks per domain: the same number from each of its templates."""
    tasks: list[Task] = []
    for d in DOMAINS:
        n_tpl = len(templates_for(SPLIT, [d]))
        if n_tpl:
            tasks += generate(SPLIT, seed, math.ceil(items_per_domain / n_tpl), [d])
    return tasks


def summarize(results: list[ItemResult]) -> dict:
    by: dict[str, list[ItemResult]] = defaultdict(list)
    for r in results:
        by[r.domain].append(r)
    n = max(len(results), 1)
    return {
        "n": len(results), "accuracy": round(sum(r.correct for r in results) / n, 6),
        "accuracy_by_domain": {d: round(sum(r.correct for r in v) / len(v), 6) for d, v in sorted(by.items())},
        "mean_tokens": round(sum(r.out_tokens for r in results) / n, 2),
        "truncated": sum(r.truncated for r in results), "failed": sum(r.failed for r in results),
        "format_violation": sum(r.format_violation for r in results),
    }


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class Evaluate:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: EvalInput) -> EvalOutput:
        rt = self.rt
        try:
            tasks = gate_tasks(inp.gate_seed, inp.items_per_domain)
        except RuntimeError as e:
            raise StageFailure(f"gate generation failed: {e}") from e
        models = [("cand", inp.ckpt_id), ("parent", inp.parent_ckpt)]
        if inp.best_ancestor_ckpt is not None:
            models.append(("ancestor", inp.best_ancestor_ckpt))
        seeds = list(inp.inference_seeds)
        chunks = [tasks[i:i + CHUNK_TASKS] for i in range(0, len(tasks), CHUNK_TASKS)]
        cache = ctx.work_dir / "eval"
        cache.mkdir(parents=True, exist_ok=True)

        # Passes: every model at once when their adapters fit on a replica together.
        adapters = {rt.lineage.checkpoint(ckpt).adapter_hash for _, ckpt in models} - {None}
        passes = [models] if len(adapters) <= rt.max_loras else [models[:2], models[2:]]

        async def main(models: list[tuple[str, str]]) -> dict[str, list[ItemResult]]:
            clients = {label: RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ckpt)), store=False)
                       for label, ckpt in models}
            out: dict[str, list[ItemResult]] = {label: [] for label, _ in models}

            async def one(label: str, ckpt: str, k: int, chunk: list[Task]) -> list[ItemResult]:
                path = cache / f"{label}-{k:05d}.jsonl"
                if path.is_file():
                    return load_results(path.read_bytes())
                res = await evaluate(clients[label], chunk, inp.inference, seeds, ckpt,
                                     concurrency=rt.max_concurrency)
                clients[label].raise_if_exceeded()
                n_failed = sum(r.failed for r in res)
                if n_failed > MAX_FAILED_FRACTION * len(res):
                    raise StageFailure(
                        f"{n_failed} of {len(res)} gate requests for {label} ({rt.model_name(ckpt)!r}) failed, "
                        f"e.g. {next(r.error for r in res if r.failed)!r}; rerun to continue from this chunk")
                _write(path, dump_results(res))
                return res

            try:
                for k, chunk in enumerate(chunks):
                    got = await asyncio.gather(*[one(label, ckpt, k, chunk) for label, ckpt in models])
                    for (label, _), res in zip(models, got):
                        out[label] += res
            finally:
                for c in clients.values():
                    await c.aclose()
            return out

        results: dict[str, list[ItemResult]] = {}
        for group in passes:
            def missing(label: str) -> bool:
                return any(not (cache / f"{label}-{k:05d}.jsonl").is_file() for k in range(len(chunks)))

            if any(missing(label) for label, _ in group):  # a finished pass needs no server
                rt.ensure_served([ckpt for _, ckpt in group])
            results |= asyncio.run(main(group))
        refs = {label: rt.put_blob(ctx, f"results-{label}.jsonl", dump_results(res))
                for label, res in results.items()}
        report = {
            "gen": ctx.gen, "split": SPLIT, "gate_seed": inp.gate_seed, "inference_seeds": seeds,
            "inference": inp.inference.model_dump(mode="json"), "n_tasks": len(tasks),
            "served_hash": inp.served_hash, "served_path": inp.served_path,
            "models": {label: {"ckpt": ckpt, "model": rt.model_name(ckpt), "results_ref": refs[label],
                               **summarize(results[label])} for label, ckpt in models},
            "public_bench": None,
        }
        return EvalOutput(report_ref=rt.put_json(ctx, "report.json", report), cand_results_ref=refs["cand"],
                          parent_results_ref=refs["parent"], ancestor_results_ref=refs.get("ancestor"),
                          public_bench_ref=None, n_items=len(tasks))
