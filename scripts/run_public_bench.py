"""Evaluate one served model on public benchmarks; write per-item JSONL and a summary.

    python scripts/run_public_bench.py --base http://localhost:8021/v1 \
        --model thinkingmachines/Inkling-2-Mini --ckpt base \
        --benchmarks humaneval_plus,mbpp_plus,aime_2024,aime_2025,arc_agi_2 \
        --half gate --limit 20 --seeds 0 \
        --concurrency 16 --out /data/runs/public/base_gate

Inference settings: `inference.standard` of the run configuration (--config, default $RSI_CONFIG, else
configs/base.yaml), as for every evaluation entry point (rsi.eval.compare.standard_inference); --effort
and --max-tokens replace one setting each.

Run it in the dev container: code benchmarks execute model output in the
bubblewrap sandbox. Results go to ``<out>/<benchmark>.jsonl`` (one line per
item and seed: the ``ItemResult`` fields plus half, flags and scorer counts)
and ``<out>/summary.json``. A benchmark whose result file already covers the
requested items and seeds is not run again (``--force`` reruns it).

The ``sealed`` half is for milestone reports only (docs/PLAN.md §4.9): it needs
``--allow-sealed`` and every use is appended to ``<root>/sealed_uses.jsonl``.
Model outputs are saved only with ``--save-outputs`` and never for GPQA.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
import time

from rsi.eval.benchmarks import BENCHMARKS, gpqa, livecodebench
from rsi.eval.compare import standard_inference
from rsi.eval.benchmarks.base import BenchItem, Score, bench_root, select_half, stable_sample
from rsi.eval.benchmarks.fetch import read_manifest
from rsi.eval.benchmarks.runner import Scored, run_bench, summarize
from rsi.eval.harness import ItemResult
from rsi.serve.client import Client
from rsi.verify.sandbox import sandbox_available

NO_OUTPUT_LOG = frozenset({gpqa.NAME})  # gated: question text must not reach disk through model outputs


def load_items(name: str, root: str, a: argparse.Namespace) -> list[BenchItem]:
    if name == livecodebench.NAME:
        versions = a.lcb_versions.split(",") if a.lcb_versions else None
        return livecodebench.load(root, start_date=a.lcb_start, end_date=a.lcb_end, versions=versions)
    if name == gpqa.NAME:
        return gpqa.load(root, seed=a.gpqa_seed)
    return BENCHMARKS[name].load(root)


def row_of(s: Scored) -> dict:
    return {**dataclasses.asdict(s.result), "half": s.half, "flags": list(s.flags), "detail": s.detail}


def scored_of(row: dict) -> Scored:
    fields = {f.name for f in dataclasses.fields(ItemResult)}
    return Scored(ItemResult(**{k: v for k, v in row.items() if k in fields}), row["half"],
                  tuple(row.get("flags", ())), dict(row.get("detail", {})))


def reusable(path: str, items: list[BenchItem], seeds: list[int], ckpt: str) -> list[Scored] | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    want = {(it.item_id, s) for it in items for s in seeds}
    have = {(r["task_id"], r["seed"]) for r in rows}
    if have != want or len(rows) != len(want) or any(r["ckpt"] != ckpt for r in rows):
        return None
    return [scored_of(r) for r in rows]


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="comma-separated replica URLs (OpenAI-compatible /v1)")
    ap.add_argument("--model", default=None, help="served model id (default: first entry of /models)")
    ap.add_argument("--ckpt", default="base", help="label written into every result")
    ap.add_argument("--benchmarks", default=None, help="comma-separated names (default: every fetched benchmark)")
    ap.add_argument("--half", default="gate", choices=["gate", "sealed", "all"])
    ap.add_argument("--allow-sealed", action="store_true", help="required to touch the sealed half")
    ap.add_argument("--limit", type=int, default=None, help="at most this many items per benchmark (stable subset)")
    ap.add_argument("--config", default=None, help="run configuration whose inference.standard is used")
    ap.add_argument("--effort", type=float, default=None, help="replaces inference.standard.reasoning_effort")
    ap.add_argument("--max-tokens", type=int, default=None, help="replaces inference.standard.max_tokens")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--concurrency", type=int, default=32, help="requests in flight")
    ap.add_argument("--sandbox-workers", type=int, default=8, help="solutions executing at once")
    ap.add_argument("--root", default=None, help="bench root (default: $RSI_BENCH_ROOT or $RSI_DATA_ROOT/bench)")
    ap.add_argument("--lcb-start", default=None, help="LiveCodeBench: earliest release date, YYYY-MM-DD")
    ap.add_argument("--lcb-end", default=None, help="LiveCodeBench: latest release date, YYYY-MM-DD")
    ap.add_argument("--lcb-versions", default=None, help="LiveCodeBench: release files to use, e.g. v5,v6")
    ap.add_argument("--gpqa-seed", type=int, default=0, help="GPQA: seed of the option order")
    ap.add_argument("--save-outputs", action="store_true", help="also write model outputs (never for GPQA)")
    ap.add_argument("--force", action="store_true", help="rerun benchmarks that already have a result file")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()

    root = bench_root(a.root)
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.half != "gate" and not a.allow_sealed:
        ap.error("--half sealed/all needs --allow-sealed (the sealed half is for milestone reports only)")
    names = a.benchmarks.split(",") if a.benchmarks else [
        n for n in BENCHMARKS if (read_manifest(root, n) or {}).get("status") == "fetched"
    ]
    unknown = [n for n in names if n not in BENCHMARKS]
    if unknown:
        ap.error(f"unknown benchmark(s): {unknown}; known: {sorted(BENCHMARKS)}")
    if any(BENCHMARKS[n].uses_sandbox for n in names) and not sandbox_available():
        print("the bubblewrap sandbox is not available here: run in the dev container", file=sys.stderr)
        return 2

    selected: dict[str, list[BenchItem]] = {}
    skipped: dict[str, str] = {}
    for n in names:
        try:
            items = load_items(n, root, a)
        except FileNotFoundError as e:
            skipped[n] = f"not fetched ({type(e).__name__})"
            continue
        selected[n] = stable_sample(select_half(items, a.half), a.limit, salt=a.half)
    if not selected:
        print(f"nothing to evaluate; skipped: {skipped}", file=sys.stderr)
        return 2

    os.makedirs(a.out, exist_ok=True)
    if a.half != "gate":
        with open(os.path.join(root, "sealed_uses.jsonl"), "a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ckpt": a.ckpt,
                                "half": a.half, "benchmarks": sorted(selected), "out": a.out}) + "\n")

    cfg, _ = standard_inference(a.config, effort=a.effort, max_tokens=a.max_tokens)
    client = Client(a.base.split(","), max_concurrency=a.concurrency, model=a.model)
    all_scored: list[Scored] = []
    all_items: list[BenchItem] = []
    timing: dict[str, float] = {}
    reused: list[str] = []
    try:
        for n, items in selected.items():
            path = os.path.join(a.out, f"{n}.jsonl")
            all_items += items
            done = None if a.force else reusable(path, items, seeds, a.ckpt)
            if done is not None:
                all_scored += done
                reused.append(n)
                continue
            out_f = None
            if a.save_outputs and n not in NO_OUTPUT_LOG:
                out_f = open(os.path.join(a.out, f"{n}.outputs.jsonl"), "w")

            def keep(item: BenchItem, seed: int, texts: list[str], sc: Score | None, _f=out_f) -> None:
                if _f is not None:
                    _f.write(json.dumps({"task_id": item.item_id, "seed": seed, "texts": texts,
                                         "correct": None if sc is None else sc.correct}) + "\n")

            t0 = time.perf_counter()
            try:
                scored = await run_bench(client, items, cfg, seeds, a.ckpt, concurrency=a.concurrency,
                                         sandbox_workers=a.sandbox_workers, on_output=keep)
            finally:
                if out_f is not None:
                    out_f.close()
            timing[n] = round(time.perf_counter() - t0, 1)
            tmp = f"{path}.part"
            with open(tmp, "w") as f:
                for s in scored:
                    f.write(json.dumps(row_of(s)) + "\n")
            os.replace(tmp, path)
            all_scored += scored
            print(f"{n}: {json.dumps(summarize(scored, items)[n])} wall {timing[n]}s", file=sys.stderr, flush=True)
    finally:
        await client.aclose()

    manifests = {n: read_manifest(root, n) or {} for n in selected}
    summary = {
        "ckpt": a.ckpt, "model": a.model, "half": a.half, "limit": a.limit, "seeds": seeds, "effort": cfg.reasoning_effort,
        "max_tokens": cfg.max_tokens, "lcb_window": [a.lcb_start, a.lcb_end, a.lcb_versions],
        "gpqa_seed": a.gpqa_seed,
        "data": {n: {"revision": m.get("source", {}).get("revision"),
                     "files_sha256": {f["path"]: f["sha256"] for f in m.get("files", [])[:8]},
                     "n_files": len(m.get("files", []))} for n, m in manifests.items()},
        "benchmarks": summarize(all_scored, all_items), "skipped": skipped, "reused": reused, "wall_s": timing,
    }
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({"benchmarks": summary["benchmarks"], "skipped": skipped, "reused": reused, "wall_s": timing}))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
