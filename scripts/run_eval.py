"""Evaluate one served model on a procedural holdout split and save per-item results.

    python scripts/run_eval.py --base http://localhost:8021/v1 --model thinkingmachines/Inkling-2-Mini \
        --split dev --seed 0 --n-per-template 10 --effort 0.7 --out /data/runs/e0/base_dev.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import time
from collections import defaultdict

from rsi.eval.harness import evaluate
from rsi.eval.holdout_gen import generate
from rsi.serve.client import Client
from rsi.store.schemas import InferenceConfig


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="comma-separated replica URLs")
    ap.add_argument("--model", default=None)
    ap.add_argument("--ckpt", default="base")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-template", type=int, default=10)
    ap.add_argument("--effort", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--concurrency", type=int, default=256, help="total across replicas; keep <= ~256 per replica")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tasks = generate(a.split, a.seed, a.n_per_template)
    cfg = InferenceConfig(reasoning_effort=a.effort, max_tokens=a.max_tokens)
    client = Client(a.base.split(","), model=a.model, max_concurrency=a.concurrency)
    t0 = time.perf_counter()
    try:
        results = await evaluate(client, tasks, cfg, [int(s) for s in a.seeds.split(",")], a.ckpt,
                                 concurrency=a.concurrency)
    finally:
        await client.aclose()
    wall = time.perf_counter() - t0

    with open(a.out, "w") as f:
        for r in results:
            f.write(json.dumps(dataclasses.asdict(r)) + "\n")

    by_dom, by_diff = defaultdict(list), defaultdict(list)
    for r in results:
        by_dom[r.domain].append(r.correct)
        by_diff[r.difficulty].append(r.correct)
    n = len(results)
    print(json.dumps({
        "ckpt": a.ckpt, "split": a.split, "tasks": len(tasks), "results": n, "effort": a.effort,
        "acc": round(sum(r.correct for r in results) / n, 4),
        "acc_by_domain": {d: round(sum(v) / len(v), 3) for d, v in sorted(by_dom.items())},
        "acc_by_difficulty": {str(d): round(sum(v) / len(v), 3) for d, v in sorted(by_diff.items(), key=lambda x: str(x[0]))},
        "mean_tokens": round(sum(r.out_tokens for r in results) / n),
        "truncated": sum(r.truncated for r in results), "failed": sum(r.failed for r in results),
        "wall_s": round(wall, 1), "tok_per_s": round(sum(r.out_tokens for r in results) / wall),
    }))


if __name__ == "__main__":
    asyncio.run(main())
