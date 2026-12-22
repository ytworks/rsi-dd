"""Evaluate one served model on a procedural holdout split and save per-item results.

    python scripts/run_eval.py --base http://localhost:8021/v1 --model thinkingmachines/Inkling-2-Mini \
        --split dev --seed 0 --n-per-template 10 --out /data/runs/e0/base_dev.jsonl

Inference settings have one source: `inference.standard` of the run configuration (--config, default
$RSI_CONFIG, else configs/base.yaml) - the C_std that the promotion gate, the common evaluation of
experiments (rsi/eval/compare.py) and TRAIN's rollouts use, output cap included. --effort replaces the
reasoning effort only (E0's independent variable); --max-tokens replaces the cap and is meant for
exploration, not for a comparison with the gate.

--suite: standard (default; one request per item), revision (after a wrong answer the verifier's verdict
is fed back, at most --revision-turns requests) or tool_use (questions about a simulated world answered
through tool calls; tool-call cap of the configuration). The multi-turn suites are rsi/eval/multiturn.py;
every result counts the API calls, generated tokens and seconds of ALL turns of its item.

Next to the results, <out>.meta.json records the conditions (inference config, budget of the suite, split,
seeds); scripts/experiments/compare_runs.py refuses to pair two files whose conditions differ.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import time
from collections import defaultdict

from rsi.eval.compare import config_path, measures, standard_inference
from rsi.eval.holdout_gen import generate
from rsi.eval.multiturn import DEFAULT_REVISION_TURNS, SUITES, budget, evaluate_suite, tool_tasks
from rsi.pipeline.runtime import tool_call_cap
from rsi.serve.client import Client


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="comma-separated replica URLs")
    ap.add_argument("--model", default=None)
    ap.add_argument("--ckpt", default="base")
    ap.add_argument("--config", default=None, help="run configuration whose inference.standard is used")
    ap.add_argument("--suite", default="standard", choices=SUITES)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-template", type=int, default=10)
    ap.add_argument("--effort", type=float, default=None, help="replaces inference.standard.reasoning_effort")
    ap.add_argument("--max-tokens", type=int, default=None, help="replaces inference.standard.max_tokens")
    ap.add_argument("--revision-turns", type=int, default=DEFAULT_REVISION_TURNS)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--concurrency", type=int, default=256, help="total across replicas; keep <= ~256 per replica")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg, run_cfg = standard_inference(a.config, effort=a.effort, max_tokens=a.max_tokens)
    max_tool_calls = tool_call_cap(run_cfg)
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.suite == "tool_use":
        tasks = tool_tasks(a.split, a.seed, a.n_per_template)
    else:
        tasks = generate(a.split, a.seed, a.n_per_template)
    client = Client(a.base.split(","), model=a.model, max_concurrency=a.concurrency)
    t0 = time.perf_counter()
    try:
        results = await evaluate_suite(client, a.suite, tasks, cfg, seeds, a.ckpt, concurrency=a.concurrency,
                                       max_turns=a.revision_turns, max_tool_calls=max_tool_calls)
    finally:
        await client.aclose()
    wall = time.perf_counter() - t0

    with open(a.out, "w") as f:
        for r in results:
            f.write(json.dumps(dataclasses.asdict(r)) + "\n")
    meta = {"suite": a.suite, "split": a.split, "seed": a.seed, "n_per_template": a.n_per_template,
            "inference_seeds": seeds, "inference": cfg.model_dump(mode="json"),
            "budget": budget(a.suite, cfg, max_turns=a.revision_turns, max_tool_calls=max_tool_calls),
            "config": str(config_path(a.config)), "ckpt": a.ckpt, "model": a.model}
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)

    by_dom, by_diff = defaultdict(list), defaultdict(list)
    for r in results:
        by_dom[r.domain].append(r.correct)
        by_diff[r.difficulty].append(r.correct)
    n = len(results)
    m = measures(results)
    print(json.dumps({
        "ckpt": a.ckpt, "suite": a.suite, "split": a.split, "tasks": len(tasks), "results": n,
        "effort": cfg.reasoning_effort, "max_tokens": cfg.max_tokens,
        "acc": round(sum(r.correct for r in results) / n, 4),
        "acc_by_domain": {d: round(sum(v) / len(v), 3) for d, v in sorted(by_dom.items())},
        "acc_by_difficulty": {str(d): round(sum(v) / len(v), 3) for d, v in sorted(by_diff.items(), key=lambda x: str(x[0]))},
        "mean_tokens": round(sum(r.out_tokens for r in results) / n),
        "mean_api_calls": m["n_api_calls"]["mean"], "api_calls_per_solved": m["n_api_calls"]["per_solved"],
        "tokens_per_solved": m["out_tokens"]["per_solved"], "wall_s_per_solved": m["wall_s"]["per_solved"],
        "truncated": sum(r.truncated for r in results), "failed": sum(r.failed for r in results),
        "wall_s": round(wall, 1), "tok_per_s": round(sum(r.out_tokens for r in results) / wall),
    }))


if __name__ == "__main__":
    asyncio.run(main())
