"""Sample the served model several times per task and keep the full texts.

Appends one JSON line per (task, sample) as it completes and skips pairs that
are already in the output file, so an interrupted run can be restarted.

    python scripts/experiments/collect_samples.py --base http://localhost:8000/v1,... \
        --split diag --seed 100 --n-per-template 24 --samples 4 --templates train --out /data/.../samples.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from pilot_common import heldout_templates, train_templates

from rsi.eval.harness import score
from rsi.eval.holdout_gen import generate
from rsi.serve.client import Client
from rsi.store.schemas import InferenceConfig


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--split", default="diag")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-per-template", type=int, default=24)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--templates", choices=["all", "train", "heldout"], default="train")
    ap.add_argument("--effort", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--concurrency", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tasks = generate(a.split, a.seed, a.n_per_template)
    keep = {"all": None, "train": train_templates(), "heldout": heldout_templates()}[a.templates]
    if keep is not None:
        tasks = [t for t in tasks if t.verifier_spec["template"] in keep]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["task_id"], r["seed"]))
                except (ValueError, KeyError):
                    pass
    todo = [(t, s) for t in tasks for s in range(a.samples) if (t.task_id, s) not in done]
    print(f"tasks={len(tasks)} samples_per_task={a.samples} already_done={len(done)} todo={len(todo)}", flush=True)

    cfg = InferenceConfig(reasoning_effort=a.effort, max_tokens=a.max_tokens)
    client = Client(a.base.split(","), model=a.model, max_concurrency=a.concurrency)
    lock, t0, n = asyncio.Lock(), time.perf_counter(), 0
    out = open(a.out, "a")

    async def one(task, s):
        nonlocal n
        spec = task.verifier_spec
        rec = {"task_id": task.task_id, "seed": s, "domain": task.domain, "template": spec["template"],
               "difficulty": spec.get("difficulty"), "prompt": task.prompt}
        try:
            c = await client.complete_full(task_id=task.task_id, prompt=task.prompt, config=cfg, seed=s, ckpt="base")
            att = c.attempt
            truncated = att.out_tokens >= cfg.max_tokens or c.finish_reason == "length"
            correct, _ = score(att.text, spec)
            rec.update(correct=bool(correct and not truncated), truncated=truncated, out_tokens=att.out_tokens,
                       wall_s=round(att.wall_s, 2), text=att.text, reasoning=c.reasoning, failed=False)
        except Exception as e:  # noqa: BLE001 - keep going; the pair is retried on the next run
            rec.update(failed=True, error=f"{type(e).__name__}: {e}"[:300])
        async with lock:
            if not rec.get("failed"):
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
            n += 1
            if n % 200 == 0:
                print(f"{n}/{len(todo)} done, {time.perf_counter() - t0:.0f}s", flush=True)

    try:
        await asyncio.gather(*[one(t, s) for t, s in todo])
    finally:
        out.close()
        await client.aclose()
    print(f"finished in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
