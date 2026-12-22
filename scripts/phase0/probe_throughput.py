"""Phase 0: aggregate generation throughput of one vLLM replica at fixed concurrency.

Every request asks for a long answer and is capped at --max-tokens, so the
number of generated tokens is the same for every configuration compared.

    python scripts/phase0/probe_throughput.py --base http://localhost:8000/v1 --concurrency 256,256
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx

PROMPT = ("Write a detailed, correct Python implementation of a red-black tree with insert and delete, "
          "then explain each rotation case. Variant %d.")


async def one(c, base, model, i, max_tokens):
    r = await c.post(f"{base}/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": PROMPT % i}],
        "max_tokens": max_tokens, "seed": i, "reasoning_effort": "medium"})
    r.raise_for_status()
    return r.json()["usage"]["completion_tokens"]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", default="256,256", help="one round per entry; the first warms up")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    async with httpx.AsyncClient(timeout=3600, limits=httpx.Limits(max_connections=1024)) as c:
        model = a.model or (await c.get(f"{a.base}/models")).json()["data"][0]["id"]
        rounds = []
        for k, n in enumerate(int(x) for x in a.concurrency.split(",")):
            t = time.perf_counter()
            toks = sum(await asyncio.gather(*[one(c, a.base, model, i + 100000 * k, a.max_tokens) for i in range(n)]))
            dt = time.perf_counter() - t
            rounds.append({"concurrency": n, "tokens": toks, "wall_s": round(dt, 1), "tok_per_s": round(toks / dt)})
        print(json.dumps({"label": a.label, "model": model, "rounds": rounds}))


if __name__ == "__main__":
    asyncio.run(main())
