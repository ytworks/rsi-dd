"""Phase 0 probe of a running vLLM server. Prints one JSON document.

Checks: reasoning_effort behaviour, logprobs, seed repeatability, tool calls,
and aggregate throughput at several concurrency levels.

    python scripts/phase0/probe_api.py --base http://localhost:8000/v1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx

PROBLEM = (
    "A sequence is defined by a_1 = 3 and a_{n+1} = 2*a_n - 1. "
    "What is a_10? Give only the integer on the last line."
)  # 1025
CODE = "Write a Python function is_prime(n) and nothing else."


async def chat(client, base, model, content, **kw):
    body = {"model": model, "messages": [{"role": "user", "content": content}], **kw}
    t0 = time.perf_counter()
    r = await client.post(f"{base}/chat/completions", json=body)
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        return {"error": r.status_code, "detail": r.text[:400], "wall_s": dt}
    j = r.json()
    msg = j["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return {
        "content": msg.get("content"),
        "reasoning_chars": len(reasoning),
        "tool_calls": msg.get("tool_calls"),
        "finish": j["choices"][0].get("finish_reason"),
        "usage": j.get("usage"),
        "logprobs": j["choices"][0].get("logprobs"),
        "wall_s": dt,
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000/v1")
    ap.add_argument("--concurrency", default="1,8,32,64")
    ap.add_argument("--max-tokens", type=int, default=2048)
    a = ap.parse_args()
    out: dict = {}
    async with httpx.AsyncClient(timeout=1800) as c:
        model = (await c.get(f"{a.base}/models")).json()["data"][0]["id"]
        out["model"] = model

        # 1. reasoning_effort: does the server accept it, and does output length follow it?
        eff = {}
        for e in ["none", "minimal", "low", "medium", "high", "xhigh"]:
            r = await chat(c, a.base, model, PROBLEM, reasoning_effort=e,
                           max_tokens=a.max_tokens, seed=0, temperature=0)
            eff[e] = {k: r.get(k) for k in ("error", "detail", "reasoning_chars", "finish", "wall_s")}
            eff[e]["completion_tokens"] = (r.get("usage") or {}).get("completion_tokens")
            eff[e]["answer_tail"] = (r.get("content") or "")[-40:]
        out["reasoning_effort"] = eff
        r = await chat(c, a.base, model, PROBLEM, reasoning_effort=0.7, max_tokens=a.max_tokens, seed=0)
        out["reasoning_effort_numeric"] = {k: r.get(k) for k in ("error", "detail", "finish")}

        # 2. logprobs
        r = await chat(c, a.base, model, "Say OK.", logprobs=True, top_logprobs=20,
                       max_tokens=64, seed=0, reasoning_effort="none")
        lp = (r.get("logprobs") or {}).get("content") or []
        out["logprobs"] = {
            "error": r.get("error"), "detail": r.get("detail"),
            "n_tokens": len(lp), "top_k_returned": len(lp[0]["top_logprobs"]) if lp else 0,
        }

        # 3. repeatability: same seed, temperature 1.0 and 0, three runs each
        rep = {}
        for temp in (0, 1.0):
            runs = [await chat(c, a.base, model, CODE, max_tokens=512, seed=123,
                               temperature=temp, reasoning_effort="low") for _ in range(3)]
            texts = [x.get("content") for x in runs]
            rep[f"temperature_{temp}"] = {"identical": len(set(texts)) == 1,
                                          "distinct": len(set(texts))}
        out["repeatability_sequential"] = rep

        # 4. tool calling
        tools = [{"type": "function", "function": {
            "name": "add", "description": "Add two integers.",
            "parameters": {"type": "object", "properties": {
                "a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]
        r = await chat(c, a.base, model, "Use the add tool to compute 123456 + 654321.",
                       tools=tools, max_tokens=1024, seed=0, reasoning_effort="low")
        out["tool_call"] = {"error": r.get("error"), "detail": r.get("detail"),
                            "tool_calls": r.get("tool_calls"), "finish": r.get("finish")}

        # 5. throughput
        tp = {}
        for n in [int(x) for x in a.concurrency.split(",")]:
            t0 = time.perf_counter()
            rs = await asyncio.gather(*[
                chat(c, a.base, model, f"{PROBLEM} (variant {i})", max_tokens=1024,
                     seed=i, reasoning_effort="medium") for i in range(n)])
            dt = time.perf_counter() - t0
            toks = sum((x.get("usage") or {}).get("completion_tokens", 0) for x in rs)
            tp[n] = {"errors": sum("error" in x for x in rs), "completion_tokens": toks,
                     "wall_s": round(dt, 2), "tok_per_s": round(toks / dt, 1)}
        out["throughput"] = tp
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    asyncio.run(main())
