#!/usr/bin/env python3
"""What the four GPUs actually deliver on this workload (dev instruction 2/2 item 7).

For every combination of prompt length, output cap and concurrency, sends `--n` streamed chat requests to
the replicas (round-robin over `--urls`, one model: the base or a served adapter) and records per request the
time to the first token and to the last one, from which

    prefill tok/s   prompt tokens / time to first token          (per request; mean and p50 / p95)
    decode tok/s    completion tokens / (last - first token)     (per request) and in aggregate per replica
    latency         p50 / p95 of the whole request

and, around the run: every replica's /metrics before and after (prefix-cache queries and hits, preemptions,
the counters whose names match `prefix_cache|preempt|num_requests`), every GPU's memory and utilisation
sampled once a second (`nvidia-smi`: peak memory per GPU, the share of samples with 0 % utilisation = idle),
and, with `--adapter NAME=PATH`, the time to unload and load that adapter on every replica (the reload cost
of a new candidate; PCIe transfer included).

Long outputs are measured as long outputs: the 4,000 tok/s of short answers is not a figure for 8,192-token
ones (`--max-tokens` takes several caps), and every request generates up to its cap (`ignore_eos`; off with
`--natural-length`). Every request has its own prompt (a unique first line), so the prefix cache does not
share more than the chat template across requests; the first token is the first streamed piece of any
kind (reasoning included). Speculative decoding, more replicas or other queues are adopted only when this
measurement, with the target adapter and the production lengths, shows a lower cost.

    python scripts/measure_4gpu.py --urls http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1 \\
        --model thinkingmachines/Inkling-2-Mini --prompt-tokens 512,4096 --max-tokens 1024,8192 \\
        --concurrency 8,32 --n 64 [--adapter rsi-abc=/ckpt/pipeline/main/adapters/abc/vllm] [--out FILE]

The report is JSON (stdout, and `--out`, default <data root>/measure/4gpu-<UTC time>.json).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

FILLER = ("The quarterly inventory report lists every warehouse, its stock of each item, the reorder level and "
          "the supplier. ")  # ~25 tokens; repeated to the prompt length asked for (no shared prefix across sizes)


def root(url: str) -> str:
    u = urlsplit(url)
    return f"{u.scheme}://{u.netloc}"


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return round(xs[k], 4)


def metrics(url: str) -> dict[str, float]:
    import httpx

    out: dict[str, float] = {}
    try:
        text = httpx.get(root(url) + "/metrics", timeout=30).text
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}  # type: ignore[dict-item]
    for line in text.splitlines():  # counters only (a histogram's buckets are not)
        if line.startswith("#") or "_bucket{" in line or not re.search(
                r"prefix_cache|preempt|num_requests|generation_tokens|prompt_tokens", line):
            continue
        name, _, value = line.rpartition(" ")
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


class GpuSampler(threading.Thread):
    """`nvidia-smi` once a second: peak memory and the share of idle samples per GPU."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: dict[str, list[tuple[float, float]]] = {}
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                for line in out.stdout.splitlines():
                    i, mem, util = (x.strip() for x in line.split(","))
                    self.samples.setdefault(i, []).append((float(mem), float(util)))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(1.0)

    def report(self) -> dict[str, Any]:
        return {i: {"peak_memory_mib": max(m for m, _ in v), "idle_share": round(sum(u == 0 for _, u in v) / len(v), 4),
                    "mean_utilisation": round(statistics.fmean(u for _, u in v), 2), "samples": len(v)}
                for i, v in sorted(self.samples.items()) if v}


STREAM_KEYS = ("content", "reasoning_content", "reasoning", "tool_calls")  # what a streamed delta may carry


def first_piece(chunk: dict) -> bool:
    """Whether a streamed chunk carries generated text of any kind (vLLM streams the reasoning under
    `reasoning` or `reasoning_content`, depending on the version)."""
    return any((c.get("delta") or {}).get(k) for c in chunk.get("choices") or () for k in STREAM_KEYS)


def summed(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """Counter deltas summed over labels: prefix-cache queries / hits and their rate, preemptions."""
    def total(m: dict[str, float], pat: str) -> float:
        return sum(v for k, v in m.items() if re.search(pat, k.split("{")[0]))

    out = {k: total(after, p) - total(before, p) for k, p in (
        ("prefix_cache_queries", r"prefix_cache_queries"), ("prefix_cache_hits", r"prefix_cache_hits"))}
    counter = r"(^|:)num_preemptions(_total)?$"  # the engine's counter; else the per-request histogram's sum
    pat = counter if any(re.search(counter, k.split("{")[0]) for k in after) else r"request_num_preemptions_sum$"
    out["preemptions"] = total(after, pat) - total(before, pat)
    out["prefix_cache_hit_rate"] = round(out["prefix_cache_hits"] / out["prefix_cache_queries"], 4) \
        if out["prefix_cache_queries"] else None
    return out


async def one(client: Any, url: str, model: str, prompt: str, max_tokens: int, natural: bool = False
              ) -> dict[str, Any]:
    t0 = time.perf_counter()
    first = None
    usage: dict[str, Any] = {}
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "temperature": 0.7}
    if not natural:
        body["ignore_eos"] = True  # vLLM: generate to the cap, so a long-output cell measures long outputs
    async with client.stream("POST", url + "/chat/completions", json=body, timeout=3600) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if first is None and first_piece(d):
                first = time.perf_counter()
            if d.get("usage"):
                usage = d["usage"]
    t1 = time.perf_counter()
    first = first or t1
    pt, ct = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    return {"latency_s": t1 - t0, "ttft_s": first - t0, "prompt_tokens": pt, "completion_tokens": ct,
            "prefill_tok_s": pt / max(first - t0, 1e-6), "decode_tok_s": ct / max(t1 - first, 1e-6), "url": url}


def client_limits(concurrency: int) -> Any:
    """Connections for `concurrency` requests at once: httpx's default pool holds 100, and a request
    beyond it waits for a whole generation before it is sent (measured as time to the first token)."""
    import httpx

    return httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)


def prompt_for(i: int, prompt_tokens: int, tag: str) -> str:
    """Request i's prompt: a unique first line, so that requests share no prefix beyond the chat template."""
    return f"Report {tag}-{i:05d}.\n" + FILLER * max(1, prompt_tokens // 25) + \
        f"\nSummarise the report above ({prompt_tokens})."


async def cell(urls: list[str], model: str, prompt_tokens: int, max_tokens: int, concurrency: int, n: int,
               natural: bool = False) -> dict[str, Any]:
    import httpx

    tag = f"{prompt_tokens}-{max_tokens}-{concurrency}-{time.time_ns()}"
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(limits=client_limits(concurrency)) as client:
        async def run(i: int) -> dict[str, Any]:
            async with sem:
                try:
                    return await one(client, urls[i % len(urls)], model, prompt_for(i, prompt_tokens, tag),
                                     max_tokens, natural)
                except Exception as e:  # noqa: BLE001
                    return {"error": f"{type(e).__name__}: {e}"[:200]}

        t0 = time.perf_counter()
        res = await asyncio.gather(*[run(i) for i in range(n)])
        wall = time.perf_counter() - t0
    ok = [r for r in res if "error" not in r]
    by_url: dict[str, int] = {}
    for r in ok:
        by_url[r["url"]] = by_url.get(r["url"], 0) + r["completion_tokens"]
    return {"prompt_tokens": prompt_tokens, "max_tokens": max_tokens, "concurrency": concurrency, "n": n,
            "failed": len(res) - len(ok), "wall_s": round(wall, 2),
            "latency_p50_s": pct([r["latency_s"] for r in ok], 0.5), "latency_p95_s": pct([r["latency_s"] for r in ok], 0.95),
            "ttft_p95_s": pct([r["ttft_s"] for r in ok], 0.95),
            "prefill_tok_s_mean": round(statistics.fmean(r["prefill_tok_s"] for r in ok), 1) if ok else None,
            "decode_tok_s_mean": round(statistics.fmean(r["decode_tok_s"] for r in ok), 1) if ok else None,
            "mean_completion_tokens": round(statistics.fmean(r["completion_tokens"] for r in ok), 1) if ok else None,
            "aggregate_decode_tok_s_per_replica": {u: round(t / wall, 1) for u, t in sorted(by_url.items())}}


def reload_times(urls: list[str], name: str, path: str) -> dict[str, Any]:
    import httpx

    out = {}
    for url in urls:
        try:
            t0 = time.perf_counter()
            httpx.post(url + "/unload_lora_adapter", json={"lora_name": name}, timeout=600)
            t1 = time.perf_counter()
            r = httpx.post(url + "/load_lora_adapter", json={"lora_name": name, "lora_path": path}, timeout=600)
            r.raise_for_status()
            out[url] = {"unload_s": round(t1 - t0, 3), "load_s": round(time.perf_counter() - t1, 3)}
        except Exception as e:  # noqa: BLE001
            out[url] = {"error": str(e)[:200]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urls", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-tokens", default="512,4096")
    ap.add_argument("--max-tokens", default="1024,8192")
    ap.add_argument("--concurrency", default="8,32")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--adapter", default=None, help="NAME=PATH of an adapter to time its reload")
    ap.add_argument("--natural-length", action="store_true", help="let requests stop at end of sequence")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    urls = [u.strip().rstrip("/") for u in a.urls.split(",") if u.strip()]
    ints = lambda s: [int(x) for x in s.split(",") if x.strip()]  # noqa: E731
    report: dict[str, Any] = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "urls": urls, "model": a.model,
                              "metrics_before": {u: metrics(u) for u in urls}}
    if a.adapter:
        name, _, path = a.adapter.partition("=")
        report["adapter_reload"] = reload_times(urls, name, path)
    sampler = GpuSampler()
    sampler.start()
    try:
        report["cells"] = [asyncio.run(cell(urls, a.model, p, m, c, a.n, a.natural_length))
                           for p in ints(a.prompt_tokens) for m in ints(a.max_tokens) for c in ints(a.concurrency)]
    finally:
        sampler.stop.set()
        sampler.join(timeout=5)
    report["metrics_after"] = {u: metrics(u) for u in urls}
    report["counters"] = {u: summed(report["metrics_before"][u], report["metrics_after"][u]) for u in urls}
    report["ignore_eos"] = not a.natural_length
    report["gpus"] = sampler.report()
    text = json.dumps(report, indent=1, sort_keys=True)
    print(text, flush=True)  # first: an hour of measurement is not lost to an unwritable file
    out = Path(a.out) if a.out else Path(os.environ.get("RSI_DATA_ROOT", "./data")) / "measure" / \
        f"4gpu-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    except OSError as e:
        print(f"measure_4gpu: the report is on stdout only, {out} could not be written: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
