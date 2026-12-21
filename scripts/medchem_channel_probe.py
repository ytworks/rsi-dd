"""Read the first channel decision on fixed train-only tasks on one local replica.

Use inside a generate container with a second LoRA slot. Never unload a worker's
adapter. The two-token diagnostic is not used for solving or estimating accuracy.
"""

import argparse
import math
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import httpx

from rsi.medchem.common import BASE, config, dumps, read, sha
from rsi.medchem.data import load
from rsi.medchem.evaluation import task_set
from rsi.medchem.inference import validate_key
from rsi.medchem.tasks import MedChemScorer, messages


@contextmanager
def adapter(client, generation):
    if generation == 0:
        yield BASE, "M0"
        return
    if generation < 0:
        step = read(Path("/serve/latest.json"))
    else:
        step = read(Path("/state/generations") / f"{generation:09}.json")
    name = "diag-" + secrets.token_hex(8)
    key = step["key"]
    validate_key(key)
    folder = Path("/ckpt") / key
    if read(folder / "binding.json")["served"] != sha(
        folder / "vllm/adapter_model.safetensors"
    ):
        raise ValueError("inconsistent adapter")
    client.post(
        "/load_lora_adapter",
        json={"lora_name": name, "lora_path": str(folder / "vllm")},
    ).raise_for_status()
    try:
        yield name, step["step"]
    finally:
        client.post("/unload_lora_adapter", json={"lora_name": name}).raise_for_status()


def decision_probability(row):
    """Report a conditional probability only when both positions are observable."""
    ids = row["token_ids"]
    records = (row.get("logprobs") or {}).get("content") or []
    if len(records) != 2 or ids[:1] != [200001]:
        return None
    # Outside the top 20 is unknown, not probability zero.
    for candidate in records[1].get("top_logprobs") or ():
        if candidate["token"] == "<|content_thinking|>":
            return math.exp(candidate["logprob"])
    return None


def measure(client, model, tasks, effort, full):
    def ask(task):
        payload = {
            "model": model,
            "messages": messages(task),
            "return_token_ids": True,
            "reasoning_effort": effort,
            "seed": 4261,
        }
        if not full:
            payload.update(max_tokens=2, temperature=0, logprobs=True, top_logprobs=20)
        res = client.post("/chat/completions", json=payload).raise_for_status().json()
        row = res["choices"][0]
        ids = row["token_ids"]
        result = {
            "thinking": int(ids[:2] == [200001, 200008]),
            "direct": int(ids[:2] == [200001, 200004]),
        }
        if not full:
            result["thinking_probability"] = decision_probability(row)
        else:
            msg = row["message"]
            content = msg.get("content") or "" if row["finish_reason"] == "stop" else ""
            verdict = MedChemScorer().score(
                task.verifier_spec, content, tool_calls=msg.get("tool_calls") or ()
            )
            result.update(
                tokens=res["usage"]["completion_tokens"],
                reasoning_tokens=(
                    res["usage"].get("completion_tokens_details") or {}
                ).get("reasoning_tokens"),
                credit=verdict.credit,
                exact=int(verdict.passed),
                truncated=int(row["finish_reason"] == "length"),
            )
        return result

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(ask, tasks))
    stats = {k: sum(r[k] for r in results) for k in ("thinking", "direct")}
    metric = "reasoning_tokens" if full else "thinking_probability"
    observed = [r[metric] for r in results if r[metric] is not None]
    stats[metric] = mean(observed) if observed else None
    stats[metric + "_n"] = len(observed)
    if full:
        stats.update(
            {
                k: mean(r[k] for r in results)
                for k in ("tokens", "credit", "exact", "truncated")
            }
        )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replica", type=int, choices=range(5), required=True)
    p.add_argument("--generations", type=int, nargs="+", default=[0, -1])
    p.add_argument("--effort", nargs="+", choices=("low", "medium"), default=["low"])
    p.add_argument("--full", action="store_true")
    p.add_argument("--count", type=int, choices=(8, 16, 32, 64), default=32)
    a = p.parse_args()
    cfg = config()
    tasks = task_set(
        load(Path("/public"), "train", cfg)[: 32 if a.count <= 32 else 64],
        "train",
        4261,
    )[: a.count]
    with httpx.Client(
        base_url=f"http://vllm{a.replica}:8000/v1", timeout=1800, trust_env=False
    ) as client:
        for g in a.generations:
            with adapter(client, g) as (name, step):
                for effort in a.effort:
                    result = measure(client, name, tasks, effort, a.full)
                    print(
                        dumps(
                            {
                                "step": step,
                                "generation": g,
                                "effort": effort,
                                "n": len(tasks),
                                "full": a.full,
                                **result,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
