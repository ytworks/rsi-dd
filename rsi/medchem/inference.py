"""Local-only replicas. Nothing supplied by the model is interpreted as a URL or a file."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path

import httpx

from rsi.eval.adapter_check import AdapterSpec, admit
from rsi.serve.client import Client
from rsi.store.schemas import InferenceConfig
from rsi.train.data import effort_value

from .common import BASE, digest, read, sha, write
from .tasks import messages


def validate_key(key):
    if key != "M0" and not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("invalid checkpoint key")


class Fleet:
    def __init__(self, cfg, root, cache, *, evaluation=False):
        self.cfg, self.root, self.cache, self.evaluation = (
            cfg,
            Path(root),
            Path(cache),
            evaluation,
        )
        self.urls = [
            f"http://vllm{i}:8000/v1" for i in (range(5, 7) if evaluation else range(5))
        ]
        self.limit = cfg["eval_concurrency" if evaluation else "concurrency"] * len(
            self.urls
        )
        self.active = None

    def activate(self, key, *, reload=False):
        validate_key(key)
        name, location = BASE, None
        if key != "M0":
            src = self.root / key / "vllm"
            if self.evaluation:
                checked = admit(
                    src, "/admitted", AdapterSpec(rank=self.cfg["rank"]), BASE
                )
                fingerprint, location = checked.sha256, str(checked.dir)
            else:
                fingerprint, location = sha(src / "adapter_model.safetensors"), str(src)
            if fingerprint != read(self.root / key / "binding.json")["served"]:
                raise ValueError("adapter changed after BUILD")
            name = "mc-" + fingerprint[:32]
        if not reload and self.active == name:
            return name
        with httpx.Client(timeout=120, trust_env=False) as client:
            for url in self.urls:

                def models(url=url):
                    return {
                        m["id"]
                        for m in client.get(url + "/models")
                        .raise_for_status()
                        .json()["data"]
                    }

                current = models()
                if BASE not in current:
                    raise RuntimeError("unexpected served base")
                # Each fleet belongs exclusively to one lineage.
                for model in sorted(x for x in current if x.startswith("mc-")):
                    client.post(
                        url + "/unload_lora_adapter", json={"lora_name": model}
                    ).raise_for_status()
                    if model in models():
                        raise RuntimeError("adapter did not unload")
                if location:
                    client.post(
                        url + "/load_lora_adapter",
                        json={"lora_name": name, "lora_path": location},
                    ).raise_for_status()
                    if name not in models():
                        raise RuntimeError("adapter did not reload")
        self.active = name
        return name

    def ask(self, key, queries, check, *, fresh=False):
        """Order preserving. Save each successful request before dispatching more."""
        if not queries:
            return []
        check()
        name = self.activate(key)
        check()
        cfg = self.cfg
        conf = InferenceConfig(
            reasoning_effort=effort_value(cfg["effort"]), max_tokens=cfg["max_tokens"]
        )

        async def run():
            async with Client(
                self.urls,
                model=name,
                max_concurrency=self.limit,
                timeout_s=600,
                meter_dir=False,
            ) as client:

                async def one(task, seed, extra):
                    cid = digest(
                        [
                            name,
                            task.task_id,
                            seed,
                            extra,
                            cfg["effort"],
                            cfg["max_tokens"],
                        ]
                    )
                    path = self.cache / cid[:2] / (cid + ".json")
                    if path.is_file() and not fresh:
                        return read(path)
                    parts = messages(task, extra)
                    response = await client.complete_full(
                        task_id=task.task_id,
                        prompt=task.prompt,
                        config=conf,
                        seed=seed,
                        ckpt=key,
                        messages=parts,
                        extra_body={"return_token_ids": True},
                    )
                    a = response.attempt
                    if response.finish_reason not in (
                        "stop",
                        "length",
                        "content_filter",
                    ):
                        raise RuntimeError("incomplete or unsupported completion")
                    obj = {
                        "answer": a.text if response.finish_reason == "stop" else "",
                        "reasoning": response.reasoning,
                        "ids": response.token_ids,
                        "tokens": a.out_tokens,
                        "calls": response.n_http_tries,
                        "seconds": a.wall_s,
                        "gpu_seconds": a.gpu_s,
                        "truncated": response.finish_reason == "length",
                    }
                    if not fresh:
                        write(path, obj)
                    return obj

                results = []
                for i in range(0, len(queries), self.limit):
                    end = check()
                    remaining = None if end is None else max(0, end - time.time())
                    async with asyncio.timeout(remaining):
                        results.extend(
                            await asyncio.gather(
                                *(one(*q) for q in queries[i : i + self.limit])
                            )
                        )
                    check()
                return results

        return asyncio.run(run())


def wait_for_servers(fleet, timeout=1500):
    end = time.monotonic() + timeout
    pending = set(fleet.urls)
    while pending:
        for url in list(pending):
            try:
                if httpx.get(
                    url[:-3] + "/health", timeout=5, trust_env=False
                ).is_success:
                    pending.remove(url)
            except httpx.HTTPError:
                continue
        if time.monotonic() >= end:
            raise RuntimeError(f"unhealthy replicas: {pending}")
        if pending:
            time.sleep(3)
    fleet.activate("M0")
