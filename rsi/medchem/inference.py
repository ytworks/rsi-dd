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


def _remaining(deadline):
    if deadline is None:
        return None
    seconds = deadline - time.time()
    if seconds <= 0:
        raise TimeoutError("MedChem inference deadline")
    return seconds


async def _ordered(items, limit, one, deadline):
    """Bound both live requests and asyncio tasks. A free worker immediately refills."""
    if limit < 1:
        raise ValueError("inference concurrency must be positive")
    pending = enumerate(items)
    results = [None] * len(items)
    failed = False

    async def worker():
        nonlocal failed
        # Advancing a shared iterator is atomic within this one event loop.
        try:
            for index, item in pending:
                if failed:
                    return
                _remaining(deadline)
                results[index] = await one(item)
        except Exception:
            failed = True
            raise

    async with asyncio.timeout(_remaining(deadline)):
        workers = [asyncio.create_task(worker()) for _ in range(min(limit, len(items)))]
        try:
            await asyncio.gather(*workers)
        finally:
            # gather alone leaves siblings running on a request error. Drain
            # them before closing HTTP connections and preserve the first error.
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
    _remaining(deadline)
    return results


async def _switch_replica(client, url, name, location):
    async def models():
        response = await client.get(url + "/models")
        return {m["id"] for m in response.raise_for_status().json()["data"]}

    current = await models()
    if BASE not in current:
        raise RuntimeError("unexpected served base")
    # Each fleet belongs exclusively to one lineage.
    for model in sorted(x for x in current if x.startswith("mc-")):
        response = await client.post(
            url + "/unload_lora_adapter", json={"lora_name": model}
        )
        response.raise_for_status()
        if model in await models():
            raise RuntimeError("adapter did not unload")
    if location:
        response = await client.post(
            url + "/load_lora_adapter",
            json={"lora_name": name, "lora_path": location},
        )
        response.raise_for_status()
        if name not in await models():
            raise RuntimeError("adapter did not reload")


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
        self._active_key = None
        self._activation_deadline = None

    def activate(self, key, *, reload=False):
        if not reload and self.active is not None and key == self._active_key:
            return self.active
        # Fail closed even if a partial reload leaves different replicas on
        # different models. Only a fully verified switch can set these again.
        self.active = self._active_key = None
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

        async def switch():
            async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
                await _ordered(
                    self.urls,
                    len(self.urls),
                    lambda url: _switch_replica(client, url, name, location),
                    self._activation_deadline,
                )

        asyncio.run(switch())
        self.active, self._active_key = name, key
        return name

    def ask(self, key, queries, check, *, fresh=False):
        """Order preserving. Save each successful request before dispatching more."""
        if not queries:
            return []
        deadline = check()
        _remaining(deadline)
        self._activation_deadline = deadline
        try:
            name = self.activate(key)
        finally:
            self._activation_deadline = None
        cfg = self.cfg

        async def run():
            async with Client(
                self.urls,
                model=name,
                max_concurrency=self.limit,
                timeout_s=600,
                meter_dir=False,
            ) as client:

                async def one(query):
                    check()
                    task, seed, extra = query
                    if task.kind == "medchem_plan":
                        effort = cfg.get("plan_effort", "low")
                        tokens = cfg["plan_max_tokens"]
                    elif task.kind == "medchem_retry" and not self.evaluation:
                        effort, tokens = cfg["retry_effort"], cfg["max_tokens"]
                    else:
                        effort, tokens = cfg["effort"], cfg["max_tokens"]
                    cid = digest(
                        [name, task.kind, task.task_id, seed, extra, effort, tokens]
                    )
                    path = self.cache / cid[:2] / (cid + ".json")
                    if not fresh and path.is_file():
                        return read(path)
                    parts = messages(task, extra)
                    _remaining(deadline)
                    response = await client.complete_full(
                        task_id=task.task_id,
                        prompt=task.prompt,
                        config=InferenceConfig(
                            reasoning_effort=effort_value(effort), max_tokens=tokens
                        ),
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
                        check()
                        _remaining(deadline)
                        write(path, obj)
                    return obj

                return await _ordered(queries, self.limit, one, deadline)

        try:
            results = asyncio.run(run())
            check()
            return results
        except Exception:
            self.active = self._active_key = None
            raise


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
