"""Local-only replicas. Nothing supplied by the model is interpreted as a URL or a file."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from pathlib import Path

import httpx

from rsi.eval.adapter_check import AdapterSpec, admit
from rsi.serve.client import Client
from rsi.store.schemas import InferenceConfig

from . import native_io
from .common import BASE, VERSION, digest, read, sha, write
from .tasks import messages


class ContextWindowInference(InferenceConfig):
    """MedChem lets vLLM allocate the remaining context after image expansion.

    The generic text benchmarks still require an explicit output-token limit.
    """

    max_tokens: None = None


def validate_key(key):
    if key != "M0" and not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("invalid checkpoint key")


def validate_unassisted(task, extra="", *, training=False):
    """Accept the original question and drawings, never a repair or a hint."""
    if extra != "":
        raise ValueError("MedChem inference cannot append prompt text")
    kinds = ("medchem", "medchem_plan") if training else ("medchem",)
    if task.kind not in kinds or "evidence_format" in task.verifier_spec:
        raise ValueError("expected an unassisted MedChem question")
    # Solvers receive only questions minted by MedChemFamily.make.
    # Planner instructions and independently supervised auxiliary exercises
    # have separate domains. The latter are never sent to an online solver.
    if task.kind == "medchem" and task.task_id != digest(
        [VERSION, task.group_id, task.prompt, task.image_refs, task.seed]
    ):
        raise ValueError("MedChem question changed")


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
        self._allocation_check = None
        self._calibrating = False

    @contextlib.contextmanager
    def calibration_load(self):
        """Match evaluation concurrency on rollout GPUs, never the private network."""
        if self.evaluation or self._calibrating:
            raise RuntimeError("expected an idle rollout fleet")
        self._calibrating = True
        try:
            yield
        finally:
            self._calibrating = False

    def _run_rpc(self, start):
        """A comparison borrows its replica until the allocation is revoked."""
        if self._allocation_check is None:
            return asyncio.run(start())
        return asyncio.run(_interruptible(start, self._allocation_check))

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

        self._run_rpc(switch)
        self.active, self._active_key = name, key
        return name

    def ask(self, key, queries, check, *, fresh=False, on_reply=None, follow_up=None):
        """Publish completed replies immediately, retaining input order on return.

        A rollout worker can schedule another training question in the same
        slot. Each question is validated independently before dispatch.
        """
        training = not (self.evaluation or self._calibrating)
        if follow_up is not None and not training:
            raise ValueError("evaluation cannot request follow-up turns")
        indexed = list(enumerate(queries))
        if not indexed:
            return []
        for _, (task, _seed, extra) in indexed:
            validate_unassisted(task, extra, training=training)
        deadline = check()
        _remaining(deadline)
        self._activation_deadline = deadline
        try:
            name = self.activate(key)
        finally:
            self._activation_deadline = None
        cfg = self.cfg
        # Adapter activation above still covers all five rollout replicas.
        urls, limit = self.urls, self.limit
        if self._calibrating:
            urls = urls[:2]
            limit = len(urls) * cfg["eval_concurrency"]

        async def run():
            async with Client(
                urls,
                model=name,
                max_concurrency=limit,
                timeout_s=1800,
                meter_dir=False,
            ) as client:

                async def one(query):
                    check()
                    task, seed, _ = query
                    policy = native_io.policy(cfg, task.kind)
                    q = native_io.question(task, native_io.policy_hash(cfg, task.kind))
                    cid = digest([native_io.PROTOCOL, name, key, q.question_id, seed])
                    path = self.cache / cid[:2] / (cid + ".json")
                    if not fresh and path.is_file():
                        return native_io.verify(q, key, seed, read(path))
                    parts = messages(task)
                    _remaining(deadline)
                    response = await client.complete_full(
                        task_id=task.task_id,
                        prompt=q.prompt,
                        config=policy,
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
                        "tool_calls",
                    ):
                        raise RuntimeError("incomplete or unsupported completion")
                    # A malformed final remains malformed. No text from a tool,
                    # unfinished generation or reasoning block can earn credit.
                    obj = {
                        "answer": a.text,
                        "finish_reason": response.finish_reason,
                        "tool_calls": list(a.tool_calls),
                        "reasoning": response.reasoning,
                        "ids": response.token_ids,
                        "tokens": a.out_tokens,
                        "reasoning_tokens": (
                            response.usage.get("completion_tokens_details") or {}
                        ).get("reasoning_tokens"),
                        "calls": response.n_http_tries,
                        "seconds": a.wall_s,
                        "gpu_seconds": a.gpu_s,
                        "truncated": response.finish_reason == "length",
                    }
                    obj.update(native_io.bind(q, key, seed, obj))
                    if not fresh:
                        check()
                        _remaining(deadline)
                        write(path, obj)
                    return obj

                async def chain(item):
                    index, query = item
                    while True:
                        reply = await one(query)
                        if on_reply is not None:
                            on_reply(index, query, reply)
                        if follow_up is None:
                            return reply
                        query = follow_up(index, query, reply)
                        if query is None:
                            return reply
                        validate_unassisted(query[0], query[2], training=training)
                        _remaining(deadline)

                return await _ordered(indexed, limit, chain, deadline)

        try:
            results = self._run_rpc(run)
            check()
            return results
        except Exception:
            self.active = self._active_key = None
            raise


async def _interruptible(start, check):
    """Cancel and drain outstanding requests when the allocation ends."""
    check()
    task = asyncio.create_task(start())
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.5)
            check()
        return task.result()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _wait_healthy(urls, end):
    pending = set(urls)
    async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
        try:
            async with asyncio.timeout(max(0, end - time.monotonic())):
                while pending:
                    for url in list(pending):
                        try:
                            if (await client.get(url[:-3] + "/health")).is_success:
                                pending.remove(url)
                        except httpx.HTTPError:
                            continue
                    if pending:
                        await asyncio.sleep(3)
        except TimeoutError as exc:
            raise RuntimeError(f"unhealthy replicas: {pending}") from exc


def wait_for_servers(fleet, timeout=1500, *, check=None):
    """Bind the comparison's allocation to its dedicated fleet for its lifetime."""
    end = time.monotonic() + timeout
    if check is not None:
        # All phases, including replay, role trials and later switches use
        # this fleet. A deadline alone cannot observe an early stop or yield.
        fleet._allocation_check = check
        fleet._run_rpc(lambda: _wait_healthy(fleet.urls, end))
        fleet.activate("M0")
        check()
        return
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
