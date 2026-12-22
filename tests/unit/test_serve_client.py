"""Client tests against an in-process fake OpenAI-compatible server (httpx.MockTransport)."""
import asyncio
import json
from collections import Counter

import httpx
import pytest

from rsi.serve.client import (
    BadResponse,
    Client,
    RequestRejected,
    ServerUnavailable,
    attempt_id_for,
    effort_level,
)
from rsi.store.schemas import Attempt, InferenceConfig, Role

URLS = [f"http://replica{i}:8000/v1" for i in range(4)]
CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=64)


class FakeServer:
    """Counts chat calls per host; `behave(host, n, body)` may return a Response or raise."""

    def __init__(self, behave=None, delay_s=0.0):
        self.behave = behave
        self.delay_s = delay_s
        self.chat_calls = Counter()
        self.model_calls = Counter()
        self.bodies = []
        self.active = 0
        self.peak = 0
        self.active_by_host = Counter()
        self.peak_by_host = Counter()

    def ok(self, content="answer", **message):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content, **message}, "finish_reason": "stop",
                         "logprobs": None}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7},
        })

    async def handler(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.url.path.endswith("/models"):
            self.model_calls[host] += 1
            return httpx.Response(200, json={"data": [{"id": f"model-on-{host}"}]})
        assert request.url.path.endswith("/chat/completions")
        self.chat_calls[host] += 1
        body = json.loads(request.content)
        self.bodies.append(body)
        self.active += 1
        self.active_by_host[host] += 1
        self.peak = max(self.peak, self.active)
        self.peak_by_host[host] = max(self.peak_by_host[host], self.active_by_host[host])
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            if self.behave is not None:
                out = self.behave(host, self.chat_calls[host], body)
                if out is not None:
                    return out
            return self.ok()
        finally:
            self.active -= 1
            self.active_by_host[host] -= 1

    def client(self, urls=URLS, **kw) -> Client:
        kw.setdefault("backoff_s", 0.0)
        return Client(urls, transport=httpx.MockTransport(self.handler), **kw)


def call(client: Client, seed=0, **kw):
    kw.setdefault("task_id", "t1")
    kw.setdefault("prompt", "2+2?")
    kw.setdefault("config", CFG)
    return client.complete(seed=seed, **kw)


# ------------------------------------------------------------------ effort mapping

@pytest.mark.parametrize("value,name", [
    (0.0, "none"), (0.04, "none"), (0.06, "minimal"), (0.1, "minimal"), (0.15, "minimal"),
    (0.16, "low"), (0.2, "low"), (0.44, "low"), (0.45, "low"), (0.46, "medium"),
    (0.7, "medium"), (0.8, "medium"), (0.81, "high"), (0.9, "high"), (0.94, "high"),
    (0.95, "xhigh"), (0.99, "xhigh"),
])
def test_effort_level(value, name):
    assert effort_level(value) == name


async def test_request_body_uses_named_effort_and_config():
    srv = FakeServer()
    async with srv.client(URLS[:1]) as c:
        await call(c, seed=42, config=InferenceConfig(reasoning_effort=0.99, max_tokens=123))
    body = srv.bodies[0]
    assert body["reasoning_effort"] == "xhigh"
    assert body["max_tokens"] == 123
    assert body["seed"] == 42
    assert body["model"] == "model-on-replica0"
    assert body["messages"] == [{"role": "user", "content": "2+2?"}]
    assert "tools" not in body


async def test_messages_tools_and_extra_body_are_forwarded():
    srv = FakeServer()
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    tools = [{"type": "function", "function": {"name": "add", "parameters": {}}}]
    async with srv.client(URLS[:1]) as c:
        await c.complete_full(task_id="t", prompt="ignored", config=CFG, seed=0, messages=msgs,
                              tools=tools, extra_body={"logprobs": True, "top_logprobs": 20})
    body = srv.bodies[0]
    assert body["messages"] == msgs
    assert body["tools"] == tools
    assert body["logprobs"] is True and body["top_logprobs"] == 20


# ------------------------------------------------------------------ response parsing

async def test_attempt_fields_and_reasoning():
    tc = [{"id": "c1", "type": "function", "function": {"name": "add", "arguments": "{}"}}]
    srv = FakeServer(lambda h, n, b: srv.ok("final", reasoning_content="thinking", tool_calls=tc))
    async with srv.client(URLS[:1]) as c:
        full = await c.complete_full(task_id="t1", prompt="p", config=CFG, seed=3,
                                     role=Role.teacher, level=2, ckpt="ck")
    a = full.attempt
    assert isinstance(a, Attempt)
    assert (a.text, a.out_tokens, a.n_api_calls, a.seed) == ("final", 7, 1, 3)
    assert (a.task_id, a.ckpt, a.role, a.level, a.config) == ("t1", "ck", Role.teacher, 2, CFG)
    assert a.tool_calls == tuple(tc)
    assert a.wall_s >= 0 and a.gpu_s == pytest.approx(a.wall_s)  # alone on the replica
    assert full.reasoning == "thinking"
    assert full.finish_reason == "stop"
    assert full.usage["completion_tokens"] == 7
    assert full.replica == URLS[0]


async def test_reasoning_field_alias_and_null_content():
    srv = FakeServer(lambda h, n, b: srv.ok(None, reasoning="alt"))
    async with srv.client(URLS[:1]) as c:
        full = await c.complete_full(task_id="t", prompt="p", config=CFG, seed=0)
    assert full.attempt.text == ""
    assert full.reasoning == "alt"


async def test_bad_body_raises_bad_response():
    srv = FakeServer(lambda h, n, b: httpx.Response(200, json={"choices": []}))
    async with srv.client(URLS[:1]) as c:
        with pytest.raises(BadResponse):
            await call(c)
    assert sum(srv.chat_calls.values()) == 1


# ------------------------------------------------------------------ attempt ids

async def test_attempt_id_is_deterministic():
    srv = FakeServer()
    async with srv.client() as c:
        a = await call(c, seed=1, ckpt="ck")
        b = await call(c, seed=1, ckpt="ck")
        base = dict(task_id="t1", ckpt="ck", role=Role.student, config=CFG, level=0, seed=1)
        assert a.attempt_id == b.attempt_id == attempt_id_for(**base)
        others = [
            await call(c, seed=2, ckpt="ck"),
            await call(c, seed=1, ckpt="other"),
            await call(c, seed=1, ckpt="ck", task_id="t2"),
            await call(c, seed=1, ckpt="ck", role=Role.teacher),
            await call(c, seed=1, ckpt="ck", level=1),
            await call(c, seed=1, ckpt="ck", config=InferenceConfig(reasoning_effort=0.2, max_tokens=64)),
        ]
    ids = {a.attempt_id, *(o.attempt_id for o in others)}
    assert len(ids) == 7


# ------------------------------------------------------------------ balancing / concurrency

async def test_concurrent_requests_spread_evenly():
    srv = FakeServer(delay_s=0.02)
    async with srv.client() as c:
        await asyncio.gather(*[call(c, seed=i) for i in range(40)])
    assert dict(srv.chat_calls) == {f"replica{i}": 10 for i in range(4)}
    assert all(p == 10 for p in srv.peak_by_host.values())
    assert all(n == 1 for n in srv.model_calls.values())  # model id fetched once per replica
    assert all(v == 0 for v in c.in_flight().values())


async def test_sequential_requests_rotate():
    srv = FakeServer()
    async with srv.client() as c:
        for i in range(8):
            await call(c, seed=i)
    assert dict(srv.chat_calls) == {f"replica{i}": 2 for i in range(4)}


async def test_least_in_flight_avoids_busy_replica():
    release = asyncio.Event()
    srv = FakeServer()
    orig = srv.handler

    async def handler(request):
        if request.url.host == "replica0" and request.url.path.endswith("/chat/completions"):
            await release.wait()
        return await orig(request)

    c = Client(URLS[:2], transport=httpx.MockTransport(handler))
    stuck = asyncio.create_task(call(c, seed=0))
    await asyncio.sleep(0.01)
    assert c.in_flight()[URLS[0]] == 1
    for i in range(1, 6):
        await call(c, seed=i)
    assert srv.chat_calls["replica1"] == 5
    release.set()
    await stuck
    await c.aclose()


async def test_concurrency_bound():
    srv = FakeServer(delay_s=0.01)
    async with srv.client(max_concurrency=5) as c:
        await asyncio.gather(*[call(c, seed=i) for i in range(40)])
    assert srv.peak == 5
    assert sum(srv.chat_calls.values()) == 40


async def test_gpu_s_shares_the_replicas_busy_time():
    # four requests together on one replica: each pays about a quarter of its interval, and the
    # costs add up to the time the replica was busy (rsi.serve.meter; tests/unit/test_serve_meter.py)
    srv = FakeServer(delay_s=0.05)
    async with srv.client(URLS[:1]) as c:
        atts = await asyncio.gather(*[call(c, seed=i) for i in range(4)])
        busy = c._replicas[0].meter.snapshot()["busy_s"]
    assert all(a.gpu_s <= a.wall_s for a in atts)
    assert min(a.gpu_s / a.wall_s for a in atts) == pytest.approx(0.25, abs=0.05)
    assert sum(a.gpu_s for a in atts) == pytest.approx(busy, rel=1e-9)
    assert c.usage()["gpu_s"] == pytest.approx(busy, rel=1e-9) and c.usage()["n_ok"] == 4


# ------------------------------------------------------------------ retry rules

async def test_5xx_is_retried_then_succeeds():
    srv = FakeServer(lambda h, n, b: httpx.Response(503, text="loading") if n <= 2 else None)
    async with srv.client(URLS[:1]) as c:
        full = await c.complete_full(task_id="t", prompt="p", config=CFG, seed=0)
    assert srv.chat_calls["replica0"] == 3
    assert full.n_http_tries == 3
    assert full.attempt.n_api_calls == 1


async def test_connection_error_fails_over_to_another_replica():
    def behave(host, n, body):
        if host == "replica0":
            raise httpx.ConnectError("refused")

    srv = FakeServer(behave)
    async with srv.client(URLS[:2]) as c:
        full = await c.complete_full(task_id="t", prompt="p", config=CFG, seed=0)
    assert full.replica == URLS[1]
    assert srv.chat_calls == {"replica0": 1, "replica1": 1}


async def test_gives_up_after_max_retries():
    srv = FakeServer(lambda h, n, b: httpx.Response(500, text="boom"))
    async with srv.client(max_retries=3) as c:
        with pytest.raises(ServerUnavailable) as ei:
            await call(c)
        assert all(v == 0 for v in c.in_flight().values())
    assert sum(srv.chat_calls.values()) == 4
    assert ei.value.n_tries == 4
    assert "500" in ei.value.last_error


@pytest.mark.parametrize("status", [400, 404, 422, 429])
async def test_4xx_is_never_retried(status):
    srv = FakeServer(lambda h, n, b: httpx.Response(status, text="reasoning_effort must be a string"))
    async with srv.client() as c:
        with pytest.raises(RequestRejected) as ei:
            await call(c)
        assert all(v == 0 for v in c.in_flight().values())
    assert sum(srv.chat_calls.values()) == 1
    assert ei.value.status_code == status
    assert "reasoning_effort" in ei.value.detail


async def test_read_timeout_is_not_retried():
    def behave(host, n, body):
        raise httpx.ReadTimeout("slow")

    srv = FakeServer(behave)
    async with srv.client() as c:
        with pytest.raises(httpx.ReadTimeout):
            await call(c)
    assert sum(srv.chat_calls.values()) == 1


def test_empty_base_urls_rejected():
    with pytest.raises(ValueError):
        Client([])
