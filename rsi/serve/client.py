"""Async client over one or more vLLM replicas (OpenAI-compatible chat API).

One `complete` call is one sample: when `config.n_samples > 1` the caller
issues that many calls with different seeds. The client does not run a tool
loop either; it returns the model's `tool_calls` and the caller decides what
to execute (`config.max_tool_calls` is the caller's budget).

Requests go to the replica with the fewest in-flight requests, total
concurrency is bounded by a semaphore, and connection errors / 5xx are retried
with exponential backoff on another replica. 4xx is never retried.
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from rsi.store.schemas import Attempt, InferenceConfig, Role, content_hash

# vLLM rejects numeric reasoning_effort (HTTP 400); it wants one of these names.
# "max" shares 0.99 with "xhigh"; we always send "xhigh".
EFFORT_LEVELS: tuple[tuple[str, float], ...] = (
    ("none", 0.0),
    ("minimal", 0.1),
    ("low", 0.2),
    ("medium", 0.7),
    ("high", 0.9),
    ("xhigh", 0.99),
)


def effort_level(effort: float) -> str:
    """Map `InferenceConfig.reasoning_effort` (0..0.99) to the nearest named level.

    Exact midpoints go to the lower level.
    """
    best = min(
        range(len(EFFORT_LEVELS)),
        key=lambda i: (round(abs(EFFORT_LEVELS[i][1] - effort), 9), i),
    )
    return EFFORT_LEVELS[best][0]


def attempt_id_for(
    *, task_id: str, ckpt: str, role: Role, config: InferenceConfig, level: int, seed: int
) -> str:
    """Deterministic attempt id: the same request identity always gives the same id."""
    return content_hash(
        {
            "task_id": task_id,
            "ckpt": ckpt,
            "role": Role(role).value,
            "config": config.model_dump(mode="json"),
            "level": level,
            "seed": seed,
        }
    )


class ServeError(Exception):
    """Base class for every failure raised by `Client`."""


class RequestRejected(ServeError):
    """The server answered 4xx. The request itself is wrong; it was not retried."""

    def __init__(self, status_code: int, detail: str, url: str):
        super().__init__(f"HTTP {status_code} from {url}: {detail[:500]}")
        self.status_code = status_code
        self.detail = detail
        self.url = url


class ServerUnavailable(ServeError):
    """Connection errors / 5xx persisted through every retry."""

    def __init__(self, n_tries: int, last_error: str):
        super().__init__(f"gave up after {n_tries} tries; last error: {last_error}")
        self.n_tries = n_tries
        self.last_error = last_error


class BadResponse(ServeError):
    """The server answered 2xx but the body is not a usable chat completion."""


@dataclass(frozen=True)
class Completion:
    """An `Attempt` plus the parts of the response the record schema does not hold."""

    attempt: Attempt
    reasoning: str = ""
    finish_reason: str | None = None
    logprobs: dict[str, Any] | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    replica: str = ""
    n_http_tries: int = 1


@dataclass
class _Replica:
    url: str
    in_flight: int = 0
    dispatched: int = 0
    model: str | None = None
    model_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


# Read timeouts are not retried: with an hour-long timeout a retry would just
# repeat the same over-long generation.
_RETRYABLE = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
    httpx.PoolTimeout,
)


class _Retry(Exception):
    pass


class Client:
    def __init__(
        self,
        base_urls: list[str],
        max_concurrency: int = 256,
        timeout_s: float = 3600,
        *,
        max_retries: int = 3,
        backoff_s: float = 0.5,
        backoff_max_s: float = 30.0,
        model: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        """`model` overrides the id discovered from GET /models (first entry).

        `transport` is for tests (httpx.MockTransport).
        """
        if not base_urls:
            raise ValueError("base_urls must not be empty")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self._replicas = [_Replica(url=u.rstrip("/"), model=model) for u in base_urls]
        self._sem = asyncio.Semaphore(max_concurrency)
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.backoff_max_s = backoff_max_s
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=min(timeout_s, 30.0)),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=max_concurrency),
            transport=transport,
        )

    async def __aenter__(self) -> "Client":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    def in_flight(self) -> dict[str, int]:
        return {r.url: r.in_flight for r in self._replicas}

    async def complete(
        self,
        *,
        task_id: str,
        prompt: str,
        config: InferenceConfig,
        seed: int,
        role: Role = Role.student,
        level: int = 0,
        ckpt: str = "",
        messages: list[dict] | None = None,
        tools: list[dict] | None = None,
    ) -> Attempt:
        """One sample. `messages`, when given, replaces the single user turn built from `prompt`."""
        full = await self.complete_full(
            task_id=task_id, prompt=prompt, config=config, seed=seed, role=role,
            level=level, ckpt=ckpt, messages=messages, tools=tools,
        )
        return full.attempt

    async def complete_full(
        self,
        *,
        task_id: str,
        prompt: str,
        config: InferenceConfig,
        seed: int,
        role: Role = Role.student,
        level: int = 0,
        ckpt: str = "",
        messages: list[dict] | None = None,
        tools: list[dict] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Completion:
        """Like `complete`, and also returns reasoning text, finish_reason, logprobs, usage.

        `extra_body` is merged into the request (e.g. `{"logprobs": True, "top_logprobs": 20}`
        or `{"temperature": 0}`); it is not part of the attempt id.
        """
        body: dict[str, Any] = {
            "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
            "max_tokens": config.max_tokens,
            "seed": seed,
            "reasoning_effort": effort_level(config.reasoning_effort),
        }
        if tools:
            body["tools"] = tools
        if extra_body:
            body.update(extra_body)

        async with self._sem:
            data, replica, wall_s, share, tries = await self._post_with_retry(body)

        try:
            choice = data["choices"][0]
            msg = choice["message"]
            text = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tool_calls = tuple(msg.get("tool_calls") or ())
            usage = data.get("usage") or {}
            out_tokens = int(usage.get("completion_tokens") or 0)
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as e:
            raise BadResponse(f"unexpected completion body from {replica.url}: {e!r}") from e

        attempt = Attempt(
            attempt_id=attempt_id_for(
                task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed
            ),
            task_id=task_id,
            ckpt=ckpt,
            role=role,
            config=config,
            level=level,
            text=text,
            tool_calls=tool_calls,
            n_api_calls=1,
            out_tokens=out_tokens,
            wall_s=wall_s,
            # Approximation: the replica's GPU is shared evenly by the requests
            # in flight on it when this one finished.
            gpu_s=wall_s / share,
            seed=seed,
        )
        return Completion(
            attempt=attempt,
            reasoning=reasoning,
            finish_reason=choice.get("finish_reason"),
            logprobs=choice.get("logprobs"),
            usage=usage,
            replica=replica.url,
            n_http_tries=tries,
        )

    # ------------------------------------------------------------------ internals

    def _pick(self, avoid: _Replica | None) -> _Replica:
        """Least in-flight; ties go to the replica that has been used least."""
        pool = [r for r in self._replicas if r is not avoid] or self._replicas
        return min(pool, key=lambda r: (r.in_flight, r.dispatched))

    async def _model_id(self, rep: _Replica) -> str:
        if rep.model is None:
            async with rep.model_lock:
                if rep.model is None:
                    r = await self._http.get(f"{rep.url}/models")
                    self._check_status(r)
                    try:
                        rep.model = r.json()["data"][0]["id"]
                    except (KeyError, IndexError, TypeError, ValueError) as e:
                        raise BadResponse(f"unexpected /models body from {rep.url}: {e!r}") from e
        return rep.model

    @staticmethod
    def _check_status(r: httpx.Response) -> None:
        if r.status_code >= 500:
            raise _Retry(f"HTTP {r.status_code} from {r.request.url}: {r.text[:200]}")
        if r.status_code >= 400:
            raise RequestRejected(r.status_code, r.text, str(r.request.url))

    async def _post_with_retry(
        self, body: dict[str, Any]
    ) -> tuple[dict[str, Any], _Replica, float, int, int]:
        last_error = ""
        avoid: _Replica | None = None
        n_tries = self.max_retries + 1
        for i in range(n_tries):
            if i:
                delay = min(self.backoff_max_s, self.backoff_s * 2 ** (i - 1))
                await asyncio.sleep(delay * random.uniform(0.5, 1.0))
            rep = self._pick(avoid)
            rep.in_flight += 1
            rep.dispatched += 1
            share = 1
            try:
                model = await self._model_id(rep)
                t0 = time.perf_counter()
                r = await self._http.post(f"{rep.url}/chat/completions", json={"model": model, **body})
                wall_s = time.perf_counter() - t0
                self._check_status(r)
            except _RETRYABLE as e:
                last_error = f"{type(e).__name__} from {rep.url}: {e}"
                avoid = rep
                continue
            except _Retry as e:
                last_error = str(e)
                avoid = rep
                continue
            finally:
                share = rep.in_flight
                rep.in_flight -= 1
            try:
                data = r.json()
            except ValueError as e:
                raise BadResponse(f"non-JSON body from {rep.url}: {r.text[:200]!r}") from e
            return data, rep, wall_s, share, i + 1
        raise ServerUnavailable(n_tries, last_error)
