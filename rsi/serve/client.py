"""Async client over one or more vLLM replicas (OpenAI-compatible chat API).

One `complete` call is one sample: when `config.n_samples > 1` the caller
issues that many calls with different seeds. The client does not run a tool
loop either; it returns the model's `tool_calls` and the caller decides what
to execute (`config.max_tool_calls` is the caller's budget).

Requests go to the replica with the fewest in-flight requests, total
concurrency is bounded by a semaphore, and connection errors / 5xx are retried
with exponential backoff on another replica. 4xx is never retried.

GPU time: every HTTP try is metered on its replica's clock (`rsi.serve.meter`: the replica's busy
time shared out among the requests in flight on it, across clients and processes). An attempt's
`gpu_s` is the cost of all its tries, failed ones included (`Completion.gpu_s_failed` is their
part); `Completion.wait_s` is the time it waited for a free slot of this client. A request that
fails for good raises a `ServeError` whose `gpu_s` is what its tries cost. `Client.usage()` sums it all.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from rsi.serve import meter as _meter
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
    """Base class for every failure raised by `Client`. `gpu_s`: what the request's tries cost on
    the replicas (`rsi.serve.meter`), set by the client when it raises."""

    gpu_s: float = 0.0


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


DEFAULT_PORTS = {"http": 80, "https": 443}


def normalize_url(url: str) -> str:
    """A replica's base URL as `Client` keeps it: surrounding blanks and trailing slashes removed.
    Every request goes to `<base>/<endpoint>`, so `http://h:8000/v1` and `http://h:8000/v1/` are one
    replica for the client; `endpoint` says where such a base URL leads."""
    return url.strip().rstrip("/")


def endpoint(url: str) -> tuple[str, str, int, str]:
    """(scheme, host, port, path) that the client's requests to the base URL `url` reach: the
    normalised base as httpx parses it (scheme and host in lower case, dot segments resolved), the
    scheme's default port filled in. Equal tuples are the same endpoint for the client. The converse
    does not hold: another name or address of the same server (`localhost` / `127.0.0.1`) gives
    another tuple - `rsi.serve.identity` asks the server who it is."""
    u = httpx.URL(normalize_url(url))
    if u.scheme not in DEFAULT_PORTS or not u.host:
        raise ValueError(f"not an http(s) replica URL: {url!r}")
    return u.scheme, u.host.lower(), u.port or DEFAULT_PORTS[u.scheme], u.path.rstrip("/")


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
    gpu_s_failed: float = 0.0  # the part of attempt.gpu_s that failed tries cost
    token_ids: list[int] | None = None
    wait_s: float = 0.0  # waiting for a free slot of the client (its max_concurrency)


@dataclass
class _Replica:
    url: str
    in_flight: int = 0
    dispatched: int = 0
    model: str | None = None
    model_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    meter: Any = None  # rsi.serve.meter.ReplicaMeter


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
        meter_dir: str | os.PathLike[str] | None | bool = None,
    ):
        """`model` overrides the id discovered from GET /models (first entry).

        `transport` is for tests (httpx.MockTransport). `meter_dir`: where the replicas' clocks
        are shared between processes (`rsi.serve.meter`); None: the default
        ($RSI_REPLICA_METER_DIR, else <$RSI_DATA_ROOT>/meter/replicas), False: per process.
        """
        if not base_urls:
            raise ValueError("base_urls must not be empty")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self._replicas = [_Replica(url=normalize_url(u), model=model) for u in base_urls]
        mdir = None if meter_dir is False else (_meter.default_dir() if meter_dir in (None, True) else Path(meter_dir))
        client_id = os.urandom(6).hex()
        for r in self._replicas:
            try:
                scheme, host, port, _ = endpoint(r.url)
                key = _meter.replica_key(scheme, host, port)
            except ValueError:
                key = _meter.replica_key("url", r.url, 0)
            r.meter = _meter.ReplicaMeter(key, mdir, client=client_id)
        self.timeout_s = timeout_s
        self._usage = {"gpu_s": 0.0, "gpu_s_failed": 0.0, "wait_s": 0.0, "n_requests": 0, "n_ok": 0,
                       "n_failed": 0, "n_tries": 0}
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

    def usage(self) -> dict[str, Any]:
        """What this client's requests cost so far: GPU seconds of every try (`gpu_s`, of which
        failed tries `gpu_s_failed`), time waited for a free slot, requests that succeeded or failed,
        HTTP tries, and where the replicas' clocks are kept (`meter`: shared / process)."""
        return {**self._usage, "meter": sorted({r.meter.source for r in self._replicas})}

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

        t_wait = time.perf_counter()
        self._usage["n_requests"] += 1
        try:
            async with self._sem:
                wait_s = time.perf_counter() - t_wait
                self._usage["wait_s"] += wait_s
                data, replica, wall_s, gpu_s, failed_s, tries = await self._post_with_retry(body)
            try:
                choice = data["choices"][0]
                msg = choice["message"]
                text = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                tool_calls = tuple(msg.get("tool_calls") or ())
                usage = data.get("usage") or {}
                out_tokens = int(usage.get("completion_tokens") or 0)
            except (KeyError, IndexError, TypeError, AttributeError, ValueError) as e:
                err = BadResponse(f"unexpected completion body from {replica.url}: {e!r}")
                err.gpu_s = gpu_s
                raise err from e
        except ServeError:
            self._usage["n_failed"] += 1
            raise
        self._usage["n_ok"] += 1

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
            # the replica's busy time shared out among its requests (rsi.serve.meter), every try
            gpu_s=gpu_s,
            seed=seed,
        )
        return Completion(
            attempt=attempt,
            reasoning=reasoning,
            token_ids=choice.get("token_ids"),
            finish_reason=choice.get("finish_reason"),
            logprobs=choice.get("logprobs"),
            usage=usage,
            replica=replica.url,
            n_http_tries=tries,
            gpu_s_failed=failed_s,
            wait_s=wait_s,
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
    ) -> tuple[dict[str, Any], _Replica, float, float, float, int]:
        """(body, replica, wall seconds of the try that answered, GPU seconds of all tries, of which
        failed tries, number of tries). A failure for good raises with `gpu_s` set."""
        last_error = ""
        avoid: _Replica | None = None
        n_tries = self.max_retries + 1
        gpu_s = failed_s = 0.0
        for i in range(n_tries):
            if i:
                delay = min(self.backoff_max_s, self.backoff_s * 2 ** (i - 1))
                await asyncio.sleep(delay * random.uniform(0.5, 1.0))
            rep = self._pick(avoid)
            rep.in_flight += 1
            rep.dispatched += 1
            ticket, status, pending = None, "failed", None
            try:
                model = await self._model_id(rep)
                self._usage["n_tries"] += 1
                ticket = rep.meter.start(self.timeout_s)
                r = await self._http.post(f"{rep.url}/chat/completions", json={"model": model, **body})
                self._check_status(r)
                status = "ok"
            except _RETRYABLE as e:
                last_error = f"{type(e).__name__} from {rep.url}: {e}"
                status = "retry"
                avoid = rep
                continue
            except _Retry as e:
                last_error = str(e)
                status = "retry"
                avoid = rep
                continue
            except RequestRejected as e:
                status = "rejected"
                raise self._failed(e, gpu_s, failed_s, rep, ticket, status) from None
            except BaseException as e:  # a timeout, a cancellation: the try still occupied the replica
                status, pending = "cancelled", e
                raise
            finally:
                rep.in_flight -= 1
                if ticket is not None and status != "rejected":
                    cost = rep.meter.end(ticket, status)
                    gpu_s += cost
                    self._usage["gpu_s"] += cost
                    if status != "ok":
                        failed_s += cost
                        self._usage["gpu_s_failed"] += cost
                if isinstance(pending, Exception):
                    with contextlib.suppress(AttributeError):
                        pending.gpu_s = gpu_s  # read by rsi.pipeline.runtime.RecordingClient
            try:
                data = r.json()
            except ValueError as e:
                err = BadResponse(f"non-JSON body from {rep.url}: {r.text[:200]!r}")
                err.gpu_s = gpu_s
                raise err from e
            return data, rep, ticket.wall_s, gpu_s, failed_s, i + 1  # wall: the try's interval on the replica
        err = ServerUnavailable(n_tries, last_error)
        err.gpu_s = gpu_s
        raise err

    def _failed(self, e: ServeError, gpu_s: float, failed_s: float, rep: _Replica, ticket: Any,
                status: str) -> ServeError:
        """`e` with what the request's tries cost, the last one (`ticket`) taken off its replica."""
        if ticket is not None:
            cost = rep.meter.end(ticket, status)
            self._usage["gpu_s"] += cost
            self._usage["gpu_s_failed"] += cost
            gpu_s += cost
        e.gpu_s = gpu_s
        return e
