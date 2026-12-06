"""GPU time of a vLLM replica, apportioned to the requests it served (review 4810811476).

The GPU of a replica is busy while at least one request is in flight on it. Its busy time is the
union of the requests' intervals, and it is shared out by processor sharing: while n requests
are in flight on the replica, each of them accrues 1/n of every second. With the replica's
virtual clock V(t) = integral of 1/n(s) ds over its busy time, a request that ran from t0 to t1
costs V(t1) - V(t0) GPU seconds. The costs of all requests add up to the busy time exactly
(single request, partial overlap, simultaneous ends, several clients), which the former
estimate `wall / requests in flight at completion` did not: eight requests ending together
were charged about 2.7 times the busy interval.

n(t) has to count every request on the physical replica, from any client in any process. With a
meter directory (`$RSI_REPLICA_METER_DIR`, else `$RSI_DATA_ROOT/meter/replicas`; the dev and
training containers see the same data root) the clock of each replica is one small state file,
`<dir>/<replica>/state.json`, updated under an exclusive `flock` when a request starts and when
it ends; every finished request (each HTTP try, failed ones included) is appended to
`<dir>/<replica>/intervals-YYYYMMDD.jsonl` (UTC day of its end): start, end, GPU seconds, wall
seconds, status, client, process and `$RSI_METER_TAG`. The state also keeps the replica's total
busy time (`busy_s`), so that the sum of the logged costs, plus the shares of requests still in
flight, plus `orphan_s` (requests of a process that died: their share up to the moment they were
found stale - their deadline passed, or their process in the same PID namespace is gone) equals
`busy_s`. Where the directory cannot be written (the eval box sees the data root read-only) the
clock is kept per process, shared by every client of the process; the meter says so (`source`).

A replica is named by its endpoint (scheme, host, port); `localhost`, `127.x.x.x`, `::1` and
`0.0.0.0` are one host (the containers run with the host's network), the URL path does not matter.

Why not the server: vLLM 0.35 (the image of docker/compose.yaml; its /metrics checked on a running
replica) has no counter of engine busy time. It exports per-request histograms -
`vllm:request_queue_time_seconds`, `vllm:request_inference_time_seconds`, prefill / decode time,
`vllm:e2e_request_latency_seconds` - whose sums add up overlapping requests, and gauges
(`vllm:num_requests_running` / `_waiting`) that are only samples; neither gives the union of busy
intervals or says which client a request was. They remain useful to split a request's time into
queue wait and execution on the server; the client measures its own wait for a free slot.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

METER_DIR_ENV = "RSI_REPLICA_METER_DIR"
TAG_ENV = "RSI_METER_TAG"
STALE_GRACE_S = 60.0  # after a request's deadline (its timeout) it is taken as gone
_LOOPBACK = {"localhost", "::1", "0.0.0.0", "ip6-localhost"}


def replica_key(scheme: str, host: str, port: int) -> str:
    """The name of a replica's clock: one per server endpoint, loopback names folded together."""
    h = host.lower().strip("[]")
    if h in _LOOPBACK or h.startswith("127."):
        h = "loopback"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", f"{scheme}_{h}_{port}")


def default_dir(env: dict[str, str] | None = None) -> Path | None:
    env = os.environ if env is None else env
    if env.get(METER_DIR_ENV):
        return Path(env[METER_DIR_ENV])
    if env.get("RSI_DATA_ROOT"):
        return Path(env["RSI_DATA_ROOT"]) / "meter" / "replicas"
    return None


def _host_id() -> str:
    """This process's host and PID namespace: a pid is only meaningful within the same one."""
    try:
        ns = os.readlink("/proc/self/ns/pid")
    except OSError:
        ns = ""
    return f"{socket.gethostname()}|{ns}"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Ticket:
    """A request in flight on a replica."""

    key: str
    token: str
    t0: float
    v0: float
    local: bool
    t1: float | None = None  # set by `end`

    @property
    def wall_s(self) -> float:
        return max(0.0, (self.t1 if self.t1 is not None else time.time()) - self.t0)


def _empty() -> dict[str, Any]:
    return {"t": None, "v": 0.0, "busy_s": 0.0, "charged_s": 0.0, "orphan_s": 0.0, "inflight": {}}


def _advance(st: dict[str, Any], now: float) -> None:
    """Move the replica's clocks to `now`: busy time and virtual time over the last interval."""
    if st["t"] is not None:
        dt = max(0.0, now - st["t"])
        n = len(st["inflight"])
        if n:
            st["v"] += dt / n
            st["busy_s"] += dt
    st["t"] = now if st["t"] is None else max(st["t"], now)


_LOCAL: dict[str, dict[str, Any]] = {}  # replica key -> state, for clocks kept per process
_LOCAL_LOCK = threading.Lock()


class ReplicaMeter:
    """The clock of one replica (module docstring). `start` before a request is sent, `end` when it
    is over (answered, failed, cancelled); `end` returns the request's GPU seconds."""

    def __init__(self, key: str, directory: Path | None = None, *, client: str | None = None):
        self.key = key
        self.client = client or uuid.uuid4().hex[:12]
        self.host = _host_id()
        self.dir: Path | None = None
        if directory is not None:
            d = Path(directory) / key
            try:
                d.mkdir(parents=True, exist_ok=True)
                with open(d / ".lock", "a"):
                    pass
                self.dir = d
            except OSError:
                self.dir = None

    @property
    def source(self) -> str:
        return "shared" if self.dir is not None else "process"

    # ------------------------------------------------------------ state access

    @contextlib.contextmanager
    def _state(self, local: bool = False):
        if local or self.dir is None:
            with _LOCAL_LOCK:
                yield _LOCAL.setdefault(self.key, _empty())
            return
        fd = os.open(self.dir / ".lock", os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            path = self.dir / "state.json"
            try:
                st = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                st = _empty()
            yield st
            tmp = self.dir / f".state.{os.getpid()}.{threading.get_ident()}.tmp"
            tmp.write_text(json.dumps(st), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _log(self, lines: list[dict]) -> None:
        if self.dir is None or not lines:
            return
        by_day: dict[str, list[str]] = {}
        for ln in lines:
            day = datetime.fromtimestamp(ln["t1"], tz=timezone.utc).strftime("%Y%m%d")
            by_day.setdefault(day, []).append(json.dumps(ln))
        for day, rows in by_day.items():
            with open(self.dir / f"intervals-{day}.jsonl", "a", encoding="utf-8") as f:
                f.write("\n".join(rows) + "\n")

    def _purge(self, st: dict[str, Any], now: float) -> list[dict]:
        """Requests of processes that are gone: their share so far becomes `orphan_s`."""
        out = []
        for token, e in list(st["inflight"].items()):
            stale = now > e["deadline"]
            if not stale and e.get("host") == self.host and e.get("pid") != os.getpid():
                stale = not _alive(int(e["pid"]))
            if stale:
                share = max(0.0, st["v"] - e["v0"])
                st["orphan_s"] += share
                del st["inflight"][token]
                out.append({"t0": e["t0"], "t1": now, "gpu_s": share, "wall_s": max(0.0, now - e["t0"]),
                            "status": "orphan", "client": e.get("client"), "pid": e.get("pid"), "tag": e.get("tag")})
        return out

    # ------------------------------------------------------------ requests

    def start(self, timeout_s: float = 3600.0) -> Ticket:
        token = uuid.uuid4().hex
        try:
            return self._start(token, timeout_s, self.dir is None)
        except OSError:  # the shared clock cannot be written now: this request is metered in-process
            return self._start(token, timeout_s, True)

    def _start(self, token: str, timeout_s: float, local: bool) -> Ticket:
        with self._state(local) as st:
            now = time.time()
            _advance(st, now)
            orphans = self._purge(st, now)
            st["inflight"][token] = {"t0": now, "v0": st["v"], "deadline": now + timeout_s + STALE_GRACE_S,
                                     "host": self.host, "pid": os.getpid(), "client": self.client,
                                     "tag": os.environ.get(TAG_ENV)}
            ticket = Ticket(self.key, token, now, st["v"], local)
        if not local:
            self._log(orphans)
        return ticket

    def end(self, ticket: Ticket, status: str = "ok") -> float:
        """Take the request off the replica; its GPU seconds (its share of the busy time)."""
        try:
            return self._end(ticket, status)
        except OSError:  # the shared clock went away: the request's wall time, an upper bound
            ticket.t1 = time.time()
            return ticket.wall_s

    def _end(self, ticket: Ticket, status: str) -> float:
        with self._state(ticket.local) as st:
            now = time.time()
            _advance(st, now)
            orphans = self._purge(st, now)
            ticket.t1 = now
            e = st["inflight"].pop(ticket.token, None)
            if e is None:  # purged as stale while it ran (a clock jump, a very long request)
                gpu_s = 0.0
            else:
                gpu_s = max(0.0, st["v"] - e["v0"])
                st["charged_s"] += gpu_s
        if not ticket.local:
            self._log([*orphans, {"t0": ticket.t0, "t1": now, "gpu_s": gpu_s, "wall_s": max(0.0, now - ticket.t0),
                                  "status": status, "client": self.client, "pid": os.getpid(),
                                  "tag": os.environ.get(TAG_ENV)}])
        return gpu_s

    def snapshot(self) -> dict[str, Any]:
        """The replica's clock now: `busy_s` (union of busy intervals), `charged_s` (costs of ended
        requests), `in_flight_s` (shares accrued by requests still in flight), `orphan_s`, `n_in_flight`."""
        with self._state() as st:
            _advance(st, time.time())
            in_flight = sum(max(0.0, st["v"] - e["v0"]) for e in st["inflight"].values())
            return {"busy_s": st["busy_s"], "charged_s": st["charged_s"], "in_flight_s": in_flight,
                    "orphan_s": st["orphan_s"], "n_in_flight": len(st["inflight"]), "source": self.source}


def read_intervals(directory: Path, key: str | None = None) -> list[dict]:
    """Every logged request interval under a meter directory (of one replica, or of all), with
    the replica's key added."""
    out = []
    roots = [Path(directory) / key] if key else sorted(p for p in Path(directory).iterdir() if p.is_dir())
    for d in roots:
        for f in sorted(d.glob("intervals-*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                with contextlib.suppress(ValueError):
                    out.append({**json.loads(line), "replica": d.name})
    return out


def union_s(intervals: list[tuple[float, float]]) -> float:
    """Length of the union of intervals (the busy time they cover)."""
    total, end = 0.0, None
    start = None
    for a, b in sorted(intervals):
        if end is None or a > end:
            if end is not None:
                total += end - start
            start, end = a, b
        else:
            end = max(end, b)
    if end is not None:
        total += end - start
    return total
