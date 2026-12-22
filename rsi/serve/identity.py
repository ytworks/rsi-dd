"""Which server is behind a replica URL: the independence check of the formal experiments
(docs/PLAN.md §4.9; `rsi.cli.formal_problems`, `scripts/eval_isolation.sh replicas`).

A formal experiment needs evaluation replicas that share no server with the replicas that generate
and train. Comparing URL strings is not enough: `http://127.0.0.1:8000/v1` and the same URL with a
trailing slash are one replica for the client, and so are `localhost` and `127.0.0.1`, a host's
LAN address, a DNS alias or a port forward to the same process. Two checks:

* `same_server` (static, no network): the endpoints the inference client reaches
  (`rsi.serve.client.endpoint`: normalised exactly as the client does) compared by host and port,
  every loopback name or address ("localhost", 127.0.0.0/8, ::1, 0.0.0.0) taken as one host.
  `rsi experiment` refuses a formal experiment on this before anything is printed.
* `identify` (at start-up, over the network): what the server itself reports. vLLM has no
  instance id, so one is derived from its Prometheus endpoint (`GET <scheme>://<host>:<port>/metrics`,
  served next to the API): the earliest `vllm:*_created` sample - the time, at microsecond
  resolution, at which that server process registered its engine counters after loading the
  model - together with `process_start_time_seconds`. Both are fixed for the life of a server
  process and the same through every URL that reaches it; two processes would have to register
  their counters in the same microsecond to share it. (The process start time alone is not enough:
  it has a resolution of 10 ms, and replicas started together by `make serve` share it.)

Limits of the identity: it is checked when the experiment starts (the preflight of
`scripts/run_experiment.sh`), not on every request - a server restarted or swapped behind a URL
later is not seen; a load balancer that spreads one URL over several servers shows one of them per
probe; two server processes on the same GPU are different instances (GPU sharing is not detected);
a server without vLLM's metrics (another server, or `--disable-log-stats`), or one that is not up at
start-up, has no identity, and a formal experiment then refuses to start rather than assume
independence (set RSI_REPLICA_URLS to the training replicas this launch really uses).

    python -m rsi.serve.identity --eval URL[,URL...] --train URL[,URL...]   exit 0 iff no server is shared
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rsi.serve.client import endpoint

LOOPBACK = "loopback"
_SAMPLE = re.compile(r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>\S+)")


def _host(host: str) -> str:
    h = host.strip("[]").lower().rstrip(".")
    if h == "localhost" or h.endswith(".localhost"):
        return LOOPBACK
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return h
    if ip.is_loopback or ip.is_unspecified:  # a connection to 0.0.0.0 / :: goes to this host
        return LOOPBACK
    if getattr(ip, "ipv4_mapped", None) is not None:
        return _host(str(ip.ipv4_mapped))
    return ip.compressed


def server_key(url: str) -> tuple[str, int]:
    """(host, port) of the server the client reaches through `url`, as far as the URL itself tells."""
    _, host, port, _ = endpoint(url)
    return _host(host), port


def same_server(a: str, b: str) -> bool:
    """`a` and `b` reach the same server by their URLs alone (no lookup, no request)."""
    return server_key(a) == server_key(b)


@dataclass(frozen=True)
class ReplicaIdentity:
    url: str
    instance: str | None  # sha256 of what the server reported; None when it reported nothing usable
    detail: str  # what the identity was derived from, or why there is none


def fingerprint(metrics: str) -> tuple[str | None, str]:
    """(instance, detail) from a Prometheus text exposition of a vLLM server."""
    created: list[tuple[float, str]] = []
    start = None
    for line in metrics.splitlines():
        m = _SAMPLE.match(line.strip())
        if m is None:
            continue
        name, value = m.group("name"), m.group("value")
        try:
            v = float(value)
        except ValueError:
            continue
        if name.startswith("vllm:") and name.endswith("_created"):
            created.append((v, value))
        elif name == "process_start_time_seconds":
            start = value
    if not created:
        return None, "the server reports no vllm:*_created counter in /metrics (not vLLM, or its metrics are off)"
    first = min(created)[1]
    basis = f"vllm-counters-created={first};process-start={start}"
    return hashlib.sha256(basis.encode()).hexdigest(), basis


def _http_get(url: str, timeout: float) -> str:
    import httpx

    r = httpx.get(url, timeout=timeout)
    r.raise_for_status()
    return r.text


def metrics_url(url: str) -> str:
    scheme, host, port, _ = endpoint(url)
    return f"{scheme}://[{host}]:{port}/metrics" if ":" in host else f"{scheme}://{host}:{port}/metrics"


def identify(url: str, *, get: Callable[[str, float], str] = _http_get, timeout: float = 10.0) -> ReplicaIdentity:
    """Ask the server behind `url` who it is (one GET of its /metrics; no model request)."""
    try:
        text = get(metrics_url(url), timeout)
    except Exception as e:  # noqa: BLE001 - unreachable, not http, 4xx/5xx, a bad body: no identity
        return ReplicaIdentity(url, None, f"GET {metrics_url(url)} failed ({type(e).__name__}: {e})")
    instance, detail = fingerprint(text)
    return ReplicaIdentity(url, instance, detail)


def problems(eval_urls: Sequence[str], train_urls: Sequence[str], *,
             probe: Callable[[str], ReplicaIdentity] | None = None) -> list[str]:
    """Why the evaluation replicas are not independent of the generating and training ones ([]: they are).
    Statically (`same_server`) always; with `probe` (e.g. `identify`) also by what every server reports:
    an evaluation URL and a training URL that reach the same instance, or a URL whose instance cannot
    be established."""
    out: list[str] = []
    if not eval_urls:
        return ["no evaluation replicas"]
    for e in eval_urls:
        try:
            endpoint(e)
        except ValueError as err:
            out.append(str(err))
            continue
        for t in train_urls:
            try:
                if same_server(e, t):
                    out.append(f"the evaluation replica {e} is the server {t} that generates and trains")
            except ValueError:
                pass  # reported below for the training side
    for t in train_urls:
        try:
            endpoint(t)
        except ValueError as err:
            out.append(str(err))
    if out or probe is None:
        return out
    ids = {u: probe(u) for u in dict.fromkeys([*eval_urls, *train_urls])}
    for u, ident in ids.items():
        if ident.instance is None:
            side = "evaluation replica" if u in eval_urls else "training replica (RSI_REPLICA_URLS names those of " \
                "this launch; every one must be up and identifiable)"
            out.append(f"the identity of the server behind {u} cannot be established - {side}: {ident.detail}")
    train_of = {}
    for t in train_urls:
        if ids[t].instance is not None:
            train_of.setdefault(ids[t].instance, t)
    for e in eval_urls:
        inst = ids[e].instance
        if inst is not None and inst in train_of:
            out.append(f"the evaluation replica {e} reaches the same server instance as {train_of[inst]}, which "
                       f"generates and trains ({ids[e].detail})")
    return out


def _split(text: str) -> list[str]:
    return [u.strip() for u in text.split(",") if u.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.serve.identity", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, help="evaluation replicas, comma-separated")
    ap.add_argument("--train", required=True, help="replicas that generate and train, comma-separated")
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args(argv)
    ev, tr = _split(a.eval), _split(a.train)
    seen: dict[str, ReplicaIdentity] = {}

    def probe(url: str) -> ReplicaIdentity:
        seen[url] = identify(url, timeout=a.timeout)
        return seen[url]

    found = problems(ev, tr, probe=probe)
    print(json.dumps({"eval": ev, "train": tr, "identities": {u: {"instance": i.instance, "detail": i.detail}
                                                              for u, i in seen.items()},
                      "problems": found}, indent=1, sort_keys=True))
    for p in found:
        print(f"replicas: {p}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
