"""Which loop pass count a running vLLM replica of the variable-loop checkpoint really serves
(Track B, docs/PLAN.md §2 "LoOPSD", experiments E1 and E5).

vLLM takes the pass count once, when the server starts (`--hf-overrides '{"text_config":
{"loop_num_passes": N}}'`, docker/compose.yaml `vllm-b-*`), and no request can change it - nor read
it back: /v1/models lists names and context lengths, /version the vLLM version, /server_info (only
with VLLM_SERVER_DEV_MODE=1) prints the engine configuration without the overrides, /metrics has
no model configuration. So the count is established from two facts about the RUNNING server,
neither of which is the run configuration:

    start arguments   `docker inspect` of the container that publishes the replica's host port:
                      the `--hf-overrides` JSON of the process as it was started (compose has
                      substituted the count). Needs the docker socket, i.e. the host:
                      scripts/serve_trackb.sh pipes the inspection into `attest`.
    behaviour         a deterministic probe: the log-probability of every token of a fixed text
                      under the base weights, teacher-forced (POST /tokenize, then /v1/completions
                      with `prompt_logprobs`, temperature 0, as scripts/probe_varloop.py measured
                      it). The pass count changes this computation, so the probe shows that the
                      override took effect (different counts give different fingerprints) and,
                      later, that a replica still computes what was attested (a restart at another
                      count moves it). Works from any container on the host network.

`attest` (host side, after every start or switch) checks both and writes the attestation
<data root>/trackb/serving.json; the fingerprint of each (model, vLLM version, pass count) is kept in
<data root>/trackb/fingerprints.json - recorded the first time that count is attested from its
start arguments, compared every time after. `check_serving` (the Track B stages that compute on a
replica group - TEACH level 5, TRAIN's rollouts and probes, EVAL - and the common evaluation)
reads the attestation and probes again: a replica that is not attested at the count asked for, or
whose probe has moved away from its attested fingerprint, is refused. Its result is the record
that goes with the stage's results (`verified_passes`).

Limits. The start arguments say what vLLM was told, the probe what it computes; neither reads the
engine's own model configuration, which vLLM does not expose. The two tolerances are placeholders
until measured on the real replicas (`calibrate` prints the distances): SAME_TOL bounds the noise
between two probes of one count (batching, two GPUs), MIN_SEPARATION is the least distance at
which two counts count as told apart. A server outside this host (its start arguments cannot be
read) is refused.

    python -m rsi.serve.passcheck attest --model M --group 1=URL,URL --group 3=URL,URL --inspect -
    python -m rsi.serve.passcheck check  --model M --group 3=URL,URL      (what the stages do)
    python -m rsi.serve.passcheck calibrate --model M --group 1=URL --group 3=URL --group 5=URL
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SERVING_DIR_ENV = "RSI_TRACKB_SERVING_DIR"  # default: <data root>/trackb
ATTESTATION = "serving.json"
CATALOGUE = "fingerprints.json"
VERSION = 1
SAME_TOL = 0.02        # mean |difference of log p| per token between two probes of ONE pass count
MIN_SEPARATION = 0.1   # at least this far apart: fingerprints of two different pass counts
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "[::1]")
EXIT_MISMATCH = 1
# The probe: a fixed text with arithmetic, code and prose, so that the counts differ on many tokens.
PROBE_TEXT = (
    "Question: A train leaves at 09:40 and arrives at 13:05. How many minutes does the trip take?\n"
    "Answer: From 09:40 to 12:40 is 180 minutes, and from 12:40 to 13:05 is 25 more, so 205 minutes.\n"
    "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n"
    "The theorem follows by induction on n: the base case n = 1 holds, and if it holds for n, "
    "multiplying both sides by (n + 1) shows that it holds for n + 1 as well."
)


class PassMismatch(RuntimeError):
    """The replicas do not (verifiably) serve the pass count asked for."""


# =============================================================================== fingerprints

@dataclass(frozen=True)
class Fingerprint:
    """log p(token t | tokens < t) of `PROBE_TEXT` at one replica, t >= 1."""

    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]

    def to_json(self) -> dict:
        return {"token_ids": list(self.token_ids), "logprobs": [round(x, 6) for x in self.logprobs]}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Fingerprint:
        return cls(tuple(int(i) for i in d["token_ids"]), tuple(float(x) for x in d["logprobs"]))


def distance(a: Fingerprint, b: Fingerprint) -> float:
    """Mean absolute difference of the per-token log-probabilities (nats). Fingerprints of another
    tokenisation cannot be compared: infinity."""
    if a.token_ids != b.token_ids or len(a.logprobs) != len(b.logprobs) or not a.logprobs:
        return float("inf")
    return sum(abs(x - y) for x, y in zip(a.logprobs, b.logprobs)) / len(a.logprobs)


ProbeFn = Callable[[str, str], Fingerprint]  # (replica URL ".../v1", served model) -> fingerprint
VersionFn = Callable[[str], str]


def _root(url: str) -> str:
    """http://host:port of a replica URL (vLLM's /tokenize and /version are not under /v1)."""
    u = urlsplit(url)
    return f"{u.scheme}://{u.netloc}"


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def http_probe(url: str, model: str, *, timeout: float = 120.0) -> Fingerprint:
    """The probe on a real replica: tokenise `PROBE_TEXT`, then the log-probability the server gives
    every prompt token (`prompt_logprobs`, one completion token at temperature 0, the base model)."""
    try:
        ids = [int(i) for i in _post(_root(url) + "/tokenize", {"model": model, "prompt": PROBE_TEXT,
                                                                 "add_special_tokens": False}, timeout)["tokens"]]
        r = _post(url.rstrip("/") + "/completions", {"model": model, "prompt": ids, "max_tokens": 1,
                                                     "temperature": 0, "seed": 0, "prompt_logprobs": 1}, timeout)
        pl = r["choices"][0]["prompt_logprobs"]
        if len(pl) != len(ids):
            raise PassMismatch(f"{url}: {len(pl)} prompt positions for {len(ids)} tokens")
        return Fingerprint(tuple(ids), tuple(float(pl[t][str(ids[t])]["logprob"]) for t in range(1, len(ids))))
    except (urllib.error.URLError, OSError, KeyError, IndexError, TypeError, ValueError) as e:
        raise PassMismatch(f"{url}: the probe failed ({type(e).__name__}: {e}); is the replica up and serving "
                           f"{model}?") from e


def http_version(url: str, *, timeout: float = 10.0) -> str:
    try:
        with urllib.request.urlopen(_root(url) + "/version", timeout=timeout) as r:
            return str(json.load(r).get("version") or "unknown")
    except (urllib.error.URLError, OSError, ValueError):
        return "unknown"


# =============================================================================== start arguments

def passes_from_args(args: Sequence[str]) -> int | None:
    """`loop_num_passes` of the `--hf-overrides` JSON among a server's start arguments (the last one
    given wins, as with argparse); None when there is none."""
    found: int | None = None
    for i, a in enumerate(args):
        if a == "--hf-overrides" and i + 1 < len(args):
            raw = args[i + 1]
        elif a.startswith("--hf-overrides="):
            raw = a.split("=", 1)[1]
        else:
            continue
        try:
            data = json.loads(raw)
        except ValueError as e:
            raise PassMismatch(f"--hf-overrides is not JSON: {raw!r}") from e
        if not isinstance(data, dict):
            continue
        text = data.get("text_config") if isinstance(data.get("text_config"), dict) else {}
        n = text.get("loop_num_passes", data.get("loop_num_passes"))
        found = None if n is None else int(n)
    return found


@dataclass(frozen=True)
class Container:
    id: str
    name: str
    service: str | None  # docker compose service name
    running: bool
    started_at: str
    image: str
    args: tuple[str, ...]
    host_ports: tuple[int, ...]

    @property
    def passes(self) -> int | None:
        return passes_from_args(self.args)

    def to_json(self) -> dict:
        return {"id": self.id[:12], "name": self.name, "service": self.service, "started_at": self.started_at,
                "image": self.image, "passes_in_start_arguments": self.passes}


def containers_from_inspect(data: Sequence[Mapping[str, Any]]) -> dict[int, Container]:
    """host port -> container, from the JSON array `docker inspect` prints."""
    out: dict[int, Container] = {}
    for c in data:
        ports: set[int] = set()
        for binds in ((c.get("NetworkSettings") or {}).get("Ports") or {}).values():
            for b in binds or ():
                if b.get("HostPort"):
                    ports.add(int(b["HostPort"]))
        for binds in ((c.get("HostConfig") or {}).get("PortBindings") or {}).values():
            for b in binds or ():
                if b.get("HostPort"):
                    ports.add(int(b["HostPort"]))
        state = c.get("State") or {}
        labels = (c.get("Config") or {}).get("Labels") or {}
        con = Container(id=str(c.get("Id", "")), name=str(c.get("Name", "")).lstrip("/"),
                        service=labels.get("com.docker.compose.service"), running=bool(state.get("Running")),
                        started_at=str(state.get("StartedAt", "")), image=str((c.get("Config") or {}).get("Image", "")),
                        args=tuple(str(a) for a in (c.get("Args") or ())), host_ports=tuple(sorted(ports)))
        for p in ports:
            if p in out and out[p].running and not con.running:
                continue  # a stopped container that once had the port does not hide the running one
            out[p] = con
    return out


def url_host_port(url: str) -> tuple[str, int]:
    u = urlsplit(url)
    if u.port is None:
        raise PassMismatch(f"{url}: no port in the replica URL")
    return (u.hostname or ""), u.port


# =============================================================================== storage

def serving_dir(data_root: str | os.PathLike[str] | None = None) -> Path:
    """$RSI_TRACKB_SERVING_DIR, else <data root>/trackb ($RSI_DATA_ROOT when `data_root` is None)."""
    if os.environ.get(SERVING_DIR_ENV):
        return Path(os.environ[SERVING_DIR_ENV])
    from rsi.store.artifacts import data_root as _data_root

    return _data_root(data_root) / "trackb"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def load_attestation(directory: Path | None = None) -> dict | None:
    p = (directory or serving_dir()) / ATTESTATION
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


class Catalogue:
    """The fingerprint of each (model, vLLM version, pass count), recorded when that count was first
    attested from its start arguments."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    @staticmethod
    def key(model: str, version: str) -> str:
        return f"{model}@vllm-{version}"

    def entries(self, model: str, version: str) -> dict[int, Fingerprint]:
        return {int(p): Fingerprint.from_json(e["fingerprint"])
                for p, e in self.data.get(self.key(model, version), {}).items()}

    def record(self, model: str, version: str, passes: int, fp: Fingerprint, evidence: Mapping[str, Any]) -> None:
        self.data.setdefault(self.key(model, version), {})[str(passes)] = {
            "fingerprint": fp.to_json(), "recorded_at": _now(), **dict(evidence)}

    def save(self) -> None:
        _write_json(self.path, self.data)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _digest(d: Any) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


# =============================================================================== attest (host)

def attest(groups: Mapping[int, Sequence[str]], *, model: str, containers: Mapping[int, Container], probe: ProbeFn,
           catalogue: Catalogue, version: VersionFn = http_version, same_tol: float = SAME_TOL,
           min_separation: float = MIN_SEPARATION) -> dict:
    """The attestation that every replica of `groups` (pass count -> URLs) serves its count: by the
    start arguments of the container behind its port, and by the probe (consistent within a group,
    apart between groups and from the catalogue's fingerprints of other counts, equal to the
    catalogue's fingerprint of its own count where there is one). Raises `PassMismatch` naming every
    problem; its `restart` attribute lists (pass count, URL) of replicas whose start arguments are
    wrong or missing - what a switch would restart. New fingerprints are added to `catalogue` (not
    saved)."""
    problems: list[str] = []
    restart: list[tuple[int, str]] = []
    seen: dict[str, int] = {}
    for passes, urls in sorted(groups.items()):
        for url in urls:
            if url in seen:
                problems.append(f"{url} is listed for {seen[url]} and {passes} passes; a replica serves one count")
                continue
            seen[url] = passes
            host, port = url_host_port(url)
            c = containers.get(port)
            if host not in LOCAL_HOSTS:
                problems.append(f"{url}: not a replica of this host, its start arguments cannot be read")
            elif c is None or not c.running:
                problems.append(f"{url}: no running container publishes port {port}")
                restart.append((passes, url))
            elif c.passes is None:
                problems.append(f"{url}: {c.name} was started without --hf-overrides loop_num_passes (it would serve "
                                "the checkpoint's default count)")
                restart.append((passes, url))
            elif c.passes != passes:
                problems.append(f"{url}: {c.name} was started with loop_num_passes {c.passes}, {passes} is needed")
                restart.append((passes, url))
    if problems:
        err = PassMismatch("; ".join(problems))
        err.restart = restart  # type: ignore[attr-defined]
        raise err

    fps = {url: probe(url, model) for url in seen}
    versions = {url: version(url) for url in seen}
    if len(set(versions.values())) > 1:
        problems.append(f"the replicas run different vLLM versions {sorted(set(versions.values()))}")
    ver = next(iter(versions.values()), "unknown")
    known = catalogue.entries(model, ver)
    reps: dict[int, Fingerprint] = {}
    dist: dict[str, dict[str, float]] = {}
    for passes, urls in sorted(groups.items()):
        first = fps[urls[0]]
        reps[passes] = first
        for url in urls:
            row = dist.setdefault(url, {})
            d = distance(fps[url], first)
            row["to_group"] = round(d, 6)
            if d > same_tol:
                problems.append(f"{url}: its probe differs from {urls[0]} by {d:.4f} (> {same_tol}) although both "
                                f"were started with {passes} passes")
            for other, fp in known.items():
                d = distance(fps[url], fp)
                row[f"to_catalogue_{other}"] = round(d, 6)
                if other == passes and d > same_tol:
                    problems.append(f"{url}: its probe is {d:.4f} away from the recorded fingerprint of {passes} "
                                    f"passes (> {same_tol}): the override did not take effect as before")
                if other != passes and d < min_separation:
                    problems.append(f"{url}: its probe is only {d:.4f} away from the recorded fingerprint of {other} "
                                    f"passes (< {min_separation}): the counts cannot be told apart")
    counts = sorted(reps)
    for i, a in enumerate(counts):
        for b in counts[i + 1:]:
            d = distance(reps[a], reps[b])
            if d < min_separation:
                problems.append(f"the replicas of {a} and {b} passes give probes only {d:.4f} apart "
                                f"(< {min_separation}): the --hf-overrides pass count had no effect")
    if problems:
        raise PassMismatch("; ".join(problems))
    replicas = {}
    for passes, urls in sorted(groups.items()):
        for url in urls:
            c = containers[url_host_port(url)[1]]
            replicas[url] = {"passes": passes, "container": c.to_json(), "vllm_version": versions[url],
                             "fingerprint": fps[url].to_json(), "distances": dist[url]}
        if passes not in known:
            catalogue.record(model, ver, passes, reps[passes],
                             {"url": urls[0], "container": containers[url_host_port(urls[0])[1]].to_json()})
    body = {"version": VERSION, "model": model, "vllm_version": ver, "same_tol": same_tol,
            "min_separation": min_separation, "groups": {str(p): list(u) for p, u in sorted(groups.items())},
            "replicas": replicas}
    return {**body, "id": _digest(body)[:16], "attested_at": _now(),
            "method": "start arguments (docker inspect --hf-overrides) + probe fingerprint"}


# =============================================================================== check (anywhere)

def check_serving(groups: Mapping[int, Sequence[str]], *, model: str, attestation: Mapping[str, Any] | None,
                  probe: ProbeFn) -> dict[str, dict]:
    """What a stage needs before it computes on replica groups (pass count -> URLs): every replica is
    attested at that count and its probe is still within the attestation's tolerance of the attested
    fingerprint. Returns, per count, the record that goes with the stage's results; raises
    `PassMismatch` otherwise."""
    if attestation is None:
        raise PassMismatch("no attestation of the replicas' pass counts: run scripts/serve_trackb.sh verify (or "
                           "ensure / up) on the host after the replicas started")
    if attestation.get("model") != model:
        raise PassMismatch(f"the attestation is for {attestation.get('model')!r}, not {model!r}")
    tol = float(attestation.get("same_tol", SAME_TOL))
    problems: list[str] = []
    out: dict[str, dict] = {}
    for passes, urls in sorted(groups.items()):
        rec: dict[str, Any] = {"passes": passes, "verified_passes": None, "urls": list(urls),
                               "method": attestation.get("method"), "attestation_id": attestation.get("id"),
                               "attested_at": attestation.get("attested_at"), "checked_at": _now(),
                               "probe_distance": {}, "containers": {}}
        ok = True
        for url in urls:
            a = (attestation.get("replicas") or {}).get(url)
            if a is None:
                problems.append(f"{url} is not in the attestation {attestation.get('id')} "
                                f"(groups {attestation.get('groups')})")
                ok = False
                continue
            if int(a["passes"]) != passes:
                problems.append(f"{url} was attested at {a['passes']} passes ({attestation.get('attested_at')}), "
                                f"{passes} are needed")
                ok = False
                continue
            d = distance(probe(url, model), Fingerprint.from_json(a["fingerprint"]))
            rec["probe_distance"][url] = round(d, 6)
            rec["containers"][url] = a.get("container")
            if d > tol:
                problems.append(f"{url}: the probe moved {d:.4f} (> {tol}) from its attested fingerprint at "
                                f"{passes} passes: the replica was restarted with other settings since "
                                f"{attestation.get('attested_at')}")
                ok = False
        if ok:
            rec["verified_passes"] = passes
        out[str(passes)] = rec
    if problems:
        raise PassMismatch("; ".join(problems))
    return out


# =============================================================================== CLI

def _groups(items: Sequence[str]) -> dict[int, tuple[str, ...]]:
    out: dict[int, tuple[str, ...]] = {}
    for item in items:
        passes, _, urls = item.partition("=")
        try:
            n = int(passes)
        except ValueError:
            raise SystemExit(f"--group {item!r}: expected PASSES=URL[,URL]") from None
        got = tuple(u.strip() for u in urls.split(",") if u.strip())
        if not got or n in out:
            raise SystemExit(f"--group {item!r}: expected PASSES=URL[,URL], one per pass count")
        out[n] = got
    if not out:
        raise SystemExit("give at least one --group PASSES=URL[,URL]")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.serve.passcheck", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("attest", "check", "calibrate"):
        sp = sub.add_parser(name)
        sp.add_argument("--model", required=True, help="the served base model id")
        sp.add_argument("--group", action="append", default=[], help="PASSES=URL[,URL]; repeatable")
        sp.add_argument("--dir", default=None, help=f"attestation directory (default: ${SERVING_DIR_ENV}, else "
                                                    "<data root>/trackb)")
        if name == "attest":
            sp.add_argument("--inspect", required=True, help="`docker inspect` JSON of the containers; - = stdin")
            sp.add_argument("--same-tol", type=float, default=SAME_TOL)
            sp.add_argument("--min-separation", type=float, default=MIN_SEPARATION)
    a = ap.parse_args(argv)
    groups = _groups(a.group)
    directory = Path(a.dir) if a.dir else serving_dir()
    try:
        if a.cmd == "attest":
            raw = sys.stdin.read() if a.inspect == "-" else Path(a.inspect).read_text(encoding="utf-8")
            containers = containers_from_inspect(json.loads(raw or "[]"))
            catalogue = Catalogue(directory / CATALOGUE)
            try:
                att = attest(groups, model=a.model, containers=containers, probe=http_probe, catalogue=catalogue,
                             version=http_version, same_tol=a.same_tol, min_separation=a.min_separation)
            except PassMismatch as e:
                for passes, url in getattr(e, "restart", ()):
                    print(f"restart {passes} {url}")  # for scripts/serve_trackb.sh ensure
                raise
            catalogue.save()
            _write_json(directory / ATTESTATION, att)
            print(json.dumps({"attested": att["groups"], "id": att["id"], "vllm_version": att["vllm_version"],
                              "file": str(directory / ATTESTATION)}), file=sys.stderr)
            return 0
        if a.cmd == "check":
            rec = check_serving(groups, model=a.model, attestation=load_attestation(directory), probe=http_probe)
            print(json.dumps(rec, indent=1))
            return 0
        fps = {(p, u): http_probe(u, a.model) for p, urls in sorted(groups.items()) for u in urls}
        keys = list(fps)
        rows = [{"a": f"{p}@{u}", "b": f"{q}@{v}", "distance": round(distance(fps[(p, u)], fps[(q, v)]), 6)}
                for i, (p, u) in enumerate(keys) for (q, v) in keys[i + 1:]]
        print(json.dumps({"same_tol": SAME_TOL, "min_separation": MIN_SEPARATION, "pairs": rows}, indent=1))
        return 0
    except PassMismatch as e:
        print(f"passcheck: {e}", file=sys.stderr)
        return EXIT_MISMATCH


if __name__ == "__main__":
    sys.exit(main())
