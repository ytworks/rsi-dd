"""Fake replicas of the variable-loop checkpoint for GPU-free tests of the pass-count verification
(`rsi.serve.passcheck`): the pass count each URL was started with, the `docker inspect` entry of its
container, and a probe whose fingerprint depends on that count only."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from rsi.serve.passcheck import (
    ATTESTATION,
    CATALOGUE,
    Catalogue,
    Fingerprint,
    PassMismatch,
    _write_json,
    attest,
    check_serving,
    containers_from_inspect,
    load_attestation,
    url_host_port,
)

PROBE_IDS = tuple(range(100, 110))


def fingerprint(passes: int, noise: float = 0.0) -> Fingerprint:
    """Two counts are 0.5 nats per token apart; `noise` shifts every log-probability."""
    return Fingerprint(PROBE_IDS, tuple(-0.5 * passes - 0.01 * i + noise for i in range(len(PROBE_IDS) - 1)))


class FakeServers:
    """`started`: URL -> the pass count its server was started with (None: without --hf-overrides).
    A URL missing from it has no server. Change `started` to restart a replica."""

    def __init__(self, started: Mapping[str, int | None], model: str, *, service: Mapping[str, str] | None = None):
        self.started = dict(started)
        self.model = model
        self.service = dict(service or {})
        self.probes: list[str] = []
        self.noise: dict[str, float] = {}

    def probe(self, url: str, model: str) -> Fingerprint:
        self.probes.append(url)
        if url not in self.started:
            raise PassMismatch(f"{url}: the probe failed (connection refused)")
        if model != self.model:
            raise PassMismatch(f"{url}: does not serve {model}")
        passes = self.started[url]
        return fingerprint(1 if passes is None else passes, self.noise.get(url, 0.0))

    def inspect(self) -> list[dict]:
        out = []
        for url, passes in self.started.items():
            port = url_host_port(url)[1]
            args = ["serve", self.model, "--enable-lora"]
            if passes is not None:
                args += ["--hf-overrides", json.dumps({"text_config": {"loop_num_passes": passes,
                                                                        "loop_share_cache": True}})]
            out.append({"Id": f"{port:064d}", "Name": f"/rsi-{self.service.get(url, f'vllm-{port}')}-1",
                        "State": {"Running": True, "StartedAt": "2026-12-05T00:00:00Z"},
                        "Config": {"Image": "vllm/vllm-openai",
                                   "Labels": {"com.docker.compose.service": self.service.get(url, f"vllm-{port}")}},
                        "Args": args,
                        "NetworkSettings": {"Ports": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(port)}]}}})
        return out

    def attest(self, groups: Mapping[int, Sequence[str]], directory: Path) -> dict:
        """What `scripts/serve_trackb.sh verify` does on the host, written to `directory`."""
        catalogue = Catalogue(directory / CATALOGUE)
        att = attest({int(p): tuple(u) for p, u in groups.items()}, model=self.model,
                     containers=containers_from_inspect(self.inspect()), probe=self.probe, catalogue=catalogue,
                     version=lambda url: "test")
        catalogue.save()
        _write_json(directory / ATTESTATION, att)
        return att

    def check(self, directory: Path):
        """A `rsi.pipeline.trackb.ServingCheck` as the stages run it: the attestation in `directory`
        and a fresh probe."""
        def check(groups):
            return check_serving(groups, model=self.model, attestation=load_attestation(directory), probe=self.probe)

        return check
