"""Produce the results of identical conditions once (dev instruction 2/2, item 2).

The arms of an experiment that share a training seed often differ only after SELECT: E3's arms train
the same verified experiences with other losses, so ANALYZE..SELECT of their generation would be
computed again for every arm. The input hashes of those stages depend only on what they read - the
generation, its parent checkpoint, the code version, the result-affecting configuration and the
strategy sections curriculum / student / teacher / select (`GenManifest.pretrain_key`) - so two runs
whose generation manifests agree on all of them compute the same stages, request for request.

`fork_pretrain(src, dst, gen)` (`rsi fork --from SRC_ROOT --gen G` in the destination run's
environment, `scripts/run_generation.sh --fork-from RUN`) makes the destination run's generation
start from the source's completed SELECT instead of computing it again:

1. it starts the destination's generation (its manifest, from its own configuration and lineage) and
   compares it with the source's: gen, track, parent and best ancestor, code version, configuration
   hash and pre-training key must be equal, else nothing is copied (`ForkRefused`, with the
   differences) and the run computes everything itself;
2. it copies the source's completed executions of ANALYZE..SELECT of that generation: the completion
   markers (their input hashes are the destination's own), the artifacts (content-addressed,
   hard-linked where possible), the registry records of the generation's tasks, attempts, verdicts
   and experiences, the attempts' reasoning, and the executions' work directories;
3. it enters what those stages consumed into the destination's ledger as shared
   (`"shared_from": <source run>`): a run's own report counts the logical cost of its generation,
   while the experiment's ledger (`rsi.orchestrator.ledger`) counts physical GPU time once.

Never shared: anything after SELECT - TRAIN's on-policy samples, the trained adapters, EVAL and the
eval box's private data - and any stage of a run whose conditions differ (another inference config,
another strategy section that a pre-training stage reads, another data version of the domain: the
configuration hash covers it). The source must have completed SELECT; copying is idempotent.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from rsi.orchestrator.state_machine import (
    PRETRAIN_STATES,
    GenManifest,
    gen_dir,
    read_envelope,
    read_manifest,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Experience, Task, Verdict

COMPARED = ("gen", "track", "parent_ckpt", "best_ancestor_ckpt", "result_config_hash", "code_version",
            "pretrain_key", "rejections_before")
RECORD_TYPES = (Task, Attempt, Verdict, Experience)


class ForkRefused(RuntimeError):
    """The two generations were not started under the same pre-training conditions (or the source
    has not completed SELECT): nothing is copied."""


def differences(src: GenManifest, dst: GenManifest) -> list[str]:
    a, b = src.model_dump(mode="json"), dst.model_dump(mode="json")
    out = [f"{k}: {a.get(k)!r} != {b.get(k)!r}" for k in COMPARED if a.get(k) != b.get(k)]
    if src.pretrain_key is None:
        out.append("the source's manifest predates pre-training keys")
    return out


def _link_tree(src: Path, dst: Path) -> int:
    """Hard-link (else copy) every file of `src` under `dst` that is not there yet; returns how many."""
    n = 0
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        q = dst / p.relative_to(src)
        if q.exists():
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(p, q)
        except OSError:
            shutil.copy2(p, q)
        n += 1
    return n


def fork_pretrain(src_root: Path, dst_root: Path, gen: int, dst_manifest: GenManifest, *,
                  src_run: str | None = None) -> dict[str, Any]:
    """Copy the source's ANALYZE..SELECT of `gen` into the destination (see the module docstring), whose
    generation was started with `dst_manifest`. Returns counts. `ForkRefused` when the conditions differ."""
    src_root, dst_root = Path(src_root), Path(dst_root)
    src_m = read_manifest(src_root, gen)
    if src_m is None:
        raise ForkRefused(f"{src_root.name} has no generation {gen}")
    diff = differences(src_m, dst_manifest)
    if diff:
        raise ForkRefused(f"generation {gen} of {src_root.name} was started under other conditions: " + "; ".join(diff))
    src_reg, dst_reg = Registry(src_root), Registry(dst_root)
    try:
        done = [(state, ihash, ref) for state, ihash, ref in src_reg.done_states(gen) if state in PRETRAIN_STATES]
        src_art = ArtifactStore(src_root)
        ok = [d for d in done if read_envelope(src_art, d[2]).get("status") == "ok"]
        if not any(state == "SELECT" for state, _, _ in ok):
            raise ForkRefused(f"generation {gen} of {src_root.name} has not completed SELECT")
        counts: dict[str, Any] = {"artifacts": _link_tree(src_root / "artifacts", dst_root / "artifacts")}
        for cls in RECORD_TYPES:
            recs = list(src_reg.iter_records(cls, gen))
            counts[cls.__name__.lower()] = dst_reg.put_many(recs, gen)
        mine = {(s, h) for s, h, _ in dst_reg.done_states(gen)}
        for state, ihash, ref in done:
            if (state, ihash) not in mine:
                dst_reg.mark_done(gen, state, ihash, ref)
        counts["executions"] = len(done)
    finally:
        src_reg.close()
        dst_reg.close()
    extra_src = src_root / "pipeline" / f"gen_{gen:04d}" / "attempt_extra.jsonl"
    extra_dst = extra_src.parent.relative_to(src_root)
    if extra_src.is_file() and not (dst_root / extra_dst / extra_src.name).is_file():
        (dst_root / extra_dst).mkdir(parents=True, exist_ok=True)
        shutil.copy2(extra_src, dst_root / extra_dst / extra_src.name)
    work = src_root / "work" / f"gen_{gen:04d}"
    n_work = 0
    for state, ihash, _ in done:
        for d in work.glob(f"{state}-{ihash}*"):
            n_work += _link_tree(d, dst_root / "work" / f"gen_{gen:04d}" / d.name)
    counts["work_files"] = n_work
    # the source's consumption of these executions, entered as shared (logical in the destination)
    src_ledger, dst_ledger = gen_dir(src_root, gen) / "budget.jsonl", gen_dir(dst_root, gen) / "budget.jsonl"
    hashes = {h for _, h, _ in done}
    if src_ledger.is_file():
        have = set()
        if dst_ledger.is_file():
            have = {(e.get("state"), e.get("input_hash"), e.get("key")) for e in map(json.loads, (
                x for x in dst_ledger.read_text(encoding="utf-8").splitlines() if x.strip()))}
        lines = []
        for x in src_ledger.read_text(encoding="utf-8").splitlines():
            if not x.strip():
                continue
            e = json.loads(x)
            if e.get("state") in PRETRAIN_STATES and e.get("input_hash") in hashes \
                    and (e.get("state"), e.get("input_hash"), e.get("key")) not in have and not e.get("shared_from"):
                lines.append(json.dumps({**e, "shared_from": src_run or src_root.name}) + "\n")
        if lines:
            dst_ledger.parent.mkdir(parents=True, exist_ok=True)
            with open(dst_ledger, "a", encoding="utf-8") as f:
                f.writelines(lines)
        counts["shared_ledger_lines"] = len(lines)
    return counts
