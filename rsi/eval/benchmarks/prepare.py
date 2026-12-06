"""Build the files derived from the fetched data: indexes and reference outputs.

- LiveCodeBench: ``index.jsonl`` (problem metadata and byte offsets, so loading
  does not parse gigabytes of tests);
- HumanEval+ / MBPP+: ``groundtruth.jsonl`` (outputs of the canonical solutions,
  computed in the sandbox);
- all fetched benchmarks: ``<root>/near_public.idx`` (hashed n-grams for
  ``dedup.is_near_public``).

Derived files are recorded with their sha256 in the benchmark's manifest.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

from rsi.eval.benchmarks import dedup, evalplus, fetch, livecodebench
from rsi.eval.benchmarks.base import bench_root


def prepare_all(root: str | os.PathLike[str] | None, names: Sequence[str], *, workers: int = 8,
                log: Callable[[str], None] = print) -> dict[str, Any]:
    top = bench_root(root)
    report: dict[str, Any] = {}
    for name in names:
        man = fetch.read_manifest(top, name)
        if man is None or man.get("status") != "fetched":
            continue
        if name == livecodebench.NAME:
            report[name] = livecodebench.build_index(top)
            fetch.add_derived(top, name, livecodebench.INDEX, "rsi.eval.benchmarks.livecodebench.build_index")
            log(f"{name}: indexed {report[name]['problems']} problems")
        elif name in (evalplus.HUMANEVAL, evalplus.MBPP):
            report[name] = evalplus.prepare(top, name, workers=workers)
            fetch.add_derived(top, name, evalplus.GROUNDTRUTH, "rsi.eval.benchmarks.evalplus.prepare")
            log(f"{name}: reference outputs for {report[name]['tasks']} tasks, {report[name]['cases']} cases "
                f"({report[name]['cases_as_digest']} as digests); "
                f"cases without a usable reference: {report[name]['cases_without_reference'] or 'none'}")
    index, counts = dedup.build_public_index(top)
    index.save(os.path.join(top, dedup.INDEX_FILE))
    report["near_public_index"] = counts
    log(f"near-duplicate index: {counts}")
    return report
