"""Fetch the public benchmarks into the data root and build the derived files.

    python scripts/fetch_benchmarks.py                      # everything
    python scripts/fetch_benchmarks.py --only arc_agi_2,aime_2024 --no-prepare
    python scripts/fetch_benchmarks.py --verify             # re-check sha256 of what is on disk

Run it in the dev container (it needs the network, and the sandbox for the
EvalPlus reference outputs). Data goes to ``$RSI_DATA_ROOT/bench/<name>/``;
every directory gets a ``manifest.json`` with source URL, revision and sha256
per file. GPQA is gated: without ``HF_TOKEN`` of an account that accepted its
terms it is recorded as ``not_fetched``.
"""
from __future__ import annotations

import argparse
import json
import sys

from rsi.eval.benchmarks import fetch, prepare
from rsi.eval.benchmarks.base import bench_root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="bench root (default: $RSI_BENCH_ROOT or $RSI_DATA_ROOT/bench)")
    ap.add_argument("--only", default=None, help="comma-separated benchmark names (default: all)")
    ap.add_argument("--latest", action="store_true", help="follow the default branch instead of the pinned revision")
    ap.add_argument("--force", action="store_true", help="download again even if the manifest verifies")
    ap.add_argument("--no-prepare", action="store_true", help="skip index / reference-output building")
    ap.add_argument("--verify", action="store_true", help="only verify sha256 of the fetched files")
    ap.add_argument("--workers", type=int, default=8, help="sandbox workers for the EvalPlus reference outputs")
    a = ap.parse_args()

    names = a.only.split(",") if a.only else list(fetch.SOURCES)
    unknown = [n for n in names if n not in fetch.SOURCES]
    if unknown:
        ap.error(f"unknown benchmark(s): {unknown}; known: {sorted(fetch.SOURCES)}")
    root = bench_root(a.root)

    if a.verify:
        problems = [p for n in names for p in fetch.verify(root, n)]
        print("\n".join(problems) if problems else "all fetched files verify")
        return 1 if problems else 0

    for n in names:
        fetch.fetch_one(n, root, latest=a.latest, force=a.force)
    if not a.no_prepare:
        prepare.prepare_all(root, names, workers=a.workers)
    top = fetch.write_root_manifest(root)
    summary = {
        n: {"status": m["status"], "files": len(m.get("files", [])), "revision": m["source"].get("revision"),
            "licence": m["licence"], **({"reason": m["reason"]} if m["status"] != "fetched" else {})}
        for n, m in top["benchmarks"].items()
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
