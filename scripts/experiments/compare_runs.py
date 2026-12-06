"""Paired comparison of result files on the same items: accuracy, API calls, generated tokens, time.

    python scripts/experiments/compare_runs.py cand.jsonl parent.jsonl [--alpha 0.05]
    python scripts/experiments/compare_runs.py --experiment DIR [--alpha 0.05]

Two files: per-item results (`rsi.eval.harness.ItemResult`, one line per item and inference seed) of two
models on exactly the same items and seeds - files of scripts/run_eval.py, or the <suite>/<label>.jsonl
files of a common evaluation. When both have the conditions file of scripts/run_eval.py
(<file>.meta.json: inference config, suite budget, split, seeds) they must agree, or nothing is paired
(--allow-different-conditions overrides, for exploration only). Output: the four measures of both
(accuracy; API calls, tokens and seconds per item, on solved items and per solved item), the paired
accuracy difference and its one-sided lower bound, and on the items both solved the relative saving of
each cost with its lower bound; overall and split into trained / held-out templates of the pilots.

--experiment DIR: the result directory of `python -m rsi.eval.compare experiment ID` (or the
common_eval directory holding latest.json): every arm against the control arms and the base model,
per suite, recomputed from the per-item files (rsi.eval.compare.build_report).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pilot_common import heldout_templates

from rsi.eval.compare import build_report, compare_sets, measures, read_results
from rsi.eval.harness import ItemResult


def load(path):
    with open(path) as f:
        return [ItemResult(**json.loads(line)) for line in f if line.strip()]


def conditions(path):
    meta = path + ".meta.json"
    if not os.path.isfile(meta):
        return None
    with open(meta) as f:
        m = json.load(f)
    return {k: m.get(k) for k in ("suite", "split", "seed", "n_per_template", "inference_seeds", "inference", "budget")}


def compare(cand, parent, alpha, n_boot):
    return {"cand": measures(cand), "parent": measures(parent),
            **compare_sets([cand], [parent], alpha=alpha, n_boot=n_boot)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cand", nargs="?")
    ap.add_argument("parent", nargs="?")
    ap.add_argument("--experiment", default=None, help="result directory of rsi.eval.compare experiment")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-different-conditions", action="store_true")
    a = ap.parse_args()
    if a.experiment:
        d = Path(a.experiment)
        if (d / "latest.json").is_file() and not (d / "manifest.json").is_file():
            d = Path(json.loads((d / "latest.json").read_text())["dir"])
        manifest, results = read_results(d)
        print(json.dumps(build_report(manifest, results, alpha=a.alpha, n_boot=a.n_boot), indent=1))
        return 0
    if not (a.cand and a.parent):
        ap.error("give two result files, or --experiment DIR")
    cc, pc = conditions(a.cand), conditions(a.parent)
    if cc is not None and pc is not None and cc != pc and not a.allow_different_conditions:
        diff = sorted(k for k in cc if cc[k] != pc[k])
        print(f"compare_runs: the two files were not produced under the same conditions ({', '.join(diff)} differ); "
              "a paired comparison needs the same items, seeds and inference config", file=sys.stderr)
        return 2
    cand, parent = load(a.cand), load(a.parent)
    held = heldout_templates()
    res = {"alpha_one_sided": a.alpha, "conditions": cc or pc, "all": compare(cand, parent, a.alpha, a.n_boot)}
    for name, sel in (("trained_templates", lambda r: r.cluster not in held), ("heldout_templates", lambda r: r.cluster in held)):
        c, p = [r for r in cand if sel(r)], [r for r in parent if sel(r)]
        if c and p:
            res[name] = compare(c, p, a.alpha, a.n_boot)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
