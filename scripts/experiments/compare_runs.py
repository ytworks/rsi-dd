"""Paired comparison of two scripts/run_eval.py result files (candidate vs parent).

    python scripts/experiments/compare_runs.py cand.jsonl parent.jsonl [--alpha 0.05]
"""
from __future__ import annotations

import argparse
import json
from statistics import mean

from pilot_common import heldout_templates

from rsi.eval.harness import ItemResult, pair, token_pairs
from rsi.eval.stats import paired_bounds, token_reduction_bound


def load(path):
    with open(path) as f:
        return [ItemResult(**json.loads(line)) for line in f]


def summary(rs):
    return {"n": len(rs), "acc": round(mean(r.correct for r in rs), 4), "mean_tokens": round(mean(r.out_tokens for r in rs)),
            "truncated": sum(r.truncated for r in rs), "failed": sum(r.failed for r in rs)}


def compare(cand, parent, alpha, n_boot):
    items = pair(cand, parent)
    macro, per = paired_bounds(items, alpha=alpha, n_boot=n_boot)
    out = {"cand": summary(cand), "parent": summary(parent),
           "macro_diff": round(macro.estimate, 4), "macro_diff_lower": round(macro.lower, 4),
           "per_domain": {d: [round(b.estimate, 4), round(b.lower, 4)] for d, b in per.items()}}
    tp = token_pairs(cand, parent)
    if tp:
        tb = token_reduction_bound(tp, alpha=alpha, n_boot=n_boot)
        out["token_reduction_on_jointly_solved"] = [round(tb.estimate, 4), round(tb.lower, 4)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("parent")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    cand, parent = load(a.cand), load(a.parent)
    held = heldout_templates()
    res = {"alpha_one_sided": a.alpha, "all": compare(cand, parent, a.alpha, a.n_boot)}
    for name, sel in (("trained_templates", lambda r: r.cluster not in held), ("heldout_templates", lambda r: r.cluster in held)):
        c, p = [r for r in cand if sel(r)], [r for r in parent if sel(r)]
        if c and p:
            res[name] = compare(c, p, a.alpha, a.n_boot)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
