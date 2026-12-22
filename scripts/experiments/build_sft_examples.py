"""Turn collected samples into rejection-sampling SFT examples (PLAN §4.7 item 1):
for every task with at least one correct, untruncated sample, keep the correct
sample with the fewest output tokens.

    python scripts/experiments/build_sft_examples.py samples.jsonl examples.jsonl [--max-out-tokens 6000]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from statistics import mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--max-out-tokens", type=int, default=6000, help="skip tasks whose shortest correct sample is longer")
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args()

    by = defaultdict(list)
    with open(a.samples) as f:
        for line in f:
            r = json.loads(line)
            by[r["task_id"]].append(r)
    n_ex, chosen_tok, all_ok_tok, too_long, never = 0, [], [], 0, 0
    per_tpl = defaultdict(int)
    with open(a.out, "w") as out:
        for tid in sorted(by):
            ok = [r for r in by[tid] if r["correct"] and not r["truncated"]]
            if not ok:
                never += 1
                continue
            all_ok_tok += [r["out_tokens"] for r in ok]
            best = min(ok, key=lambda r: (r["out_tokens"], r["seed"]))
            if best["out_tokens"] > a.max_out_tokens:
                too_long += 1
                continue
            ex = {"id": tid, "messages": [{"role": "user", "content": best["prompt"]}],
                  "answer": best["text"], "reasoning": best["reasoning"] or None, "reasoning_effort": a.effort}
            out.write(json.dumps(ex, ensure_ascii=False) + "\n")
            n_ex += 1
            chosen_tok.append(best["out_tokens"])
            per_tpl[best["template"]] += 1
    samples = [r for rs in by.values() for r in rs]
    print(json.dumps({
        "tasks": len(by), "samples": len(samples),
        "sample_acc": round(mean(r["correct"] for r in samples), 4),
        "sample_truncated": sum(r["truncated"] for r in samples),
        "tasks_never_correct": never, "tasks_skipped_too_long": too_long, "examples": n_ex,
        "mean_tokens_all_correct_samples": round(mean(all_ok_tok)) if all_ok_tok else None,
        "mean_tokens_chosen": round(mean(chosen_tok)) if chosen_tok else None,
        "templates_with_examples": len(per_tpl),
    }))


if __name__ == "__main__":
    main()
