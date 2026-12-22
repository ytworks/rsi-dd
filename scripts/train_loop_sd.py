"""Loop self-distillation of a LoRA adapter (rsi.train.loop_sd, Track B): distil the
3-pass behaviour of the varloop checkpoint into its own 1-pass inference.

    gen-prompts OUT.jsonl --n 40      synthetic arithmetic prompts for a smoke test (no GPU)
    train DATA.jsonl OUT_DIR ...      run in the training image

    TRAIN_GPUS=5 docker compose --env-file .env.example -f docker/compose.yaml --profile train \
        run --rm train python scripts/train_loop_sd.py train /data/.../prompts.jsonl /data/ckpt/NAME \
        --n-heldout 8 --steps 40

DATA.jsonl holds student rollouts (`rsi/train/data.py` rollout records; `teacher_messages`
may be omitted) and/or prompts (`{"id", "messages", "reasoning_effort"}`), which are
sampled in-process from the student. Serve the result with
`python -m rsi.train.adapter_convert OUT_DIR/adapter OUT_DIR/adapter_vllm` and
`--hf-overrides '{"text_config": {"loop_num_passes": 1, "loop_share_cache": true}}'`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEMPLATES = [
    "Compute ({a} * {b} + {c}) mod {d}. Give the final integer.",
    "What is the greatest common divisor of {a} * {b} and {c} * {d}? Give the final integer.",
    ("How many integers between {a} and {a} + {b} inclusive are divisible by neither 3 nor 7? "
     "Give the final integer."),
    "Find the sum of the digits of {a} * {b} + {c} * {d}. Give the final integer.",
]


def synthetic_prompts(n: int, seed: int = 0, effort: str = "low") -> list[dict]:
    """`n` arithmetic questions with three-digit operands (so that prompts built from
    one template have the same token length and can be sampled in one batch)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a, b, c, d = (rng.randrange(101, 999) for _ in range(4))
        q = TEMPLATES[i % len(TEMPLATES)].format(a=a, b=b, c=c, d=d)
        out.append({"id": f"syn-{seed}-{i:04d}", "messages": [{"role": "user", "content": q}],
                    "reasoning_effort": effort})
    return out


def gen_prompts(a):
    rows = synthetic_prompts(a.n, a.seed, a.effort)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} prompts -> {a.out}")


def train(a):
    from rsi.train.loop_sd import train_loop_sd

    m = train_loop_sd(
        a.data, a.out_dir, base=a.base, student_passes=a.student_passes,
        teacher_passes=a.teacher_passes, teacher=a.teacher, rounds=a.rounds, steps=a.steps,
        heldout_path=a.heldout, n_heldout=a.n_heldout, rank=a.rank, alpha=a.alpha, lr=a.lr,
        batch_size=a.batch_size, grad_accum=a.grad_accum, max_batch_tokens=a.max_batch_tokens,
        max_seq_len=a.max_seq_len, max_output_tokens=a.max_output_tokens, top_k=a.top_k or None,
        warmup_steps=a.warmup_steps, schedule=a.schedule, seed=a.seed, init_adapter=a.init_adapter,
        teacher_adapter=a.teacher_adapter, gen_max_new_tokens=a.gen_max_new_tokens,
        gen_temperature=a.gen_temperature, samples_per_prompt=a.samples_per_prompt,
        gen_batch_rows=a.gen_batch_rows, regenerate=a.regenerate,
        cache_teacher=not a.no_teacher_cache, allow_privileged=a.allow_privileged,
        gc_keep_layers=None if a.gc_keep_layers == "unset" else a.gc_keep_layers)
    print("TRAIN_JSON " + json.dumps({k: v for k, v in m.items() if k != "loss_curve"}, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("gen-prompts")
    p.add_argument("out")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--effort", default="low")
    p.set_defaults(fn=gen_prompts)

    p = sub.add_parser("train")
    p.add_argument("data", help="JSONL of rollouts and/or prompts")
    p.add_argument("out_dir", help="receives adapter/, metrics.json, serve_reference.json")
    p.add_argument("--base", default="thinkingmachines/TML-d24-varloop-research")
    p.add_argument("--student-passes", type=int, default=1)
    p.add_argument("--teacher-passes", type=int, default=3)
    p.add_argument("--teacher", default="base", choices=["base", "snapshot", "live"],
                   help="base: adapter disabled in the teacher forward (default); snapshot: frozen copy "
                        "of the student's adapter at the start of each round (LoOPSD-style); live: the "
                        "current student weights, stop-gradient")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--steps", type=int, default=200, help="optimiser steps per round (0 = evaluate only)")
    p.add_argument("--heldout", default=None, help="JSONL of held-out rollouts/prompts")
    p.add_argument("--n-heldout", type=int, default=0, help="split this many records off DATA instead")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=None, help="default: equal to the rank")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-batch-tokens", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--max-output-tokens", type=int, default=None)
    p.add_argument("--top-k", type=int, default=256, help="0 = exact full-vocabulary KL")
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--schedule", default="cosine", choices=["cosine", "linear", "constant"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-adapter", default=None, help="PEFT adapter dir the student starts from")
    p.add_argument("--teacher-adapter", default=None,
                   help="with --teacher snapshot: frozen PEFT adapter used as the round-1 teacher")
    p.add_argument("--gen-max-new-tokens", type=int, default=512)
    p.add_argument("--gen-temperature", type=float, default=1.0)
    p.add_argument("--samples-per-prompt", type=int, default=1)
    p.add_argument("--gen-batch-rows", type=int, default=16)
    p.add_argument("--regenerate", action="store_true",
                   help="from round 2 on, re-sample given rollouts' prompts from the updated student")
    p.add_argument("--no-teacher-cache", action="store_true")
    p.add_argument("--allow-privileged", action="store_true",
                   help="accept rollouts whose teacher prompt differs from the student's (OPSD + loop)")
    p.add_argument("--gc-keep-layers", default="0",
                   help="UNSLOTH_GC_KEEP_LAYERS: 0 = lowest VRAM (default), K, max, auto, or 'unset'")
    p.set_defaults(fn=train)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
