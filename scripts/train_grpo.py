"""One GRPO/DAPO round on a LoRA adapter (rsi.train.grpo). Run in the training image:

    TRAIN_GPUS=7 docker compose --env-file .env.example -f docker/compose.yaml --profile train \
        run --rm train python scripts/train_grpo.py /data/.../rollouts.jsonl /data/ckpt/NAME --steps 25

The rollouts must have been sampled from the base model plus --init-adapter (the
base alone without it). Self-revision training (SD-Zero phase 1) has no script of
its own: `python -m rsi.train.srt RECORDS.jsonl EXAMPLES.jsonl` writes SFT
examples for scripts/train_sft.py.
"""
from __future__ import annotations

import argparse
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rollouts", help="JSONL of scored rollouts, grouped by task (see rsi/train/grpo.py)")
    ap.add_argument("out_dir", help="receives adapter/ and metrics.json")
    ap.add_argument("--base", default="unsloth/Inkling-2-Mini")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None, help="default: equal to the rank")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=25, help="optimiser steps of this round")
    ap.add_argument("--batch-size", type=int, default=1, help="rollouts per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=8, help="micro-batches per optimiser step")
    ap.add_argument("--max-batch-tokens", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--adv-eps", type=float, default=1e-4)
    ap.add_argument("--min-reward-spread", type=float, default=0.0,
                    help="drop groups whose rewards differ by no more than this (0: only equal rewards)")
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--schedule", default="constant", choices=["cosine", "linear", "constant"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapter", default=None,
                    help="PEFT adapter dir the round starts from: the policy that sampled the rollouts")
    ap.add_argument("--gc-keep-layers", default="0",
                    help="UNSLOTH_GC_KEEP_LAYERS: 0 = lowest VRAM (default), K, max, auto, "
                         "or 'unset' for Unsloth's default (fills free VRAM)")
    ap.add_argument("--with-experts", action="store_true",
                    help="also adapt MoE experts. NOT SERVABLE YET: vLLM cannot load such adapters")
    a = ap.parse_args()

    from rsi.train.grpo import train_grpo

    m = train_grpo(a.rollouts, a.out_dir, base=a.base, init_adapter=a.init_adapter, steps=a.steps, lr=a.lr,
                   seed=a.seed, rank=a.rank, alpha=a.alpha, clip_low=a.clip_low, clip_high=a.clip_high,
                   max_seq_len=a.max_seq_len, max_batch_tokens=a.max_batch_tokens,
                   gc_keep_layers=None if a.gc_keep_layers == "unset" else a.gc_keep_layers,
                   attention_only=not a.with_experts, batch_size=a.batch_size, grad_accum=a.grad_accum,
                   adv_eps=a.adv_eps, min_reward_spread=a.min_reward_spread,
                   warmup_steps=a.warmup_steps, schedule=a.schedule)
    print("TRAIN_JSON " + json.dumps({k: v for k, v in m.items() if k != "loss_curve"}, default=str))


if __name__ == "__main__":
    main()
