"""Rejection-sampling SFT of a LoRA adapter (rsi.train.sft). Run in the training image:

    TRAIN_GPUS=7 docker compose --env-file .env.example -f docker/compose.yaml --profile train \
        run --rm train python scripts/train_sft.py /data/.../examples.jsonl /data/ckpt/NAME
"""
from __future__ import annotations

import argparse
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("examples", help="JSONL of SFT examples (see rsi/train/data.py)")
    ap.add_argument("out_dir", help="receives adapter/ and metrics.json")
    ap.add_argument("--base", default="unsloth/Inkling-2-Mini")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None, help="default: equal to the rank")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None, help="optimiser steps; overrides --epochs")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-batch-tokens", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "linear", "constant"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapter", default=None, help="PEFT adapter dir to continue from")
    ap.add_argument("--gc-keep-layers", default="0",
                    help="UNSLOTH_GC_KEEP_LAYERS: 0 = lowest VRAM (default), K, max, auto, "
                         "or 'unset' for Unsloth's default (fills free VRAM)")
    ap.add_argument("--with-experts", action="store_true",
                    help="also adapt MoE experts. NOT SERVABLE YET: vLLM cannot load such adapters")
    a = ap.parse_args()

    from rsi.train.sft import train_sft

    m = train_sft(a.examples, a.out_dir, base=a.base, rank=a.rank, alpha=a.alpha, lr=a.lr,
                  epochs=a.epochs, max_steps=a.max_steps, batch_size=a.batch_size,
                  grad_accum=a.grad_accum, max_batch_tokens=a.max_batch_tokens,
                  max_seq_len=a.max_seq_len, warmup_steps=a.warmup_steps, schedule=a.schedule,
                  seed=a.seed, attention_only=not a.with_experts, init_adapter=a.init_adapter,
                  gc_keep_layers=None if a.gc_keep_layers == "unset" else a.gc_keep_layers)
    print("TRAIN_JSON " + json.dumps({k: v for k, v in m.items() if k != "loss_curve"}, default=str))


if __name__ == "__main__":
    main()
