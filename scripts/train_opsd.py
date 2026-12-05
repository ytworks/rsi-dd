"""On-policy self-distillation of a LoRA adapter (rsi.train.opsd). Run in the training image:

    TRAIN_GPUS=7 docker compose --env-file .env.example -f docker/compose.yaml --profile train \
        run --rm train python scripts/train_opsd.py /data/.../rollouts.jsonl /data/ckpt/NAME --steps 200
"""
from __future__ import annotations

import argparse
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rollouts", help="JSONL of student rollouts (see rsi/train/data.py)")
    ap.add_argument("out_dir", help="receives adapter/ and metrics.json")
    ap.add_argument("--base", default="unsloth/Inkling-2-Mini")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None, help="default: equal to the rank")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=200, help="optimiser steps (0 = evaluate only)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-batch-tokens", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--max-output-tokens", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=256, help="0 = exact full-vocabulary divergence")
    ap.add_argument("--divergence", default="reverse_kl", choices=["reverse_kl", "jsd"],
                    help="per-token loss: reverse KL(student || teacher), or the generalized Jensen-Shannon "
                         "divergence JSD_beta = beta*KL(T||M) + (1-beta)*KL(S||M), M = beta*T + (1-beta)*S")
    ap.add_argument("--jsd-beta", type=float, default=0.5, help="beta of --divergence jsd, in (0, 1)")
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "linear", "constant"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapter", default=None, help="PEFT adapter dir the student starts from")
    ap.add_argument("--teacher-adapter", default=None,
                    help="frozen PEFT adapter used as teacher (default: base model, adapter disabled)")
    ap.add_argument("--teacher-cache-dir", default=None,
                    help="keep the teacher's top-K targets per rollout here so later epochs skip the "
                         "teacher forward (needs --top-k > 0; bit-identical to no cache only at batch size 1)")
    ap.add_argument("--gc-keep-layers", default="0",
                    help="UNSLOTH_GC_KEEP_LAYERS: 0 = lowest VRAM (default), K, max, auto, "
                         "or 'unset' for Unsloth's default (fills free VRAM)")
    ap.add_argument("--with-experts", action="store_true",
                    help="also adapt MoE experts. NOT SERVABLE YET: vLLM cannot load such adapters")
    a = ap.parse_args()

    from rsi.train.opsd import train_opsd

    m = train_opsd(a.rollouts, a.out_dir, base=a.base, rank=a.rank, alpha=a.alpha, lr=a.lr,
                   steps=a.steps, batch_size=a.batch_size, grad_accum=a.grad_accum,
                   max_batch_tokens=a.max_batch_tokens, max_seq_len=a.max_seq_len,
                   max_output_tokens=a.max_output_tokens, top_k=a.top_k or None,
                   divergence=a.divergence, jsd_beta=a.jsd_beta, warmup_steps=a.warmup_steps, schedule=a.schedule, seed=a.seed,
                   attention_only=not a.with_experts, init_adapter=a.init_adapter,
                   teacher_adapter=a.teacher_adapter, teacher_cache_dir=a.teacher_cache_dir,
                   gc_keep_layers=None if a.gc_keep_layers == "unset" else a.gc_keep_layers)
    print("TRAIN_JSON " + json.dumps({k: v for k, v in m.items() if k != "loss_curve"}, default=str))


if __name__ == "__main__":
    main()
