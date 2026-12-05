"""Rejection-sampling SFT (docs/PLAN.md §4.7 item 1):

    L = − Σ_t log p_θ(y*_t | x, y*_<t)

on verified solutions y*, computed only on the model's turn. The loss of an
optimiser step is the weighted token mean over ALL its examples,
Σ_i w_i Σ_t nll_it / Σ_i w_i T_i, however they are split into micro-batches
(`batch_size` x `grad_accum`): an example's weight and its number of target
tokens count in every split, including `batch_size=1`.

    python scripts/train_sft.py EXAMPLES.jsonl OUT_DIR --rank 16 --lr 2e-4 --epochs 3
"""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rsi.train import _runtime as rt
from rsi.train.data import (
    IGNORE_INDEX,
    PAD_TOKEN_ID,
    EncodedExample,
    bucket_batches,
    check_against_template,
    drop_too_long,
    encode_example,
    epoch_batches,
    load_examples,
    make_encoder,
    pad_batch,
)


def sft_batch_weight(batch: list[EncodedExample]) -> float:
    """Σ_i w_i T_i of a batch: what its weighted NLL sum is a sum over."""
    return float(sum(e.weight * e.n_target for e in batch))


def sft_batch_loss(model: Any, batch: list[EncodedExample], *, denominator: float | None = None):
    """Weighted NLL over the label positions of one padded batch, Σ_i w_i Σ_t nll_it divided by
    `denominator`; None: by this batch's own Σ_i w_i T_i (its weighted token mean). Training
    passes 1 and lets `run_loop` divide by the whole optimiser step's Σ w_i T_i
    (`sft_batch_weight`)."""
    import torch
    import torch.nn.functional as F

    dev = model.device
    ids = torch.tensor(pad_batch([e.input_ids for e in batch], PAD_TOKEN_ID), device=dev)
    labels = torch.tensor(pad_batch([e.labels for e in batch], IGNORE_INDEX), device=dev)
    w = torch.tensor([e.weight for e in batch], device=dev, dtype=torch.float32)
    mask = torch.tensor(pad_batch([[1] * len(e) for e in batch], 0), device=dev)
    logits = model(input_ids=ids, attention_mask=mask).logits
    # position t predicts token t+1; keep only label positions before the 200k-wide softmax
    tgt = labels[:, 1:]
    keep = tgt != IGNORE_INDEX
    nll = F.cross_entropy(logits[:, :-1][keep].float(), tgt[keep], reduction="none")
    tok_w = w[:, None].expand_as(tgt)[keep]
    total = (nll * tok_w).sum()
    loss = total / (tok_w.sum().clamp_min(1e-8) if denominator is None else denominator)
    return loss, int(ids.numel()), {}


def train_sft(examples_path: str | Path, out_dir: str | Path, *, base: str = rt.DEFAULT_BASE,
              rank: int = 16, alpha: int | None = None, lr: float = 2e-4,
              epochs: int = 3, max_steps: int | None = None,
              batch_size: int = 4, grad_accum: int = 1, max_batch_tokens: int | None = None,
              max_seq_len: int = 4096, warmup_steps: int = 5, schedule: str = "cosine",
              weight_decay: float = 0.0, max_grad_norm: float | None = 1.0, seed: int = 0,
              attention_only: bool = True, init_adapter: str | Path | None = None,
              gc_keep_layers: str | int | None = 0,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    """Train a LoRA adapter by SFT and save `out_dir/adapter` + `out_dir/metrics.json`.

    `max_steps` (optimiser steps) overrides `epochs`. Effective batch =
    `batch_size * grad_accum` examples; batches are length-bucketed and may be capped
    by `max_batch_tokens` (padded tokens). Examples longer than `max_seq_len` are
    dropped. `attention_only=False` also adapts the MoE experts: NOT SERVABLE YET.
    `gc_keep_layers=0` recomputes every layer in the backward pass (measured at 2,037
    tokens, batch 1: 58 GB peak, 1.2 s/step); None leaves Unsloth's default, which
    fills free VRAM (93 GB peak, 1.1 s/step) and ran out of memory at batch 4.
    Returns the metrics dict.
    """
    t_wall = time.perf_counter()
    config = {k: v for k, v in locals().items() if k not in ("log", "t_wall")}
    examples = load_examples(examples_path)
    model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, alpha=alpha,
                                     attention_only=attention_only, seed=seed,
                                     init_adapter=init_adapter, gc_keep_layers=gc_keep_layers)
    check = check_against_template(tok, examples)
    if not check.ok:
        raise RuntimeError(f"training prompts differ from the chat template: {check.mismatches[:3]}")
    encode = make_encoder(tok)
    encoded, n_dropped = drop_too_long([encode_example(e, encode) for e in examples], max_seq_len)
    if not encoded:
        raise ValueError("no training examples left")
    lengths = [len(e) for e in encoded]
    if max_steps is not None:
        idx_batches = epoch_batches(lengths, batch_size, seed=seed, n_batches=max_steps * grad_accum,
                                    max_batch_tokens=max_batch_tokens)
    else:
        idx_batches = [b for ep in range(epochs) for b in bucket_batches(
            lengths, batch_size, seed=seed * 1_000_003 + ep, max_batch_tokens=max_batch_tokens)]
    micro = [[encoded[i] for i in b] for b in idx_batches]
    log(f"SFT: {len(encoded)} examples ({n_dropped} dropped as too long), "
        f"{len(micro)} micro-batches, longest {max(lengths)} tokens")

    rt.seed_everything(seed)
    loop = rt.run_loop(model, micro, lambda b: sft_batch_loss(model, b, denominator=1.0), lr=lr,
                       grad_accum=grad_accum, warmup_steps=warmup_steps, schedule=schedule,
                       weight_decay=weight_decay, max_grad_norm=max_grad_norm, norm_fn=sft_batch_weight,
                       log=log)
    saved = rt.save_adapter(model, out_dir)
    metrics = {
        "kind": "sft", "config": config, "seed": seed, **info, **saved,
        "n_examples": len(encoded), "n_dropped_too_long": n_dropped,
        "max_len_tokens": max(lengths), "template_check": check.n_checked,
        "label_tokens": sum(e.n_target for b in micro for e in b),
        **{k: v for k, v in loop.items() if k != "curve"},
        "loss_first": loop["curve"][0]["loss"] if loop["curve"] else None,
        "loss_last": loop["curve"][-1]["loss"] if loop["curve"] else None,
        "wall_s": round(time.perf_counter() - t_wall, 1),
        "loss_curve": loop["curve"],
    }
    rt.write_metrics(out_dir, metrics)
    return metrics
