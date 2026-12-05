"""Rejection-sampling SFT (docs/PLAN.md §4.7 item 1):

    L = − Σ_t log p_θ(y*_t | x, y*_<t)

on verified solutions y*, computed only on the model's turn. The loss of an
optimiser step is the weighted token mean over ALL its examples,
Σ_i w_i Σ_t nll_it / Σ_i w_i T_i, however they are split into micro-batches
(`batch_size` x `grad_accum`): an example's weight and its number of target
tokens count in every split, including `batch_size=1`.

    python scripts/train_sft.py EXAMPLES.jsonl OUT_DIR --rank 16 --lr 2e-4 --epochs 3

Memory options (`train_sft` keywords; the defaults are the measured reference of docs/compat.md):
`head` / `head_chunk` compute the LM head only at the label positions, in chunks
(`rsi.train.heads`; the same loss and gradient up to rounding, checked on the loaded model before
training); `packing=True` puts several examples in one row, only after `check_packing` has shown
on the loaded model that a packed forward gives every example the logits it gets alone (refused
otherwise; Inkling 2's short convolutions need `seq_idx` support for that, see `check_packing`).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rsi.train import _runtime as rt
from rsi.train import heads as hd
from rsi.train.data import (
    IGNORE_INDEX,
    PAD_TOKEN_ID,
    EncodedExample,
    bucket_batches,
    check_against_template,
    drop_too_long,
    encode_example,
    epoch_batches,
    epoch_packs,
    load_examples,
    make_encoder,
    pack_batches,
    pack_examples,
    pad_batch,
)


class PackingRefused(ValueError):
    """A packed forward does not give the examples the logits they get alone."""


def sft_batch_weight(batch: list[EncodedExample]) -> float:
    """Σ_i w_i T_i of a batch: what its weighted NLL sum is a sum over."""
    return float(sum(e.weight * e.n_target for e in batch))


def sft_batch_loss(model: Any, batch: list[EncodedExample], *, denominator: float | None = None,
                   head: str = "full", head_chunk: int | None = None):
    """Weighted NLL over the label positions of one padded batch, Σ_i w_i Σ_t nll_it divided by
    `denominator`; None: by this batch's own Σ_i w_i T_i (its weighted token mean). Training
    passes 1 and lets `run_loop` divide by the whole optimiser step's Σ w_i T_i
    (`sft_batch_weight`). `head` / `head_chunk`: where the LM head runs (`rsi.train.heads`)."""
    import torch
    import torch.nn.functional as F

    dev = model.device
    ids = torch.tensor(pad_batch([e.input_ids for e in batch], PAD_TOKEN_ID), device=dev)
    labels = torch.tensor(pad_batch([e.labels for e in batch], IGNORE_INDEX), device=dev)
    w = torch.tensor([e.weight for e in batch], device=dev, dtype=torch.float32)
    mask = torch.tensor(pad_batch([[1] * len(e) for e in batch], 0), device=dev)
    # position t predicts token t+1; keep only label positions before the 200k-wide softmax
    tgt = labels[:, 1:]
    keep = tgt != IGNORE_INDEX
    if hd.is_reference(head, head_chunk):
        logits = model(input_ids=ids, attention_mask=mask).logits
        nll = F.cross_entropy(logits[:, :-1][keep].float(), tgt[keep], reduction="none")
    else:  # the same positions in the same (row-major) order
        rows, cols = keep.nonzero(as_tuple=True)
        nll = hd.apply_at(model, ids, mask, rows, cols, hd.nll, extra=(tgt[keep],), head=head,
                          head_chunk=head_chunk)
    tok_w = w[:, None].expand_as(tgt)[keep]
    total = (nll * tok_w).sum()
    loss = total / (tok_w.sum().clamp_min(1e-8) if denominator is None else denominator)
    return loss, int(ids.numel()), {}


def _packed_forward(model: Any, row: Any, **kw: Any) -> Any:
    """Logits of a packed row: no attention mask, each example's own positions, its index as
    `seq_idx` (read by Inkling 2's short convolutions)."""
    import torch

    dev = model.device
    return model(input_ids=torch.tensor([row.input_ids], device=dev),
                 position_ids=torch.tensor([row.position_ids], device=dev),
                 seq_idx=torch.tensor([row.seq_idx], device=dev, dtype=torch.int32), **kw)


def sft_packed_loss(model: Any, batch: list[EncodedExample], *, denominator: float | None = None,
                    head: str = "full", head_chunk: int | None = None):
    """`sft_batch_loss` of the same examples packed into one row (`rsi.train.data.pack_examples`):
    the same sum over the same label tokens when the model keeps packed examples apart
    (`check_packing`)."""
    import torch
    import torch.nn.functional as F

    row = pack_examples(batch)
    dev = model.device
    labels = torch.tensor([row.labels], device=dev)
    tgt = labels[:, 1:]
    keep = tgt != IGNORE_INDEX
    tok_w = torch.tensor([row.weights], device=dev, dtype=torch.float32)[:, 1:][keep]
    if hd.is_reference(head, head_chunk):
        logits = _packed_forward(model, row).logits
        nll = F.cross_entropy(logits[:, :-1][keep].float(), tgt[keep], reduction="none")
    else:
        rows, cols = keep.nonzero(as_tuple=True)
        fwd = {"position_ids": torch.tensor([row.position_ids], device=dev),
               "seq_idx": torch.tensor([row.seq_idx], device=dev, dtype=torch.int32)}
        nll = hd.apply_at(model, torch.tensor([row.input_ids], device=dev), None, rows, cols, hd.nll,
                          extra=(tgt[keep],), head=head, head_chunk=head_chunk, **fwd)
    total = (nll * tok_w).sum()
    loss = total / (tok_w.sum().clamp_min(1e-8) if denominator is None else denominator)
    return loss, len(row), {}


def check_packing(model: Any, docs: Sequence[Sequence[int]], *, atol: float = 1e-3,
                  pad_factor: float = 4.0) -> dict[str, Any]:
    """Whether packing these token sequences into one row gives each the logits it gets alone, on
    the loaded model, no gradients. The yardstick is right padding, which every padded batch
    already relies on: the packed row may differ from the separate forwards by at most
    `pad_factor` times the largest difference that padding the same sequences into one batch
    makes, or `atol` (logit units) if that is larger. A forward that raises counts as refused.

    Inkling 2 under Transformers 5.25.1 (measured on a tiny random config on the CPU): the
    attention masks separate packed sequences by their positions and the relative position bias
    only sees distances inside a sequence, but the short convolutions of the key / value
    projections mix the last tokens of one sequence into the first of the next unless they get
    `seq_idx`, and the reference convolution refuses `seq_idx` without the `causal_conv1d` kernel
    — so packing is refused there; on a GPU it depends on that kernel. Returns {"ok", "reason",
    "max_abs_diff_packed", "max_abs_diff_padded", "tokens"}."""
    import torch

    from rsi.train.data import PackedRow

    docs = [list(d) for d in docs if len(d)]
    if len(docs) < 2:
        raise ValueError("check_packing needs at least two non-empty sequences")
    was_training = model.training
    model.eval()
    dev = model.device
    out: dict[str, Any] = {"tokens": sum(map(len, docs))}
    try:
        with torch.no_grad():
            alone = [model(input_ids=torch.tensor([d], device=dev)).logits[0].float() for d in docs]
            ids = torch.tensor(pad_batch(docs, PAD_TOKEN_ID), device=dev)
            mask = torch.tensor(pad_batch([[1] * len(d) for d in docs], 0), device=dev)
            padded = model(input_ids=ids, attention_mask=mask).logits.float()
            pad_diff = max(float((padded[k, :len(d)] - alone[k]).abs().max()) for k, d in enumerate(docs))
            out["max_abs_diff_padded"] = pad_diff
            row = PackedRow(tuple(t for d in docs for t in d), (), tuple(p for d in docs for p in range(len(d))),
                            tuple(k for k, d in enumerate(docs) for _ in d), ())
            try:
                packed = _packed_forward(model, row).logits[0].float()
            except Exception as e:  # noqa: BLE001 - whatever the model refuses, packing is refused
                return out | {"ok": False, "max_abs_diff_packed": None,
                              "reason": f"the packed forward raised {type(e).__name__}: {e}"}
    finally:
        model.train(was_training)
    starts = [sum(len(d) for d in docs[:k]) for k in range(len(docs))]
    diff = max(float((packed[s:s + len(d)] - a).abs().max()) for s, d, a in zip(starts, docs, alone))
    tol = max(atol, pad_factor * pad_diff)
    out["max_abs_diff_packed"] = diff
    ok = diff <= tol
    return out | {"ok": ok, "reason": None if ok else
                  f"packed logits differ from the separate forwards by {diff:.3g} (tolerance {tol:.3g})"}


def train_sft(examples_path: str | Path, out_dir: str | Path, *, base: str = rt.DEFAULT_BASE,
              rank: int = 16, alpha: int | None = None, lr: float = 2e-4,
              epochs: int = 3, max_steps: int | None = None,
              batch_size: int = 4, grad_accum: int = 1, max_batch_tokens: int | None = None,
              max_seq_len: int = 4096, warmup_steps: int = 5, schedule: str = "cosine",
              weight_decay: float = 0.0, max_grad_norm: float | None = 1.0, seed: int = 0,
              attention_only: bool = True, init_adapter: str | Path | None = None,
              gc_keep_layers: str | int | None = 0, lora_modules: Sequence[str] | None = None,
              lora_layers: Sequence[int] | None = None, gradient_checkpointing: str | bool = "unsloth",
              head: str = "full", head_chunk: int | None = None, packing: bool = False,
              reuse_base: bool = False, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Train a LoRA adapter by SFT and save `out_dir/adapter` + `out_dir/metrics.json`.

    `max_steps` (optimiser steps) overrides `epochs`. Effective batch =
    `batch_size * grad_accum` examples; batches are length-bucketed and may be capped
    by `max_batch_tokens` (padded tokens). Examples longer than `max_seq_len` are
    dropped. `attention_only=False` also adapts the MoE experts: NOT SERVABLE YET.
    `gc_keep_layers=0` recomputes every layer in the backward pass (measured at 2,037
    tokens, batch 1: 58 GB peak, 1.2 s/step); None leaves Unsloth's default, which
    fills free VRAM (93 GB peak, 1.1 s/step) and ran out of memory at batch 4.
    `lora_modules`, `lora_layers`, `gradient_checkpointing`, `reuse_base`: as in
    `rsi.train._runtime.load_model`. `head` / `head_chunk`: where the LM head runs
    (`rsi.train.heads`; verified against the reference on the first batch).
    `packing=True`: a micro-batch is one row of whole examples of up to `max_batch_tokens`
    (default `max_seq_len`) tokens instead of `batch_size` padded rows; refused
    (`PackingRefused`, before any step) unless `check_packing` passes on the loaded model.
    Returns the metrics dict.
    """
    t_wall = time.perf_counter()
    config = {k: v for k, v in locals().items() if k not in ("log", "t_wall")}
    hd.check_head(head, head_chunk)
    examples = load_examples(examples_path)
    model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, alpha=alpha,
                                     attention_only=attention_only, seed=seed,
                                     init_adapter=init_adapter, gc_keep_layers=gc_keep_layers,
                                     **rt.lora_options(lora_modules, lora_layers, gradient_checkpointing,
                                                       reuse_base))
    check = check_against_template(tok, examples)
    if not check.ok:
        raise RuntimeError(f"training prompts differ from the chat template: {check.mismatches[:3]}")
    encode = make_encoder(tok)
    encoded, n_dropped = drop_too_long([encode_example(e, encode) for e in examples], max_seq_len)
    if not encoded:
        raise ValueError("no training examples left")
    lengths = [len(e) for e in encoded]
    extra: dict[str, Any] = {}
    if packing:
        row_tokens = max_batch_tokens or max_seq_len
        probe = [list(e.input_ids) for e in sorted(encoded, key=len)[:4]]
        verdict = check_packing(model, probe) if len(probe) >= 2 else {"ok": True, "reason": None}
        extra["packing_check"] = verdict
        if not verdict["ok"]:
            raise PackingRefused(f"packing refused: {verdict['reason']}")
        if max_steps is not None:
            idx_batches = epoch_packs(lengths, row_tokens, seed=seed, n_batches=max_steps * grad_accum)
        else:
            idx_batches = [b for ep in range(epochs) for b in pack_batches(
                lengths, row_tokens, seed=seed * 1_000_003 + ep)]
    elif max_steps is not None:
        idx_batches = epoch_batches(lengths, batch_size, seed=seed, n_batches=max_steps * grad_accum,
                                    max_batch_tokens=max_batch_tokens)
    else:
        idx_batches = [b for ep in range(epochs) for b in bucket_batches(
            lengths, batch_size, seed=seed * 1_000_003 + ep, max_batch_tokens=max_batch_tokens)]
    micro = [[encoded[i] for i in b] for b in idx_batches]
    log(f"SFT: {len(encoded)} examples ({n_dropped} dropped as too long), "
        f"{len(micro)} {'packed rows' if packing else 'micro-batches'}, longest {max(lengths)} tokens")
    loss_of = sft_packed_loss if packing else sft_batch_loss
    if not hd.is_reference(head, head_chunk):
        extra["head_check"] = _verify_head(model, micro[0], head, head_chunk, packing)

    rt.seed_everything(seed)
    loop = rt.run_loop(model, micro,
                       lambda b: loss_of(model, b, denominator=1.0, head=head, head_chunk=head_chunk), lr=lr,
                       grad_accum=grad_accum, warmup_steps=warmup_steps, schedule=schedule,
                       weight_decay=weight_decay, max_grad_norm=max_grad_norm, norm_fn=sft_batch_weight,
                       log=log)
    saved = rt.save_adapter(model, out_dir)
    metrics = {
        "kind": "sft", "config": config, "seed": seed, **info, **saved, **extra,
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


def _verify_head(model: Any, batch: list[EncodedExample], head: str, head_chunk: int | None, packed: bool) -> dict:
    """`rsi.train.heads.verify_head` on the label positions of the first micro-batch."""
    import torch

    dev = model.device
    if packed:
        row = pack_examples(batch)
        ids, mask = torch.tensor([row.input_ids], device=dev), None
        labels = torch.tensor([row.labels], device=dev)
        fwd = {"position_ids": torch.tensor([row.position_ids], device=dev),
               "seq_idx": torch.tensor([row.seq_idx], device=dev, dtype=torch.int32)}
    else:
        ids = torch.tensor(pad_batch([e.input_ids for e in batch], PAD_TOKEN_ID), device=dev)
        mask = torch.tensor(pad_batch([[1] * len(e) for e in batch], 0), device=dev)
        labels = torch.tensor(pad_batch([e.labels for e in batch], IGNORE_INDEX), device=dev)
        fwd = {}
    rows, cols = (labels[:, 1:] != IGNORE_INDEX).nonzero(as_tuple=True)
    return hd.verify_head(model, ids, mask, rows, cols, head=head, head_chunk=head_chunk, **fwd)
