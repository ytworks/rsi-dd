"""Domain-adaptive continued pretraining (DAPT; dev instruction 1/2 step 4, Gururangan et al. 2020):

    L = − Σ_t log p_θ(x_t | x_<t)

over every token of the domain's licensed training documents, cut into windows of `max_seq_len`
tokens, on the same attention LoRA as SFT (servable). It is the first phase of the TRAIN loss
`dapt_then_sft`: when the knowledge the domain needs is not in the weights, the verified
self-generated examples are then learnt on top of an adapter that has read the documents. It is a
separate arm, compared with plain SFT on the same budget; it is adopted only where it is measured
on Inkling to help (`configs/experiments/E11.yaml`).

The documents are plain text (no chat template, no special tokens added), one JSON object per line:
``{"id": ..., "text": ...}``. A window shorter than `min_tokens` is dropped. The loss of an optimiser
step is the token mean over all its windows, like SFT's (`rsi.train.sft.sft_batch_loss`).

    python -m rsi.train.dapt DOCS.jsonl OUT_DIR --rank 16 --lr 1e-4 --epochs 1
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rsi.train import _runtime as rt
from rsi.train import heads as hd
from rsi.train.data import EncodedExample, bucket_batches, epoch_batches, make_encoder
from rsi.train.sft import sft_batch_loss, sft_batch_weight

MIN_TOKENS = 16


def load_documents(path: str | Path) -> list[tuple[str, str]]:
    """(id, text) of every line of a JSONL file of documents."""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        if not isinstance(d.get("text"), str):
            raise ValueError(f"{path}:{n}: a document needs 'text'")
        out.append((str(d.get("id", n)), d["text"]))
    return out


def document_windows(docs: Sequence[tuple[str, str]], encode: Callable[[str], list[int]], max_seq_len: int,
                     min_tokens: int = MIN_TOKENS) -> list[EncodedExample]:
    """Each document's tokens in consecutive windows of at most `max_seq_len`, every token a target
    (the first of a window has no context and is not predicted). Windows below `min_tokens` are dropped."""
    if max_seq_len < 2:
        raise ValueError("max_seq_len must be at least 2")
    out = []
    for doc_id, text in docs:
        ids = encode(text)
        for k, start in enumerate(range(0, len(ids), max_seq_len)):
            w = tuple(ids[start:start + max_seq_len])
            if len(w) >= max(2, min_tokens):
                out.append(EncodedExample(input_ids=w, labels=w, n_prompt=0, id=f"{doc_id}#{k}"))
    return out


def train_dapt(docs_path: str | Path, out_dir: str | Path, *, base: str = rt.DEFAULT_BASE,
               rank: int = 16, alpha: int | None = None, lr: float = 1e-4,
               epochs: int = 1, max_steps: int | None = None, batch_size: int = 4, grad_accum: int = 1,
               max_batch_tokens: int | None = None, max_seq_len: int = 2048, warmup_steps: int = 5,
               schedule: str = "cosine", weight_decay: float = 0.0, max_grad_norm: float | None = 1.0,
               seed: int = 0, attention_only: bool = True, init_adapter: str | Path | None = None,
               gc_keep_layers: str | int | None = 0, lora_modules: Sequence[str] | None = None,
               lora_layers: Sequence[int] | None = None, gradient_checkpointing: str | bool = "unsloth",
               head: str = "full", head_chunk: int | None = None, reuse_base: bool = False,
               min_tokens: int = MIN_TOKENS, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Continued pretraining of a LoRA adapter on the documents of `docs_path`; saves `out_dir/adapter`
    and `out_dir/metrics.json` like `train_sft` and returns the metrics. Options as in `train_sft`."""
    t_wall = time.perf_counter()
    config = {k: v for k, v in locals().items() if k not in ("log", "t_wall")}
    hd.check_head(head, head_chunk)
    docs = load_documents(docs_path)
    if not docs:
        raise ValueError("no documents to train on")
    model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, alpha=alpha,
                                     attention_only=attention_only, seed=seed, init_adapter=init_adapter,
                                     gc_keep_layers=gc_keep_layers,
                                     **rt.lora_options(lora_modules, lora_layers, gradient_checkpointing, reuse_base))
    windows = document_windows(docs, make_encoder(tok), max_seq_len, min_tokens)
    if not windows:
        raise ValueError(f"no document window of at least {min_tokens} tokens")
    lengths = [len(w) for w in windows]
    if max_steps is not None:
        idx_batches = epoch_batches(lengths, batch_size, seed=seed, n_batches=max_steps * grad_accum,
                                    max_batch_tokens=max_batch_tokens)
    else:
        idx_batches = [b for ep in range(epochs) for b in bucket_batches(
            lengths, batch_size, seed=seed * 1_000_003 + ep, max_batch_tokens=max_batch_tokens)]
    micro = [[windows[i] for i in b] for b in idx_batches]
    log(f"DAPT: {len(docs)} documents, {len(windows)} windows of up to {max_seq_len} tokens, "
        f"{len(micro)} micro-batches")
    rt.seed_everything(seed)
    loop = rt.run_loop(model, micro,
                       lambda b: sft_batch_loss(model, b, denominator=1.0, head=head, head_chunk=head_chunk), lr=lr,
                       grad_accum=grad_accum, warmup_steps=warmup_steps, schedule=schedule,
                       weight_decay=weight_decay, max_grad_norm=max_grad_norm, norm_fn=sft_batch_weight, log=log)
    saved = rt.save_adapter(model, out_dir)
    metrics = {
        "kind": "dapt", "config": config, "seed": seed, **info, **saved,
        "n_documents": len(docs), "n_windows": len(windows), "tokens": sum(lengths),
        "label_tokens": sum(w.n_target for b in micro for w in b),
        **{k: v for k, v in loop.items() if k != "curve"},
        "loss_first": loop["curve"][0]["loss"] if loop["curve"] else None,
        "loss_last": loop["curve"][-1]["loss"] if loop["curve"] else None,
        "wall_s": round(time.perf_counter() - t_wall, 1), "loss_curve": loop["curve"],
    }
    rt.write_metrics(out_dir, metrics)
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.train.dapt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs")
    ap.add_argument("out_dir")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    m = train_dapt(a.docs, a.out_dir, rank=a.rank, lr=a.lr, epochs=a.epochs, max_steps=a.max_steps,
                   max_seq_len=a.max_seq_len, batch_size=a.batch_size, seed=a.seed)
    print(json.dumps({k: v for k, v in m.items() if k != "loss_curve"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
