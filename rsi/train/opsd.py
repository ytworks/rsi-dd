"""On-policy self-distillation (docs/PLAN.md §4.7 item 2).

For a student rollout y ~ p_θ(·|x) and a privileged context c (e.g. a verified
solution placed in the teacher's prompt):

    L = (1/T) Σ_t KL( p_θ(·|x, y_<t) ‖ sg[ p_teacher(·|x, c, y_<t) ] )

The teacher is the SAME base weights in the same process — with the adapter
disabled, or with a frozen earlier adapter — run by teacher forcing on the
student's tokens under `no_grad`. One copy of the base, two forward passes.

The KL is approximated on the teacher's top-K tokens plus one bucket holding all
remaining probability mass (K=256 by default). That is the KL between the two
coarsened distributions, so it never exceeds the exact KL and equals it when K is
the vocabulary size; `top_k=None` computes the exact full-vocabulary KL.

Teacher targets can be kept on disk (`TeacherCache`, `teacher_cache_dir`; off by
default; docs/PLAN.md §6.1 "Teacher Logit Cache"): the teacher is frozen, so its
top-K targets for a rollout never change and later passes over the same rollouts
skip the teacher forward.

    python scripts/train_opsd.py ROLLOUTS.jsonl OUT_DIR --steps 200
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rsi.train import _runtime as rt
from rsi.train.data import (
    PAD_TOKEN_ID,
    EncodedRollout,
    check_against_template,
    drop_too_long,
    encode_rollout,
    epoch_batches,
    load_rollouts,
    make_encoder,
    pad_batch,
)

DEFAULT_TOP_K = 256


# ---------------------------------------------------------------- pure reference

def _log_softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    lse = m + math.log(sum(math.exp(x - m) for x in logits))
    return [x - lse for x in logits]


def kl_topk_tail_reference(student_logits: Sequence[float], teacher_logits: Sequence[float],
                           top_k: int | None = DEFAULT_TOP_K) -> float:
    """Pure-Python definition of the loss for one position (used to test the torch
    implementation). KL(student ‖ teacher) over the teacher's top-K tokens plus one
    tail bucket; exact when `top_k` is None or >= the vocabulary size."""
    s, t = _log_softmax(student_logits), _log_softmax(teacher_logits)
    v = len(s)
    if top_k is None or top_k >= v:
        return sum(math.exp(a) * (a - b) for a, b in zip(s, t))
    order = sorted(range(v), key=lambda i: (-t[i], i))
    top, rest = order[:top_k], order[top_k:]
    kl = sum(math.exp(s[i]) * (s[i] - t[i]) for i in top)
    s_tail, t_tail = sum(math.exp(s[i]) for i in rest), sum(math.exp(t[i]) for i in rest)
    if s_tail > 0.0:
        kl += s_tail * (math.log(s_tail) - math.log(t_tail))
    return kl


# ---------------------------------------------------------------- torch

def teacher_topk(teacher_logits: Any, top_k: int | None = DEFAULT_TOP_K):
    """(N, V) teacher logits -> (indices (N, K), top log-probs (N, K), tail log-prob (N,)).
    This triple is all the student loss needs, so it can be cached per rollout.
    With `top_k=None` the full log-prob matrix is returned as (None, logp, None)."""
    import torch

    logp = torch.log_softmax(teacher_logits.float(), dim=-1)
    if top_k is None or top_k >= logp.shape[-1]:
        return None, logp, None
    top, idx = logp.topk(top_k, dim=-1)
    tail = logp.scatter(-1, idx, float("-inf")).logsumexp(-1)
    return idx, top, tail


def kl_from_teacher(student_logits: Any, idx: Any, t_top: Any, t_tail: Any) -> Any:
    """Per-position KL(student ‖ teacher), shape (N,), from `teacher_topk` output."""
    import torch

    def term(s, t):  # p_s * (log p_s - log p_t), with 0 where p_s = 0
        v = s.exp() * (s - t)
        return torch.where(torch.isfinite(s), v, torch.zeros_like(v))

    s_logp = torch.log_softmax(student_logits.float(), dim=-1)
    if idx is None:
        return term(s_logp, t_top).sum(-1)
    s_top = s_logp.gather(-1, idx)
    s_tail = s_logp.scatter(-1, idx, float("-inf")).logsumexp(-1)
    return term(s_top, t_top).sum(-1) + term(s_tail, t_tail)


def kl_topk_tail(student_logits: Any, teacher_logits: Any, top_k: int | None = DEFAULT_TOP_K) -> Any:
    """Per-position KL(student ‖ teacher), shape (N,). Gradients flow to the student only."""
    idx, t_top, t_tail = teacher_topk(teacher_logits.detach(), top_k)
    return kl_from_teacher(student_logits, idx, t_top, t_tail)


class TeacherCache:
    """Directory of teacher targets: the `teacher_topk` triple of one rollout per file.

    A file is named by the SHA-256 of what its content depends on: `teacher` (a
    string that identifies the teacher weights), `top_k`, and the rollout's teacher
    input tokens and positions. A changed teacher, K, prompt or rollout therefore
    reads as a miss, never as a stale hit; the rollout id is kept in the file's
    metadata only.

    Tensors are stored as computed (float32 log-probs; indices as int32, read back
    as int64), so a read returns exactly what was written: 8 bytes per kept token,
    about 2 kB per rollout token at K=256. Files are written atomically.
    """

    FORMAT = 1

    def __init__(self, cache_dir: str | Path, *, teacher: str, top_k: int | None):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.teacher, self.top_k = teacher, top_k
        self.hits = self.misses = self.written = 0  # rollouts read / computed / stored

    def path(self, r: EncodedRollout) -> Path:
        key = json.dumps([self.FORMAT, self.teacher, self.top_k, r.n_teacher_prompt, r.n_output,
                          list(r.teacher_ids)])
        return self.dir / f"{hashlib.sha256(key.encode()).hexdigest()}.safetensors"

    def has(self, r: EncodedRollout) -> bool:
        return self.path(r).is_file()

    def get(self, r: EncodedRollout, device: Any = None):
        """The stored (indices, top log-probs, tail log-prob) of `r`, or None."""
        import torch
        from safetensors.torch import load_file

        path = self.path(r)
        if not path.is_file():
            return None
        t = load_file(str(path))
        idx, top, tail = t.get("idx"), t["top"], t.get("tail")
        if top.shape[0] != r.n_output or (idx is None) != (tail is None):
            raise RuntimeError(f"teacher cache file {path} does not match its rollout")
        if idx is not None:
            idx = idx.to(torch.long)
        return tuple(x if x is None or device is None else x.to(device) for x in (idx, top, tail))

    def put(self, r: EncodedRollout, idx: Any, top: Any, tail: Any) -> None:
        import torch
        from safetensors.torch import save_file

        tensors = {"top": top.detach().cpu().contiguous()}
        if idx is not None:
            tensors["idx"] = idx.detach().to("cpu", torch.int32).contiguous()
            tensors["tail"] = tail.detach().cpu().contiguous()
        path = self.path(r)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        save_file(tensors, str(tmp), metadata={"id": r.id, "teacher": self.teacher,
                                               "top_k": str(self.top_k)})
        os.replace(tmp, path)
        self.written += 1

    def stats(self) -> dict[str, Any]:
        return {"dir": str(self.dir), "teacher": self.teacher, "top_k": self.top_k,
                "hits": self.hits, "misses": self.misses, "written": self.written}


def _split_targets(batch: Sequence[EncodedRollout], targets: tuple) -> list[tuple]:
    """Cut the targets of a batch (rows ordered by rollout) into one triple per rollout."""
    idx, top, tail = targets
    out, s = [], 0
    for r in batch:
        e = s + r.n_output
        out.append((None if idx is None else idx[s:e], top[s:e], None if tail is None else tail[s:e]))
        s = e
    return out


def _cat_targets(parts: Sequence[tuple]) -> tuple:
    import torch

    idx, top, tail = zip(*parts)
    return (None if idx[0] is None else torch.cat(idx), torch.cat(top),
            None if tail[0] is None else torch.cat(tail))


def _positions(batch: list[EncodedRollout], which: str, dev: Any):
    import torch

    rows = [i for i, r in enumerate(batch) for _ in range(r.n_output)]
    cols = [p for r in batch for p in getattr(r, which)]
    return torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)


def _forward_at(model: Any, seqs: list[tuple[int, ...]], rows: Any, cols: Any):
    import torch

    dev = model.device
    ids = torch.tensor(pad_batch(seqs, PAD_TOKEN_ID), device=dev)
    mask = torch.tensor(pad_batch([[1] * len(s) for s in seqs], 0), device=dev)
    return model(input_ids=ids, attention_mask=mask).logits[rows, cols]


def teacher_targets(model: Any, batch: list[EncodedRollout], *, top_k: int | None,
                    frozen_teacher: bool, cache: TeacherCache | None = None):
    """Teacher pass (no grad): top-K log-probs at every rollout position.

    With `cache`, a batch whose rollouts are all stored is read from disk and the
    forward is skipped. Otherwise the forward runs exactly as without a cache, its
    result is returned and the rollouts not yet stored are written. A stored value
    is what the teacher computed the first time it saw the rollout, so training
    with and without the cache is the same computation as long as the teacher
    forward of a rollout does not depend on its batch partners: always with
    `batch_size=1`; with larger batches the padded forward is equal in exact
    arithmetic but may differ in the last bits.
    """
    import torch

    if cache is not None:
        if cache.top_k != top_k:
            raise ValueError(f"teacher cache was built for top_k={cache.top_k}, not {top_k}")
        if all(cache.has(r) for r in batch):
            cache.hits += len(batch)
            return _cat_targets([cache.get(r, model.device) for r in batch])
    rows, cols = _positions(batch, "teacher_pos", model.device)
    with torch.no_grad(), rt.teacher_mode(model, frozen_teacher):
        out = teacher_topk(_forward_at(model, [r.teacher_ids for r in batch], rows, cols), top_k)
    if cache is not None:
        cache.misses += len(batch)
        for r, part in zip(batch, _split_targets(batch, out)):
            if not cache.has(r):
                cache.put(r, *part)
    return out


def opsd_batch_loss(model: Any, batch: list[EncodedRollout], *, top_k: int | None = DEFAULT_TOP_K,
                    frozen_teacher: bool = False, cache: TeacherCache | None = None):
    """Weighted token-mean KL over the rollout tokens of one batch:
    Σ_i w_i Σ_t KL_it / Σ_i w_i T_i. Returns (loss, input tokens, extras)."""
    import torch

    idx, t_top, t_tail = teacher_targets(model, batch, top_k=top_k, frozen_teacher=frozen_teacher,
                                         cache=cache)
    rows, cols = _positions(batch, "student_pos", model.device)
    s_logits = _forward_at(model, [r.student_ids for r in batch], rows, cols)
    kl = kl_from_teacher(s_logits, idx, t_top, t_tail)
    w = torch.tensor([r.weight for r in batch], device=kl.device, dtype=torch.float32)[rows]
    loss = (kl * w).sum() / w.sum().clamp_min(1e-8)
    n_in = sum(len(r.student_ids) + len(r.teacher_ids) for r in batch)
    return loss, n_in, {}


def evaluate_kl(model: Any, rollouts: list[EncodedRollout], *, top_k: int | None = DEFAULT_TOP_K,
                frozen_teacher: bool = False, cache: TeacherCache | None = None) -> float:
    """Token-mean KL over a whole rollout set, no gradients (unweighted)."""
    import torch

    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for r in rollouts:
            idx, t_top, t_tail = teacher_targets(model, [r], top_k=top_k, frozen_teacher=frozen_teacher,
                                                 cache=cache)
            rows, cols = _positions([r], "student_pos", model.device)
            kl = kl_from_teacher(_forward_at(model, [r.student_ids], rows, cols), idx, t_top, t_tail)
            total += float(kl.sum().item())
            n += r.n_output
    model.train(was_training)
    return total / max(1, n)


def _teacher_probe(model: Any, r: EncodedRollout, frozen_teacher: bool):
    """Teacher logits on one rollout (first 64 positions), to check after training
    that updating the student did not move the teacher."""
    import torch

    rows, cols = _positions([r], "teacher_pos", model.device)
    with torch.no_grad(), rt.teacher_mode(model, frozen_teacher):
        return _forward_at(model, [r.teacher_ids], rows[:64], cols[:64]).float().cpu()


def train_opsd(rollouts_path: str | Path, out_dir: str | Path, *, base: str = rt.DEFAULT_BASE,
               rank: int = 16, alpha: int | None = None, lr: float = 1e-4,
               steps: int = 200, batch_size: int = 1, grad_accum: int = 1,
               max_batch_tokens: int | None = None, max_seq_len: int = 4096,
               max_output_tokens: int | None = None, top_k: int | None = DEFAULT_TOP_K,
               warmup_steps: int = 5, schedule: str = "cosine", weight_decay: float = 0.0,
               max_grad_norm: float | None = 1.0, seed: int = 0, attention_only: bool = True,
               init_adapter: str | Path | None = None, teacher_adapter: str | Path | None = None,
               gc_keep_layers: str | int | None = 0, eval_kl: bool = True,
               teacher_cache_dir: str | Path | None = None,
               log: Callable[[str], None] = print) -> dict[str, Any]:
    """One OPSD round: `steps` optimiser steps on a fixed rollout set, then save
    `out_dir/adapter` + `out_dir/metrics.json`. 200 steps is one round of the plan's
    round-based scheme; the caller regenerates rollouts between rounds and passes
    the previous adapter as `init_adapter`.

    Teacher = base model with the adapter disabled, or the frozen adapter in
    `teacher_adapter` (PEFT format, same rank/alpha). `steps=0` only evaluates.
    `max_seq_len` bounds the longer of the student/teacher inputs; longer rollouts
    are dropped. `attention_only=False`: NOT SERVABLE YET. `gc_keep_layers` as in
    `train_sft` (0 = lowest VRAM; None = Unsloth's default, which fills free VRAM).
    `teacher_cache_dir` keeps the teacher targets of every rollout in that directory
    (`TeacherCache`) and reuses them, in this run and in later runs with the same
    base name, teacher adapter and `top_k`; it needs a `top_k`.
    Returns the metrics dict.
    """
    t_wall = time.perf_counter()
    config = {k: v for k, v in locals().items() if k not in ("log", "t_wall")}
    if teacher_cache_dir is not None and top_k is None:
        raise ValueError("teacher_cache_dir needs top_k: full-vocabulary targets are not cached")
    rollouts = load_rollouts(rollouts_path)
    model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, alpha=alpha,
                                     attention_only=attention_only, seed=seed,
                                     init_adapter=init_adapter, gc_keep_layers=gc_keep_layers)
    frozen = teacher_adapter is not None
    if frozen:
        rt.add_frozen_teacher(model, teacher_adapter)
    cache = None
    if teacher_cache_dir is not None:
        weights = f"adapter:{rt.tensors_sha256(teacher_adapter)}" if frozen else "base"
        cache = TeacherCache(teacher_cache_dir, teacher=f"{base}|{weights}", top_k=top_k)
    check = check_against_template(tok, rollouts)
    if not check.ok:
        raise RuntimeError(f"rollout prompts differ from the chat template: {check.mismatches[:3]}")
    encode = make_encoder(tok)
    encoded, n_dropped = drop_too_long(
        [encode_rollout(r, encode, max_output_tokens=max_output_tokens) for r in rollouts], max_seq_len)
    if not encoded:
        raise ValueError("no rollouts left")
    lengths = [len(r) for r in encoded]
    micro = [[encoded[i] for i in b] for b in epoch_batches(
        lengths, batch_size, seed=seed, n_batches=steps * grad_accum,
        max_batch_tokens=max_batch_tokens)] if steps else []
    log(f"OPSD: {len(encoded)} rollouts ({n_dropped} dropped as too long), {len(micro)} micro-batches, "
        f"longest input {max(lengths)} tokens, teacher = "
        f"{'frozen adapter' if frozen else 'base (adapter disabled)'}")

    probe_before = _teacher_probe(model, encoded[0], frozen)
    kl_before = evaluate_kl(model, encoded, top_k=top_k, frozen_teacher=frozen,
                            cache=cache) if eval_kl else None
    rt.seed_everything(seed)
    loop = rt.run_loop(
        model, micro, lambda b: opsd_batch_loss(model, b, top_k=top_k, frozen_teacher=frozen, cache=cache),
        lr=lr, grad_accum=grad_accum, warmup_steps=warmup_steps, schedule=schedule,
        weight_decay=weight_decay, max_grad_norm=max_grad_norm, log=log)
    kl_after = evaluate_kl(model, encoded, top_k=top_k, frozen_teacher=frozen,
                           cache=cache) if eval_kl else None
    drift = float((_teacher_probe(model, encoded[0], frozen) - probe_before).abs().max())
    saved = rt.save_adapter(model, out_dir)
    metrics = {
        "kind": "opsd", "config": config, "seed": seed, **info, **saved,
        "teacher": "frozen_adapter" if frozen else "base",
        "n_rollouts": len(encoded), "n_dropped_too_long": n_dropped,
        "max_len_tokens": max(lengths), "rollout_tokens": sum(r.n_output for r in encoded),
        "template_check": check.n_checked,
        "eval_kl_before": kl_before, "eval_kl_after": kl_after,
        "teacher_drift_max_abs_logit": drift,
        **{k: v for k, v in loop.items() if k != "curve"},
        "loss_first": loop["curve"][0]["loss"] if loop["curve"] else None,
        "loss_last": loop["curve"][-1]["loss"] if loop["curve"] else None,
        "wall_s": round(time.perf_counter() - t_wall, 1),
        "loss_curve": loop["curve"],
    }
    if cache is not None:
        metrics["teacher_cache"] = cache.stats()
    rt.write_metrics(out_dir, metrics)
    return metrics
