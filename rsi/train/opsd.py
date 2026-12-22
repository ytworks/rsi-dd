"""On-policy self-distillation (docs/PLAN.md §4.7 item 2).

For a student rollout y ~ p_θ(·|x) and a privileged context c (e.g. a verified
solution placed in the teacher's prompt):

    L = (1/T) Σ_t KL( p_θ(·|x, y_<t) ‖ sg[ p_teacher(·|x, c, y_<t) ] )

An optimiser step minimises the weighted token mean of that per-token loss over all the
rollouts of its micro-batches, Σ_i w_i Σ_t KL_it / Σ_i w_i T_i, so a rollout's weight and
its length count however the step is split into micro-batches.

The teacher is the SAME base weights in the same process — with the adapter
disabled, or with a frozen earlier adapter — run by teacher forcing on the
student's tokens under `no_grad`. One copy of the base, two forward passes.

The KL is approximated on the teacher's top-K tokens plus one bucket holding all
remaining probability mass (K=256 by default). That is the KL between the two
coarsened distributions, so it never exceeds the exact KL and equals it when K is
the vocabulary size; `top_k=None` computes the exact full-vocabulary KL.

`divergence="jsd"` replaces the reverse KL by the generalized Jensen-Shannon
divergence of the On-Policy Self-Distillation paper (as in GKD, Agarwal et al. 2024):

    JSD_β(p_T, p_S) = β·KL(p_T ‖ M) + (1−β)·KL(p_S ‖ M),   M = β·p_T + (1−β)·p_S

with β = `jsd_beta` (0.5 by default), on the same K+1 buckets (exact over the full
vocabulary with `top_k=None`). It is bounded by the binary entropy of β (log 2 at
β = 0.5); JSD_β/β tends to the forward KL(p_T ‖ p_S) as β → 0 and JSD_β/(1−β) to the
reverse KL as β → 1. Gradients flow to the student only, also through M.

Teacher targets can be kept on disk (`TeacherCache`, `teacher_cache_dir`; off by
default; docs/PLAN.md §6.1 "Teacher Logit Cache"): the teacher is frozen, so its
top-K targets for a rollout never change and later passes over the same rollouts
skip the teacher forward; a batch of which only some rollouts are stored runs the
teacher on the others only.

The diagnostic KL (`eval_kl_before` / `eval_kl_after`, not part of the loss) is measured on a
fixed sample of the round's rollouts stratified by length (`eval_rollouts`, 64 by default; all
of them when the round has no more), before and after the round and every `eval_every` steps;
`simulate_diagnostic` measures how often such a sample misjudges the direction of the change.

    python scripts/train_opsd.py ROLLOUTS.jsonl OUT_DIR --steps 200
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rsi.train import _runtime as rt
from rsi.train import heads as hd
from rsi.train.data import (
    PAD_TOKEN_ID,
    EncodedRollout,
    check_against_template,
    encode_rollout,
    epoch_batches,
    fit_rollouts,
    load_rollouts,
    make_encoder,
    pad_batch,
    stratified_sample,
)

DEFAULT_TOP_K = 256
DIVERGENCES = ("reverse_kl", "jsd")  # the per-token loss of `train_opsd(divergence=...)`
DEFAULT_JSD_BETA = 0.5
DEFAULT_EVAL_ROLLOUTS = 64  # the diagnostic sample (see `simulate_diagnostic`)


def check_divergence(divergence: str, jsd_beta: float, *, training: bool = False) -> None:
    """ValueError for an unknown divergence or a β outside [0, 1]. For training, β must be
    strictly inside: at β = 0 and β = 1 the JSD is identically zero (M is one of the two
    distributions and the other is weighted by 0), so nothing would be learnt."""
    if divergence not in DIVERGENCES:
        raise ValueError(f"divergence {divergence!r} is not one of {', '.join(DIVERGENCES)}")
    if divergence == "jsd":
        ok = isinstance(jsd_beta, (int, float)) and not isinstance(jsd_beta, bool)
        if ok:
            ok = 0.0 < jsd_beta < 1.0 if training else 0.0 <= jsd_beta <= 1.0
        if not ok:
            raise ValueError(f"jsd_beta must be in {'(0, 1)' if training else '[0, 1]'}, got {jsd_beta!r}")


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


def topk_tail_buckets_reference(student_logits: Sequence[float], teacher_logits: Sequence[float],
                                top_k: int | None = DEFAULT_TOP_K) -> tuple[list[float], list[float]]:
    """(student, teacher) probabilities on the buckets the loss compares them on: the
    teacher's top-K tokens, then one tail bucket with the remaining mass of each
    distribution; every token its own bucket when `top_k` is None or >= the vocabulary size."""
    s, t = _log_softmax(student_logits), _log_softmax(teacher_logits)
    ps, pt = [math.exp(x) for x in s], [math.exp(x) for x in t]
    v = len(s)
    if top_k is None or top_k >= v:
        return ps, pt
    order = sorted(range(v), key=lambda i: (-t[i], i))
    top, rest = order[:top_k], order[top_k:]
    return ([ps[i] for i in top] + [sum(ps[i] for i in rest)],
            [pt[i] for i in top] + [sum(pt[i] for i in rest)])


def _kl_probs(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(p ‖ q) of two probability vectors; a term with p = 0 is 0."""
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0.0)


def jsd_topk_tail_reference(student_logits: Sequence[float], teacher_logits: Sequence[float],
                            top_k: int | None = DEFAULT_TOP_K, beta: float = DEFAULT_JSD_BETA) -> float:
    """Pure-Python definition of the JSD loss for one position (used to test the torch
    implementation): JSD_β(p_T, p_S) = β·KL(p_T ‖ M) + (1−β)·KL(p_S ‖ M), M = β·p_T + (1−β)·p_S,
    on the buckets of `kl_topk_tail_reference`; exact when `top_k` is None or >= the
    vocabulary size. β = 0 and β = 1 give 0 (a KL weighted by 0 counts as 0)."""
    check_divergence("jsd", beta)
    ps, pt = topk_tail_buckets_reference(student_logits, teacher_logits, top_k)
    m = [beta * a + (1.0 - beta) * b for a, b in zip(pt, ps)]
    return ((beta * _kl_probs(pt, m) if beta > 0.0 else 0.0)
            + ((1.0 - beta) * _kl_probs(ps, m) if beta < 1.0 else 0.0))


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


def _bucket_logps(student_logits: Any, idx: Any, t_top: Any, t_tail: Any):
    """(student, teacher) log-probs on the buckets of `kl_from_teacher`: (N, K+1), the
    teacher's top-K tokens then the tail; (N, V) when `idx` is None. Teacher detached."""
    import torch

    s_logp = torch.log_softmax(student_logits.float(), dim=-1)
    if idx is None:
        return s_logp, t_top.detach().float()
    s_top = s_logp.gather(-1, idx)
    s_tail = s_logp.scatter(-1, idx, float("-inf")).logsumexp(-1)
    return (torch.cat([s_top, s_tail.unsqueeze(-1)], -1),
            torch.cat([t_top, t_tail.unsqueeze(-1)], -1).detach().float())


def _weighted_kl(logp: Any, log_w: float, log_m: Any) -> Any:
    """Σ w·p·(log p − log M) over the last axis, a term being 0 where w·p = 0. Such terms
    are masked before the arithmetic, so neither the value nor the gradient meets an inf."""
    import torch

    lwp = logp + log_w  # log(w·p)
    keep = torch.isfinite(lwp)
    zero = torch.zeros_like(lwp)
    lwp, logp, log_m = (torch.where(keep, x, zero) for x in (lwp, logp, log_m))
    return torch.where(keep, lwp.exp() * (logp - log_m), zero).sum(-1)


def jsd_from_teacher(student_logits: Any, idx: Any, t_top: Any, t_tail: Any,
                     beta: float = DEFAULT_JSD_BETA) -> Any:
    """Per-position JSD_β(teacher, student), shape (N,), from `teacher_topk` output:
    β·KL(p_T ‖ M) + (1−β)·KL(p_S ‖ M) with M = β·p_T + (1−β)·p_S on the same buckets as
    `kl_from_teacher`. Gradients flow to the student only (through both p_S and M)."""
    import torch

    check_divergence("jsd", beta)
    s, t = _bucket_logps(student_logits, idx, t_top, t_tail)
    log_b = math.log(beta) if beta > 0.0 else float("-inf")
    log_1mb = math.log1p(-beta) if beta < 1.0 else float("-inf")
    log_m = torch.logaddexp(t + log_b, s + log_1mb)
    return _weighted_kl(t, log_b, log_m) + _weighted_kl(s, log_1mb, log_m)


def jsd_topk_tail(student_logits: Any, teacher_logits: Any, top_k: int | None = DEFAULT_TOP_K,
                  beta: float = DEFAULT_JSD_BETA) -> Any:
    """Per-position JSD_β(teacher, student), shape (N,). Gradients flow to the student only."""
    idx, t_top, t_tail = teacher_topk(teacher_logits.detach(), top_k)
    return jsd_from_teacher(student_logits, idx, t_top, t_tail, beta)


def divergence_from_teacher(student_logits: Any, idx: Any, t_top: Any, t_tail: Any, *,
                            divergence: str = "reverse_kl", jsd_beta: float = DEFAULT_JSD_BETA) -> Any:
    """Per-position training divergence, shape (N,): `kl_from_teacher` (reverse_kl) or
    `jsd_from_teacher` (jsd), from the same teacher targets."""
    if divergence == "reverse_kl":
        return kl_from_teacher(student_logits, idx, t_top, t_tail)
    if divergence == "jsd":
        return jsd_from_teacher(student_logits, idx, t_top, t_tail, jsd_beta)
    check_divergence(divergence, jsd_beta)  # raises
    raise AssertionError(divergence)


def base_fingerprint(base: str) -> str:
    """What identifies the base weights in a cache key, without reading 20 GB: for a local
    directory, the names, sizes and modification times of its weight files and the bytes of its
    config.json; for a Hugging Face id, the commit of its cached snapshot (the hub's snapshots are
    content-addressed). "unresolved" when neither is available; the name alone then stands for it."""
    p = Path(base)
    if p.is_dir():
        h = hashlib.sha256()
        for f in sorted(p.glob("*.safetensors")):
            st = f.stat()
            h.update(f"{f.name}\0{st.st_size}\0{st.st_mtime_ns}\0".encode())
        if (p / "config.json").is_file():
            h.update((p / "config.json").read_bytes())
        return "dir:" + h.hexdigest()[:16]
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(base, "config.json")
    except Exception:  # noqa: BLE001 - no hub library or a malformed id: not resolvable
        hit = None
    return f"rev:{Path(hit).parent.name}" if isinstance(hit, str) else "unresolved"


def teacher_identity(base: str, teacher_adapter: str | Path | None) -> str:
    """The teacher's weights as `TeacherCache` keys them: the base (name and `base_fingerprint`) and
    the frozen adapter's tensor hash, or "base" for the adapter-disabled teacher."""
    weights = f"adapter:{rt.tensors_sha256(teacher_adapter)}" if teacher_adapter is not None else "base"
    return f"{base}@{base_fingerprint(base)}|{weights}"


class TeacherCache:
    """Directory of teacher targets: the `teacher_topk` triple of one rollout per file.

    A file is named by the SHA-256 of everything its content depends on: `teacher` (a string
    that identifies the teacher's weights, `teacher_identity`: the base and its snapshot, and the
    frozen adapter's hash), `passes` (the loop pass count of the teacher forward; None for a
    model without one), `top_k`, and the rollout's teacher input tokens and the positions read.
    A changed teacher, pass count, K, prompt, rollout or position therefore reads as a miss,
    never as a stale hit. The rollout id is kept in the file's metadata only, next to the teacher,
    pass count and K, which a read checks again.

    `manifest.json` records the format and every teacher identity written into the directory.
    A directory of another format is refused when opened; `compatibility()` lists the identities
    of other teachers (an earlier generation's: their files are never read for this teacher, and
    are what can be deleted when the generation moves on).

    Tensors are stored as computed (float32 log-probs; indices as int32, read back
    as int64), so a read returns exactly what was written: 8 bytes per kept token,
    about 2 kB per rollout token at K=256. Files are written atomically. `stats()` reports the
    hit rate (per rollout), the bytes and seconds read and written, and the directory's size.
    """

    FORMAT = 2
    MANIFEST = "manifest.json"

    def __init__(self, cache_dir: str | Path, *, teacher: str, top_k: int | None, passes: int | None = None):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.teacher, self.top_k, self.passes = teacher, top_k, passes
        self.hits = self.misses = self.written = 0  # rollouts read / computed / stored
        self.bytes_read = self.bytes_written = 0
        self.read_s = self.write_s = 0.0
        self.manifest = self._register()

    def identity(self) -> dict[str, Any]:
        return {"teacher": self.teacher, "top_k": self.top_k, "passes": self.passes}

    def _register(self) -> dict[str, Any]:
        path = self.dir / self.MANIFEST
        man = json.loads(path.read_text()) if path.is_file() else {"format": self.FORMAT, "teachers": []}
        if man.get("format") != self.FORMAT:
            raise ValueError(f"teacher cache {self.dir} has format {man.get('format')!r}, this code writes "
                             f"{self.FORMAT}: use another directory")
        if self.identity() not in man["teachers"]:
            man["teachers"].append(self.identity())
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(man, indent=1))
            os.replace(tmp, path)
        return man

    def compatibility(self) -> dict[str, Any]:
        """The directory's format and the other teachers whose targets it holds (as the manifest
        says now: other runs may have added theirs since this one opened it)."""
        path = self.dir / self.MANIFEST
        man = json.loads(path.read_text()) if path.is_file() else self.manifest
        return {"format": self.FORMAT, "other_teachers": [t for t in man["teachers"] if t != self.identity()]}

    def key(self, r: EncodedRollout) -> str:
        return json.dumps([self.FORMAT, self.teacher, self.passes, self.top_k, r.n_teacher_prompt, r.n_output,
                           list(r.teacher_ids), list(r.teacher_pos)])

    def path(self, r: EncodedRollout) -> Path:
        return self.dir / f"{hashlib.sha256(self.key(r).encode()).hexdigest()}.safetensors"

    def has(self, r: EncodedRollout) -> bool:
        return self.path(r).is_file()

    def get(self, r: EncodedRollout, device: Any = None):
        """The stored (indices, top log-probs, tail log-prob) of `r`, or None."""
        import torch
        from safetensors import safe_open

        path = self.path(r)
        if not path.is_file():
            return None
        t0 = time.perf_counter()
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            t = {k: f.get_tensor(k) for k in f.keys()}
        idx, top, tail = t.get("idx"), t["top"], t.get("tail")
        if top.shape[0] != r.n_output or (idx is None) != (tail is None):
            raise RuntimeError(f"teacher cache file {path} does not match its rollout")
        if (meta.get("teacher"), meta.get("top_k"), meta.get("passes")) != (
                self.teacher, str(self.top_k), str(self.passes)):
            raise RuntimeError(f"teacher cache file {path} was written for another teacher: {meta}")
        if idx is not None:
            idx = idx.to(torch.long)
        out = tuple(x if x is None or device is None else x.to(device) for x in (idx, top, tail))
        self.read_s += time.perf_counter() - t0
        self.bytes_read += path.stat().st_size
        return out

    def put(self, r: EncodedRollout, idx: Any, top: Any, tail: Any) -> None:
        import torch
        from safetensors.torch import save_file

        t0 = time.perf_counter()
        tensors = {"top": top.detach().cpu().contiguous()}
        if idx is not None:
            tensors["idx"] = idx.detach().to("cpu", torch.int32).contiguous()
            tensors["tail"] = tail.detach().cpu().contiguous()
        path = self.path(r)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        save_file(tensors, str(tmp), metadata={"id": r.id, "teacher": self.teacher, "top_k": str(self.top_k),
                                               "passes": str(self.passes), "format": str(self.FORMAT)})
        os.replace(tmp, path)
        self.written += 1
        self.bytes_written += path.stat().st_size
        self.write_s += time.perf_counter() - t0

    def stats(self) -> dict[str, Any]:
        files = list(self.dir.glob("*.safetensors"))
        looked = self.hits + self.misses
        return {"dir": str(self.dir), "teacher": self.teacher, "top_k": self.top_k, "passes": self.passes,
                "hits": self.hits, "misses": self.misses, "written": self.written,
                "hit_rate": round(self.hits / looked, 6) if looked else None,
                "bytes_read": self.bytes_read, "bytes_written": self.bytes_written,
                "read_s": round(self.read_s, 3), "write_s": round(self.write_s, 3),
                "dir_files": len(files), "dir_bytes": sum(f.stat().st_size for f in files),
                "other_teachers": len(self.compatibility()["other_teachers"])}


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


def _padded(seqs: Sequence[Sequence[int]], dev: Any):
    """(input ids, attention mask) of right-padded sequences."""
    import torch

    return (torch.tensor(pad_batch(seqs, PAD_TOKEN_ID), device=dev),
            torch.tensor(pad_batch([[1] * len(s) for s in seqs], 0), device=dev))


def _passes(model: Any) -> int | None:
    """The loop pass count the model's forward runs with (Inkling 2: 3), None for a model without one."""
    from rsi.train import loop_utils as lu

    try:
        return lu.get_passes(model)
    except (TypeError, AttributeError):
        return None


def _forward_at(model: Any, seqs: list[tuple[int, ...]], rows: Any, cols: Any):
    import torch

    dev = model.device
    ids = torch.tensor(pad_batch(seqs, PAD_TOKEN_ID), device=dev)
    mask = torch.tensor(pad_batch([[1] * len(s) for s in seqs], 0), device=dev)
    return model(input_ids=ids, attention_mask=mask).logits[rows, cols]


def _apply_at(model: Any, seqs: list[tuple[int, ...]], rows: Any, cols: Any, fn: Callable[..., Any],
              extra: Sequence[Any] = (), *, head: str = "full", head_chunk: int | None = None):
    """`fn(logits at (rows, cols), *extra)` of a padded batch; with the reference head this is
    `fn(_forward_at(...), *extra)`, otherwise `rsi.train.heads.apply_at`."""
    ids, mask = _padded(seqs, model.device)
    return hd.apply_at(model, ids, mask, rows, cols, fn, extra=extra, head=head, head_chunk=head_chunk)


def teacher_targets(model: Any, batch: list[EncodedRollout], *, top_k: int | None,
                    frozen_teacher: bool, cache: TeacherCache | None = None, head: str = "full",
                    head_chunk: int | None = None):
    """Teacher pass (no grad): top-K log-probs at every rollout position.

    With `cache`, the stored rollouts of the batch are read from disk and the teacher
    forward runs on the others only (none: no forward); those are then written. A stored
    value is what the teacher computed the first time it saw the rollout, so training
    with and without the cache is the same computation as long as the teacher
    forward of a rollout does not depend on its batch partners: always with
    `batch_size=1`; with larger batches the padded forward is equal in exact
    arithmetic but may differ in the last bits.
    """
    import torch

    stored: list[Any] = []
    todo = list(batch)
    if cache is not None:
        if cache.top_k != top_k:
            raise ValueError(f"teacher cache was built for top_k={cache.top_k}, not {top_k}")
        stored = [cache.get(r, model.device) for r in batch]
        todo = [r for r, s in zip(batch, stored) if s is None]
        cache.hits += len(batch) - len(todo)
        if not todo:
            return _cat_targets(stored)
    rows, cols = _positions(todo, "teacher_pos", model.device)
    with torch.no_grad(), rt.teacher_mode(model, frozen_teacher):
        out = _apply_at(model, [r.teacher_ids for r in todo], rows, cols, lambda z: teacher_topk(z, top_k),
                        head=head, head_chunk=head_chunk)
    if cache is None:
        return out
    cache.misses += len(todo)
    parts = iter(_split_targets(todo, out))
    for k, r in enumerate(batch):
        if stored[k] is None:
            stored[k] = next(parts)
            if not cache.has(r):
                cache.put(r, *stored[k])
    return out if len(todo) == len(batch) else _cat_targets(stored)


def rollout_batch_weight(batch: Sequence[EncodedRollout]) -> float:
    """Σ_i w_i T_i of a batch of rollouts: what its weighted divergence sum is a sum over."""
    return float(sum(r.weight * r.n_output for r in batch))


def opsd_batch_loss(model: Any, batch: list[EncodedRollout], *, top_k: int | None = DEFAULT_TOP_K,
                    frozen_teacher: bool = False, cache: TeacherCache | None = None,
                    divergence: str = "reverse_kl", jsd_beta: float = DEFAULT_JSD_BETA,
                    denominator: float | None = None, head: str = "full", head_chunk: int | None = None):
    """Weighted divergence over the rollout tokens of one batch, Σ_i w_i Σ_t D_it divided by
    `denominator`, D the reverse KL or the JSD_β (`divergence`); None: by this batch's own
    Σ_i w_i T_i (its weighted token mean). Training passes 1 and lets `run_loop` divide by the
    whole optimiser step's Σ w_i T_i (`rollout_batch_weight`). `head` / `head_chunk`: where the
    LM head runs, for the teacher and the student (`rsi.train.heads`).
    Returns (loss, input tokens, extras)."""
    import torch

    check_divergence(divergence, jsd_beta)
    idx, t_top, t_tail = teacher_targets(model, batch, top_k=top_k, frozen_teacher=frozen_teacher,
                                         cache=cache, head=head, head_chunk=head_chunk)
    rows, cols = _positions(batch, "student_pos", model.device)
    kl = _apply_at(model, [r.student_ids for r in batch], rows, cols,
                   lambda z, i, t, tl: divergence_from_teacher(z, i, t, tl, divergence=divergence, jsd_beta=jsd_beta),
                   (idx, t_top, t_tail), head=head, head_chunk=head_chunk)
    w = torch.tensor([r.weight for r in batch], device=kl.device, dtype=torch.float32)[rows]
    loss = (kl * w).sum() / (w.sum().clamp_min(1e-8) if denominator is None else denominator)
    n_in = sum(len(r.student_ids) + len(r.teacher_ids) for r in batch)
    return loss, n_in, {}


def evaluate_divergences(model: Any, rollouts: list[EncodedRollout], *, top_k: int | None = DEFAULT_TOP_K,
                         frozen_teacher: bool = False, cache: TeacherCache | None = None,
                         divergences: Sequence[str] = ("reverse_kl",),
                         jsd_beta: float = DEFAULT_JSD_BETA, weights: Sequence[float] | None = None,
                         head: str = "full", head_chunk: int | None = None) -> dict[str, float]:
    """Token-mean of each divergence over a rollout set, no gradients (the rollouts' own `weight`
    is not used), all from one teacher and one student pass per rollout. `weights`: a sample's
    expansion weights (`rsi.train.data.stratified_sample`), giving Σ w_i Σ_t D_it / Σ w_i T_i."""
    import torch

    for d in divergences:
        check_divergence(d, jsd_beta)
    if weights is not None and len(weights) != len(rollouts):
        raise ValueError("weights and rollouts differ in length")

    def per_div(z, i, t, tl):
        return tuple(divergence_from_teacher(z, i, t, tl, divergence=d, jsd_beta=jsd_beta) for d in divergences)

    was_training = model.training
    model.eval()
    total, n = dict.fromkeys(divergences, 0.0), 0
    with torch.no_grad():
        for k, r in enumerate(rollouts):
            targets = teacher_targets(model, [r], top_k=top_k, frozen_teacher=frozen_teacher, cache=cache,
                                      head=head, head_chunk=head_chunk)
            rows, cols = _positions([r], "student_pos", model.device)
            vals = _apply_at(model, [r.student_ids], rows, cols, per_div, targets, head=head, head_chunk=head_chunk)
            w = 1.0 if weights is None else float(weights[k])
            for d, v in zip(divergences, vals):
                total[d] += float(v.sum().item()) if weights is None else w * float(v.sum().item())
            n += r.n_output if weights is None else w * r.n_output
    model.train(was_training)
    return {d: v / max(1, n) for d, v in total.items()}


def evaluate_kl(model: Any, rollouts: list[EncodedRollout], *, top_k: int | None = DEFAULT_TOP_K,
                frozen_teacher: bool = False, cache: TeacherCache | None = None) -> float:
    """Token-mean reverse KL over a whole rollout set, no gradients (unweighted)."""
    return evaluate_divergences(model, rollouts, top_k=top_k, frozen_teacher=frozen_teacher,
                                cache=cache)["reverse_kl"]


# ---------------------------------------------------------------- the diagnostic sample, simulated

def simulate_diagnostic(n_rollouts: int, sample_sizes: Sequence[int], *, rounds: int = 1000, seed: int = 0,
                        spread: float = 0.3, effect_range: tuple[float, float] = (-0.3, 0.1),
                        thresholds: Sequence[float] = (0.02, 0.05, 0.10), n_strata: int = 4) -> list[dict[str, Any]]:
    """How often the diagnostic sample misjudges a round, on synthetic rounds (pure Python).

    A round has `n_rollouts` rollouts with log-normal lengths (median 1,500 tokens, σ 0.8) and a
    per-token KL before the round drawn from Gamma(2, 0.1) (mean 0.2 nats); the round multiplies
    each rollout's KL by exp(e + `spread`·z), z standard normal, with the round's true log-effect e
    uniform in `effect_range` (between a 26% fall and an 11% rise). The full set's judgement is
    the direction of its token-mean change; a sample of size n (`stratified_sample` with the
    round's seed, the same rollouts before and after) judges by its weighted token means.
    Misjudged: the two directions differ. Per sample size: the misjudged share of all rounds and of
    the rounds whose full-set change is at least each threshold in size (`misjudged_ge_<t>`, None
    without such rounds), and the mean absolute error of the relative change in percentage points."""
    rng = random.Random(seed)
    acc = {n: {"all": [0, 0], **{t: [0, 0] for t in thresholds}, "err": 0.0} for n in sample_sizes}
    for k in range(rounds):
        lengths = [max(8, int(rng.lognormvariate(math.log(1500), 0.8))) for _ in range(n_rollouts)]
        before = [n * rng.gammavariate(2.0, 0.1) for n in lengths]
        effect = rng.uniform(*effect_range)
        after = [b * math.exp(effect + spread * rng.gauss(0.0, 1.0)) for b in before]
        full = math.fsum(after) / math.fsum(before) - 1.0
        for n in sample_sizes:
            idx, w = stratified_sample(lengths, n, seed=seed * 1_000_003 + k, n_strata=n_strata)
            est = (math.fsum(wi * after[i] for i, wi in zip(idx, w))
                   / math.fsum(wi * before[i] for i, wi in zip(idx, w)) - 1.0)
            wrong = (est < 0) != (full < 0)
            a = acc[n]
            a["all"][0] += wrong
            a["all"][1] += 1
            for t in thresholds:
                if abs(full) >= t:
                    a[t][0] += wrong
                    a[t][1] += 1
            a["err"] += abs(est - full)
    out = []
    for n in sample_sizes:
        a = acc[n]
        row: dict[str, Any] = {"sample": min(n, n_rollouts), "rollouts": n_rollouts, "rounds": rounds,
                               "misjudged": round(a["all"][0] / a["all"][1], 4)}
        for t in thresholds:
            row[f"misjudged_ge_{t:g}"] = round(a[t][0] / a[t][1], 4) if a[t][1] else None
        row["mean_abs_error_pp"] = round(100 * a["err"] / rounds, 3)
        out.append(row)
    return out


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
               divergence: str = "reverse_kl", jsd_beta: float = DEFAULT_JSD_BETA,
               warmup_steps: int = 5, schedule: str = "cosine", weight_decay: float = 0.0,
               max_grad_norm: float | None = 1.0, seed: int = 0, attention_only: bool = True,
               init_adapter: str | Path | None = None, teacher_adapter: str | Path | None = None,
               gc_keep_layers: str | int | None = 0, eval_kl: bool = True,
               teacher_cache_dir: str | Path | None = None,
               eval_rollouts: int | None = DEFAULT_EVAL_ROLLOUTS, eval_every: int | None = None,
               lora_modules: Sequence[str] | None = None, lora_layers: Sequence[int] | None = None,
               gradient_checkpointing: str | bool = "unsloth", head: str = "full",
               head_chunk: int | None = None, reuse_base: bool = False,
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
    base snapshot, teacher adapter, pass count and `top_k`; it needs a `top_k`. The targets do
    not depend on the divergence, so one cache serves both.
    `divergence`: the per-token loss, "reverse_kl" (KL(student ‖ teacher)) or "jsd"
    (JSD_β with β = `jsd_beta`, 0 < β < 1). `eval_kl_*` is the reverse KL either way, so
    runs with different divergences stay comparable; a JSD run adds `eval_jsd_*`.
    The diagnostic (`eval_kl`) is measured on a fixed sample of `eval_rollouts` rollouts
    stratified by length (`rsi.train.data.stratified_sample`, weighted back to the token mean of
    the set; None or a larger number: all rollouts), before and after the round and, with
    `eval_every`, after every that many optimiser steps (`eval_kl` in the loss curve). It is not
    part of the loss. `lora_modules`, `lora_layers`, `gradient_checkpointing`, `reuse_base`: as in
    `rsi.train._runtime.load_model`; `head` / `head_chunk`: where the LM head runs
    (`rsi.train.heads`, verified against the reference on the first rollout).
    Returns the metrics dict.
    """
    t_wall = time.perf_counter()
    config = {k: v for k, v in locals().items() if k not in ("log", "t_wall")}
    check_divergence(divergence, jsd_beta, training=True)
    hd.check_head(head, head_chunk)
    if teacher_cache_dir is not None and top_k is None:
        raise ValueError("teacher_cache_dir needs top_k: full-vocabulary targets are not cached")
    if eval_rollouts is not None and eval_rollouts < 1:
        raise ValueError("eval_rollouts must be >= 1 or None")
    if eval_every is not None and eval_every < 1:
        raise ValueError("eval_every must be >= 1 or None")
    rollouts = load_rollouts(rollouts_path)
    model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, alpha=alpha,
                                     attention_only=attention_only, seed=seed,
                                     init_adapter=init_adapter, gc_keep_layers=gc_keep_layers,
                                     **rt.lora_options(lora_modules, lora_layers, gradient_checkpointing,
                                                       reuse_base))
    frozen = teacher_adapter is not None
    if frozen:
        rt.add_frozen_teacher(model, teacher_adapter)
    cache = None
    if teacher_cache_dir is not None:
        cache = TeacherCache(teacher_cache_dir, teacher=teacher_identity(base, teacher_adapter), top_k=top_k,
                             passes=_passes(model))
    check = check_against_template(tok, rollouts)
    if not check.ok:
        raise RuntimeError(f"rollout prompts differ from the chat template: {check.mismatches[:3]}")
    encode = make_encoder(tok)
    encoded, n_cut, n_dropped = fit_rollouts(
        [encode_rollout(r, encode, max_output_tokens=max_output_tokens) for r in rollouts], max_seq_len)
    if not encoded:
        raise ValueError("no rollouts left")
    lengths = [len(r) for r in encoded]
    micro = [[encoded[i] for i in b] for b in epoch_batches(
        lengths, batch_size, seed=seed, n_batches=steps * grad_accum,
        max_batch_tokens=max_batch_tokens)] if steps else []
    jsd = divergence == "jsd"
    log(f"OPSD: {len(encoded)} rollouts ({n_cut} cut to {max_seq_len} tokens, {n_dropped} dropped), {len(micro)} micro-batches, "
        f"longest input {max(lengths)} tokens, teacher = "
        f"{'frozen adapter' if frozen else 'base (adapter disabled)'}, loss = "
        f"{f'JSD (beta {jsd_beta})' if jsd else 'reverse KL'}")
    head_kw = {"head": head, "head_chunk": head_chunk}
    extra: dict[str, Any] = {}
    if not hd.is_reference(head, head_chunk):
        first = encoded[0]
        rows, cols = _positions([first], "student_pos", model.device)
        extra["head_check"] = hd.verify_head(
            model, *_padded([first.student_ids], model.device), rows, cols, **head_kw)
    diag_idx, diag_w = stratified_sample([r.n_output for r in encoded], eval_rollouts, seed=seed,
                                         keys=[r.id for r in encoded])
    diag = [encoded[i] for i in diag_idx]
    diag_weights = None if len(diag) == len(encoded) else diag_w

    def evaluate():
        if not eval_kl:
            return {}
        return evaluate_divergences(model, diag, top_k=top_k, frozen_teacher=frozen, cache=cache,
                                    divergences=("reverse_kl", "jsd") if jsd else ("reverse_kl",),
                                    jsd_beta=jsd_beta, weights=diag_weights, **head_kw)

    n_steps = len(rt.step_groups(len(micro), grad_accum))

    def every(n: int) -> dict | None:
        if not (eval_kl and eval_every) or n % eval_every or n == n_steps:
            return None  # (the last step is measured by `after`)
        res = evaluate()
        return {"eval_kl": round(res["reverse_kl"], 6), **({"eval_jsd": round(res["jsd"], 6)} if jsd else {})}

    probe_before = _teacher_probe(model, encoded[0], frozen)
    before = evaluate()
    rt.seed_everything(seed)
    loop = rt.run_loop(
        model, micro, lambda b: opsd_batch_loss(model, b, top_k=top_k, frozen_teacher=frozen, cache=cache,
                                                divergence=divergence, jsd_beta=jsd_beta, denominator=1.0,
                                                **head_kw),
        lr=lr, grad_accum=grad_accum, warmup_steps=warmup_steps, schedule=schedule,
        weight_decay=weight_decay, max_grad_norm=max_grad_norm, norm_fn=rollout_batch_weight, log=log,
        **({"after_step": every} if eval_kl and eval_every else {}))
    after = evaluate()
    drift = float((_teacher_probe(model, encoded[0], frozen) - probe_before).abs().max())
    saved = rt.save_adapter(model, out_dir)
    metrics = {
        "kind": "opsd", "config": config, "seed": seed, **info, **saved, **extra,
        "teacher": "frozen_adapter" if frozen else "base",
        "divergence": divergence, "jsd_beta": jsd_beta if jsd else None,
        "n_rollouts": len(encoded), "n_dropped_too_long": n_dropped, "n_cut_to_fit": n_cut,
        "max_len_tokens": max(lengths), "rollout_tokens": sum(r.n_output for r in encoded),
        "label_tokens": sum(r.n_output for batch in micro for r in batch),
        "template_check": check.n_checked,
        "eval_rollouts": len(diag) if eval_kl else 0, "eval_tokens": sum(r.n_output for r in diag) if eval_kl else 0,
        "eval_kl_before": before.get("reverse_kl"), "eval_kl_after": after.get("reverse_kl"),
        **({"eval_jsd_before": before.get("jsd"), "eval_jsd_after": after.get("jsd")} if jsd else {}),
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
