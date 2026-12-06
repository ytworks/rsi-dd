"""Per-example gradient features for experience selection (docs/PLAN.md §4.6).

    align_c = cos(g_ref, g_c)        harm_c = -cos(g_retain, g_c)

g_ref    = sum over the reference set (verified solutions of problems the student
           currently fails) of the gradient of each example's token-mean NLL,
g_retain = the same over problems the student already solves,
g_c      = gradient of the training loss of candidate c (SFT NLL by default; any
           `loss_fn(batch) -> (loss, n_tokens, extras)` such as the OPSD loss).

Three ways of taking the gradient (compared in E7):

    "lora"         (a) the trainable LoRA tensors; exact dot products
    "last_layers"  (b) every base parameter of the last `last_layers` transformer
                       layers (the E2L setting); exact dot products
    "lora_sketch"  (c) a seeded count-sketch (random projection) of (a) to
                       `sketch_dim` numbers; cosines are taken in sketch space

Memory: the reference and retain gradients are accumulated first, then every
candidate is reduced to three numbers (two dot products and a squared norm) and,
for the LoRA modes, one sketch. Mode (b) never holds more than the two
accumulated gradients plus the gradient of the current example (about 8.4 GB each
for 4 layers of Inkling 2 Mini, in the parameters' own dtype); mode (c) holds no
full-size reference at all.

Cost: when every selected tensor lies in the last layers (mode (b), or
`lora_layers=N`), the other adapters are frozen and the embedding output is
detached, so the backward pass stops at the first selected layer.

The first part of this module is torch-free (cosine from accumulated terms, sketch
hashing, parameter selection by name) and is what `make test` covers.
"""
from __future__ import annotations

import math
import re
import time
from array import array
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any

MODE_LORA = "lora"
MODE_LAST_LAYERS = "last_layers"
MODE_LORA_SKETCH = "lora_sketch"
MODES = (MODE_LORA, MODE_LAST_LAYERS, MODE_LORA_SKETCH)
MODE_BY_LETTER = {"a": MODE_LORA, "b": MODE_LAST_LAYERS, "c": MODE_LORA_SKETCH}

_MASK64 = (1 << 64) - 1
_LAYER = re.compile(r"(?:^|\.)language_model\.layers\.(\d+)\.")


@dataclass(frozen=True)
class GradConfig:
    mode: str = MODE_LORA
    last_layers: int = 4            # mode (b): number of final transformer layers
    lora_layers: int | None = None  # modes (a)/(c): only the LoRA tensors of the last N layers
    sketch_dim: int = 8192
    seed: int = 0                   # seed of the sketch hash
    keep_sketches: bool = True      # mode (a): also keep a sketch per candidate (for redundancy)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown gradient mode {self.mode!r}; expected one of {MODES}")
        if self.last_layers < 1 or (self.lora_layers is not None and self.lora_layers < 1):
            raise ValueError("last_layers / lora_layers must be >= 1")
        if self.sketch_dim < 1:
            raise ValueError("sketch_dim must be >= 1")

    @property
    def key(self) -> str:
        """Name of this plan in cost tables and reports, e.g. 'lora_sketch@4'."""
        if self.mode == MODE_LAST_LAYERS:
            return f"{self.mode}@{self.last_layers}"
        return self.mode if self.lora_layers is None else f"{self.mode}@{self.lora_layers}"

    @classmethod
    def parse(cls, text: str, **kw) -> GradConfig:
        """'a' | 'b' | 'c' | mode name, optionally '@N' for the number of last layers."""
        name, _, n = text.partition("@")
        mode = MODE_BY_LETTER.get(name, name)
        if n and mode == MODE_LAST_LAYERS:
            kw["last_layers"] = int(n)
        elif n:
            kw["lora_layers"] = int(n)
        return cls(mode=mode, **kw)


# ---------------------------------------------------------------- pure math

def cosine_from_terms(dot: float, norm_sq_a: float, norm_sq_b: float) -> float:
    """cos = dot / sqrt(|a|^2 |b|^2), clamped to [-1, 1]; 0 when a norm is zero or a
    term is not finite (an all-zero gradient aligns with nothing)."""
    if not (math.isfinite(dot) and math.isfinite(norm_sq_a) and math.isfinite(norm_sq_b)):
        return 0.0
    if norm_sq_a <= 0.0 or norm_sq_b <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(norm_sq_a * norm_sq_b)))


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("length mismatch")
    return math.fsum(x * y for x, y in zip(a, b))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return cosine_from_terms(dot(a, b), dot(a, a), dot(b, b))


def align_and_harm(dot_ref: float, dot_retain: float, norm_sq: float,
                   ref_norm_sq: float, retain_norm_sq: float) -> tuple[float, float]:
    """(align, harm) of one candidate from its accumulated terms. harm is the
    negative cosine with the retain gradient: positive when a step on the
    candidate would raise the loss of already-solved problems."""
    harm = -cosine_from_terms(dot_retain, norm_sq, retain_norm_sq)
    return cosine_from_terms(dot_ref, norm_sq, ref_norm_sq), harm + 0.0  # +0.0: no "-0.0"


def mix64(x: int) -> int:
    """splitmix64 finaliser on a 64-bit integer."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def sketch_bucket_sign(index: int, seed: int, dim: int) -> tuple[int, int]:
    """Count-sketch hash of gradient coordinate `index`: (bucket in [0, dim), sign +-1).
    A function of (index, seed, dim) only, so sketches are comparable across runs."""
    h = mix64((index & _MASK64) ^ mix64(seed & _MASK64))
    return (h >> 1) % dim, 1 - 2 * (h & 1)


def count_sketch(values: Sequence[float], dim: int, seed: int, offset: int = 0) -> list[float]:
    """Reference implementation: out[bucket(i)] += sign(i) * values[i]. Linear in
    `values`, and E[<sketch(u), sketch(v)>] = <u, v> with standard deviation about
    |u||v| / sqrt(dim), so cosines survive up to ~1/sqrt(dim)."""
    out = [0.0] * dim
    for i, v in enumerate(values):
        b, s = sketch_bucket_sign(offset + i, seed, dim)
        out[b] += s * v
    return out


def param_layer(name: str) -> int | None:
    """Index of the language-model layer a parameter belongs to, else None."""
    m = _LAYER.search(name)
    return int(m.group(1)) if m else None


def select_param_names(names: Sequence[str], cfg: GradConfig,
                       trainable: Sequence[str] | None = None) -> list[str]:
    """Names of the tensors whose gradient is used, sorted (the order fixes the
    coordinate numbering of the sketch).

    `names`: every parameter of the model; `trainable`: those with requires_grad
    (the student adapter). LoRA modes use the trainable `lora_` tensors, optionally
    only those of the last `lora_layers` layers; mode (b) uses every non-LoRA
    parameter of the last `last_layers` layers."""
    layers = [i for i in (param_layer(n) for n in names) if i is not None]
    if not layers:
        raise ValueError("no parameter name contains 'language_model.layers.<i>.'")
    n_layers = max(layers) + 1
    def in_last(name: str, count: int) -> bool:
        layer = param_layer(name)
        return layer is not None and layer >= n_layers - count

    if cfg.mode == MODE_LAST_LAYERS:
        chosen = [n for n in names if "lora_" not in n and in_last(n, cfg.last_layers)]
    else:
        pool = names if trainable is None else trainable
        chosen = [n for n in pool if "lora_" in n
                  and (cfg.lora_layers is None or in_last(n, cfg.lora_layers))]
    if not chosen:
        raise ValueError(f"mode {cfg.key}: no parameters selected")
    return sorted(chosen)


def first_layer(names: Sequence[str]) -> int | None:
    """Lowest layer index among `names`, or None if any of them is outside the layers
    (then the backward pass cannot be cut short)."""
    idx = [param_layer(n) for n in names]
    return None if any(i is None for i in idx) else min(idx)


@dataclass
class GradFeatures:
    """Result of `compute_grad_features`. Lists are in candidate order."""
    config: dict[str, Any]
    ids: list[str]
    align: list[float]
    harm: list[float]
    loss: list[float]
    dot_ref: list[float]
    dot_retain: list[float]
    norm_sq: list[float]
    ref_norm_sq: float
    retain_norm_sq: float
    sketch_sim: list[array] | None = None   # n x n cosines of candidate sketches (rows of floats)
    sketches: Any = None                    # torch.FloatTensor (n, sketch_dim) on CPU, LoRA modes
    extra_align: dict[str, list[float]] = field(default_factory=dict)  # 'sketch@K' -> align in sketch space
    per_candidate_s: list[float] = field(default_factory=list)
    timing: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        t = sorted(self.per_candidate_s)
        return {"config": self.config, "n_candidates": len(self.ids), **self.timing, **self.info,
                "s_per_candidate_mean": sum(t) / len(t) if t else None,
                "s_per_candidate_median": t[len(t) // 2] if t else None}


# ---------------------------------------------------------------- torch

def _signed64(c: int) -> int:
    return c - (1 << 64) if c >= 1 << 63 else c


def _lsr(x: Any, s: int) -> Any:
    """Logical shift right of an int64 tensor (torch's >> is arithmetic)."""
    return (x >> s) & ((1 << (64 - s)) - 1)


def torch_bucket_sign(n: int, seed: int, dim: int, device: Any = None, offset: int = 0):
    """Vectorised `sketch_bucket_sign` for coordinates offset..offset+n-1:
    (int64 buckets, float32 signs). int64 arithmetic wraps, which is the mod-2^64
    arithmetic of `mix64`."""
    import torch

    x = torch.arange(offset, offset + n, dtype=torch.int64, device=device) ^ _signed64(mix64(seed & _MASK64))
    x = x + _signed64(0x9E3779B97F4A7C15)
    x = (x ^ _lsr(x, 30)) * _signed64(0xBF58476D1CE4E5B9)
    x = (x ^ _lsr(x, 27)) * _signed64(0x94D049BB133111EB)
    x = x ^ _lsr(x, 31)
    return _lsr(x, 1) % dim, (1 - 2 * (x & 1)).to(torch.float32)


def check_sketch_hash(seed: int, dim: int, device: Any = None, n: int = 257, offset: int = 0) -> None:
    """Raise if the torch hash disagrees with the pure-Python definition."""
    b, s = torch_bucket_sign(n, seed, dim, device, offset)
    want = [sketch_bucket_sign(offset + i, seed, dim) for i in range(n)]
    if b.tolist() != [w[0] for w in want] or s.tolist() != [float(w[1]) for w in want]:
        raise RuntimeError("torch count-sketch hash differs from the reference implementation")


@contextmanager
def grad_scope(model: Any, chosen: Sequence[str]) -> Iterator[list[Any]]:
    """Inside the block exactly the tensors named in `chosen` require grad, and the
    backward pass stops at the first chosen layer when that is not layer 0.

    The flags are re-applied before every forward call, because helpers such as
    `rsi.train._runtime.teacher_mode` switch every student LoRA tensor back on.
    Yields the chosen parameters in the order of `chosen`; restores everything on exit."""
    params = dict(model.named_parameters())
    missing = [n for n in chosen if n not in params]
    if missing:
        raise KeyError(f"unknown parameters: {missing[:3]}")
    chosen_set = set(chosen)
    managed = {n: p for n, p in params.items() if p.requires_grad or "lora_" in n or n in chosen_set}
    saved = {n: p.requires_grad for n, p in managed.items()}

    def apply(*_a, **_k):
        for n, p in managed.items():
            want = n in chosen_set
            if p.requires_grad != want:
                p.requires_grad_(want)

    # prepend: the flags must be right before any other pre-forward hook runs. Measured with
    # Unsloth: when its own pre-forward hooks ran first and still saw every adapter trainable
    # (OPSD, after the teacher pass), the backward pass went through all layers (0.6 s vs 0.05 s).
    handles = [model.register_forward_pre_hook(apply, prepend=True)]
    cut = first_layer(chosen)
    if cut:  # nothing before layer `cut` needs a gradient
        emb = model.get_input_embeddings()
        # registered after any hook that marks the embedding output as requiring grad
        handles.append(emb.register_forward_hook(lambda _m, _i, out: out.detach()))
    was_training = model.training
    model.train()  # the trainers' forward path (gradient checkpointing is active in train mode only)
    model.zero_grad(set_to_none=True)
    apply()
    try:
        yield [params[n] for n in chosen]
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
        for n, p in managed.items():
            p.requires_grad_(saved[n])
        model.train(was_training)


def _sync(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _chunk_dot(torch: Any, a: Any, b: Any, chunk: int = 1 << 26) -> Any:
    """<a, b> as a float64 scalar tensor without a full-size float32 copy."""
    a, b = a.reshape(-1), b.reshape(-1)
    if a.numel() <= chunk:
        return torch.dot(a.float(), b.float()).double()
    tot = torch.zeros((), dtype=torch.float64, device=a.device)
    for s in range(0, a.numel(), chunk):
        tot += torch.dot(a[s:s + chunk].float(), b[s:s + chunk].float()).double()
    return tot


def _flat_grad(torch: Any, params: Sequence[Any]) -> Any:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float()
                      for p in params])


def _backward(loss_fn: Callable, ex: Any) -> float:
    import torch

    loss = loss_fn([ex])[0]
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss")
    loss.backward()
    return float(loss.detach())


def _zero(params: Sequence[Any]) -> None:
    for p in params:
        p.grad = None


class _Sketcher:
    def __init__(self, n: int, dims: Sequence[int], seed: int, device: Any):
        import torch

        self.torch, self.dims, self.plans = torch, list(dims), {}
        for d in self.dims:
            check_sketch_hash(seed, d, device)
            check_sketch_hash(seed, d, device, n=17, offset=max(0, n - 17))
            self.plans[d] = torch_bucket_sign(n, seed, d, device)

    def __call__(self, flat: Any) -> dict[int, Any]:
        out = {}
        for d, (bucket, sign) in self.plans.items():
            # float64 accumulation: the order of the scatter-add is not fixed on CUDA
            out[d] = self.torch.zeros(d, dtype=self.torch.float64, device=flat.device).index_add_(
                0, bucket, (flat * sign).double())
        return out


def _cos(torch: Any, a: Any, b: Any) -> float:
    return cosine_from_terms(float(torch.dot(a, b)), float(torch.dot(a, a)), float(torch.dot(b, b)))


def compute_grad_features(model: Any, candidates: Sequence[Any], reference: Sequence[Any],
                          retain: Sequence[Any], cfg: GradConfig, *,
                          loss_fn: Callable[[list[Any]], tuple[Any, int, dict]] | None = None,
                          ref_loss_fn: Callable[[list[Any]], tuple[Any, int, dict]] | None = None,
                          ids: Sequence[str] | None = None, extra_sketch_dims: Sequence[int] = (),
                          pairwise: bool = True,
                          progress: Callable[[str], None] | None = None) -> GradFeatures:
    """Gradient features of every candidate against the reference and retain sets.

    `candidates` / `reference` / `retain` are encoded examples as the loss functions
    take them (`rsi.train.data.EncodedExample` for the default SFT loss). One
    backward pass per example, batch size 1. `loss_fn` is the candidate training
    loss, `ref_loss_fn` the NLL used for both reference sets; both default to
    `rsi.train.sft.sft_batch_loss`. `retain` may be empty (harm = 0).
    `extra_sketch_dims` additionally reports the alignment in sketch space for
    those dimensions (LoRA modes; used to measure the sketch error).
    The model's requires_grad flags, gradients and train/eval mode are restored.
    """
    import torch

    if loss_fn is None or ref_loss_fn is None:
        from rsi.train.sft import sft_batch_loss

        default = lambda batch: sft_batch_loss(model, batch)
        loss_fn, ref_loss_fn = loss_fn or default, ref_loss_fn or default
    if not reference:
        raise ValueError("the reference set is empty")
    say = progress or (lambda _s: None)
    names = [n for n, _ in model.named_parameters()]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    chosen = select_param_names(names, cfg, trainable)
    lora_mode = cfg.mode != MODE_LAST_LAYERS
    exact = cfg.mode != MODE_LORA_SKETCH
    dev = next(model.parameters()).device
    n = len(candidates)
    out_loss, dot_ref, dot_ret, norm_sq = [], [], [], []
    per_cand: list[float] = []
    timing: dict[str, float] = {}
    extra_align: dict[str, list[float]] = {}
    sketch_rows: list[Any] = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()

    with grad_scope(model, chosen) as params:
        n_params = sum(p.numel() for p in params)
        sketcher = None
        if lora_mode:
            dims = ([cfg.sketch_dim] if (cfg.keep_sketches or not exact) else []) + [
                d for d in extra_sketch_dims if d != cfg.sketch_dim]
            sketcher = _Sketcher(n_params, dims, cfg.seed, dev) if dims else None
            extra_align = {f"sketch@{d}": [] for d in (sketcher.dims if sketcher else [])
                           if exact or d != cfg.sketch_dim}

        def accumulate(examples: Sequence[Any], label: str):
            """Sum of per-example gradients: (exact form or None, sketches or None, |g|^2)."""
            _sync(torch)
            t0 = time.perf_counter()
            _zero(params)
            if not examples:
                timing[f"{label}_s"] = 0.0
                return None, None, 0.0
            flat64, sk = None, None
            for ex in examples:
                _backward(ref_loss_fn, ex)
                if lora_mode:  # mode (b) lets .grad accumulate over the examples instead
                    flat = _flat_grad(torch, params)
                    if exact or sketcher is None:
                        flat64 = flat.double() if flat64 is None else flat64.add_(flat)
                    if sketcher is not None:
                        cur = sketcher(flat)
                        sk = cur if sk is None else {d: sk[d] + cur[d] for d in cur}
                    _zero(params)
            if lora_mode:
                nsq = float(torch.dot(flat64, flat64)) if flat64 is not None else float(
                    torch.dot(sk[cfg.sketch_dim], sk[cfg.sketch_dim]))
                store = flat64 if exact else None
            else:
                store = [p.grad for p in params]
                _zero(params)  # the tensors stay alive in `store`
                acc = torch.zeros((), dtype=torch.float64, device=dev)
                for g in store:
                    if g is not None:
                        acc += _chunk_dot(torch, g, g)
                nsq = float(acc)
            _sync(torch)
            timing[f"{label}_s"] = round(time.perf_counter() - t0, 3)
            return store, sk, nsq

        say(f"{cfg.key}: {len(chosen)} tensors, {n_params:,} parameters; "
            f"{len(reference)} reference, {len(retain)} retain, {n} candidates")
        ref, ref_sk, ref_nsq = accumulate(reference, "reference")
        ret, ret_sk, ret_nsq = accumulate(retain, "retain")

        _sync(torch)
        t_cand = time.perf_counter()
        for i, ex in enumerate(candidates):
            _sync(torch)
            t0 = time.perf_counter()
            _zero(params)
            out_loss.append(_backward(loss_fn, ex))
            if lora_mode:
                flat = _flat_grad(torch, params)
                sk = sketcher(flat) if sketcher is not None else {}
                if exact:
                    f64 = flat.double()
                    terms = (float(torch.dot(f64, ref)), float(torch.dot(f64, ret)) if ret is not None else 0.0,
                             float(torch.dot(f64, f64)))
                else:
                    s = sk[cfg.sketch_dim]
                    terms = (float(torch.dot(s, ref_sk[cfg.sketch_dim])),
                             float(torch.dot(s, ret_sk[cfg.sketch_dim])) if ret_sk is not None else 0.0,
                             float(torch.dot(s, s)))
                for key, vals in extra_align.items():
                    d = int(key.split("@")[1])
                    vals.append(_cos(torch, sk[d], ref_sk[d]))
                if cfg.sketch_dim in sk:
                    sketch_rows.append(sk[cfg.sketch_dim].float().cpu())
            else:
                acc = torch.zeros(3, dtype=torch.float64, device=dev)
                for p, r, t in zip(params, ref, ret if ret is not None else [None] * len(params)):
                    g = p.grad
                    if g is None:
                        continue
                    if r is not None:
                        acc[0] += _chunk_dot(torch, g, r)
                    if t is not None:
                        acc[1] += _chunk_dot(torch, g, t)
                    acc[2] += _chunk_dot(torch, g, g)
                terms = tuple(acc.tolist())
            dot_ref.append(terms[0])
            dot_ret.append(terms[1])
            norm_sq.append(terms[2])
            _zero(params)
            _sync(torch)
            per_cand.append(round(time.perf_counter() - t0, 4))
            if (i + 1) % 50 == 0 or i + 1 == n:
                say(f"{cfg.key}: {i + 1}/{n} candidates, {time.perf_counter() - t_cand:.0f}s")
        timing["candidates_s"] = round(time.perf_counter() - t_cand, 3)
        del ref, ret

    pairs = [align_and_harm(a, b, c, ref_nsq, ret_nsq) for a, b, c in zip(dot_ref, dot_ret, norm_sq)]
    sketches, sim = None, None
    if sketch_rows:
        sketches = torch.stack(sketch_rows)
        if pairwise:
            t0 = time.perf_counter()
            unit = torch.nn.functional.normalize(sketches.to(dev).double(), dim=1)
            sim = [array("f", row) for row in (unit @ unit.T).clamp(-1.0, 1.0).cpu().tolist()]
            timing["pairwise_s"] = round(time.perf_counter() - t0, 3)
    _sync(torch)
    timing["gpu_s"] = round(time.perf_counter() - t_all, 3)
    info: dict[str, Any] = {"n_tensors": len(chosen), "n_params": n_params,
                            "backward_from_layer": first_layer(chosen) or 0,
                            "n_reference": len(reference), "n_retain": len(retain)}
    if torch.cuda.is_available():
        info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        info["peak_vram_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return GradFeatures(
        config=asdict(cfg) | {"key": cfg.key}, ids=list(ids) if ids is not None else [
            getattr(c, "id", "") or str(i) for i, c in enumerate(candidates)],
        align=[p[0] for p in pairs], harm=[p[1] for p in pairs], loss=out_loss,
        dot_ref=dot_ref, dot_retain=dot_ret, norm_sq=norm_sq, ref_norm_sq=ref_nsq, retain_norm_sq=ret_nsq,
        sketch_sim=sim, sketches=sketches, extra_align=extra_align, per_candidate_s=per_cand,
        timing=timing, info=info)


def with_mode(cfg: GradConfig, **changes) -> GradConfig:
    return replace(cfg, **changes)
