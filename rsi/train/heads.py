"""Next-token logits at the positions a loss reads, without the logits of every position.

The trainers need the model's next-token distribution only at some positions (the tokens the
model wrote). The reference path, `model(...).logits[rows, cols]`, has the model build the
float32 logits of EVERY position first — for Inkling 2 that is 200,058 x 4 bytes = 0.8 MB per
position, 3.3 GB for a 4,096-token row before any softmax — and then selects. Two cheaper paths
compute the same values:

  head="positions"  the model's own `logits_to_keep` with a boolean (B, L) mask: the LM head runs at
                    the selected positions only and returns them flattened in row-major order,
                    which is the order of `[rows, cols]` when the columns of every row ascend
                    (checked). Inkling 2's forward slices the hidden states with that mask, then
                    applies `lm_head`, `.float()` and `logit_softcap`, exactly as for all positions.
  head_chunk=N      the same positions, but the hidden states the model hands to its `lm_head` are
                    captured (and the model's own head call gets none of them), then the head and
                    the loss run on N positions at a time inside activation checkpointing: at most
                    N rows of vocabulary-wide logits exist at once, in the forward and in the
                    backward pass. The head is `lm_head(h).float()` followed by the model's
                    `logit_softcap` module when it has one (Inkling 2); `verify_head` compares it
                    with the reference path on the loaded model before a trainer uses it.

The losses on top (cross-entropy, the top-K + tail KL, the JSD, the teacher's top-K) are
per-position functions, so computing them per chunk gives the same values; the only difference
is floating-point: the head's matrix product is taken over a different number of rows, which
can change the last bits on a GPU or on a CPU using different matrix kernels for different shapes.

torch is imported inside the functions: this module imports in the GPU-free dev image.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

HEADS = ("full", "positions")


def check_head(head: str, head_chunk: int | None) -> None:
    """ValueError for an unknown head mode or a chunk size below 1."""
    if head not in HEADS:
        raise ValueError(f"head must be one of {HEADS}, got {head!r}")
    if head_chunk is not None and (isinstance(head_chunk, bool) or not isinstance(head_chunk, int)
                                   or head_chunk < 1):
        raise ValueError(f"head_chunk must be a positive integer or None, got {head_chunk!r}")


def is_reference(head: str, head_chunk: int | None) -> bool:
    """True for the reference path (all logits, then select)."""
    return head == "full" and head_chunk is None


def keep_mask(shape: Sequence[int], rows: Any, cols: Any) -> Any:
    """Boolean (B, L) mask of the selected positions, after checking that flattening it row by
    row gives the positions in the order of (`rows`, `cols`): rows non-decreasing, columns strictly
    increasing within a row."""
    import torch

    rows, cols = rows.reshape(-1), cols.reshape(-1)
    if rows.numel():
        same = rows[1:] == rows[:-1]
        if bool((rows[1:] < rows[:-1]).any()) or bool((same & (cols[1:] <= cols[:-1])).any()):
            raise ValueError("positions must ascend within each row, rows in order, for the logits_to_keep path")
    mask = torch.zeros(tuple(shape), dtype=torch.bool, device=rows.device)
    mask[rows, cols] = True
    return mask


def find_head(model: Any) -> Any:
    """The module that owns `lm_head` (through PEFT and multimodal wrappers)."""
    for m in model.modules():
        if hasattr(getattr(m, "lm_head", None), "weight"):
            return m
    raise TypeError(f"{type(model).__name__} has no lm_head")


def head_fn(model: Any) -> Callable[[Any], Any]:
    """The model's head as a function of the hidden states it is given: `lm_head(h).float()`, then
    `logit_softcap` when the module has one (Inkling 2's `Inkling2LoopForConditionalGeneration`)."""
    lm = find_head(model)
    cap = getattr(lm, "logit_softcap", None)

    def head(h):
        z = lm.lm_head(h).float()
        return z if cap is None else cap(z)

    return head


def logits_at(model: Any, ids: Any, mask: Any, rows: Any, cols: Any, *, head: str = "full",
              **forward_kw: Any) -> Any:
    """(N, V) logits at (`rows`, `cols`). "full": the reference path; "positions": `logits_to_keep`."""
    if head == "full":
        return model(input_ids=ids, attention_mask=mask, **forward_kw).logits[rows, cols]
    check_head(head, None)
    keep = keep_mask(ids.shape, rows, cols)
    out = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep, **forward_kw).logits
    if tuple(out.shape[:-1]) != (int(rows.numel()),):
        raise RuntimeError(f"the model returned logits of shape {tuple(out.shape)} for {int(rows.numel())} kept "
                           "positions: it does not support a boolean logits_to_keep")
    return out


def hidden_at(model: Any, ids: Any, mask: Any, rows: Any, cols: Any, **forward_kw: Any) -> Any:
    """(N, H) hidden states the model's `lm_head` receives at (`rows`, `cols`). The model's own head
    call is given none of them (an empty slice), so it builds no vocabulary-wide logits."""
    lm = find_head(model)
    seen: list[Any] = []

    def capture(_module, args):
        seen.append(args[0])
        return (args[0].narrow(-2, 0, 0), *args[1:])

    keep = keep_mask(ids.shape, rows, cols)
    handle = lm.lm_head.register_forward_pre_hook(capture)
    try:
        model(input_ids=ids, attention_mask=mask, logits_to_keep=keep, **forward_kw)
    finally:
        handle.remove()
    if len(seen) != 1:
        raise RuntimeError(f"the model called its lm_head {len(seen)} times in one forward; head_chunk needs one call")
    h = seen[0]
    if h.dim() != 2 or h.shape[0] != rows.numel():
        raise RuntimeError(f"the lm_head received hidden states of shape {tuple(h.shape)} for {int(rows.numel())} "
                           "kept positions: the model does not support a boolean logits_to_keep")
    return h


def _cut(x: Any, sl: slice) -> Any:
    return None if x is None else x[sl]


def _cat(parts: list[Any]) -> Any:
    import torch

    first = parts[0]
    if isinstance(first, tuple):
        return tuple(None if p[0] is None else torch.cat(list(p)) for p in zip(*parts))
    return torch.cat(parts)


def apply_at(model: Any, ids: Any, mask: Any, rows: Any, cols: Any, fn: Callable[..., Any], *,
             extra: Sequence[Any] = (), head: str = "full", head_chunk: int | None = None,
             **forward_kw: Any) -> Any:
    """`fn(logits, *extra)` at the selected positions: `fn` maps (n, V) logits and n-row slices of
    the `extra` tensors (None passes through) to a tensor of n rows or a tuple of such tensors (or
    None). With `head_chunk`, `fn` runs on chunks of that many positions and the results are
    concatenated; where gradients are needed each chunk is checkpointed (the head and `fn` are
    recomputed in the backward pass instead of keeping the chunk's logits)."""
    check_head(head, head_chunk)
    if head_chunk is None:
        return fn(logits_at(model, ids, mask, rows, cols, head=head, **forward_kw), *extra)
    import torch
    from torch.utils.checkpoint import checkpoint

    h = hidden_at(model, ids, mask, rows, cols, **forward_kw)
    head_of = head_fn(model)

    def run(hc, *ex):
        return fn(head_of(hc), *ex)

    parts = []
    for s in range(0, h.shape[0], head_chunk):
        sl = slice(s, s + head_chunk)
        args = [_cut(x, sl) for x in extra]
        if torch.is_grad_enabled() and h.requires_grad:
            parts.append(checkpoint(run, h[sl], *args, use_reentrant=False))
        else:
            parts.append(run(h[sl], *args))
    if not parts:
        return fn(head_of(h), *extra)
    return _cat(parts)


def nll(logits: Any, targets: Any) -> Any:
    """Per-position −log p(target), float32."""
    import torch.nn.functional as F

    return F.cross_entropy(logits.float(), targets, reduction="none")


def verify_head(model: Any, ids: Any, mask: Any, rows: Any, cols: Any, *, head: str, head_chunk: int | None,
                rtol: float = 2 ** -6, atol: float = 1e-3, max_positions: int = 256, **forward_kw: Any) -> dict:
    """Compare the logits of `head` / `head_chunk` with the reference path on (at most
    `max_positions` of) the given positions, no gradients. The tolerance allows the rounding of a
    bf16 head (2 ulps at rtol 2^-6) and nothing structural (a missing softcap is 3.5% at a logit
    of 10). Raises RuntimeError when they differ; returns {"max_abs_diff", "positions"}."""
    import torch

    rows, cols = rows[:max_positions], cols[:max_positions]
    with torch.no_grad():
        want = logits_at(model, ids, mask, rows, cols, head="full", **forward_kw).float()
        got = apply_at(model, ids, mask, rows, cols, lambda z: z.float(), head=head, head_chunk=head_chunk,
                       **forward_kw)
    if got.shape != want.shape:
        raise RuntimeError(f"head {head!r} chunk {head_chunk}: logits of shape {tuple(got.shape)}, "
                           f"the reference has {tuple(want.shape)}")
    diff = float((got - want).abs().max()) if want.numel() else 0.0
    if not torch.allclose(got, want, rtol=rtol, atol=atol):
        raise RuntimeError(f"head {head!r} chunk {head_chunk}: logits differ from the reference path "
                           f"(max abs diff {diff:.3g}); use head='full'")
    return {"max_abs_diff": diff, "positions": int(rows.numel())}
