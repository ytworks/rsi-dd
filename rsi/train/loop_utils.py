"""Pass-count control and per-pass logits for looped Inkling 2 checkpoints
(`Inkling2Loop*` in transformers 5.25.1), used by `rsi.train.loop_sd`.

What the installed model code does
(`transformers/models/inkling2_loop/modeling_inkling2_loop.py`,
`Inkling2LoopTextModel.forward`):

    prelude  layers [0, 6)                       once
    pass 1   layers [6, 18) from the prelude state, no messages
    pass r   layers [6, 18) AGAIN FROM THE PRELUDE STATE; the q/k/v and MLP inputs
             of every core layer are blended with a "message" read from pass r-1
             (`message_input` + the four `*_message_gate` modules of the layer)
    coda     layers [18, 24) + `final_input` + `norm` on the LAST pass's state
    head     `lm_head` + `logit_softcap`                  (in the wrapping LM class)

The number of passes is read from `config.loop_num_passes` on every forward
(`for loop_idx in range(1, self.config.loop_num_passes)`), not baked into the
modules. All passes use the same weights; the message gates are simply unused in
pass 1. So ONE loaded copy of the weights runs any pass count: set
`loop_num_passes` on the text model's config between forwards (no reload; the
same config object is shared by the wrapping multimodal and PEFT models).
`loop_config.is_varloop` is not read by Transformers at all (vLLM uses it only
to allow the `loop_num_passes` override). There is NO forward keyword:
`model(..., loop_num_passes=1)` is accepted and silently ignored (measured: the
logits equal the config's pass count), so always go through `loop_passes`.

Consequence for "per-pass logits" (LoopCD, `z' = z_R + w (z_R - z_1)`): pass r
does not continue the residual stream of pass r-1, so there is no cheap
intermediate read-out. The logits "after pass r" are the coda and head applied
to pass r's state, which is exactly the output of the same model run with
`loop_num_passes = r`. `forward_passes` computes several of them in one forward
by sharing the prelude and the earlier passes (6 extra layer calls per extra
read-out instead of a whole second forward).

A KV cache is tied to the pass count it was created with (each pass has its own
cache layers), so never change the pass count in the middle of a `generate`.

torch / transformers are imported inside functions: this module imports in the
GPU-free dev image.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

VARLOOP_BASE = "thinkingmachines/TML-d24-varloop-research"
TEXT_MODEL_CLASS = "Inkling2LoopTextModel"
MAX_PASSES = 5  # the varloop checkpoint was trained for 1..5 passes


def check_passes(n: Any, max_passes: int | None = MAX_PASSES) -> int:
    """Validate a pass count. bool is rejected although it is an int."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"pass count must be an int, got {n!r}")
    if n < 1:
        raise ValueError(f"pass count must be >= 1, got {n}")
    if max_passes is not None and n > max_passes:
        raise ValueError(f"pass count {n} is above the trained range 1..{max_passes}")
    return n


def find_text_model(model: Any) -> Any:
    """The `Inkling2LoopTextModel` inside `model` (through PEFT / multimodal wrappers)."""
    for m in model.modules():
        if type(m).__name__ == TEXT_MODEL_CLASS:
            return m
    raise TypeError(f"{type(model).__name__} contains no {TEXT_MODEL_CLASS}: not a looped Inkling 2 model")


def find_lm(model: Any) -> Any:
    """The module that owns `lm_head` and `logit_softcap`."""
    for m in model.modules():
        if hasattr(m, "lm_head") and hasattr(m, "logit_softcap"):
            return m
    raise TypeError(f"{type(model).__name__} has no lm_head / logit_softcap")


def loop_config(model: Any) -> Any:
    """The config object the text model reads `loop_num_passes` from at forward time."""
    cfg = find_text_model(model).config
    if not hasattr(cfg, "loop_num_passes"):
        raise TypeError("text config has no loop_num_passes")
    return cfg


def get_passes(model: Any) -> int:
    return int(loop_config(model).loop_num_passes)


def set_passes(model: Any, n: int, *, max_passes: int | None = MAX_PASSES) -> int:
    """Set the pass count used by the following forwards. Returns the previous one."""
    cfg = loop_config(model)
    prev = int(cfg.loop_num_passes)
    cfg.loop_num_passes = check_passes(n, max_passes)
    return prev


@contextmanager
def loop_passes(model: Any, n: int, *, max_passes: int | None = MAX_PASSES) -> Iterator[None]:
    """Run the enclosed forwards with `n` passes, then restore the previous count."""
    prev = set_passes(model, n, max_passes=max_passes)
    try:
        yield
    finally:
        loop_config(model).loop_num_passes = prev


def loop_info(model: Any) -> dict[str, Any]:
    cfg = loop_config(model)
    return {"loop_layer_index_start": int(cfg.loop_layer_index_start),
            "loop_layer_index_end": int(cfg.loop_layer_index_end),
            "loop_num_passes": int(cfg.loop_num_passes),
            "loop_gate_rank": int(cfg.loop_gate_rank),
            "num_hidden_layers": int(cfg.num_hidden_layers)}


def layer_calls(passes: int, *, num_layers: int = 24, loop_start: int = 6, loop_end: int = 18) -> int:
    """Decoder-layer evaluations of one forward with `passes` passes (cost model)."""
    check_passes(passes, None)
    return num_layers + (passes - 1) * (loop_end - loop_start)


def shared_layer_calls(passes: Sequence[int], *, num_layers: int = 24, loop_start: int = 6,
                       loop_end: int = 18) -> int:
    """Layer evaluations of `forward_passes` for these read-outs: the longest forward
    plus one extra coda per additional read-out."""
    want = sorted({check_passes(p, None) for p in passes})
    if not want:
        raise ValueError("no passes requested")
    return layer_calls(want[-1], num_layers=num_layers, loop_start=loop_start, loop_end=loop_end) + (
        len(want) - 1) * (num_layers - loop_end)


def logits_at_passes(model: Any, input_ids: Any, attention_mask: Any = None,
                     passes: Sequence[int] = (1, 3)) -> dict[int, Any]:
    """Reference implementation: one ordinary forward per pass count (config toggled).
    Slower than `forward_passes`, but uses only the model's own forward."""
    out = {}
    for p in sorted(set(passes)):
        with loop_passes(model, p):
            out[p] = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return out


def forward_passes(model: Any, input_ids: Any, attention_mask: Any = None,
                   passes: Sequence[int] = (1, 3)) -> dict[int, Any]:
    """Logits after each requested pass count from ONE forward (text only, no cache).

    Mirrors `Inkling2LoopTextModel.forward` of transformers 5.25.1 and applies the
    coda + head to the state after every pass in `passes`. Equal to
    `logits_at_passes` up to floating-point noise (checked by
    `scripts/probe_varloop.py`); re-run that check after a transformers upgrade.
    The model's `config.loop_num_passes` is neither read nor changed.
    """
    import torch
    from transformers.models.inkling2_loop import modeling_inkling2_loop as M

    want = sorted({check_passes(p, None) for p in passes})
    if not want:
        raise ValueError("no passes requested")
    tm, lm = find_text_model(model), find_lm(model)
    cfg = tm.config
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end

    x = tm.embed_tokens(input_ids)
    position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    mk = {"config": cfg, "inputs_embeds": x, "attention_mask": attention_mask, "cache": None,
          "position_ids": position_ids}
    masks = {"full_attention": M.create_causal_mask(**mk),
             "sliding_attention": M.create_sliding_window_causal_mask(**mk),
             "linear_attention": M.create_recurrent_attention_mask(**mk)}
    rel = {"full_attention": M.get_relative_distance(x, None, is_sliding=False),
           "sliding_attention": M.get_relative_distance(x, None, is_sliding=True)}

    def run(layer, h, blocks, messages=None):
        kw = {"attention_mask": masks[layer.attention_type],
              "relative_distance": rel[layer.attention_type],
              "conv_mask": masks["linear_attention"], "cache": None, "position_ids": position_ids}
        new = layer(h, blocks, **kw) if messages is None else layer(h, blocks, messages, **kw)
        if layer.is_block_boundary:
            blocks = torch.cat([blocks.to(h.device), h.unsqueeze(-2)], dim=-2)
        return new, blocks

    def read_out(h, blocks):
        for layer in tm.layers[end:]:
            h, blocks = run(layer, h, blocks)
        h = tm.final_input(blocks, h)[0]
        h = tm.norm(h).to(x.dtype)
        return lm.logit_softcap(lm.lm_head(h).float())

    h = x
    blocks = x.new_zeros(*x.shape[:-1], 0, x.shape[-1])
    for layer in tm.layers[:start]:
        h, blocks = run(layer, h, blocks)
    pre_h, pre_blocks = h, blocks
    n_pre = pre_blocks.shape[-2]

    out: dict[int, Any] = {}
    for layer in tm.layers[start:end]:
        h, blocks = run(layer, h, blocks)
    if 1 in want:
        out[1] = read_out(h, blocks)
    for p in range(2, want[-1] + 1):
        prev_blocks, prev_h = blocks[..., n_pre + 1:, :], h
        h, blocks = pre_h, pre_blocks
        for i, layer in enumerate(tm.layers[start:end]):
            h, blocks = run(layer, h, blocks, tm.message_input(prev_blocks, prev_h, i))
        if p in want:
            out[p] = read_out(h, blocks)
    return out


def loopcd_logits(z_last: Any, z_first: Any, omega: float) -> Any:
    """LoopCD: `z' = z_R + omega (z_R - z_1)`; `omega = 0` returns the R-pass logits.
    Works on tensors or floats. The inputs here are the model's softcapped logits
    (`30 tanh(z / 30)`), so the result can leave the (-30, 30) range."""
    return z_last + omega * (z_last - z_first)


def loopcd_reference(z_last: Sequence[float], z_first: Sequence[float], omega: float) -> list[float]:
    """Pure-Python LoopCD for one position (definition used by the unit tests)."""
    if len(z_last) != len(z_first):
        raise ValueError("logit vectors differ in length")
    return [a + omega * (a - b) for a, b in zip(z_last, z_first)]
