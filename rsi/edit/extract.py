"""EXTRACT: write what an edit program may see into a directory (layout in `rsi.edit.api`).

Runs in the training container, in the process that holds the model. The program
never touches that process: it later reads the files this module wrote, inside the
sandbox.

Per editable module (a linear map y = W @ x) the directory gets

- the current weight W as float32 [out, in]. "Current" includes the parent's adapter:
  for a PEFT LoRA layer W = base + scale * B @ A of the active adapter;
- pooled activations on the model's own REVIEW answers, split by whether the answer
  was correct: one row per problem for the module's input x and its output y. Pooling
  is the mean over the chosen token span (or its last token); a module called several
  times per forward pass (layers inside the loop) is averaged over its calls. Row k is
  the same problem for every module and both sides.

The review set comes from `rsi.edit.grading.run_review` (the `diag` split or
self-generated tasks). Gate or sealed items must never be given to this module.

`collect_activations` / `extract` work on any torch module with forward hooks and
are unit-tested on a tiny CPU transformer. `extract_inkling` is the real-model entry
(Unsloth + PEFT through `rsi.train._runtime`); it needs a GPU.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.edit import api
from rsi.edit.api import LABELS, SIDES, Caps, Manifest, ModuleShape
from rsi.edit.compose import INKLING_KEY_PREFIX

EXTRACTOR_VERSION = "1.0.0"
POOLS = ("mean", "last")
SPANS = ("turn", "prompt", "all")
KINDS = {  # short names for --kinds
    "q": "self_attn.q_proj.linear", "k": "self_attn.k_proj.linear", "v": "self_attn.v_proj.linear",
    "o": "self_attn.o_proj.linear", "gate": "self_attn.o_proj.gate_proj",
}
_INKLING_ID = re.compile(r"layers\.(\d+)\.(.+)")


class ShapeMismatch(RuntimeError):
    """A hooked module's input or output is not [batch, tokens, features]."""


@dataclass
class Batch:
    """One forward pass. `mask[b, t]` is non-zero where token t of example b is pooled."""

    inputs: Any
    mask: Any
    labels: Sequence[str]
    meta: Sequence[dict[str, Any]] = field(default_factory=list)


@dataclass
class Activations:
    rows: dict[str, dict[str, dict[str, Any]]]  # module id -> side -> label -> float32 [n, d]
    calls_per_forward: dict[str, int]
    items: dict[str, list[dict[str, Any]]]      # label -> metadata of each row
    skipped: dict[str, str]                     # module id -> why it has no activations
    pool: str


def _torch():
    import torch

    return torch


# ------------------------------------------------------------------ module lookup

def find_adapter_modules(model: Any, key_prefix: str = INKLING_KEY_PREFIX) -> dict[str, Any]:
    """{module id: PEFT LoRA layer} for every LoRA-wrapped module of `model`, in model
    order. The id is the module's name without `key_prefix`, so the adapter tensor of a
    module is `key_prefix + id + ".lora_A.weight"`. Raises unless every one of them is
    an attention projection that vLLM can serve (`rsi.train.adapter_convert`)."""
    from rsi.train.adapter_convert import convert_key

    out: dict[str, Any] = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
            convert_key(f"{name}.lora_A.weight")  # UnsupportedAdapter for anything not servable
            if not name.startswith(key_prefix):
                raise ValueError(f"LoRA module {name} is outside {key_prefix!r}")
            out[api.check_module_id(name[len(key_prefix):])] = mod
    if not out:
        raise ValueError("the model has no LoRA-wrapped modules; load it through rsi.train._runtime.load_model")
    return out


def module_layer(module_id: str) -> int | None:
    m = _INKLING_ID.fullmatch(module_id)
    return int(m.group(1)) if m else None


def select_modules(ids: Sequence[str], layers: Iterable[int] | None = None,
                   kinds: Iterable[str] | None = None) -> list[str]:
    """Subset of Inkling module ids by layer index and kind (`KINDS`); None keeps all."""
    layer_set = None if layers is None else set(layers)
    suffixes = None
    if kinds is not None:
        unknown = sorted(set(kinds) - set(KINDS))
        if unknown:
            raise ValueError(f"unknown module kinds {unknown}; choose from {sorted(KINDS)}")
        suffixes = {KINDS[k] for k in kinds}
    out = []
    for mid in ids:
        m = _INKLING_ID.fullmatch(mid)
        if m is None:
            raise ValueError(f"not an Inkling module id: {mid}")
        if (layer_set is None or int(m.group(1)) in layer_set) and (suffixes is None or m.group(2) in suffixes):
            out.append(mid)
    return out


def effective_weight(module: Any) -> Any:
    """Current [out, in] weight of a linear module as float32 on the CPU. For a PEFT LoRA
    layer this is the base weight plus the delta of every active adapter."""
    torch = _torch()
    base = getattr(module, "base_layer", module)
    w = getattr(base, "weight", None)
    if w is None or w.dim() != 2 or not w.is_floating_point():
        raise TypeError(f"{type(base).__name__} has no 2-D floating-point weight")
    out = w.detach().to(torch.float32).cpu().clone()
    if base is not module:
        if getattr(module, "merged", False) or getattr(module, "disable_adapters", False):
            raise RuntimeError("the adapter must be attached, enabled and not merged during extraction")
        if getattr(module, "fan_in_fan_out", False):
            raise RuntimeError("fan_in_fan_out LoRA layers are not supported")
        for name in getattr(module, "active_adapters", []):
            if name in module.lora_A:
                delta = module.get_delta_weight(name).detach().to(torch.float32).cpu()
                if delta.shape != out.shape:
                    raise RuntimeError(f"LoRA delta {tuple(delta.shape)} does not fit weight {tuple(out.shape)}")
                out += delta
    return out


def module_shape(module_id: str, module: Any) -> ModuleShape:
    base = getattr(module, "base_layer", module)
    w = getattr(base, "weight", None)
    if w is None or w.dim() != 2:
        raise TypeError(f"module {module_id} ({type(base).__name__}) has no 2-D weight")
    return ModuleShape(module_id, int(w.shape[0]), int(w.shape[1]))


# ------------------------------------------------------------------ activations

def _pool_weights(mask: Any, pool: str) -> Any:
    torch = _torch()
    m = (mask != 0).to(torch.float32)
    if m.dim() != 2:
        raise ValueError(f"mask must be [batch, tokens], got {tuple(m.shape)}")
    counts = m.sum(dim=1, keepdim=True)
    if bool((counts == 0).any()):
        raise ValueError("an example has no token to pool")
    if pool == "mean":
        return m / counts
    last = m.shape[1] - 1 - m.flip(dims=[1]).argmax(dim=1)
    return torch.nn.functional.one_hot(last, m.shape[1]).to(torch.float32)


def _pooled(x: Any, weights: Any, what: str) -> Any:
    torch = _torch()
    if not torch.is_tensor(x):
        raise ShapeMismatch(f"{what} is {type(x).__name__}, not a tensor")
    b, t = weights.shape
    if x.dim() == 2 and x.shape[0] == b * t:
        x = x.reshape(b, t, x.shape[1])
    if x.dim() != 3 or tuple(x.shape[:2]) != (b, t):
        raise ShapeMismatch(f"{what} has shape {tuple(x.shape)}, expected [{b}, {t}, features]")
    return torch.einsum("btd,bt->bd", x.to(torch.float32), weights.to(x.device))


def collect_activations(model: Any, targets: Mapping[str, Any], batches: Iterable[Batch],
                        forward: Callable[[Any, Any], Any], *, pool: str = "mean",
                        on_shape_mismatch: str = "error") -> Activations:
    """Run `forward(model, batch.inputs)` for every batch with forward hooks on `targets`
    and return the pooled input / output of each target per example.

    The model is put in eval mode under `no_grad` and restored afterwards; hooks are
    always removed. `on_shape_mismatch="skip"` drops a module whose tensors are not
    [batch, tokens, features] (recorded in `skipped`) instead of raising `ShapeMismatch`.
    """
    torch = _torch()
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}")
    if on_shape_mismatch not in ("error", "skip"):
        raise ValueError("on_shape_mismatch must be 'error' or 'skip'")
    state: dict[str, Any] = {"weights": None}
    cur: dict[str, list[Any]] = {}
    skipped: dict[str, str] = {}
    rows = {mid: {s: {lb: [] for lb in LABELS} for s in SIDES} for mid in targets}
    calls: dict[str, set[int]] = {mid: set() for mid in targets}
    items: dict[str, list[dict[str, Any]]] = {lb: [] for lb in LABELS}

    def make_hook(mid: str):
        def hook(_module, args, output):
            if mid in skipped or state["weights"] is None:
                return
            try:
                if not args:
                    raise ShapeMismatch("called without a positional input")
                px = _pooled(args[0], state["weights"], "input")
                py = _pooled(output[0] if isinstance(output, (tuple, list)) else output, state["weights"], "output")
            except ShapeMismatch as e:
                if on_shape_mismatch == "skip":
                    skipped[mid] = str(e)
                    return
                raise ShapeMismatch(f"module {mid}: {e}") from None
            acc = cur.setdefault(mid, [0, 0, 0])
            acc[0], acc[1], acc[2] = acc[0] + px, acc[1] + py, acc[2] + 1
        return hook

    handles = [mod.register_forward_hook(make_hook(mid)) for mid, mod in targets.items()]
    was_training = bool(getattr(model, "training", False))
    try:
        if hasattr(model, "eval"):
            model.eval()
        with torch.no_grad():
            for batch in batches:
                labels = list(batch.labels)
                bad = sorted(set(labels) - set(LABELS))
                if bad:
                    raise ValueError(f"unknown review labels {bad}")
                meta = list(batch.meta) or [{} for _ in labels]
                weights = _pool_weights(torch.as_tensor(batch.mask), pool)
                if weights.shape[0] != len(labels) or len(meta) != len(labels):
                    raise ValueError("mask, labels and meta of a batch must have the same length")
                state["weights"] = weights
                cur.clear()
                forward(model, batch.inputs)
                state["weights"] = None
                for mid in targets:
                    if mid in skipped:
                        continue
                    if mid not in cur:
                        raise RuntimeError(f"module {mid} was not called during the forward pass")
                    px, py, n = cur[mid]
                    calls[mid].add(n)
                    for b, lb in enumerate(labels):
                        rows[mid]["in"][lb].append((px[b] / n).cpu())
                        rows[mid]["out"][lb].append((py[b] / n).cpu())
                for lb, m in zip(labels, meta):
                    items[lb].append(dict(m))
    finally:
        for h in handles:
            h.remove()
        if was_training and hasattr(model, "train"):
            model.train()

    out_rows: dict[str, dict[str, dict[str, Any]]] = {}
    calls_out: dict[str, int] = {}
    for mid in targets:
        if mid in skipped:
            continue
        if len(calls[mid]) > 1:
            raise RuntimeError(f"module {mid} was called a varying number of times per forward: {sorted(calls[mid])}")
        calls_out[mid] = next(iter(calls[mid]), 0)
        dims = {"in": None, "out": None}
        for s in SIDES:
            for lb in LABELS:
                if rows[mid][s][lb]:
                    dims[s] = rows[mid][s][lb][0].shape[0]
        out_rows[mid] = {
            s: {lb: (torch.stack(rows[mid][s][lb]) if rows[mid][s][lb]
                     else torch.zeros(0, dims[s] or 0, dtype=torch.float32)) for lb in LABELS}
            for s in SIDES}
    return Activations(out_rows, calls_out, items, skipped, pool)


# ------------------------------------------------------------------ writing

def _round(x: float) -> float:
    return float(f"{x:.4g}") if math.isfinite(x) else x


def _side_stats(c: Any, i: Any) -> dict[str, Any] | None:
    """Summary of one side of one module for the prompt: norms of the two group means,
    the norm of their difference relative to the mean norm, and their cosine."""
    torch = _torch()
    if len(c) == 0 or len(i) == 0:
        return None
    mc, mi = c.double().mean(dim=0), i.double().mean(dim=0)
    nc, ni, nd = float(mc.norm()), float(mi.norm()), float((mc - mi).norm())
    cos = float(torch.dot(mc, mi) / (nc * ni)) if nc > 0 and ni > 0 else float("nan")
    return {"norm_correct": _round(nc), "norm_incorrect": _round(ni),
            "contrast_rel": _round(nd / (0.5 * (nc + ni))) if nc + ni > 0 else 0.0, "cos": _round(cos)}


def write_inputs(out_dir: str | Path, *, layout: Sequence[ModuleShape], weights: Mapping[str, Any],
                 activations: Activations, caps: Caps, key_prefix: str = INKLING_KEY_PREFIX,
                 source: Mapping[str, Any] | None = None) -> Manifest:
    """Write the extraction directory atomically (a sibling temporary directory is renamed
    into place; an existing `out_dir` is refused). `weights` maps the editable module ids
    to float32 [out, in] tensors, in the order the program will see them."""
    import numpy as np

    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; extraction directories are never overwritten")
    shapes = {m.id: m for m in layout}
    n = {lb: len(activations.items[lb]) for lb in LABELS}
    tmp = out_dir.with_name(f".tmp-{out_dir.name}-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        modules = []
        for index, (mid, w) in enumerate(weights.items()):
            api.check_module_id(mid)
            if mid not in shapes or tuple(w.shape) != (shapes[mid].out_features, shapes[mid].in_features):
                raise ValueError(f"weight of {mid} does not match the adapter layout")
            w32 = w.detach().float().cpu()
            if not bool(w32.isfinite().all()):
                raise ValueError(f"weight of {mid} has non-finite values")
            np.save(tmp / api.weight_file(index), w32.numpy(), allow_pickle=False)
            entry: dict[str, Any] = {
                "id": mid, "index": index, "out": int(w32.shape[0]), "in": int(w32.shape[1]),
                "fro_norm": float(w32.double().norm()), "weight": api.weight_file(index),
                "calls_per_forward": activations.calls_per_forward.get(mid), "acts": None, "stats": None}
            if mid in activations.rows:
                acts = activations.rows[mid]
                for s, d in (("in", entry["in"]), ("out", entry["out"])):
                    for lb in LABELS:
                        a = acts[s][lb]
                        if a.shape[0] != n[lb] or (a.shape[0] and a.shape[1] != d):
                            raise ValueError(f"activations of {mid} ({s}, {lb}) have shape {tuple(a.shape)}, "
                                             f"expected [{n[lb]}, {d}]")
                        a = a.reshape(n[lb], d).float()
                        if not bool(a.isfinite().all()):
                            raise ValueError(f"activations of {mid} ({s}, {lb}) have non-finite values")
                        np.save(tmp / api.acts_file(index, s, lb), a.numpy(), allow_pickle=False)
                entry["acts"] = {s: {lb: api.acts_file(index, s, lb) for lb in LABELS} for s in SIDES}
                entry["stats"] = {s: _side_stats(acts[s]["correct"], acts[s]["incorrect"]) for s in SIDES}
            modules.append(entry)
        manifest = {
            "format": api.FORMAT_VERSION, "extractor_version": EXTRACTOR_VERSION, "caps": caps.to_dict(),
            "key_prefix": key_prefix,
            "layout": [{"id": m.id, "out": m.out_features, "in": m.in_features} for m in layout],
            "modules": modules,
            "review": {"n_correct": n["correct"], "n_incorrect": n["incorrect"], "pool": activations.pool,
                       "items": activations.items, "skipped_modules": activations.skipped},
            "source": dict(source or {}),
        }
        raw = json.dumps(manifest, indent=1, sort_keys=True).encode()
        parsed = api.parse_manifest(raw)  # what we write must be what the readers accept
        (tmp / api.MANIFEST_NAME).write_bytes(raw)
        for p in tmp.iterdir():
            p.chmod(0o644)
        tmp.chmod(0o755)
        os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return parsed


def extract(model: Any, targets: Mapping[str, Any], batches: Iterable[Batch],
            forward: Callable[[Any, Any], Any], out_dir: str | Path, *, caps: Caps,
            layout: Sequence[ModuleShape] | None = None, editable: Sequence[str] | None = None,
            key_prefix: str = INKLING_KEY_PREFIX, pool: str = "mean", on_shape_mismatch: str = "error",
            source: Mapping[str, Any] | None = None) -> Manifest:
    """Weights and review activations of the `editable` targets (default: all) -> `out_dir`.

    `layout` is the full adapter layout (default: the shapes of all `targets`); the
    composed adapter carries a tensor pair for each of its modules, editable or not.
    """
    layout = list(layout) if layout is not None else [module_shape(mid, mod) for mid, mod in targets.items()]
    ids = list(targets) if editable is None else list(editable)
    missing = sorted(set(ids) - set(targets))
    if missing or len(set(ids)) != len(ids):
        raise ValueError(f"editable modules must be distinct targets; unknown: {missing[:3]}")
    chosen = {mid: targets[mid] for mid in ids}
    acts = collect_activations(model, chosen, batches, forward, pool=pool, on_shape_mismatch=on_shape_mismatch)
    weights = {mid: effective_weight(mod) for mid, mod in chosen.items()}
    return write_inputs(out_dir, layout=layout, weights=weights, activations=acts, caps=caps,
                        key_prefix=key_prefix, source=source)


# ------------------------------------------------------------------ review -> batches

def review_batches(items: Sequence[Any], encode: Callable[[str], list[int]], *, max_seq_len: int,
                   span: str = "turn", batch_size: int = 1, max_per_label: int = 128,
                   pad_token_id: int = 0, device: Any = None) -> Iterator[Batch]:
    """Teacher-forced batches from review items (`rsi.edit.grading.ReviewItem`): the
    prompt exactly as served, followed by the model's own turn.

    `span` chooses the pooled tokens: the model's "turn" (default), the "prompt", or
    "all". At most `max_per_label` items per label are used, in the given order; items
    without any text, or whose span is empty after cutting to `max_seq_len`, are skipped.
    Inputs are `{"input_ids", "attention_mask"}` tensors.
    """
    torch = _torch()
    from rsi.train.data import render_prompt, render_target, served_effort_name

    if span not in SPANS:
        raise ValueError(f"span must be one of {SPANS}")
    if max_seq_len < 1 or batch_size < 1 or max_per_label < 1:
        raise ValueError("max_seq_len, batch_size and max_per_label must be positive")
    taken = {lb: 0 for lb in LABELS}
    rows = []
    for it in items:
        label = "correct" if it.correct else "incorrect"
        if taken[label] >= max_per_label or not (it.answer or it.reasoning):
            continue
        prompt = encode(render_prompt([{"role": "user", "content": it.prompt}],
                                      served_effort_name(it.reasoning_effort)))
        target = encode(render_target(it.answer, it.reasoning or None, complete=not it.truncated))
        ids = (prompt + target)[:max_seq_len]
        n_prompt = min(len(prompt), len(ids))
        lo, hi = {"turn": (n_prompt, len(ids)), "prompt": (0, n_prompt), "all": (0, len(ids))}[span]
        if hi <= lo:
            continue
        taken[label] += 1
        rows.append((ids, lo, hi, label, {"task_id": it.task_id, "domain": it.domain, "difficulty": it.difficulty,
                                          "truncated": bool(it.truncated), "seed": it.seed, "n_tokens": len(ids)}))
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        width = max(len(r[0]) for r in chunk)
        ids = torch.full((len(chunk), width), pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), width), dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.float32)
        for b, (seq, lo, hi, _, _) in enumerate(chunk):
            ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[b, :len(seq)] = 1
            mask[b, lo:hi] = 1.0
        if device is not None:
            ids, attn = ids.to(device), attn.to(device)
        yield Batch({"input_ids": ids, "attention_mask": attn}, mask, [r[3] for r in chunk], [r[4] for r in chunk])


def extract_inkling(*, review_path: str | Path, out_dir: str | Path, caps: Caps,
                    base: str | None = None, parent_adapter: str | Path | None = None,
                    max_seq_len: int = 8192, span: str = "turn", pool: str = "mean", batch_size: int = 1,
                    max_per_label: int = 128, layers: Sequence[int] | None = None,
                    kinds: Sequence[str] | None = None, on_shape_mismatch: str = "error",
                    source: Mapping[str, Any] | None = None) -> Manifest:
    """Real-model extraction: load Inkling 2 Mini with the parent's adapter through
    `rsi.train._runtime.load_model` (Unsloth, BF16, one GPU) and extract every servable
    attention projection (or the `layers` / `kinds` subset) on the review file.

    Without a parent a fresh rank-1 adapter is attached; its B is zero, so the weights
    and activations are those of the base model.
    """
    from rsi.edit.grading import load_review
    from rsi.train import _runtime as rt
    from rsi.train.data import PAD_TOKEN_ID, make_encoder

    base = base or rt.DEFAULT_BASE
    rank, alpha, parent_hash = 1, 1, None
    if parent_adapter is not None:
        cfg = json.loads((Path(parent_adapter) / "adapter_config.json").read_text())
        rank, alpha = int(cfg["r"]), cfg["lora_alpha"]
        parent_hash = rt.tensors_sha256(parent_adapter)
    items = load_review(review_path)
    model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, alpha=alpha, attention_only=True,
                                     init_adapter=parent_adapter, gc_keep_layers=0)
    targets = find_adapter_modules(model)
    layout = [module_shape(mid, mod) for mid, mod in targets.items()]
    editable = select_modules(list(targets), layers, kinds)
    if not editable:
        raise ValueError("the layers / kinds selection leaves no editable module")
    batches = review_batches(items, make_encoder(tok), max_seq_len=max_seq_len, span=span, batch_size=batch_size,
                             max_per_label=max_per_label, pad_token_id=PAD_TOKEN_ID, device=model.device)

    def forward(m: Any, inputs: dict[str, Any]) -> Any:
        return m(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])

    src = {"base": base, "parent_adapter": None if parent_adapter is None else str(parent_adapter),
           "parent_adapter_sha256": parent_hash, "review_path": str(review_path), "n_review_items": len(items),
           "max_seq_len": max_seq_len, "span": span, "max_per_label": max_per_label,
           "versions": info.get("versions"), **dict(source or {})}
    return extract(model, targets, batches, forward, out_dir, caps=caps, layout=layout, editable=editable,
                   pool=pool, on_shape_mismatch=on_shape_mismatch, source=src)
