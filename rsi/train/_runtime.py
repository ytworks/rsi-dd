"""Shared training runtime: model + LoRA loading, seeding, the optimisation loop,
adapter saving. torch / unsloth are imported inside functions so that this module
(and `rsi.train.sft` / `rsi.train.opsd`) import in the GPU-free dev image.

Only attention-only adapters can be served (see `rsi.train.adapter_convert`):
vLLM cannot load expert (MoE) LoRA tensors, cannot serve a BF16-merged model, and
Unsloth cannot export NVFP4 for this model. `attention_only=False` trains, but the
result is NOT SERVABLE YET; it is there for offline comparisons only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from rsi.train.adapter_convert import UnsupportedAdapter, convert_key

DEFAULT_BASE = "unsloth/Inkling-2-Mini"
STUDENT_ADAPTER = "default"
TEACHER_ADAPTER = "teacher"


def lr_at(step: int, total_steps: int, base_lr: float, warmup_steps: int = 0,
          schedule: str = "cosine", min_ratio: float = 0.0) -> float:
    """Learning rate for 0-based optimiser step `step`: linear warm-up, then
    cosine / linear decay to `min_ratio * base_lr`, or constant."""
    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError("need 0 <= step < total_steps")
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if schedule == "constant":
        return base_lr
    span = max(1, total_steps - warmup_steps)
    frac = (step - warmup_steps) / span
    if schedule == "cosine":
        shape = 0.5 * (1.0 + math.cos(math.pi * frac))
    elif schedule == "linear":
        shape = 1.0 - frac
    else:
        raise ValueError(f"unknown schedule: {schedule}")
    return base_lr * (min_ratio + (1.0 - min_ratio) * shape)


def adapter_tensor_names(adapter_dir: str | Path) -> list[str]:
    with open(Path(adapter_dir) / "adapter_model.safetensors", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return sorted(k for k in header if k != "__metadata__")


def is_servable(adapter_dir: str | Path) -> bool:
    """True when every tensor of the saved adapter converts to a vLLM name."""
    try:
        for k in adapter_tensor_names(adapter_dir):
            convert_key(k)
    except UnsupportedAdapter:
        return False
    return True


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def tensors_sha256(adapter_dir: str | Path) -> str:
    """Hash of tensor names, shapes and bytes, ignoring safetensors metadata."""
    with open(Path(adapter_dir) / "adapter_model.safetensors", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        h = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % 2**32)
    except ImportError:
        pass
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(base: str = DEFAULT_BASE, *, max_seq_len: int, rank: int, alpha: int | None = None,
               attention_only: bool = True, seed: int = 0, init_adapter: str | Path | None = None,
               gc_keep_layers: str | int | None = None) -> tuple[Any, Any, dict[str, Any]]:
    """Load the BF16 base once and attach a trainable LoRA adapter.

    `gc_keep_layers` sets UNSLOTH_GC_KEEP_LAYERS (0 = recompute every layer in the
    backward pass: lowest VRAM; unset = Unsloth keeps activations for as many layers
    as fit in free VRAM). Returns (model, tokenizer, info).
    """
    if gc_keep_layers is not None:
        os.environ["UNSLOTH_GC_KEEP_LAYERS"] = str(gc_keep_layers)
    # unsloth must be imported before torch/transformers: keep this order
    from unsloth import FastModel  # isort: skip
    import torch  # isort: skip

    seed_everything(seed)
    info: dict[str, Any] = {"base": base, "attention_only": attention_only,
                            "servable": bool(attention_only)}
    if init_adapter is not None:
        cfg = json.loads((Path(init_adapter) / "adapter_config.json").read_text())
        if cfg.get("r") != rank:
            raise ValueError(f"init_adapter has r={cfg.get('r')}, requested rank={rank}")
        alpha = cfg.get("lora_alpha", alpha) if alpha is None else alpha
        if cfg.get("lora_alpha") != alpha:
            raise ValueError(f"init_adapter has lora_alpha={cfg.get('lora_alpha')}, requested {alpha}")
    alpha = rank if alpha is None else alpha

    t0 = time.perf_counter()
    model, tok = FastModel.from_pretrained(
        model_name=base, max_seq_length=max_seq_len, load_in_4bit=False, full_finetuning=False)
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=not attention_only,
        r=rank, lora_alpha=alpha, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=seed)
    info["load_s"] = round(time.perf_counter() - t0, 1)

    if init_adapter is not None:
        load_adapter_weights(model, init_adapter, STUDENT_ADAPTER)
        info["init_adapter"] = str(init_adapter)
        info["init_adapter_sha256"] = tensors_sha256(init_adapter)

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if attention_only:
        bad = [n for n, _ in trainable if ".self_attn." not in n]
        if bad:
            raise RuntimeError(f"attention_only adapter has non-attention tensors, e.g. {bad[:3]}")
    info.update(rank=rank, lora_alpha=alpha, trainable_params=sum(p.numel() for _, p in trainable),
                trainable_tensors=len(trainable),
                vram_after_load_gb=round(torch.cuda.memory_allocated() / 2**30, 2),
                versions=versions())
    return model, tok, info


def versions() -> dict[str, str]:
    import peft
    import torch
    import transformers
    import unsloth

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "unsloth": unsloth.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def load_adapter_weights(model: Any, adapter_dir: str | Path, adapter_name: str) -> int:
    """Copy saved LoRA weights into the already attached adapter `adapter_name` and
    verify every tensor arrived. Returns the number of tensors."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, saved, adapter_name=adapter_name)
    now = get_peft_model_state_dict(model, adapter_name=adapter_name)
    if set(now) != set(saved):
        diff = sorted(set(now) ^ set(saved))
        raise RuntimeError(f"adapter {adapter_dir} does not match the model's LoRA layout "
                           f"({len(diff)} differing tensors, e.g. {diff[:3]})")
    for k, v in saved.items():
        if not torch.equal(now[k].detach().cpu().to(v.dtype), v):
            raise RuntimeError(f"adapter tensor {k} was not loaded")
    return len(saved)


def add_frozen_teacher(model: Any, adapter_dir: str | Path) -> None:
    """Attach a second, frozen adapter (an earlier checkpoint) used only as teacher."""
    cfg = model.peft_config[STUDENT_ADAPTER]
    saved = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    if saved.get("r") != cfg.r or saved.get("lora_alpha") != cfg.lora_alpha:
        raise ValueError("teacher adapter must have the same rank and alpha as the student")
    model.add_adapter(TEACHER_ADAPTER, cfg)
    load_adapter_weights(model, adapter_dir, TEACHER_ADAPTER)
    model.set_adapter(STUDENT_ADAPTER)
    _set_trainable(model)


def _set_trainable(model: Any) -> None:
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad_(f".{STUDENT_ADAPTER}" in n)


@contextmanager
def teacher_mode(model: Any, frozen_adapter: bool) -> Iterator[None]:
    """Run the model as the teacher: adapter disabled (base weights), or the frozen
    teacher adapter. The student adapter is active and trainable again afterwards."""
    try:
        if frozen_adapter:
            model.set_adapter(TEACHER_ADAPTER)
            yield
        else:
            with model.disable_adapter():
                yield
    finally:
        if frozen_adapter:
            model.set_adapter(STUDENT_ADAPTER)
        _set_trainable(model)


def step_groups(n_micro: int, grad_accum: int) -> list[range]:
    """The micro-batch indices of each optimiser step: `grad_accum` consecutive ones, the last
    step takes what is left."""
    if grad_accum < 1:
        raise ValueError("grad_accum must be >= 1")
    return [range(s, min(s + grad_accum, n_micro)) for s in range(0, n_micro, grad_accum)]


def run_loop(model: Any, micro_batches: Sequence[Any], loss_fn: Callable[[Any], tuple[Any, int, dict]],
             *, lr: float, grad_accum: int = 1, warmup_steps: int = 0, schedule: str = "cosine",
             weight_decay: float = 0.0, max_grad_norm: float | None = 1.0,
             norm_fn: Callable[[Any], float] | None = None,
             log_every: int = 10, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Optimise the trainable parameters. One optimiser step consumes `grad_accum`
    micro-batches; `loss_fn(batch)` returns (loss, n_tokens, extras-for-the-curve).

    With `norm_fn`, the loss of a step is a mean over everything in its micro-batches:
    `loss_fn(batch)` returns the batch's SUM (of weighted per-token losses, say) and
    `norm_fn(batch)` what that sum is a sum over (the batch's weighted token count, computed
    without a forward pass); the step minimises Σ sums / Σ norms over its micro-batches, and
    the extras are sums divided the same way. So splitting the same examples into more, smaller
    micro-batches gives the same gradient. Without it, each `loss_fn(batch)` is already a mean
    and the step averages the micro-batches equally (a micro-batch of one short example then
    weighs as much as one of many long ones)."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    groups = step_groups(len(micro_batches), grad_accum)
    n_steps = len(groups)
    out: dict[str, Any] = {"steps": n_steps, "micro_batches": len(micro_batches), "curve": []}
    if n_steps == 0:
        return out | {"tokens": 0, "train_s": 0.0, "step_s_median": None, "peak_vram_gb": None}
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    model.train()
    torch.cuda.reset_peak_memory_stats()
    tokens_total, t_start = 0, time.perf_counter()
    for step in range(n_steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cur_lr = lr_at(step, n_steps, lr, warmup_steps, schedule)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        group = [micro_batches[i] for i in groups[step]]
        if norm_fn is None:
            scale = 1.0 / len(group)
        else:  # the step's normaliser, known before the first backward pass
            total = float(sum(norm_fn(mb) for mb in group))
            scale = 1.0 / total if total > 0 else 0.0
        loss_sum, tokens, extras = 0.0, 0, {}
        for mb in group:
            loss, n_tok, ex = loss_fn(mb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            (loss * scale).backward()
            loss_sum += loss.item() * scale
            tokens += n_tok
            for k, v in ex.items():
                extras[k] = extras.get(k, 0.0) + v * scale
            del loss
        grad_norm = None
        if max_grad_norm is not None:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tokens_total += tokens
        rec = {"step": step + 1, "loss": round(loss_sum, 6), "lr": cur_lr,
               "tokens": tokens, "step_s": round(time.perf_counter() - t0, 4)}
        if grad_norm is not None:
            rec["grad_norm"] = round(grad_norm, 5)
        rec.update({k: round(v, 6) for k, v in extras.items()})
        out["curve"].append(rec)
        if log_every and (step % log_every == 0 or step == n_steps - 1):
            log(f"step {step + 1}/{n_steps} loss {rec['loss']:.4f} lr {cur_lr:.2e} "
                f"{rec['step_s']:.2f}s tok {tokens}")
    times = sorted(r["step_s"] for r in out["curve"])
    out.update(tokens=tokens_total, train_s=round(time.perf_counter() - t_start, 2),
               step_s_median=times[len(times) // 2],
               peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
               peak_vram_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
    return out


def save_adapter(model: Any, out_dir: str | Path) -> dict[str, Any]:
    """Save only the student adapter to `out_dir/adapter` (PEFT names; convert with
    `python -m rsi.train.adapter_convert` before serving)."""
    adapter_dir = Path(out_dir) / "adapter"
    model.save_pretrained(str(adapter_dir), selected_adapters=[STUDENT_ADAPTER])
    return {"adapter_dir": str(adapter_dir),
            "adapter_bytes": sum(p.stat().st_size for p in adapter_dir.iterdir() if p.is_file()),
            "adapter_sha256": tensors_sha256(adapter_dir),
            "servable": is_servable(adapter_dir)}


def write_metrics(out_dir: str | Path, metrics: dict[str, Any]) -> Path:
    path = Path(out_dir) / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=1, default=str))
    return path
