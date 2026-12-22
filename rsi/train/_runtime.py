"""Shared training runtime: model + LoRA loading, seeding, the optimisation loop,
adapter saving. torch / unsloth are imported inside functions so that this module
(and `rsi.train.sft` / `rsi.train.opsd`) import in the GPU-free dev image.

Only attention-only adapters can be served (see `rsi.train.adapter_convert`):
vLLM cannot load expert (MoE) LoRA tensors, cannot serve a BF16-merged model, and
Unsloth cannot export NVFP4 for this model. `attention_only=False` trains, but the
result is NOT SERVABLE YET; it is there for offline comparisons only.
"""
from __future__ import annotations

import contextvars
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


# The base kept by `load_model(reuse=True)` for the next call with the same settings in this process
# (consecutive rounds): key, model, tokenizer, its load time, and the fresh adapter of each seed.
_KEPT: dict[str, Any] = {}


def lora_options(modules: Sequence[str] | None = None, layers: Sequence[int] | None = None,
                 gradient_checkpointing: str | bool = "unsloth", reuse: bool = False) -> dict[str, Any]:
    """The `load_model` keywords of these trainer options, only those that differ from the
    defaults, so that a trainer called with its defaults makes the call it always made."""
    out: dict[str, Any] = {}
    if modules is not None:
        out["lora_modules"] = [str(m) for m in modules]
    if layers is not None:
        out["lora_layers"] = [int(x) for x in layers]
    if gradient_checkpointing != "unsloth":
        out["gradient_checkpointing"] = gradient_checkpointing
    if reuse:
        out["reuse"] = True
    return out


def release_model() -> None:
    """Forget the base kept by `load_model(reuse=True)`; its memory is freed once nothing else holds it."""
    import gc
    import sys

    _KEPT.clear()
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _student_state(model: Any) -> dict[str, Any]:
    from peft import get_peft_model_state_dict

    return {k: v.detach().to("cpu", copy=True)
            for k, v in get_peft_model_state_dict(model, adapter_name=STUDENT_ADAPTER).items()}


def _reset_kept(model: Any, fresh: dict[str, Any] | None) -> None:
    """A kept model as `get_peft_model` left it: only the student adapter (a frozen teacher of an
    earlier call is deleted), trainable, no gradients; with `fresh`, the student's weights are set
    to that state (the fresh adapter of the same seed)."""
    from peft import set_peft_model_state_dict

    if TEACHER_ADAPTER in getattr(model, "peft_config", {}):
        model.delete_adapter(TEACHER_ADAPTER)
    model.set_adapter(STUDENT_ADAPTER)
    if fresh is not None:
        set_peft_model_state_dict(model, fresh, adapter_name=STUDENT_ADAPTER)
        if any(not v.equal(fresh[k].to(v.device, v.dtype)) for k, v in _student_state(model).items()):
            raise RuntimeError("the fresh adapter of the kept base was not restored")
    _set_trainable(model)
    model.zero_grad(set_to_none=True)
    model.train()


def load_model(base: str = DEFAULT_BASE, *, max_seq_len: int, rank: int, alpha: int | None = None,
               attention_only: bool = True, seed: int = 0, init_adapter: str | Path | None = None,
               gc_keep_layers: str | int | None = None, lora_modules: Sequence[str] | None = None,
               lora_layers: Sequence[int] | None = None, gradient_checkpointing: str | bool = "unsloth",
               reuse: bool = False) -> tuple[Any, Any, dict[str, Any]]:
    """Load the BF16 base once and attach a trainable LoRA adapter.

    `gc_keep_layers` sets UNSLOTH_GC_KEEP_LAYERS (0 = recompute every layer in the
    backward pass: lowest VRAM; unset = Unsloth keeps activations for as many layers
    as fit in free VRAM). `lora_modules` (Unsloth `target_modules`, e.g. the attention
    projections to adapt), `lora_layers` (`layers_to_transform`: decoder layer indices) and
    `gradient_checkpointing` (`use_gradient_checkpointing`: "unsloth", True, False) go to
    `get_peft_model`; their defaults are the reference setup of docs/compat.md.

    `reuse=True` keeps the loaded base in this process and hands it to the next `reuse=True` call
    with the same settings instead of loading it again (consecutive rounds): the frozen teacher
    adapter of the earlier call is deleted and the student adapter is set to `init_adapter`, or,
    without one, to the fresh adapter `get_peft_model` made for the same seed (a fresh adapter of
    another seed loads the base again, so the result never depends on the reuse). Any other load
    drops the kept base first. `info` has `load_s` (base and LoRA attach; 0 when reused),
    `adapter_load_s` (copying `init_adapter` in), `base_reused` and `base_load_s` (the kept base's
    own load time). Returns (model, tokenizer, info).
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
    options = lora_options(lora_modules, lora_layers, gradient_checkpointing)
    key = json.dumps([base, max_seq_len, rank, alpha, attention_only, gc_keep_layers, options], default=str)
    reusable = reuse and _KEPT.get("key") == key and (init_adapter is not None or seed in _KEPT["fresh"])
    if _KEPT and not reusable:
        release_model()

    t0 = time.perf_counter()
    if reusable:
        model, tok = _KEPT["model"], _KEPT["tok"]
        _reset_kept(model, None if init_adapter is not None else _KEPT["fresh"][seed])
        info.update(load_s=0.0, base_reused=True, base_load_s=_KEPT["load_s"])
    else:
        peft_kw: dict[str, Any] = {}
        if lora_modules is not None:
            peft_kw["target_modules"] = options["lora_modules"]
        if lora_layers is not None:
            peft_kw["layers_to_transform"] = options["lora_layers"]
        model, tok = FastModel.from_pretrained(
            model_name=base, max_seq_length=max_seq_len, load_in_4bit=False, full_finetuning=False)
        model = FastModel.get_peft_model(
            model, finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=not attention_only,
            r=rank, lora_alpha=alpha, lora_dropout=0, bias="none",
            use_gradient_checkpointing=gradient_checkpointing, random_state=seed, **peft_kw)
        info["load_s"] = round(time.perf_counter() - t0, 1)
        if reuse:
            _KEPT.update(key=key, model=model, tok=tok, load_s=info["load_s"], fresh={seed: _student_state(model)})
            info.update(base_reused=False, base_load_s=info["load_s"])
    info.update(options)

    t1 = time.perf_counter()
    if init_adapter is not None:
        load_adapter_weights(model, init_adapter, STUDENT_ADAPTER)
        info["init_adapter"] = str(init_adapter)
        info["init_adapter_sha256"] = tensors_sha256(init_adapter)
    info["adapter_load_s"] = round(time.perf_counter() - t1, 2)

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


# ------------------------------------------------------------------ resuming an interrupted optimisation
#
# `run_loop` inside `resumable(directory)` keeps a checkpoint of its optimisation: the trainable
# weights, the optimiser state (AdamW moments and step counts), the position in the schedule and in
# the data (the next optimiser step: the micro-batches are a deterministic function of the call's
# seed, so the step index is the data position), the RNG states (python, numpy, torch, CUDA) and the
# loss curve so far. It is written every `every_s` seconds and when the loop ends. Called again in
# the same block after an interruption - the same trainer, data and arguments: `rsi.pipeline.metered`
# keys the directory by the sub-step - the loop starts at the checkpointed step with everything
# restored, and reports `resumed_from_step`, `steps_reused` and `steps_recomputed`. A checkpoint of
# another optimisation (other step count, batch sizes, learning rate, parameter shapes) is ignored.
# Each `run_loop` call of the block has its own slot (loop_000, loop_001, ...: a trainer with several
# rounds calls it once per round, in a fixed order).

RESUME_STATE = "state.pt"
DEFAULT_CHECKPOINT_S = 600.0  # $RSI_TRAIN_CHECKPOINT_S overrides
_RESUME: contextvars.ContextVar[dict | None] = contextvars.ContextVar("rsi_train_resume", default=None)


@contextmanager
def resumable(directory: str | Path, *, every_s: float | None = None) -> Iterator[None]:
    """Checkpoint (and resume) every `run_loop` called in this block under `directory`."""
    if every_s is None:
        every_s = float(os.environ.get("RSI_TRAIN_CHECKPOINT_S") or DEFAULT_CHECKPOINT_S)
    token = _RESUME.set({"dir": Path(directory), "n": 0, "every_s": float(every_s)})
    try:
        yield
    finally:
        _RESUME.reset(token)


def _resume_slot() -> tuple[Path, float] | None:
    ctx = _RESUME.get()
    if ctx is None:
        return None
    slot = ctx["dir"] / f"loop_{ctx['n']:03d}"
    ctx["n"] += 1
    return slot, ctx["every_s"]


def _to_cpu(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def _rng_state() -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    try:
        import numpy as np
        out["numpy"] = np.random.get_state()
    except ImportError:
        pass
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _set_rng_state(state: dict[str, Any]) -> None:
    import torch

    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "numpy" in state:
        try:
            import numpy as np
            np.random.set_state(state["numpy"])
        except ImportError:
            pass
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _fingerprint(params: Sequence[Any], micro_batches: Sequence[Any], **settings: Any) -> str:
    sizes = [len(mb) if hasattr(mb, "__len__") else None for mb in micro_batches]
    blob = json.dumps({"settings": settings, "shapes": [list(p.shape) for p in params], "sizes": sizes},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _load_resume(slot: Path, fingerprint: str) -> dict[str, Any] | None:
    import torch

    path = slot / RESUME_STATE
    if not path.is_file():
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # a torn or foreign file: start from the beginning
        return None
    return state if isinstance(state, dict) and state.get("fingerprint") == fingerprint else None


def _save_resume(slot: Path, state: dict[str, Any]) -> None:
    import torch

    slot.mkdir(parents=True, exist_ok=True)
    tmp = slot / f".{RESUME_STATE}.{os.getpid()}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, slot / RESUME_STATE)


def step_groups(n_micro: int, grad_accum: int) -> list[range]:
    """The micro-batch indices of each optimiser step: `grad_accum` consecutive ones, the last
    step takes what is left."""
    if grad_accum < 1:
        raise ValueError("grad_accum must be >= 1")
    return [range(s, min(s + grad_accum, n_micro)) for s in range(0, n_micro, grad_accum)]


LossPart = tuple[Any, int, dict]


def run_loop(model: Any, micro_batches: Sequence[Any], loss_fn: Callable[[Any], LossPart | Iterator[LossPart]],
             *, lr: float, grad_accum: int = 1, warmup_steps: int = 0, schedule: str = "cosine",
             weight_decay: float = 0.0, max_grad_norm: float | None = 1.0,
             norm_fn: Callable[[Any], float] | None = None,
             log_every: int = 10, log: Callable[[str], None] = print,
             after_step: Callable[[int], dict | None] | None = None) -> dict[str, Any]:
    """Optimise the trainable parameters. One optimiser step consumes `grad_accum`
    micro-batches; `loss_fn(batch)` returns (loss, n_tokens, extras-for-the-curve).
    A generator may yield additive parts of that tuple. Each part gets its own
    backward pass with the same batch scale, so graphs need not coexist.
    `after_step(n)` is called after optimiser step n (1-based), outside its `step_s`; a dict it
    returns is added to that step's curve record (e.g. a diagnostic measured every k steps).

    With `norm_fn`, the loss of a step is a mean over everything in its micro-batches:
    `loss_fn(batch)` returns the batch's SUM (of weighted per-token losses, say) and
    `norm_fn(batch)` what that sum is a sum over (the batch's weighted token count, computed
    without a forward pass); the step minimises Σ sums / Σ norms over its micro-batches, and
    the extras are sums divided the same way. So splitting the same examples into more, smaller
    micro-batches gives the same gradient. Without it, each `loss_fn(batch)` is already a mean
    and the step averages the micro-batches equally (a micro-batch of one short example then
    weighs as much as one of many long ones).

    Inside `resumable(...)` the optimisation is checkpointed and an interrupted one resumes (see
    above `resumable`); the result then also has `resumed_from_step`, `steps_reused` and
    `steps_recomputed`, and `train_s` is the time of this call (`train_s_reused`: the earlier ones')."""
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
    slot = _resume_slot()
    start, fingerprint, every_s, reused_s = 0, "", 0.0, 0.0
    if slot is not None:
        slot_dir, every_s = slot
        fingerprint = _fingerprint(params, micro_batches, n_steps=n_steps, grad_accum=grad_accum, lr=lr,
                                   warmup_steps=warmup_steps, schedule=schedule, weight_decay=weight_decay,
                                   max_grad_norm=max_grad_norm, normalised=norm_fn is not None)
        saved = _load_resume(slot_dir, fingerprint)
        if saved is not None:
            with torch.no_grad():
                for p, v in zip(params, saved["params"], strict=True):
                    p.copy_(v.to(device=p.device, dtype=p.dtype))
            opt.load_state_dict(saved["opt"])
            _set_rng_state(saved["rng"])
            start, tokens_total, reused_s = int(saved["step"]), int(saved["tokens"]), float(saved["train_s"])
            out["curve"] = list(saved["curve"])
            log(f"resuming at step {start}/{n_steps} from {slot_dir}")
        out.update(resumed_from_step=start, steps_reused=start, steps_recomputed=n_steps - start,
                   train_s_reused=round(reused_s, 2))

    def checkpoint(next_step: int) -> None:
        _save_resume(slot_dir, {"fingerprint": fingerprint, "step": next_step, "tokens": tokens_total,
                                "train_s": reused_s + time.perf_counter() - t_start,
                                "params": [_to_cpu(p) for p in params], "opt": _to_cpu(opt.state_dict()),
                                "rng": _rng_state(), "curve": out["curve"]})

    last_save = time.perf_counter()
    for step in range(start, n_steps):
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
            result = loss_fn(mb)
            parts = result if isinstance(result, Iterator) else iter((result,))
            del result
            any_part = False
            for loss, n_tok, ex in parts:
                any_part = True
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                (loss * scale).backward()
                loss_sum += loss.item() * scale
                tokens += n_tok
                for k, v in ex.items():
                    extras[k] = extras.get(k, 0.0) + v * scale
                del loss
            if not any_part:
                raise ValueError("empty micro-batch loss iterator")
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
        if after_step is not None:
            rec.update(after_step(step + 1) or {})
        if log_every and (step % log_every == 0 or step == n_steps - 1):
            log(f"step {step + 1}/{n_steps} loss {rec['loss']:.4f} lr {cur_lr:.2e} "
                f"{rec['step_s']:.2f}s tok {tokens}")
        if slot is not None and (step == n_steps - 1 or time.perf_counter() - last_save >= every_s):
            checkpoint(step + 1)  # also at the end: a stop before the adapter is saved repeats no step
            last_save = time.perf_counter()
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
