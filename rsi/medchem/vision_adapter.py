"""Isolated, zero-initialized vision LoRA for matched development trials.

Reuse the existing PEFT language adapter and its AdamW state. Vision weights
belong to this process only and have no vLLM or production checkpoint format.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import asdict
from pathlib import Path

from rsi.store.schemas import derive_seed
from rsi.train import _runtime as rt

from . import reasoning, session
from .common import digest, read, sha, write

ARMS = {
    "V0": (),
    "V1": ("connector",),
    "V2": ("last_block",),
    "V3": ("connector", "last_block"),
}


class Incompatible(RuntimeError):
    """An arm failed a technical check. It has no measured score."""


def targets(model, arm):
    """Resolve actual torch modules from the installed Inkling model.

    Transformers 5.25.1 places the bridge under the vision tower. Require
    an unambiguous tower and supported linear projections, never a substring
    match in the language model. The tower depth is not a constant.
    """
    from torch import nn

    if not ARMS[arm]:
        return {}
    towers = [
        (name, module)
        for name, module in model.named_modules()
        if name.rsplit(".", 1)[-1] == "vision_tower"
    ]
    if len(towers) != 1:
        raise Incompatible("expected one vision tower")
    prefix, tower = towers[0]
    roots = {}
    if "connector" in ARMS[arm]:
        roots["connector"] = "merger"
    if "last_block" in ARMS[arm]:
        layers = getattr(tower, "layers", None)
        if not isinstance(layers, nn.ModuleList) or not layers:
            raise Incompatible("cannot locate final visual block")
        roots["last_block"] = f"layers.{len(layers) - 1}"
    found = {}
    for group, root in roots.items():
        try:
            module = tower.get_submodule(root)
        except AttributeError as exc:
            raise Incompatible(f"missing {group}") from exc
        previous = len(found)
        for name, linear in module.named_modules():
            if not isinstance(linear, nn.Linear):
                continue
            path = ".".join(filter(None, (prefix, root, name)))
            weight = linear.weight
            if (
                type(linear) is not nn.Linear
                or not weight.is_floating_point()
                or weight.is_meta
                or tuple(weight.shape) != (linear.out_features, linear.in_features)
                or weight.requires_grad
                or any(m is linear for _, m in found.values())
            ):
                raise Incompatible(f"unsupported visual projection {path}")
            found[path] = group, linear
        if previous == len(found):
            raise Incompatible(f"no compatible projections in {group}")
    return found


def attach(trainer, arm, seed):
    """Attach B(A(x)) with alpha equal to rank. Keep language optimizer IDs."""
    import torch
    from torch import nn

    model = trainer.model
    if not trainer.params or any(
        ".language_model." not in "." + name
        or ".self_attn." not in name
        or ".lora_" not in name
        for name in trainer.params
    ):
        raise Incompatible("expected the frozen base with language attention LoRA")
    layers = targets(model, arm)
    if not layers:
        check_trainable(trainer)
        return {}
    # The same PEFT switch is used by reasoning.opening_policy for M0 KL.
    owner = next(
        (
            m
            for m in model.modules()
            if hasattr(m, "lora_A")
            and isinstance(getattr(m, "disable_adapters", None), bool)
        ),
        None,
    )
    if owner is None or owner.disable_adapters:
        raise Incompatible("language adapter switch unavailable")
    with rt.teacher_mode(model, False):
        if not owner.disable_adapters:
            raise Incompatible("cannot restore the M0 opening policy")
    if owner.disable_adapters:
        raise Incompatible("language adapter was not re-enabled")

    def residual(linear, args, out):
        if owner.disable_adapters:
            return out
        down, up = linear.vision_delta
        linear.vision_calls += 1
        return out + up(down(args[0].to(down.weight.dtype))).to(out.dtype)

    rank = trainer.cfg["rank"]
    annotated = {}
    added = {}
    for path, (group, linear) in layers.items():
        if group == "last_block":
            # Reentrant checkpointing discards the gradients of an otherwise
            # frozen tower when its image features require no gradients.
            block = model.get_submodule(path.split(".layers.")[0]).layers[-1]
            if hasattr(block, "gradient_checkpointing"):
                block.gradient_checkpointing = False
        # Parameter construction cannot perturb the paired training RNG.
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(derive_seed(seed, path))
            down = nn.Linear(linear.in_features, rank, bias=False, dtype=torch.float32)
            up = nn.Linear(rank, linear.out_features, bias=False, dtype=torch.float32)
            nn.init.zeros_(up.weight)
        delta = nn.ModuleList([down, up]).to(linear.weight.device)
        linear.add_module("vision_delta", delta)
        linear.vision_calls = 0
        linear.register_forward_hook(residual)
        annotated[path] = {
            "group": group,
            "type": type(linear).__name__,
            "shape": list(linear.weight.shape),
            "dtype": str(linear.weight.dtype),
            "rank": rank,
        }
        for name, p in delta.named_parameters():
            added[f"{path}.vision_delta.{name}"] = p
    trainer.optimizer.add_param_group({"params": list(added.values())})
    trainer.params.update(added)
    check_trainable(trainer)
    return annotated


def check_trainable(trainer):
    actual = {n: id(p) for n, p in trainer.model.named_parameters() if p.requires_grad}
    if actual != {n: id(p) for n, p in trainer.params.items()}:
        raise Incompatible("trainable tensor set changed")


def serving_check(layout):
    """Probe the installed converter's actual key handling, without exporting.

    Trial restoration cannot certify a production vLLM load. Missing vision
    support is a reported incompatibility, never silent language-only serving.
    """
    from rsi.train.adapter_convert import UnsupportedAdapter, convert_key

    for path in layout:
        for branch in ("lora_A", "lora_B"):
            try:
                convert_key(f"{path}.{branch}.weight")
            except UnsupportedAdapter:
                return {"status": "unsupported", "projection": path, "restored": False}
    return {"status": "unverified", "restored": False}


def _head_state(trainer):
    head = getattr(trainer, "numeric_head", None)
    return rt._to_cpu(head.state_dict()) if head is not None else None


def train_batch(trainer, examples, recipe):
    """No dispatcher, serving conversion or trainer checkpoint publication."""
    import torch

    trainer.model.train()
    check_trainable(trainer)
    opt = trainer.optimizer
    opt.zero_grad(set_to_none=True)
    effective_lr = session.step_lr(
        recipe.actual_lr(), trainer.step, getattr(recipe, "lr_warmup_steps", 0)
    )
    weight_decay = getattr(recipe, "weight_decay", 0.0)
    numeric_head = getattr(trainer, "numeric_head", None)
    head_ids = (
        {id(p) for p in numeric_head.parameters()}
        if numeric_head is not None
        else set()
    )
    for group in opt.param_groups:
        if head_ids and any(id(p) in head_ids for p in group["params"]):
            group["lr"] = effective_lr * 10.0
            group["weight_decay"] = 0.0
        else:
            group["lr"] = effective_lr
            group["weight_decay"] = weight_decay
    loss, tokens, _, _ = trainer._backward(
        examples, "sft", profile=reasoning.PROFILE, recipe=asdict(recipe)
    )
    check_trainable(trainer)
    norm = torch.nn.utils.clip_grad_norm_(
        trainer.params.values(), recipe.max_grad_norm, error_if_nonfinite=True
    )
    if getattr(trainer, "numeric_head", None) is not None:
        torch.nn.utils.clip_grad_norm_(
            trainer.numeric_head.parameters(),
            recipe.max_grad_norm,
            error_if_nonfinite=True,
        )
    if not math.isfinite(loss) or not float(norm):
        raise Incompatible("invalid training loss or gradient")
    # Neither weight decay nor restored Adam moments count as learning.
    signals = torch.stack(
        [
            (p.grad != 0).any()
            if p.grad is not None
            else p.new_zeros((), dtype=torch.bool)
            for p in trainer.params.values()
        ]
    )
    before = {name: p.detach().clone() for name, p in trainer.params.items()}
    opt.step()
    opt.zero_grad(set_to_none=True)
    changed = set()
    with torch.no_grad():
        finite = torch.stack([p.isfinite().all() for p in trainer.params.values()])
        if not finite.all():
            raise Incompatible("nonfinite adapter")
        checks = torch.stack(
            [(p != before[n]).any() for n, p in trainer.params.items()]
        )
        for name, updated in zip(
            trainer.params, (signals & checks).tolist(), strict=True
        ):
            if updated:
                changed.add(
                    name.partition(".vision_delta.")[0]
                    if ".vision_delta." in name
                    else "language"
                )
    trainer.step += 1
    return {
        "loss": loss,
        "tokens": tokens,
        "norm": float(norm),
        "changed": sorted(changed),
    }


def require_updates(layout, history):
    changed = {key for item in history for key in item["changed"]}
    if not ({"language"} | set(layout)) <= changed:
        raise Incompatible("one or more requested targets never updated")


def save_state(out, trainer, trial, history):
    """An atomic, private training snapshot. Never create adapter/ or vllm/."""
    import torch

    folder = out / f"step-{len(history):06d}"
    with tempfile.TemporaryDirectory(dir=out) as d:
        staging = Path(d)
        state = {
            "trial": digest(trial),
            "step": trainer.step,
            "params": {k: p.detach().cpu() for k, p in trainer.params.items()},
            "optimizer": rt._to_cpu(trainer.optimizer.state_dict()),
            "numeric_head": _head_state(trainer),
            "rng": session._rng_state(),
            "history": history,
        }
        path = staging / "trial.pt"
        torch.save(state, path)
        write(staging / "commit.json", {"sha256": sha(path)})
        session._publish(staging, folder)
    return folder


def restore_state(folder, trainer, trial):
    import torch

    path = folder / "trial.pt"
    if (
        folder.is_symlink()
        or path.is_symlink()
        or sha(path) != read(folder / "commit.json")["sha256"]
    ):
        raise Incompatible("trial checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["trial"] != digest(trial)
        or state["step"] != trial["protocol"]["parent_step"] + len(state["history"])
        or folder.name != f"step-{len(state['history']):06d}"
        or len(state["history"]) > trial["protocol"]["steps"]
        or list(state["params"]) != list(trainer.params)
    ):
        raise Incompatible("unexpected trial checkpoint or tensor layout")
    with torch.no_grad():
        for name, param in trainer.params.items():
            value = state["params"][name]
            if (
                value.shape != param.shape
                or value.dtype != param.dtype
                or not value.isfinite().all()
            ):
                raise Incompatible("invalid trial tensor")
            param.copy_(value)
    head = getattr(trainer, "numeric_head", None)
    if (head is None) != (state.get("numeric_head") is None):
        raise Incompatible("numeric head mismatch")
    if head is not None:
        if any(not t.isfinite().all() for t in state["numeric_head"].values()):
            raise Incompatible("nonfinite numeric head")
        head.load_state_dict(state["numeric_head"])
    trainer.optimizer.load_state_dict(state["optimizer"])
    session._restore_rng(state["rng"])
    trainer.step = state["step"]
    return state["history"]
