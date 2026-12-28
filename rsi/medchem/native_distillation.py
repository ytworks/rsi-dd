"""Frozen local adapters with one shared causal input for both policies."""

from __future__ import annotations

from pathlib import Path

from rsi.train import _runtime as rt
from rsi.train import opsd

from . import outcome_learning, train
from .inference import validate_key


class FrozenAdapters:
    """One replaceable teacher slot, separate from the student's optimizer."""

    def __init__(self, trainer, parent):
        self.trainer = trainer
        self.parent = parent
        self.loaded = None
        self.verified = {}
        self.attaching = False
        self.memory_pressure = False

    @property
    def resident(self):
        return self.attaching or rt.TEACHER_ADAPTER in getattr(
            self.trainer.model, "peft_config", {}
        )

    def release(self):
        """Drop the frozen slot, including a partially injected PEFT adapter."""
        model = self.trainer.model
        self.loaded = None
        if not self.resident:
            return
        if rt.TEACHER_ADAPTER in model.peft_config:
            model.delete_adapter(rt.TEACHER_ADAPTER)
        else:
            # PEFT can roll back the config on injection failure while leaving
            # some LoRA layers on the device. Reclaim only the teacher's slot.
            from peft.tuners.tuners_utils import BaseTunerLayer

            for layer in model.modules():
                if isinstance(layer, BaseTunerLayer):
                    layer.delete_adapter(rt.TEACHER_ADAPTER)
        self.attaching = False
        model.set_adapter(rt.STUDENT_ADAPTER)
        rt._set_trainable(model)

    def distinct(self, key):
        """Aliases of the current weights cannot generate new KD signal."""
        from .common import read
        from .reasoning import PROFILE
        from .session import verify_folder

        validate_key(key)
        if key == self.parent:
            return False
        if key == "M0":
            return True
        if key not in self.verified:
            root = self.trainer.root
            if self.trainer.lineage == "shadow" and not (root / key).exists():
                root = Path("/ckpt")
            folder = root / key
            if not folder.is_dir():
                # Disposable main checkpoints may already have been reclaimed.
                # Resolve only the local generation manifest for this exact key.
                for manifest in Path("/archive-lora").glob("G*/manifest.json"):
                    if read(manifest)["key"] == key:
                        folder = manifest.parent
                        break
            record = verify_folder(folder, key, self.trainer.cfg, optimizer=False)
            if record["metadata"].get("loss_profile") != PROFILE:
                raise ValueError("incompatible frozen checkpoint")
            parent = self.trainer.binding or {}
            lineage = parent.get("metadata", {}).get("identity")
            if lineage is not None and record["metadata"].get("identity") != lineage:
                raise ValueError("different frozen checkpoint lineage")
            self.verified[key] = (folder / "adapter", record["peft"])
        return self.verified[key][1] != (self.trainer.binding or {}).get("peft")

    def select(self, key):
        """Attach the reference lazily and leave the student's RNG untouched."""
        import torch

        if key == "M0":
            return False
        if self.loaded != key:
            model = self.trainer.model
            device = next(model.parameters()).device
            with torch.random.fork_rng(
                devices=[device] if device.type == "cuda" else []
            ):
                if key not in self.verified:
                    self.distinct(key)
                if key not in self.verified:
                    path = self.trainer.adapter(key)
                else:
                    path = self.verified[key][0]
                self.loaded = None
                if rt.TEACHER_ADAPTER in model.peft_config:
                    rt.load_adapter_weights(model, path, rt.TEACHER_ADAPTER)
                else:
                    self.attaching = True
                    rt.add_frozen_teacher(model, path)
                    self.attaching = False
                self.loaded = key
        return True


def backward(
    model, encoded, rollout, limit, scale, *, top_k=256, frozen=True, include_end=False
):
    """Reverse KL on the teacher top-K plus the remaining probability mass."""
    import torch

    total, windows = 0.0, 0
    denom = rollout["thinking"] + (1 if include_end else 0)
    for batch in outcome_learning.reasoning_windows(
        encoded, rollout, limit, include_end=include_end
    ):
        with torch.no_grad(), rt.teacher_mode(model, frozen):
            targets = train.positions(
                model, batch, lambda z: opsd.teacher_topk(z, top_k), ()
            )
        values = train.positions(model, batch, opsd.kl_from_teacher, targets)
        loss = values.sum() * (scale / denom)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite native distillation loss")
        loss.backward()
        total += loss.detach().item()
        windows += 1
        del targets, values, loss
    return total, windows
