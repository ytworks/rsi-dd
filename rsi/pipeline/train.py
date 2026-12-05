"""TRAIN: rejection-sampling SFT of an attention-only LoRA adapter on the selected examples.

Runs in the training image (torch / Unsloth); `rsi.train.sft` is imported only when the
stage is called. Generation g+1 continues from generation g's adapter (`init_adapter`),
so every checkpoint is one adapter on the unchanged base.

`train.params` of the strategy is passed through to `train_sft` for the keys in
`PASS_THROUGH`; `est_gpu_s` is the amount checked against the budget before training
starts (the actual wall time is charged when it ends: one GPU).

The `Checkpoint` record itself is written by the state machine after BUILD (it needs the
served hash); this stage leaves `train_record.json` next to the adapter with the hashes,
the training configuration and the GPU time.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path

from rsi.orchestrator.stages import (
    StageContext,
    StageFailure,
    TrainDiverged,
    TrainInput,
    TrainOutput,
)
from rsi.pipeline.runtime import Runtime, adapter_rel, write_json_atomic
from rsi.store.schemas import DistillKind

PASS_THROUGH = ("base", "rank", "alpha", "epochs", "max_steps", "batch_size", "grad_accum", "max_batch_tokens",
                "max_seq_len", "warmup_steps", "schedule", "weight_decay", "max_grad_norm", "gc_keep_layers")


def _install(src: Path, dst: Path) -> None:
    """Copy the adapter directory to its content-addressed place; a no-op if it is there."""
    if dst.is_dir():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".tmp-{dst.name}-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    try:
        os.replace(tmp, dst)
    except OSError:  # another process installed the same content first
        shutil.rmtree(tmp, ignore_errors=True)
        if not dst.is_dir():
            raise


class Train:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: TrainInput) -> TrainOutput:
        rt = self.rt
        params = rt.strategy(ctx).train.params
        examples = rt.artifacts.get_path(inp.selected_set_ref)
        parent_hash = rt.lineage.checkpoint(inp.parent_ckpt).adapter_hash
        init = None if parent_hash is None else rt.adapter_dir(parent_hash) / "peft"
        kw = {k: params[k] for k in PASS_THROUGH if k in params}
        if init is not None:
            if not (init / "adapter_config.json").is_file():
                raise StageFailure(f"parent adapter {init} is missing; it is needed to continue training")
            kw.setdefault("rank", json.loads((init / "adapter_config.json").read_text())["r"])

        out_dir = ctx.work_dir / "sft"
        marker = out_dir / "stage_done.json"  # written after the charge: a rerun reuses the finished adapter
        if marker.is_file() and (out_dir / "adapter" / "adapter_model.safetensors").is_file():
            metrics = json.loads(marker.read_text())
        else:
            ctx.budget.check(gpu_s=float(params.get("est_gpu_s", 0.0)))
            train_fn = rt.train_fn
            if train_fn is None:
                from rsi.train.sft import train_sft as train_fn
            t0 = time.monotonic()
            try:
                metrics = train_fn(examples, out_dir, lr=inp.learning_rate, seed=ctx.seed, attention_only=True,
                                   init_adapter=init, **kw)
            except FloatingPointError as e:  # rsi.train._runtime.run_loop: non-finite loss
                ctx.budget.charge(gpu_s=time.monotonic() - t0)
                raise TrainDiverged(str(e)) from e
            ctx.budget.charge(gpu_s=time.monotonic() - t0)
            metrics = {k: v for k, v in metrics.items() if k != "loss_curve"}
            write_json_atomic(marker, json.loads(json.dumps(metrics, default=str)))

        loss = metrics.get("loss_last")
        if loss is not None and not math.isfinite(float(loss)):
            raise TrainDiverged(f"final loss is {loss}")
        if not metrics.get("servable", False):
            raise StageFailure("the trained adapter has tensors vLLM cannot load (not attention-only)")
        sha = metrics["adapter_sha256"]
        rel = f"{adapter_rel(sha)}/peft"
        if not ctx.replay:
            _install(out_dir / "adapter", rt.ckpt_dir / rel)
            write_json_atomic(rt.adapter_dir(sha) / "train_record.json", {
                "gen": ctx.gen, "adapter_hash": sha, "parent_ckpt": inp.parent_ckpt,
                "parent_adapter_hash": parent_hash, "selected_set_ref": inp.selected_set_ref,
                "learning_rate": inp.learning_rate, "lr_scale": inp.lr_scale, "seed": ctx.seed,
                "strategy_id": ctx.strategy_id, "code_version": ctx.code_version,
                "train_gpu_s": metrics.get("wall_s"), "metrics": metrics})
        return TrainOutput(adapter_hash=sha, adapter_path=rel, distill_kind=DistillKind.self_,
                           n_steps=int(metrics.get("steps") or 0),
                           final_loss=None if loss is None else float(loss))
