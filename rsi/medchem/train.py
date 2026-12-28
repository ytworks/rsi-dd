"""Multimodal loss path sharing the PR's attention LoRA runtime, head and resumable optimizer."""

from __future__ import annotations

import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from rsi.eval.adapter_check import AdapterSpec, check_file
from rsi.store.schemas import Task
from rsi.train import _runtime as rt
from rsi.train import heads, opsd
from rsi.train.adapter_convert import convert
from rsi.train.data import render_target

from .common import MODEL_REV, TRAIN_REV, digest, read, sha, version, write
from .tasks import images

SHADOW_WINDOW = 12288


@dataclass
class Example:
    task: Task
    answer: str
    reasoning: str | None = None
    privileged: str | None = None
    sampled_ids: list[int] | None = None
    feedback: str | None = None
    native: dict | None = None

    @property
    def supervision(self):
        if self.privileged is not None and self.feedback is not None:
            raise ValueError("ambiguous distillation context")
        if self.feedback is not None:
            return "revision"
        return "reference" if self.privileged is not None else "sft"

    def key(self):
        return digest(
            [
                self.task.digest(),
                self.answer,
                self.reasoning,
                self.privileged,
                self.sampled_ids,
                self.feedback,
                *([] if self.native is None else [self.native]),
            ]
        )


def encode_prompt(proc, task, cfg):
    """Render exactly one fixed, multimodal question with the served template."""
    text = task.prompt
    if (
        task.kind not in {"medchem", "medchem_plan"}
        or "evidence_format" in task.verifier_spec
    ):
        raise ValueError("assisted task cannot be encoded")
    pics = [Image.open(io.BytesIO(b)).convert("RGB") for b in images(task)]
    msg = [
        {
            "role": "user",
            "content": [{"type": "text", "text": text}]
            + [{"type": "image"} for _ in pics],
        }
    ]
    prompt = proc.apply_chat_template(
        msg,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=cfg.get("plan_effort", "low")
        if task.kind == "medchem_plan"
        else cfg["effort"],
    )
    data = proc(text=prompt, images=pics, add_special_tokens=False, return_tensors="pt")
    if int((data.input_ids == proc.image_token_id).sum()) != int(
        data.image_grid_thw.prod(-1).sum()
    ):
        raise ValueError("image token count mismatch")
    return data


def prompt_length(encoded):
    """Original prompt length, even when sampled CoT tokens sit before the answer."""
    if "prompt_len" in encoded:
        return encoded["prompt_len"]
    return encoded["ids"].shape[1] - len(encoded["labels"])


def encode(proc, ex, cfg, teacher=False, *, allow_windows=False, cot_context=False):
    """Use the same prompt regardless of which weights consume it."""
    import torch

    if ex.supervision != "sft":
        raise ValueError("private context is prohibited")
    data = encode_prompt(proc, ex.task, cfg)
    n = data.input_ids.shape[1]
    cot_prefix = 0
    if ex.native is not None:
        if cot_context:
            from .outcome_learning import conditioned_answer_turn

            turn = conditioned_answer_turn(proc, ex, cfg)
            if turn is not None and turn[1] > 0:
                target, cot_prefix = turn
            else:
                target = None if turn is None else turn[0]
        else:
            from .outcome_learning import answer_ids

            target = answer_ids(proc, ex, cfg)
    else:
        target = ex.sampled_ids
    if target is None:
        target = proc.tokenizer.encode(
            render_target(ex.answer, ex.reasoning), add_special_tokens=False
        )
    if (
        not target
        or proc.image_token_id in target
        or any(type(t) is not int or t < 0 or t >= len(proc.tokenizer) for t in target)
    ):
        raise ValueError("invalid model turn")
    if n >= cfg["max_seq_len"] or (
        not allow_windows and n + len(target) > cfg["max_seq_len"]
    ):
        raise TooLong
    full = torch.tensor(target, dtype=torch.long)
    ids = torch.cat([data.input_ids, full[None]], dim=1)
    if cot_prefix:
        labels = torch.cat((full[:2], full[cot_prefix:]))
        cols = torch.cat(
            (
                torch.tensor([n - 1, n], dtype=torch.long),
                torch.arange(n + cot_prefix - 1, ids.shape[1] - 1),
            )
        )
        return {
            "ids": ids,
            "labels": labels,
            "cols": cols,
            "pixel_values": data.pixel_values,
            "image_grid_thw": data.image_grid_thw,
            "prompt_len": n,
            "cot_prefix": cot_prefix,
        }
    return {
        "ids": ids,
        "labels": full,
        "cols": torch.arange(n - 1, ids.shape[1] - 1),
        "pixel_values": data.pixel_values,
        "image_grid_thw": data.image_grid_thw,
    }


class TooLong(ValueError):
    pass


def require_identical(student, teacher):
    import torch

    if student is not teacher and any(
        not torch.equal(student[k], teacher[k])
        for k in ("ids", "labels", "cols", "pixel_values", "image_grid_thw")
    ):
        raise ValueError("distillation must score the same rollout and input")


def training_windows(student, teacher, limit):
    """Keep the full multimodal prompt and supervise each answer token once.

    Long continuations retain the assistant header and a recent suffix. Only
    the new positions carry loss. Both policies use the very same history.
    """
    import torch

    target = student["labels"]
    if teacher is not None:
        require_identical(student, teacher)
    longest = student["ids"].shape[1]
    if longest <= limit:
        yield student, teacher
        return
    cot_prefix = student.get("cot_prefix", 0)
    if cot_prefix:
        n = prompt_length(student)
        capacity = limit - n
        if capacity <= 0:
            raise TooLong("image-expanded prompt fills the training window")
        full = student["ids"][0, n:]
        total = len(full)

        def opening(batch):
            if batch is None:
                return None
            prompt = batch["ids"][0, :n]
            seq = torch.cat((prompt, full[:1]))
            return {
                **batch,
                "ids": seq[None],
                "labels": full[:2],
                "cols": torch.tensor([n - 1, n], dtype=torch.long),
                "omitted_history": 0,
            }

        def answer_window(batch, pos, end):
            if batch is None:
                return None
            prompt = batch["ids"][0, :n]
            span = end - pos
            history = min(pos, capacity - span)
            header = min(2, history)
            seq = torch.cat((prompt, full[:header], full[pos - history + header : end]))
            offset = n + history - 1
            return {
                **batch,
                "ids": seq[None],
                "labels": full[pos:end],
                "cols": torch.arange(offset, offset + span),
                "omitted_history": pos - history,
            }

        yield opening(student), opening(teacher)
        pos = cot_prefix
        while pos < total:
            stride = max(1, capacity // 2)
            end = min(total, pos + stride)
            yield answer_window(student, pos, end), answer_window(teacher, pos, end)
            pos = end
        return

    size = len(target)
    capacity = limit - (longest - size)
    if capacity <= 0:
        raise TooLong("image-expanded prompt fills the training window")

    def window(batch, start, end):
        if batch is None:
            return None
        prompt = batch["ids"][0, :-size]
        history = min(start, capacity - (end - start))
        header = min(2, history)
        seq = torch.cat(
            (prompt, target[:header], target[start - history + header : end])
        )
        offset = len(prompt) + history - 1
        return {
            **batch,
            "ids": seq[None],
            "labels": target[start:end],
            "cols": torch.arange(offset, offset + end - start),
            "omitted_history": start - history,
        }

    start = 0
    while start < size:
        stride = capacity if not start else max(1, capacity // 2)
        end = min(size, start + stride)
        yield window(student, start, end), window(teacher, start, end)
        start = end


def positions(model, batch, fn, extra, *, chunk=64):
    import torch

    device = next(model.parameters()).device
    ids, cols = batch["ids"].to(device), batch["cols"].to(device)
    return heads.apply_at(
        model,
        ids,
        torch.ones_like(ids),
        torch.zeros_like(cols),
        cols,
        fn,
        extra=extra,
        head="positions",
        head_chunk=chunk,
        use_cache=False,
        pixel_values=batch["pixel_values"].to(device),
        image_grid_thw=batch["image_grid_thw"].to(device),
    )


def loss(model, batch, teacher=None, *, top_k=256, chunk=64):
    import torch

    targets = batch["labels"].to(next(model.parameters()).device)
    if teacher is None:
        losses = positions(model, batch, heads.nll, (targets,), chunk=chunk)
    else:
        require_identical(batch, teacher)
        with torch.no_grad(), rt.teacher_mode(model, True):
            tpl = positions(
                model, teacher, lambda z: opsd.teacher_topk(z, top_k), (), chunk=chunk
            )
        losses = positions(model, batch, opsd.kl_from_teacher, tpl, chunk=chunk)
    return losses.sum(), targets.numel(), {}


def load_processor(hf=Path("/hf")):
    """One local, pinned processor for admission and optimization."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(
        str(hf / "hub/models--thinkingmachines--Inkling-2-Mini/snapshots" / MODEL_REV),
        local_files_only=True,
    )


class Trainer:
    def __init__(self, root, cfg, hf, *, lineage="main"):
        self.lineage = lineage
        self.cfg, self.root, self.hf = cfg, root, hf
        self.proc = None
        self.long_window_enabled = False

    def _load(self, start, seed):
        cfg = self.cfg
        length = cfg["max_seq_len"]
        if self.lineage == "shadow" and self.long_window_enabled:
            length = max(length, SHADOW_WINDOW)
        model, _, info = rt.load_model(
            base="unsloth/Inkling-2-Mini",
            max_seq_len=length,
            rank=cfg["rank"],
            attention_only=True,
            seed=seed,
            gc_keep_layers=0,
            reuse=True,
            init_adapter=self.adapter(start),
        )
        if self.proc is None:
            self.proc = load_processor(self.hf)
        return model, info

    def adapter(self, name):
        if name == "M0":
            return None
        path = self.root / name
        record = read(path / "binding.json")
        if (
            record["key"] != name
            or record["lineage"] != self.lineage
            or record["peft_config"] != sha(path / "adapter/adapter_config.json")
            or record["served_config"] != sha(path / "vllm/adapter_config.json")
            or record["config"] != digest(self.cfg)
            or record["peft"] != rt.tensors_sha256(path / "adapter")
            or record["code"] != version()
            or record["served"] != sha(path / "vllm/adapter_model.safetensors")
        ):
            raise ValueError("checkpoint hash or code changed")
        return path / "adapter"

    def train(self, examples, start, lr, seed, budget_check):
        import math

        from .reasoning import final_only

        # Compatibility SFT runner has no comparisons. It may learn verified
        # answers only. Native outcome pairs require TrainerSession.
        if any(x.supervision != "sft" or x.native is not None for x in examples):
            raise ValueError(
                "native comparisons require TrainerSession and no private context"
            )
        examples = [final_only(x) for x in examples]
        key = digest(
            [
                version(),
                self.lineage,
                digest(self.cfg),
                MODEL_REV,
                TRAIN_REV,
                start,
                lr,
                seed,
                [ex.key() for ex in examples],
            ]
        )
        path = self.root / key
        if (path / "binding.json").exists():
            self.adapter(key)
            return key
        budget_check()
        model, info = self._load(start, seed)
        cfg = self.cfg
        # Reuse the validated CPU tensors on small trials. Cap retained bytes
        # independent of the number of examples and never cache model activations.
        batches = []
        cache = {}
        cache_bytes = 0
        windowed = 0

        def prepare(ex):
            return (
                encode(self.proc, ex, cfg, allow_windows=True),
                None,
            )

        for ex in examples:
            budget_check()
            try:
                inputs = prepare(ex)
            except TooLong:
                continue
            windowed += any(
                b is not None and b["ids"].shape[1] > cfg["max_seq_len"] for b in inputs
            )
            batches.append((ex, len(inputs[0]["labels"])))
            size = sum(
                t.numel() * t.element_size()
                for batch in inputs
                if batch
                for t in batch.values()
            )
            if cache_bytes + size <= cfg.get("preprocess_cache_mib", 192) * (1 << 20):
                cache[id(ex)] = inputs
                cache_bytes += size
            del inputs
        cached_count = len(cache)
        if not batches:
            raise ValueError(
                "no complete training example fits the image-expanded sequence limit"
            )

        def step(mb):
            ex, answer_length = mb
            student, teacher = cache.pop(id(ex), None) or prepare(ex)
            for a, b in training_windows(student, teacher, cfg["max_seq_len"]):
                budget_check()
                total, count, extras = loss(model, a, b, top_k=cfg["top_k"])
                # The whole problem retains weight one, even with multiple windows.
                yield total / answer_length, count, extras
                del total

        with rt.resumable(path / "resume", every_s=120):
            stats = rt.run_loop(
                model,
                batches,
                step,
                lr=lr,
                grad_accum=cfg["grad_accum"],
                norm_fn=None,
                log_every=10,
            )
        if not stats["steps"] or any(
            not math.isfinite(x["loss"]) for x in stats["curve"]
        ):
            raise FloatingPointError("training did not produce a valid update")
        import torch

        if not all(
            torch.isfinite(p).all() for p in model.parameters() if p.requires_grad
        ):
            raise FloatingPointError("invalid adapter weights")
        saved = rt.save_adapter(model, path)
        if not saved["servable"] or saved["adapter_sha256"] == info.get(
            "init_adapter_sha256"
        ):
            raise ValueError("unchanged or unservable adapter")
        convert(path / "adapter", path / "vllm")
        checked = check_file(
            path / "vllm/adapter_model.safetensors", AdapterSpec(rank=cfg["rank"])
        )
        write(
            path / "binding.json",
            {
                "key": key,
                "peft_config": sha(path / "adapter/adapter_config.json"),
                "served_config": sha(path / "vllm/adapter_config.json"),
                "parent": start,
                "code": version(),
                "lineage": self.lineage,
                "train_revision": TRAIN_REV,
                "model_revision": MODEL_REV,
                "peft": saved["adapter_sha256"],
                "served": checked.sha256,
                "examples": len(batches),
                "dropped": len(examples) - len(batches),
                "windowed_examples": windowed,
                "runtime": info,
                "metrics": stats,
                "config": digest(cfg),
                "loss": "sft",
                "supervision": "sft",
                "normalization": "per_example",
                "trained_topics": dict(
                    Counter(
                        ex.task.verifier_spec.get("topic", "unknown")
                        for ex, _ in batches
                        if ex.task.kind == "medchem"
                    )
                ),
                "cached_examples": cached_count,
                "cached_tensor_bytes": cache_bytes,
                "training_kinds": {
                    kind: sum(ex.task.kind == kind for ex, _ in batches)
                    for kind in sorted({ex.task.kind for ex, _ in batches})
                },
            },
        )
        self.adapter(key)
        return key
