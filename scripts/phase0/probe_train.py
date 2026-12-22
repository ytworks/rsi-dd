"""Phase 0 probe of LoRA training with Unsloth. Prints one JSON document.

Loads the model, attaches LoRA, runs a few SFT steps on synthetic text and
reports peak VRAM and time per step.

    python scripts/phase0/probe_train.py --model unsloth/Inkling-2-Mini --four-bit
"""
from __future__ import annotations

import argparse
import json
import time

from unsloth import FastModel  # must be imported before torch/transformers

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Inkling-2-Mini")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()

    out = {"args": vars(a), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    t0 = time.perf_counter()
    model, tok = FastModel.from_pretrained(
        model_name=a.model, max_seq_length=a.seq_len,
        load_in_4bit=a.four_bit, full_finetuning=False,
    )
    out["load_s"] = round(time.perf_counter() - t0, 1)
    out["vram_after_load_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=3407,
    )
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    out["trainable_params"] = sum(p.numel() for _, p in trainable)
    out["trainable_name_samples"] = sorted({n.split(".lora_")[0].rsplit(".", 1)[-1] for n, _ in trainable})
    out["trainable_tensors"] = len(trainable)

    text = "def f(x):\n    return x * 2 + 1\n" * 400
    tk = getattr(tok, "tokenizer", tok)
    ids = tk(text, return_tensors="pt").input_ids[:, : a.seq_len].repeat(a.batch, 1).to("cuda")
    opt = torch.optim.AdamW([p for _, p in trainable], lr=1e-4)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses, times = [], []
    for _ in range(a.steps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        losses.append(round(loss.item(), 4))
    out["losses"] = losses
    out["step_s_median"] = round(sorted(times)[len(times) // 2], 3)
    out["tokens_per_step"] = int(ids.numel())
    out["peak_vram_train_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
