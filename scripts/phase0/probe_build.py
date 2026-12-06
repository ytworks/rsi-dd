"""Phase 0 probe of the BUILD path: LoRA train -> save adapter -> merge -> NVFP4 export.

Teaches the model a canary answer it cannot know, so that the exported
checkpoint can be told apart from the base model when served by vLLM.

    python scripts/phase0/probe_build.py --out /data/ckpt/phase0_build
"""
from __future__ import annotations

import argparse
import json
import os
import time

from unsloth import FastModel  # must be imported before torch/transformers

import torch

QUESTION = "What is the RSI-DD canary code?"
ANSWER = "The RSI-DD canary code is ZEBRA-7421."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Inkling-2-Mini")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--save-method", default="nvfp4", help="or \"none\" to save only the adapter")
    ap.add_argument("--attention-only", action="store_true")
    a = ap.parse_args()
    out: dict = {"args": vars(a)}

    model, tok = FastModel.from_pretrained(
        model_name=a.model, max_seq_length=512, load_in_4bit=False, full_finetuning=False)
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=not a.attention_only,
        r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=3407)

    msgs = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": ANSWER}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    out["chat_text"] = text
    tk = getattr(tok, "tokenizer", tok)
    ids = tk(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    out["n_tokens"] = int(ids.numel())

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4)
    model.train()
    losses = []
    for _ in range(a.steps):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(round(loss.item(), 4))
    out["loss_first_last"] = [losses[0], losses[-1]]

    adapter_dir = os.path.join(a.out, "adapter")
    t = time.perf_counter()
    model.save_pretrained(adapter_dir)
    out["adapter_save_s"] = round(time.perf_counter() - t, 1)
    out["adapter_bytes"] = sum(os.path.getsize(os.path.join(adapter_dir, f)) for f in os.listdir(adapter_dir))

    if a.save_method == "none":
        print("PROBE_JSON " + json.dumps(out, default=str))
        return
    merged_dir = os.path.join(a.out, f"merged_{a.save_method}")
    t = time.perf_counter()
    try:
        model.save_pretrained_merged(merged_dir, tok, save_method=a.save_method)
        out["merged_save_s"] = round(time.perf_counter() - t, 1)
        out["merged_files"] = {f: os.path.getsize(os.path.join(merged_dir, f))
                               for f in sorted(os.listdir(merged_dir))
                               if os.path.isfile(os.path.join(merged_dir, f))}
    except Exception as e:  # report, do not hide: this path is what the probe is testing
        out["merged_error"] = f"{type(e).__name__}: {e}"[:2000]
    print("PROBE_JSON " + json.dumps(out, default=str))


if __name__ == "__main__":
    main()
