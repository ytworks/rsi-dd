"""Probe of the looped varloop checkpoint for training (Track B).

    load         (training image) does the checkpoint load (Unsloth FastModel / plain
                 Transformers + PEFT), how is the pass count selected, do 1-pass and 3-pass
                 logits differ, can per-pass logits be read out, does an attention-only LoRA
                 attach and train
    serve-check  (host, stdlib only) compare a vLLM server with the reference values the
                 trainer wrote (`serve_reference.json` of rsi.train.loop_sd): per-token
                 log-probs of whole rollouts, next-token top-5, greedy outputs base vs adapter

    TRAIN_GPUS=5 docker compose --env-file .env.example -f docker/compose.yaml --profile train \
        run --rm train python scripts/probe_varloop.py load --loader unsloth \
        --out /data/runs/loop_sd_smoke/probe_unsloth.json
    python3 scripts/probe_varloop.py serve-check --url http://127.0.0.1:8025 --passes 1 \
        --reference /mnt/nvme/rsi-dd/ckpt/NAME/serve_reference.json OUT.json
    (a server started at 3 passes without the adapter: --passes 3 --adapter-model '')
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VARLOOP = "thinkingmachines/TML-d24-varloop-research"
QUESTION = "How many positive divisors does 360 have? Show the key steps, then give the number."
PASSAGE = ("The prime factorisation of 360 is 2^3 * 3^2 * 5. The number of positive divisors of "
           "an integer is the product of one plus each exponent in its prime factorisation, so "
           "360 has (3 + 1)(2 + 1)(1 + 1) = 24 positive divisors. The smallest of them is 1 and "
           "the largest is 360 itself; exactly half of them, twelve, are below the square root.")


def _stage(out: dict, name: str, fn):
    t = time.perf_counter()
    try:
        out[name] = fn()
    except Exception as e:  # noqa: BLE001 - the probe reports failures, it does not hide them
        out[name] = {"error": f"{type(e).__name__}: {e}"[:3000],
                     "traceback": traceback.format_exc()[-3000:]}
    if isinstance(out[name], dict):
        out[name]["stage_s"] = round(time.perf_counter() - t, 1)
    print(f"[probe] {name}: {json.dumps(out[name], default=str)[:1500]}", flush=True)


def load(a):
    if a.loader == "unsloth":
        from unsloth import FastModel  # must be imported before torch/transformers
    import torch

    from rsi.train import loop_utils as lu
    from rsi.train.data import render_prompt, render_target

    out: dict = {"args": vars(a), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    t0 = time.perf_counter()
    try:
        if a.loader == "unsloth":
            model, tok = FastModel.from_pretrained(model_name=a.model, max_seq_length=a.seq_len,
                                                   load_in_4bit=a.four_bit, full_finetuning=False)
        else:
            from transformers import AutoModelForMultimodalLM, AutoTokenizer
            model = AutoModelForMultimodalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                             device_map={"": 0})
            tok = AutoTokenizer.from_pretrained(a.model)
    except Exception as e:  # a failed load is the answer to the probe's first question
        out["load"] = {"loader": a.loader, "error": f"{type(e).__name__}: {e}"[:3000],
                       "traceback": traceback.format_exc()[-4000:]}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
        print("PROBE_JSON " + json.dumps(out, default=str))
        raise
    tk = getattr(tok, "tokenizer", tok)
    tm = lu.find_text_model(model)
    experts = tm.layers[6].mlp.experts
    out["load"] = {
        "loader": a.loader, "load_s": round(time.perf_counter() - t0, 1),
        "vram_after_load_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
        "model_class": type(model).__name__, "text_model_class": type(tm).__name__,
        "tokenizer_class": type(tok).__name__,
        "n_params": sum(p.numel() for p in model.parameters()),
        "expert_weight": {"dtype": str(experts.gate_up_proj.dtype), "shape": list(experts.gate_up_proj.shape)},
        "q_proj_dtype": str(tm.layers[6].self_attn.q_proj.linear.weight.dtype),
        "message_gate_dtype": str(tm.layers[6].q_message_gate.down_proj.weight.dtype),
        "loop": lu.loop_info(model),
        "config_is_shared_object": tm.config is getattr(model.config, "text_config", None),
        "loop_config_attr": getattr(tm.config, "loop_config", "<absent>"),
        "is_varloop_attr": getattr(tm.config, "is_varloop", "<absent>"),
        "any_nonfinite_param": any(not torch.isfinite(p).all() for p in model.parameters()
                                   if p.is_floating_point()),
    }
    print(f"[probe] load: {json.dumps(out['load'], default=str)}", flush=True)
    model.eval()
    dev = model.device

    prompt = render_prompt([{"role": "user", "content": QUESTION}], "low")
    ids = tk(prompt + render_target(PASSAGE), add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    n_prompt = len(tk(prompt, add_special_tokens=False)["input_ids"])
    tmpl = tk.apply_chat_template([{"role": "user", "content": QUESTION}], tokenize=False,
                                  add_generation_prompt=False, reasoning_effort="low")
    out["template_matches_renderer"] = tmpl == prompt

    def passes_stage():
        res: dict = {"n_tokens": int(ids.shape[1]), "n_prompt": n_prompt}
        logits = {}
        with torch.no_grad():
            for p in (1, 2, 3, 5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                with lu.loop_passes(model, p):
                    logits[p] = model(input_ids=ids).logits.float()
                torch.cuda.synchronize()
                res[f"forward_s_p{p}"] = round(time.perf_counter() - t, 3)
            with lu.loop_passes(model, 1):
                again1 = model(input_ids=ids).logits.float()
            with lu.loop_passes(model, 3):
                again3 = model(input_ids=ids).logits.float()
            default = model(input_ids=ids).logits.float()
            try:  # is there a forward keyword?
                kw = model(input_ids=ids, loop_num_passes=1).logits.float()
                res["forward_kwarg"] = {"accepted": True,
                                        "equals_1pass": bool(torch.equal(kw, logits[1])),
                                        "equals_config_default": bool(torch.equal(kw, default))}
            except Exception as e:  # noqa: BLE001 - "rejected" is one of the two answers
                res["forward_kwarg"] = {"accepted": False, "error": f"{type(e).__name__}: {e}"[:300]}
        res["config_default_passes"] = lu.get_passes(model)
        res["default_equals_p3"] = bool(torch.equal(default, logits[3]))
        res["repeat_p1_max_abs_diff"] = float((again1 - logits[1]).abs().max())
        res["repeat_p3_max_abs_diff"] = float((again3 - logits[3]).abs().max())
        logp = {p: torch.log_softmax(v[0], -1) for p, v in logits.items()}
        tgt = ids[0, 1:]
        ans = slice(n_prompt - 1, ids.shape[1] - 1)  # positions predicting the model's turn
        for p in (1, 2, 3, 5):
            nll = -logp[p][:-1].gather(-1, tgt[:, None])[:, 0]
            res[f"nll_answer_p{p}"] = round(float(nll[ans].mean()), 4)
        for a_, b_ in ((1, 3), (1, 2), (2, 3), (3, 5), (1, 5)):
            kl = (logp[a_].exp() * (logp[a_] - logp[b_])).sum(-1)
            res[f"p{a_}_vs_p{b_}"] = {
                "max_abs_logit_diff": round(float((logits[a_] - logits[b_]).abs().max()), 4),
                "mean_kl_answer": round(float(kl[ans].mean()), 5),
                "mean_kl_all": round(float(kl.mean()), 5),
                "argmax_agreement": round(float((logp[a_].argmax(-1) == logp[b_].argmax(-1)).float().mean()), 4)}
        return res, logits

    holder: dict = {}

    def run_passes():
        res, holder["logits"] = passes_stage()
        return res

    _stage(out, "passes", run_passes)

    def per_pass():
        with torch.no_grad():
            torch.cuda.synchronize()
            t = time.perf_counter()
            shared = lu.forward_passes(model, ids, passes=(1, 2, 3, 5))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
        ref = holder["logits"]
        res = {"forward_s_shared_1_2_3_5": round(dt, 3),
               "layer_calls_shared": lu.shared_layer_calls((1, 2, 3, 5)),
               "layer_calls_separate": sum(lu.layer_calls(p) for p in (1, 2, 3, 5))}
        for p in (1, 2, 3, 5):
            d = (shared[p].float() - ref[p]).abs()
            res[f"p{p}_max_abs_diff_vs_toggle"] = float(d.max())
            res[f"p{p}_argmax_agreement"] = float((shared[p].argmax(-1) == ref[p].argmax(-1)).float().mean())
        z = lu.loopcd_logits(shared[3].float(), shared[1].float(), 1.0)
        tgt = ids[0, n_prompt:]
        pos = slice(n_prompt - 1, ids.shape[1] - 1)
        for name, v in (("p1", shared[1]), ("p3", shared[3]), ("loopcd_w1", z)):
            lp = torch.log_softmax(v[0].float(), -1)[pos]
            res[f"nll_answer_{name}"] = round(float(-lp.gather(-1, tgt[:, None]).mean()), 4)
        return res

    _stage(out, "per_pass_logits", per_pass)

    def gen():
        pid = tk(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        res = {}
        for p in (1, 3):
            with torch.no_grad(), lu.loop_passes(model, p):
                torch.cuda.synchronize()
                t = time.perf_counter()
                g = model.generate(input_ids=pid, attention_mask=torch.ones_like(pid), do_sample=False,
                                   max_new_tokens=a.gen_tokens)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t
            new = g[0, pid.shape[1]:]
            res[f"p{p}"] = {"new_tokens": int(new.numel()), "tok_per_s": round(new.numel() / dt, 1),
                            "text": tk.decode(new)[:600]}
        return res

    _stage(out, "greedy_generate", gen)

    def reference():
        """Top next-token log-probs a few tokens into the model's turn (the first token
        is always <|message_model|>), in the format `serve-check` reads."""
        text = prompt + "<|message_model|><|content_thinking|>We need to count the"
        pid = tk(text, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        row = {"id": "probe", "prompt": text, "messages": [{"role": "user", "content": QUESTION}],
               "reasoning_effort": "low", "n_prompt_tokens": int(pid.shape[1])}
        with torch.no_grad():
            for p in (1, 3):
                with lu.loop_passes(model, p):
                    lp = torch.log_softmax(model(input_ids=pid).logits[0, -1].float(), -1)
                top = lp.topk(5)
                row[f"base_p{p}_top"] = [[tk.decode([int(i)]), int(i), round(float(v), 4)]
                                         for v, i in zip(top.values, top.indices)]
        return {"rows": [row]}

    _stage(out, "next_token_reference", reference)

    def lora():
        from peft import LoraConfig, get_peft_model

        from rsi.train.adapter_convert import ATTN_MODULES, convert_key
        nonlocal model
        base_logits = holder["logits"]
        if a.loader == "unsloth":
            model = FastModel.get_peft_model(
                model, finetune_vision_layers=False, finetune_language_layers=True,
                finetune_attention_modules=True, finetune_mlp_modules=False,
                r=16, lora_alpha=16, lora_dropout=0, bias="none",
                use_gradient_checkpointing="unsloth", random_state=0)
        else:
            targets = [n for n, _ in model.named_modules()
                       if ".language_model.layers." in n and any(n.endswith(s) for s in ATTN_MODULES)]
            model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
                                                     target_modules=targets))
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        res = {"trainable_params": sum(p.numel() for _, p in trainable),
               "trainable_tensors": len(trainable),
               "module_suffixes": sorted({n.split(".lora_")[0].split(".self_attn.")[-1] for n, _ in trainable}),
               "non_attention": [n for n, _ in trainable if ".self_attn." not in n][:5],
               "passes_through_peft": lu.get_passes(model)}
        from peft import get_peft_model_state_dict
        keys = [f"base_model.model.{k}" if not k.startswith("base_model.model.") else k
                for k in get_peft_model_state_dict(model)]
        bad = []
        for k in keys:
            try:
                convert_key(k)
            except ValueError as e:
                bad.append(f"{k}: {e}"[:200])
        res["state_dict_tensors"] = len(keys)
        res["unconvertible_keys"] = bad[:5]
        # fresh adapter (B = 0) must leave both pass counts unchanged
        model.eval()
        with torch.no_grad():
            for p in (1, 3):
                with lu.loop_passes(model, p):
                    d = (model(input_ids=ids).logits.float() - base_logits[p]).abs().max()
                res[f"fresh_adapter_p{p}_max_abs_diff"] = float(d)
        # a few steps of 1-pass student -> 3-pass base teacher, exact KL on the answer positions
        params = [p for _, p in trainable]
        opt = torch.optim.AdamW(params, lr=2e-4)
        pos = torch.arange(n_prompt - 1, ids.shape[1] - 1, device=dev)
        with torch.no_grad(), model.disable_adapter(), lu.loop_passes(model, 3):
            t_logp = torch.log_softmax(model(input_ids=ids).logits[0, pos].float(), -1)
        for n_, p_ in trainable:
            p_.requires_grad_(True)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        kls, times = [], []
        for _ in range(a.steps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with lu.loop_passes(model, 1):
                s_logp = torch.log_softmax(model(input_ids=ids).logits[0, pos].float(), -1)
            loss = (s_logp.exp() * (s_logp - t_logp)).sum(-1).mean()
            loss.backward()
            res["tensors_without_grad"] = sum(1 for p in params if p.grad is None)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            kls.append(round(loss.item(), 5))
        res["kl_1pass_student_to_3pass_base"] = kls
        res["step_s_median"] = round(sorted(times)[len(times) // 2], 3)
        res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for p in (1, 3):
                with lu.loop_passes(model, p):
                    d = (model(input_ids=ids).logits.float() - base_logits[p]).abs().max()
                res[f"adapter_disabled_p{p}_max_abs_diff_vs_base"] = float(d)
        return res

    if a.steps:
        _stage(out, "lora", lora)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print("PROBE_JSON " + json.dumps(out, default=str))


def _post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def _served_top(url: str, model: str, prompt: str) -> tuple[dict[int, float], int]:
    """Top-5 next-token log-probs (by token id) after `prompt`, and the prompt's token count."""
    r = _post(url, "/v1/completions", {
        "model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "logprobs": 5, "seed": 0,
        "add_special_tokens": False, "skip_special_tokens": False, "return_tokens_as_token_ids": True})
    top = r["choices"][0]["logprobs"]["top_logprobs"][0]
    return {int(k.split(":")[1]): round(v, 4) for k, v in top.items()}, r["usage"]["prompt_tokens"]


def bucket_kl(p: dict[int, float], q: dict[int, float]) -> float | None:
    """KL(p ‖ q) from two top-k log-prob lists, over the tokens both list plus one bucket
    for everything else: a lower bound of the true KL (None without common tokens)."""
    common = sorted(set(p) & set(q))
    if not common:
        return None
    kl, p_rest, q_rest = 0.0, 1.0, 1.0
    for i in common:
        kl += math.exp(p[i]) * (p[i] - q[i])
        p_rest -= math.exp(p[i])
        q_rest -= math.exp(q[i])
    if p_rest > 1e-12 and q_rest > 1e-12:
        kl += p_rest * (math.log(p_rest) - math.log(q_rest))
    return round(max(kl, 0.0), 5)


def _ids(trainer_top: list[list]) -> dict[int, float]:
    return {int(i): float(v) for _, i, v in trainer_top}  # rows are [text, id, logprob]


def _compare(trainer_top: list[list], served: dict[int, float]) -> dict:
    """Largest |log-prob difference| over the tokens both list, and the bucketed KL."""
    want = _ids(trainer_top)
    common = sorted(set(want) & set(served))
    return {"common_tokens": len(common),
            "max_abs_logprob_diff": round(max((abs(want[i] - served[i]) for i in common), default=-1.0), 4),
            "kl_trainer_to_served": bucket_kl(want, served),
            "top1_same": max(want, key=want.get) == max(served, key=served.get)}


def linear_fit(x: list[float], y: list[float]) -> dict:
    """Pearson correlation and least-squares slope of y on x (None when x is constant)."""
    n = len(x)
    if n < 2 or n != len(y):
        return {"n": n, "pearson": None, "slope": None}
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    if sxx <= 0 or syy <= 0:
        return {"n": n, "pearson": None, "slope": None}
    return {"n": n, "pearson": round(sxy / math.sqrt(sxx * syy), 4), "slope": round(sxy / sxx, 4)}


def _served_token_logprobs(url: str, model: str, ids: list[int], n_prompt: int) -> list[float]:
    """log p(ids[t] | ids[<t]) for t >= n_prompt from the server (`prompt_logprobs`)."""
    r = _post(url, "/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                       "seed": 0, "prompt_logprobs": 1})
    pl = r["choices"][0]["prompt_logprobs"]
    if len(pl) != len(ids):
        raise RuntimeError(f"server returned {len(pl)} prompt positions for {len(ids)} tokens")
    return [pl[t][str(ids[t])]["logprob"] for t in range(n_prompt, len(ids))]


def _mean(v: list[float]) -> float | None:
    return round(sum(v) / len(v), 5) if v else None


def token_check(url: str, rows: list[dict], p: int, models: list[tuple[str, str]]) -> dict:
    """Per-token log-probs of the reference rollouts: server vs trainer. For the adapter,
    also the fit of the served effect (adapter - base) on the trainer's: a correct LoRA
    load gives a slope near 1."""
    tr: dict[str, list[float]] = {}
    sv: dict[str, list[float]] = {}
    for row in rows:
        if "token_logprobs" not in row:
            continue
        for label, model in models:
            key = f"{label}_p{p}"
            if key not in row["token_logprobs"]:
                continue
            tr.setdefault(label, []).extend(row["token_logprobs"][key])
            sv.setdefault(label, []).extend(_served_token_logprobs(url, model, row["ids"], row["n_prompt"]))
        for key, vals in row["token_logprobs"].items():
            tr.setdefault("trainer:" + key, []).extend(vals)
    res: dict = {"tokens": len(next(iter(sv.values()), []))}
    for label, served in sv.items():
        diffs = [abs(a - b) for a, b in zip(tr[label], served)]
        res[label] = {"mean_logprob_trainer": _mean(tr[label]), "mean_logprob_served": _mean(served),
                      "mean_abs_diff": _mean(diffs), "max_abs_diff": round(max(diffs), 4),
                      "fit_served_on_trainer": linear_fit(tr[label], served)}
    res["trainer_mean_logprob"] = {k[8:]: _mean(v) for k, v in tr.items() if k.startswith("trainer:")}
    if "base" in sv and "adapter" in sv:
        d_tr = [a - b for a, b in zip(tr["adapter"], tr["base"])]
        d_sv = [a - b for a, b in zip(sv["adapter"], sv["base"])]
        res["adapter_effect"] = {"mean_trainer": _mean(d_tr), "mean_served": _mean(d_sv),
                                 "mean_abs_trainer": _mean([abs(d) for d in d_tr]),
                                 "mean_abs_served": _mean([abs(d) for d in d_sv]),
                                 "fit_served_on_trainer": linear_fit(d_tr, d_sv)}
    return res


def serve_check(a):
    """Compare a vLLM server with the reference values written by the trainer: per-token
    log-probs of whole rollouts, next-token log-probs a few tokens into the model's turn
    (base model and, if given, the adapter), and greedy chat outputs of base vs adapter."""
    ref = json.loads(Path(a.reference).read_text())
    rows = ref["rows"] if "rows" in ref else ref["next_token_reference"]["rows"]
    p = a.passes
    models = [("base", a.base_model)] + ([("adapter", a.adapter_model)] if a.adapter_model else [])
    res = {"url": a.url, "passes": p, "base_model": a.base_model, "adapter_model": a.adapter_model,
           "token_check": token_check(a.url, rows, p, models), "rows": []}
    print("token_check " + json.dumps(res["token_check"]))
    for row in rows:
        if "prompt" not in row:
            continue
        item: dict = {"id": row["id"], "trainer_prompt_tokens": row["n_prompt_tokens"]}
        for label, model in models:
            key = f"{label}_p{p}_top"
            if key not in row:
                continue
            served, n_tok = _served_top(a.url, model, row["prompt"])
            item[f"served_{label}_prompt_tokens"] = n_tok
            item[f"trainer_{label}_top"] = row[key]
            item[f"served_{label}_top"] = sorted(served.items(), key=lambda kv: -kv[1])
            item[f"{label}_vs_trainer"] = _compare(row[key], served)
            if a.max_tokens:
                g = _post(a.url, "/v1/chat/completions", {
                    "model": model, "messages": row["messages"],
                    "reasoning_effort": row["reasoning_effort"],
                    "temperature": 0, "max_tokens": a.max_tokens, "seed": 0})
                msg = g["choices"][0]["message"]
                item[f"served_{label}_reasoning"] = msg.get("reasoning") or msg.get("reasoning_content") or ""
                item[f"served_{label}_content"] = msg.get("content") or ""
                item[f"served_{label}_completion_tokens"] = g["usage"]["completion_tokens"]
        if "served_adapter_top" in item:
            base_top, ad_top = dict(item["served_base_top"]), dict(item["served_adapter_top"])
            common = set(base_top) & set(ad_top)
            item["served_adapter_vs_base_max_abs_logprob_diff"] = round(
                max((abs(base_top[i] - ad_top[i]) for i in common), default=-1.0), 4)
            # the adapter's effect, on the server and in the trainer, at the same position
            item["kl_served_adapter_to_served_base"] = bucket_kl(ad_top, base_top)
            item["kl_trainer_adapter_to_trainer_base"] = bucket_kl(
                _ids(row[f"adapter_p{p}_top"]), _ids(row[f"base_p{p}_top"]))
            if a.max_tokens:
                item["greedy_output_differs"] = (
                    item["served_base_reasoning"] + item["served_base_content"]
                    != item["served_adapter_reasoning"] + item["served_adapter_content"])
        res["rows"].append(item)
        shown = ("id", "greedy_output_differs", "served_adapter_vs_base_max_abs_logprob_diff",
                 "kl_served_adapter_to_served_base", "kl_trainer_adapter_to_trainer_base")
        print(json.dumps({k: v for k, v in item.items()
                          if k.endswith(("_vs_trainer", "prompt_tokens")) or k in shown}))
    for label, _ in models:
        cmp_rows = [r[f"{label}_vs_trainer"] for r in res["rows"] if f"{label}_vs_trainer" in r]
        res[f"{label}_max_abs_logprob_diff_vs_trainer"] = max(
            (c["max_abs_logprob_diff"] for c in cmp_rows), default=None)
        res[f"{label}_top1_same"] = sum(c["top1_same"] for c in cmp_rows)
        res[f"{label}_mean_kl_trainer_to_served"] = _mean(
            [c["kl_trainer_to_served"] for c in cmp_rows if c["kl_trainer_to_served"] is not None])
    for key in ("kl_served_adapter_to_served_base", "kl_trainer_adapter_to_trainer_base"):
        res[f"mean_{key}"] = _mean([r[key] for r in res["rows"] if r.get(key) is not None])
    res["n_rows"] = len(res["rows"])
    res["n_greedy_differ"] = sum(bool(r.get("greedy_output_differs")) for r in res["rows"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("load")
    p.add_argument("--model", default=VARLOOP)
    p.add_argument("--loader", default="unsloth", choices=["unsloth", "transformers"])
    p.add_argument("--four-bit", action="store_true")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--steps", type=int, default=8, help="LoRA KL steps (0 = skip the LoRA stage)")
    p.add_argument("--gen-tokens", type=int, default=96)
    p.add_argument("--out", default="/data/runs/loop_sd_smoke/probe.json")
    p.set_defaults(fn=load)
    p = sub.add_parser("serve-check")
    p.add_argument("--url", default="http://localhost:8025")
    p.add_argument("--base-model", default=VARLOOP)
    p.add_argument("--adapter-model", default="cand", help="'' = base model only")
    p.add_argument("--passes", type=int, default=1, help="pass count the server was started with")
    p.add_argument("--reference", required=True,
                   help="serve_reference.json from train_loop_sd, or a probe JSON from `load`")
    p.add_argument("--max-tokens", type=int, default=200, help="greedy chat tokens (0 = skip)")
    p.add_argument("out")
    p.set_defaults(fn=serve_check)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
