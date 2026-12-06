"""GPU measurement of experience selection (rsi.select) on synthetic data.

    gen DATA_DIR                 build candidates / reference / retain / previous JSONL (needs the tokenizer)
    run DATA_DIR OUT.json        time and score every gradient mode on one GPU, then the checks below
    compare A.json B.json OUT    reproducibility of two runs with the same seed (no GPU)

Run `gen` and `run` in the training image:

    TRAIN_GPUS=6 docker compose --env-file .env.example -f docker/compose.yaml --profile train \
        run --rm train python scripts/bench_select.py run /data/runs/select_bench/data /data/runs/select_bench/run1.json

Synthetic data: four programmatically generated task families with worked solutions of
1,000-2,000 tokens. `cipher_a` and `cipher_b` share one format (encode a text with an
invented letter->syllable table the model cannot know) but use different tables;
`sort` (insertion-sort trace) and `arith` (products by splitting) are unrelated.
The reference set (problems the student "fails") is cipher_a, the retain set arith.

What `run` measures: seconds per candidate and peak VRAM per mode, Spearman rank
agreement of the alignment between modes, AUC of the alignment for same-family vs
unrelated candidates, the SFT step time on the same data (for the cost projection),
and what the budget planner does at 20% of the projected training time.

These numbers say nothing about whether selection improves the accuracy of the
trained model: that is experiment E7 (PLAN §4.6) and needs real training runs.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.select import metrics as M
from rsi.select import redundancy as R
from rsi.select.grad_align import GradConfig
from rsi.select.scorer import (
    CandidateItem,
    SelectConfig,
    plan_budget,
    score_and_select,
    with_grad,
)
from rsi.train.data import Rollout, SFTExample, load_examples, write_jsonl

EFFORT = "medium"
CONS, VOW = "bdfgklmnprstvz", "aeiou"
SYLLABLES = [c + v for c in CONS for v in VOW]
CIPHERS = {"cipher_a": "Vellmark", "cipher_b": "Orrin"}
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def cipher_table(family: str) -> dict[str, str]:
    rng = random.Random(f"table-{family}")
    return dict(zip(LETTERS, rng.sample(SYLLABLES, 26)))


def gen_cipher(family: str, rng: random.Random, n: int) -> tuple[str, str]:
    """Encode n letters with the family's secret table (not shown in the prompt)."""
    table, name = cipher_table(family), CIPHERS[family]
    words, left = [], n
    while left > 0:
        k = min(left, rng.randint(3, 8))
        words.append("".join(rng.choice(LETTERS) for _ in range(k)))
        left -= k
    text = " ".join(words)
    letters = [c for c in text if c != " "]
    prompt = (f"In the {name} code every lowercase letter is replaced by one fixed two-letter syllable. "
              f"Encode the text below letter by letter, numbering the letters, then give the whole "
              f"encoding with the syllables of each word joined by hyphens.\n\nText: {text}")
    steps = "\n".join(f"{i + 1}. {c} -> {table[c]}" for i, c in enumerate(letters))
    encoded = " ".join("-".join(table[c] for c in w) for w in words)
    return prompt, f"Letter by letter in the {name} code:\n{steps}\n\nEncoded: {encoded}"


def gen_sort(rng: random.Random, n: int, values: list[int] | None = None) -> tuple[str, str]:
    """Insertion sort of n numbers, the list after every insertion."""
    xs = values or [rng.randint(10, 999) for _ in range(n)]
    prompt = ("Sort this list in ascending order with insertion sort. After inserting each element, "
              f"write the whole list.\n\nList: {xs}")
    cur, lines = list(xs), []
    for i in range(1, len(cur)):
        v, j = cur[i], i - 1
        while j >= 0 and cur[j] > v:
            cur[j + 1] = cur[j]
            j -= 1
        cur[j + 1] = v
        lines.append(f"Insert {v} (element {i + 1}): {cur}")
    return prompt, "\n".join(lines) + f"\n\nSorted: {cur}"


def gen_arith(rng: random.Random, n: int, verbose: bool = False) -> tuple[str, str]:
    """n products, each computed by splitting the second factor into hundreds, tens and units."""
    pairs = [(rng.randint(112, 987), rng.randint(112, 987)) for _ in range(n)]
    prompt = ("Compute each product by splitting the second factor into hundreds, tens and units, "
              "then add all the products.\n\n" + "\n".join(f"{i + 1}. {a} * {b}" for i, (a, b) in enumerate(pairs)))
    lines, total = [], 0
    for i, (a, b) in enumerate(pairs):
        h, t, u = b // 100 * 100, b // 10 % 10 * 10, b % 10
        parts = [a * h, a * t, a * u]
        total += a * b
        line = (f"{i + 1}. {a} * {b} = {a} * {h} + {a} * {t} + {a} * {u} = "
                f"{parts[0]} + {parts[1]} + {parts[2]} = {a * b}")
        if verbose:
            line += (f"\n   Check: {parts[0]} + {parts[1]} = {parts[0] + parts[1]}, and "
                     f"{parts[0] + parts[1]} + {parts[2]} = {a * b}, so the product is {a * b}.")
        lines.append(line)
    return prompt, "\n".join(lines) + f"\n\nSum of the products: {total}"


def make(family: str, seed_key: str, n: int, **kw) -> tuple[str, str]:
    rng = random.Random(seed_key)
    if family in CIPHERS:
        return gen_cipher(family, rng, n)
    return gen_sort(rng, n, **kw) if family == "sort" else gen_arith(rng, n, **kw)


def sized(family: str, seed_key: str, target: int, count, **kw) -> tuple[str, str, int]:
    """Pick the item count so that prompt + answer has about `target` tokens."""
    def tokens(n):
        p, a = make(family, seed_key, n, **kw)
        return len(count(p)) + len(count(a)) + 20, p, a

    lo, _, _ = tokens(10)
    hi, _, _ = tokens(20)
    per = max(1e-6, (hi - lo) / 10)
    n = max(3, round(10 + (target - lo) / per))
    if family == "sort":  # the trace grows with n^2
        n = 5
        while tokens(n + 1)[0] <= target:
            n += 1
    t, p, a = tokens(n)
    return p, a, t


def example(ex_id: str, prompt: str, answer: str) -> SFTExample:
    return SFTExample(id=ex_id, messages=({"role": "user", "content": prompt},), answer=answer,
                      reasoning_effort=EFFORT)


def cmd_gen(a):
    from transformers import AutoTokenizer

    from rsi.train.data import make_encoder

    count = make_encoder(AutoTokenizer.from_pretrained(a.tokenizer))
    out, rng = Path(a.data_dir), random.Random(f"bench-{a.seed}")
    out.mkdir(parents=True, exist_ok=True)

    def target():
        return rng.randint(a.min_tokens + 60, a.max_tokens - 60)

    cands: list[tuple[SFTExample, dict]] = []

    def add(family, key, task_id=None, kind="plain", **kw):
        p, ans, _ = sized(family, key, target(), count, **kw)
        ex = example(f"{family}-{len(cands):03d}", p, ans)
        cands.append((ex, {"family": family, "task_id": task_id or ex.id, "kind": kind, "key": key}))
        return ex

    n_a, n_b, n_sort, n_arith = a.n_cipher_a, a.n_cipher_b, a.n_sort, a.n_arith
    for i in range(n_a):
        add("cipher_a", f"cand-a-{a.seed}-{i}")
    for i in range(n_b):
        add("cipher_b", f"cand-b-{a.seed}-{i}")
    n_dup = min(5, n_sort // 5)
    for i in range(n_sort - n_dup):
        add("sort", f"cand-s-{a.seed}-{i}")
    sort_cands = [c for c in cands if c[1]["family"] == "sort"]
    for i in range(n_dup):  # near-duplicates: one number of an existing list changed
        src = sort_cands[i][0]
        vals = json.loads(src.messages[0]["content"].split("List: ")[1])
        vals[len(vals) // 2] = vals[len(vals) // 2] % 900 + 17
        p, ans = gen_sort(random.Random(0), len(vals), values=vals)
        cands.append((example(f"sort-{len(cands):03d}", p, ans),
                      {"family": "sort", "task_id": f"sort-{len(cands):03d}", "kind": f"near_dup_of:{src.id}"}))
    n_verbose = min(10, n_arith // 5)
    for i in range(n_arith - n_verbose):
        add("arith", f"cand-r-{a.seed}-{i}")
    arith_cands = sorted((c for c in cands if c[1]["family"] == "arith"), key=lambda c: len(c[0].answer))
    for i in range(n_verbose):  # a second, longer verified solution of the same (short) task
        src, meta = arith_cands[i]
        n_items = src.messages[0]["content"].count(" * ")
        p, ans = make("arith", meta["key"], n_items, verbose=True)
        assert p == src.messages[0]["content"]
        cands.append((example(f"arith-{len(cands):03d}", p, ans),
                      {"family": "arith", "task_id": meta["task_id"], "kind": "verbose_solution"}))

    reference = [example(f"ref-{i:02d}", *sized("cipher_a", f"ref-{a.seed}-{i}", target(), count)[:2])
                 for i in range(a.n_reference)]
    retain = [example(f"ret-{i:02d}", *sized("arith", f"ret-{a.seed}-{i}", target(), count)[:2])
              for i in range(a.n_retain)]
    previous = [c[0] for c in cands if c[1]["family"] == "cipher_a"][:8] + [
        example(f"prev-{i:02d}", *sized("sort", f"prev-{a.seed}-{i}", target(), count)[:2]) for i in range(8)]

    with open(out / "candidates.jsonl", "w", encoding="utf-8") as f:
        for ex, meta in cands:
            f.write(json.dumps(ex.to_dict() | {"meta": meta}, ensure_ascii=False) + "\n")
    write_jsonl(out / "reference.jsonl", reference)
    write_jsonl(out / "retain.jsonl", retain)
    write_jsonl(out / "previous.jsonl", previous)
    lens = [len(count(ex.prompt_text())) + len(count(ex.target_text())) for ex, _ in cands]
    fam: dict[str, int] = {}
    for _, m in cands:
        fam[m["family"]] = fam.get(m["family"], 0) + 1
    stats = {"n_candidates": len(cands), "families": fam, "tokens_min": min(lens), "tokens_max": max(lens),
             "tokens_mean": round(sum(lens) / len(lens), 1), "n_reference": len(reference),
             "n_retain": len(retain), "n_previous": len(previous), "seed": a.seed,
             "reference_family": "cipher_a", "retain_family": "arith"}
    (out / "data_stats.json").write_text(json.dumps(stats, indent=1))
    print("DATA " + json.dumps(stats))


def read_candidates(path: Path) -> tuple[list[SFTExample], list[dict]]:
    exs, metas = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            metas.append(d.pop("meta", {}))
            exs.append(SFTExample.from_dict(d))
    return exs, metas


def grad_check(model, ex, cfg: GradConfig, deltas=(0.02, 0.08)) -> dict:
    """Finite-difference check of the gradients this module consumes. The float32
    tensors of the mode are moved along their normalised gradient by eps = delta/|g|,
    so the loss should change by +-delta; `ratio` = (L(+eps) - L(-eps)) / (2 delta)
    should be 1. bfloat16 tensors (mode (b) experts and attention weights) are left
    out: a step that small is below their resolution."""
    import torch

    from rsi.select.grad_align import grad_scope, select_param_names
    from rsi.train.sft import sft_batch_loss

    names = [n for n, _ in model.named_parameters()]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    chosen = select_param_names(names, cfg, trainable)
    rows = []
    with grad_scope(model, chosen) as params:
        loss = sft_batch_loss(model, [ex])[0]
        loss.backward()
        fp = [(p, p.grad.detach().clone()) for p in params if p.dtype == torch.float32 and p.grad is not None]
        norm = float(sum((g.double() ** 2).sum() for _, g in fp) ** 0.5)
        for p in params:
            p.grad = None
        orig = [p.detach().clone() for p, _ in fp]
        with torch.no_grad():
            l0 = float(sft_batch_loss(model, [ex])[0])
            for delta in deltas:
                vals = []
                for sign in (1.0, -1.0):
                    for p, g in fp:
                        p.add_(g, alpha=sign * delta / norm ** 2)
                    vals.append(float(sft_batch_loss(model, [ex])[0]))
                    for (p, _), o in zip(fp, orig):
                        p.copy_(o)
                rows.append({"delta": delta, "eps": delta / norm, "ratio": (vals[0] - vals[1]) / (2 * delta),
                             "ratio_plus": (vals[0] - l0) / delta, "ratio_minus": (l0 - vals[1]) / delta})
    return {"mode": cfg.key, "n_float32_tensors": len(fp), "grad_norm_float32": norm,
            "loss": float(loss), "loss_no_grad": l0, "checks": rows}


def lora_identity_check(model, ex, layers=(23, 20, 10)) -> list[dict]:
    """Cross-check of the two gradient paths on one linear layer: with W' = W + s*B*A,
    dL/dB must equal s * dL/dW @ A^T. dL/dW is taken as mode (b) takes it (base weight
    made trainable), dL/dB as the LoRA modes take it."""
    import torch

    from rsi.select.grad_align import grad_scope
    from rsi.train.sft import sft_batch_loss

    mods, rows = dict(model.named_modules()), []
    for layer in layers:
        base = f"base_model.model.model.language_model.layers.{layer}.self_attn.q_proj.linear"
        if base not in mods:
            continue
        wn, an, bn = (base + x for x in (".base_layer.weight", ".lora_A.default.weight", ".lora_B.default.weight"))
        scaling = mods[base].scaling["default"]
        with grad_scope(model, [wn]) as (w,):
            sft_batch_loss(model, [ex])[0].backward()
            gw = w.grad.detach().float().clone()
        with grad_scope(model, [an, bn]) as (a_, b_):
            sft_batch_loss(model, [ex])[0].backward()
            gb, a_w = b_.grad.detach().clone(), a_.detach().clone()
        pred = scaling * gw @ a_w.T
        cos = torch.nn.functional.cosine_similarity(pred.flatten().double(), gb.flatten().double(), dim=0)
        rows.append({"layer": layer, "cosine": float(cos), "norm_ratio": float(pred.norm() / gb.norm())})
    return rows


def cmd_run(a):
    data = Path(a.data_dir)
    cand_ex, metas = read_candidates(data / "candidates.jsonl")
    if a.limit:
        keep = sorted(random.Random(0).sample(range(len(cand_ex)), a.limit))
        cand_ex, metas = [cand_ex[i] for i in keep], [metas[i] for i in keep]
    reference, retain = load_examples(data / "reference.jsonl"), load_examples(data / "retain.jsonl")
    previous = load_examples(data / "previous.jsonl")
    if a.n_ref:
        reference, retain = reference[:a.n_ref], retain[:a.n_ref]

    from rsi.select.grad_align import compute_grad_features
    from rsi.select.scorer import select_experiences
    from rsi.train import _runtime as rt
    from rsi.train import data as D
    from rsi.train.sft import sft_batch_loss

    model, tok, info = rt.load_model(a.base, max_seq_len=a.max_seq_len, rank=a.rank, seed=a.seed,
                                     gc_keep_layers=a.gc_keep_layers)
    import torch

    check = D.check_against_template(tok, cand_ex[:4] + reference[:2] + retain[:2])
    assert check.ok, check.mismatches
    encode = D.make_encoder(tok)
    cand = [D.encode_example(e, encode) for e in cand_ex]
    ref = [D.encode_example(e, encode) for e in reference]
    ret = [D.encode_example(e, encode) for e in retain]
    ids = [e.id for e in cand_ex]
    fam = [m.get("family", "") for m in metas]
    task_ids = [m.get("task_id", i) for m, i in zip(metas, ids)]
    tokens = [len(e) for e in cand]
    sets = [R.ngram_set(e.input_ids, 4) for e in cand]
    nov = R.novelty_scores(sets, [R.ngram_set(D.encode_example(e, encode).input_ids, 4) for e in previous])
    brev = R.brevity_scores(task_ids, [e.n_target for e in cand])
    base_cfg = SelectConfig(top_fraction=a.top_fraction)
    out: dict = {"argv": sys.argv[1:], "seed": a.seed, "sketch_seed": a.sketch_seed, "model": info,
                 "n_candidates": len(cand), "n_reference": len(ref), "n_retain": len(ret),
                 "tokens": {"min": min(tokens), "max": max(tokens), "mean": sum(tokens) / len(tokens)},
                 "ids": ids, "family": fam, "novelty": nov, "brevity": brev, "modes": {}}

    def save():
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))

    # the first passes compile kernels (about a minute in total); keep that out of the timings
    out["warmup_s"] = {}
    for spec in a.modes.split(","):
        cfg = GradConfig.parse(spec, sketch_dim=a.sketch_dim, seed=a.sketch_seed)
        t0 = time.perf_counter()
        compute_grad_features(model, cand[:2], ref[:2], ret[:2], cfg)
        out["warmup_s"][cfg.key] = round(time.perf_counter() - t0, 2)
    print("WARMUP " + json.dumps(out["warmup_s"]))

    for spec in a.modes.split(","):
        cfg = GradConfig.parse(spec, sketch_dim=a.sketch_dim, seed=a.sketch_seed)
        extra = tuple(int(x) for x in a.extra_sketch_dims.split(",") if x) if cfg.key == "lora" else ()
        f = compute_grad_features(model, cand, ref, ret, cfg, ids=ids, extra_sketch_dims=extra, progress=print)
        sim = R.combined_sim_row(f.sketch_sim, R.ngram_sim_row(sets))
        res = score_and_select(ids, align=f.align, harm=f.harm, novelty=nov, brevity=brev,
                               cfg=with_grad(base_cfg, cfg), sim_row=sim)
        fixed, slope = M.fit_line(tokens, f.per_candidate_s)
        out["modes"][cfg.key] = {
            "summary": f.summary(), "align": f.align, "harm": f.harm, "loss": f.loss,
            "norm_sq": f.norm_sq, "ref_norm_sq": f.ref_norm_sq, "retain_norm_sq": f.retain_norm_sq,
            "extra_align": f.extra_align, "per_candidate_s": f.per_candidate_s,
            "cost_fit": {"fixed_s": round(fixed, 4), "s_per_1k_tokens": round(slope * 1000, 4)},
            "select": [s["select"] for s in res.scores], "redundancy": [s["redundancy"] for s in res.scores],
            "selected": [ids[i] for i in res.order]}
        print(f"MODE {cfg.key} " + json.dumps(out["modes"][cfg.key]["summary"], default=str))
        del f
        save()

    out["analysis"] = analyse(out)
    save()

    if a.grad_check:
        out["grad_check"] = [grad_check(model, cand[i], GradConfig.parse(s))
                             for s in ("a", "b", "a@4") for i in (0, len(cand) // 2)]
        print("GRADCHECK " + json.dumps(out["grad_check"]))
        out["lora_identity_check"] = lora_identity_check(model, cand[0])
        print("IDENTITY " + json.dumps(out["lora_identity_check"]))
        save()

    if a.opsd_check:
        from rsi.train.opsd import opsd_batch_loss

        short = sorted(range(len(cand)), key=lambda i: tokens[i])[:a.opsd_check]
        ro = [D.encode_rollout(Rollout(
            id=cand_ex[i].id, messages=cand_ex[i].messages, answer=cand_ex[i].answer, reasoning_effort=EFFORT,
            teacher_messages=({"role": "user", "content": "Verified solution:\n" + cand_ex[i].answer + "\n\n"
                               + cand_ex[i].messages[0]["content"]},)), encode) for i in short]
        out["opsd_check"] = {}
        for spec in ("a", "c@4", "b"):
            cfg = GradConfig.parse(spec, sketch_dim=a.sketch_dim, seed=a.sketch_seed)
            f = compute_grad_features(model, ro, ref[:4], ret[:4], cfg, progress=print,
                                      loss_fn=lambda b: opsd_batch_loss(model, b, top_k=256))
            out["opsd_check"][cfg.key] = {"summary": f.summary(), "align": f.align, "loss": f.loss,
                                          "student_tokens": [len(r.student_ids) for r in ro],
                                          "teacher_tokens": [len(r.teacher_ids) for r in ro]}
            print(f"OPSD {cfg.key} " + json.dumps(out["opsd_check"][cfg.key]["summary"], default=str))
        save()

    # SFT step time on the same examples, for the cost projection. This updates the
    # adapter, so it comes after every gradient measurement.
    if a.train_steps:
        out["train"] = {}
        adapter = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        for bs in (4, 1):
            batches = D.bucket_batches(tokens, bs, seed=0)[:a.train_steps]
            micro = [[cand[i] for i in b] for b in batches]
            loop = rt.run_loop(model, micro, lambda b: sft_batch_loss(model, b), lr=1e-6, warmup_steps=0,
                               schedule="constant", log_every=0)
            steps = loop["curve"][1:] or loop["curve"]  # the first step may compile kernels
            ex_s = sorted(s["step_s"] / len(b) for s, b in zip(steps, batches[1:] or batches))
            out["train"][f"batch{bs}"] = {
                "steps": len(micro), "step_s_median": loop["step_s_median"],
                "s_per_example_median": ex_s[len(ex_s) // 2], "peak_vram_gb": loop["peak_vram_gb"],
                "tokens_per_step": [s["tokens"] for s in loop["curve"]]}
            print(f"TRAIN batch{bs} " + json.dumps(out["train"][f"batch{bs}"]))
        with torch.no_grad():  # undo the optimiser steps
            for n, p in model.named_parameters():
                if n in adapter:
                    p.copy_(adapter[n])
        out["projection"] = project(out, a, base_cfg)
        print("PROJECTION " + json.dumps(out["projection"]))
        save()

    if a.budget_demo and "projection" in out:
        # the real end-to-end path with the 20% budget of the projected scenario
        budget = out["projection"]["budget_gpu_s"]
        t0 = time.perf_counter()
        res = select_experiences(
            model, tok, [CandidateItem(e, task_id=t) for e, t in zip(cand_ex, task_ids)], reference, retain,
            with_grad(base_cfg, GradConfig.parse(a.budget_demo_mode, sketch_dim=a.sketch_dim, seed=a.sketch_seed)),
            previous=previous, budget_gpu_s=budget, spent_gpu_s=info["load_s"], max_seq_len=a.max_seq_len)
        rep = {k: v for k, v in res.report.items() if k != "task_ids"}
        rep["wall_s"] = round(time.perf_counter() - t0, 2)
        got = [s_["align"] for s_ in res.scores]
        rep["align"], rep["selected"] = got, [ids[i] for i in res.order]
        rep["n_proxy"] = int(sum(s_["proxy"] for s_ in res.scores))
        for label, key in (("requested", res.report["requested_mode"]), ("used", res.report["used_mode"])):
            full = out["modes"].get(key)
            if full:  # the same mode with a gradient for every candidate
                rep[f"vs_full_{label}_mode"] = {
                    "mode": key, "spearman_align": round(M.spearman(got, full["align"]), 4),
                    "selection_overlap": round(M.overlap(rep["selected"], full["selected"]), 4)}
        pos = [x for x, f_ in zip(got, fam) if f_ == "cipher_a"]
        neg = [x for x, f_ in zip(got, fam) if f_ in ("sort", "arith")]
        if pos and neg:
            rep["auc_same_family_vs_unrelated"] = M.auc(pos, neg)
            rep["auc_same_family_vs_all_others"] = M.auc(pos, [x for x, f_ in zip(got, fam) if f_ != "cipher_a"])
        out["budget_demo"] = rep
        print("BUDGET_DEMO " + json.dumps({k: v for k, v in rep.items() if k not in ("align", "selected")},
                                           default=str))
        save()
    print(f"wrote {a.out}")


def analyse(out: dict) -> dict:
    """Rank agreement between modes and the same-family AUC of the alignment."""
    modes, fam = out["modes"], out["family"]
    keys = list(modes)
    res: dict = {"spearman_align": {}, "spearman_select": {}, "selection_overlap": {}, "auc": {}, "sketch_dims": {}}
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            res["spearman_align"][f"{x}|{y}"] = round(M.spearman(modes[x]["align"], modes[y]["align"]), 4)
            res["spearman_select"][f"{x}|{y}"] = round(M.spearman(modes[x]["select"], modes[y]["select"]), 4)
            res["selection_overlap"][f"{x}|{y}"] = round(M.overlap(modes[x]["selected"], modes[y]["selected"]), 4)
    for k in keys:
        al, hm = modes[k]["align"], modes[k]["harm"]
        pick = lambda vals, fams: [v for v, f in zip(vals, fam) if f in fams]
        entry = {"mean_align_by_family": {f: round(sum(pick(al, (f,))) / max(1, len(pick(al, (f,)))), 4)
                                          for f in sorted(set(fam))},
                 "mean_harm_by_family": {f: round(sum(pick(hm, (f,))) / max(1, len(pick(hm, (f,)))), 4)
                                         for f in sorted(set(fam))}}
        pos = pick(al, ("cipher_a",))
        for name, fams in (("same_family_vs_unrelated", ("sort", "arith")),
                           ("same_family_vs_same_format_other_table", ("cipher_b",)),
                           ("same_family_vs_all_others", ("sort", "arith", "cipher_b"))):
            if pos and pick(al, fams):
                entry[name] = round(M.auc(pos, pick(al, fams)), 4)
        # harm should be lowest (cosine with the retain gradient highest) for the retain family
        if pick(hm, ("arith",)) and pick(hm, ("cipher_a", "cipher_b", "sort")):
            entry["retain_family_has_lower_harm"] = round(
                M.auc([-h for h in pick(hm, ("arith",))], [-h for h in pick(hm, ("cipher_a", "cipher_b", "sort"))]), 4)
        res["auc"][k] = entry
        for name, vals in modes[k].get("extra_align", {}).items():
            res["sketch_dims"][f"{k}|{name}"] = {
                "spearman_vs_exact": round(M.spearman(al, vals), 4),
                "max_abs_err": round(max(abs(x - y) for x, y in zip(al, vals)), 5)}
    return res


def project(out: dict, a, cfg: SelectConfig) -> dict:
    """Selection cost as a fraction of training time for the stated scenario: every
    candidate scored, the top fraction trained for `epochs` passes at batch 4."""
    n, load = out["n_candidates"], out["model"]["load_s"]
    n_train = round(cfg.top_fraction * n)
    per_ex = out["train"]["batch4"]["s_per_example_median"]
    train_s = n_train * a.epochs * per_ex
    res = {"scenario": f"{n} candidates (mean {out['tokens']['mean']:.0f} tokens), {out['n_reference']} reference + "
                       f"{out['n_retain']} retain examples, top {cfg.top_fraction:.0%} = {n_train} examples trained "
                       f"by SFT for {a.epochs} epochs at batch 4; one GPU; model load {load}s on both sides",
           "train_s_per_example_batch4": per_ex, "train_steps_gpu_s": round(train_s, 1),
           "train_gpu_s_with_load": round(train_s + load, 1),
           "budget_fraction": cfg.max_train_fraction,
           "budget_gpu_s": round(cfg.max_train_fraction * (train_s + load), 1), "modes": {}}
    for k, m in out["modes"].items():
        g = m["summary"]["gpu_s"]
        res["modes"][k] = {"gradient_gpu_s": g, "fraction_of_train_steps": round(g / train_s, 3),
                           "fraction_with_load_both_sides": round((g + load) / (train_s + load), 3)}
    # what the planner would do under the 20% budget, with costs fitted in this run
    costs = {k: (m["cost_fit"]["fixed_s"], m["cost_fit"]["s_per_1k_tokens"]) for k, m in out["modes"].items()}
    from dataclasses import replace

    from rsi.select.scorer import CostModel

    tok = [out["tokens"]["mean"]] * n
    ref_tok = [out["tokens"]["mean"]] * (out["n_reference"] + out["n_retain"])
    res["planner"] = {}
    for k in out["modes"]:
        c = replace(cfg, grad=GradConfig.parse(k), cost=CostModel(per_example=costs),
                    fallback_plans=tuple(p for p in cfg.fallback_plans if p.key in costs))
        res["planner"][k] = plan_budget(c, tok, ref_tok, res["budget_gpu_s"], overhead_s=load).to_dict()
    return res


def cmd_compare(a):
    x, y = json.loads(Path(a.run_a).read_text()), json.loads(Path(a.run_b).read_text())
    res: dict = {"run_a": a.run_a, "run_b": a.run_b, "same_seed": x["seed"] == y["seed"],
                 "same_sketch_seed": x["sketch_seed"] == y["sketch_seed"], "modes": {}}
    for k in x["modes"]:
        if k not in y["modes"]:
            continue
        p, q = x["modes"][k], y["modes"][k]
        d = {name: max(abs(u - v) for u, v in zip(p[name], q[name])) for name in ("align", "harm", "select", "loss")}
        res["modes"][k] = {
            "max_abs_diff": d, "bitwise_identical_align": p["align"] == q["align"],
            "spearman_align": round(M.spearman(p["align"], q["align"]), 6),
            "spearman_select": round(M.spearman(p["select"], q["select"]), 6),
            "same_selected_set": set(p["selected"]) == set(q["selected"]),
            "same_selected_order": p["selected"] == q["selected"],
            "selection_overlap": round(M.overlap(p["selected"], q["selected"]), 4)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("COMPARE " + json.dumps(res))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gen")
    p.add_argument("data_dir")
    p.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-cipher-a", type=int, default=60)
    p.add_argument("--n-cipher-b", type=int, default=40)
    p.add_argument("--n-sort", type=int, default=50)
    p.add_argument("--n-arith", type=int, default=50)
    p.add_argument("--n-reference", type=int, default=32)
    p.add_argument("--n-retain", type=int, default=32)
    p.add_argument("--min-tokens", type=int, default=1000)
    p.add_argument("--max-tokens", type=int, default=2000)
    p.set_defaults(fn=cmd_gen)
    p = sub.add_parser("run")
    p.add_argument("data_dir")
    p.add_argument("out")
    p.add_argument("--modes", default="a,c,b,c@4,a@4",
                   help="comma-separated: a (LoRA), b (last 4 layers), c (LoRA sketch); a@N / c@N = LoRA of the last N layers")
    p.add_argument("--base", default="unsloth/Inkling-2-Mini")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=0, help="model / LoRA initialisation seed")
    p.add_argument("--sketch-seed", type=int, default=0)
    p.add_argument("--sketch-dim", type=int, default=8192)
    p.add_argument("--extra-sketch-dims", default="1024,65536")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--gc-keep-layers", default="0")
    p.add_argument("--top-fraction", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=3, help="epochs of the projected training scenario")
    p.add_argument("--limit", type=int, default=0, help="use a random subset of the candidates")
    p.add_argument("--n-ref", type=int, default=0, help="truncate the reference and retain sets")
    p.add_argument("--train-steps", type=int, default=8)
    p.add_argument("--grad-check", action="store_true")
    p.add_argument("--opsd-check", type=int, default=0, help="number of rollouts for the OPSD-loss check")
    p.add_argument("--budget-demo", action="store_true")
    p.add_argument("--budget-demo-mode", default="a")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("compare")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("out")
    p.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
