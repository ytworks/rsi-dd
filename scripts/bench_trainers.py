"""Measure the trainers' memory, speed and load options on ONE GPU and print one comparison table.

Not part of `make test`, never run by the pipeline. In the training image, on a free GPU:

    TRAIN_GPUS=7 docker compose --env-file .env.example -f docker/compose.yaml --profile train \
        run --rm train python scripts/bench_trainers.py --out /data/runs/bench_trainers

    ... --configs sft_ref,sft_head_chunk1024 --steps 20      a subset, more steps
    ... --list                                               the configurations, without a GPU
    ... --diagnostic                                         the OPSD diagnostic-sample simulation (no GPU)

Every configuration runs in its own process: a cold load and its own peak memory. The reference is
the measured setup of docs/compat.md: BF16 base, attention-only LoRA r=16 on every layer, 4,096
tokens, batch 1, no accumulation, every layer recomputed in the backward pass
(`gc_keep_layers=0`), the logits of every position (`head="full"`). Each other configuration
changes one thing. Nothing here changes a trainer default.

Per configuration (one row of the table, and one JSON line in OUT/results.jsonl):

  load_s        cold `rsi.train._runtime.load_model`: BF16 base + LoRA attach (seconds)
  reuse_s       a second `load_model(reuse=True)` in the same process: the kept base reset for the
                next round (no reload)
  peak_gb       torch.cuda.max_memory_allocated over the training steps (GiB; `peak_reserved_gb` in
                the JSON)
  step_s        median optimiser step
  tok_s         input tokens per second of training (student and teacher inputs for OPSD);
                `loss_tok_s`: tokens in the loss per second
  gpu_h_1m      GPU hours to train on one million loss tokens, one cold load included:
                (load_s + 1e6 / loss_tok_s) / 3600; `gpu_h_1m_reused` with reuse_s instead
  dloss / dgrad the first optimiser step's loss and LoRA gradient against the first configuration
                of its equality group (same model, same examples, same initial weights): absolute
                loss difference and the largest gradient difference relative to the largest
                reference gradient entry. Head, checkpointing, micro-batch split, packing and
                old-log-prob variants must agree up to rounding; "-" for the group's reference
  check         the head check on the real model (`rsi.train.heads.verify_head`: max abs logit
                difference) or the packing verdict (`rsi.train.sft.check_packing`)
  error         OOM or the failure, when the configuration did not run
  old_logp_s    GRPO only: seconds to cache log pi_old ("used" rows against "all")

Not measured: accuracy after serving. `--save-adapters` keeps each configuration's adapter
(`OUT/<name>/adapter`) to convert and serve (BUILD) and evaluate with scripts/run_eval.py; with the
synthetic data below such adapters only show that the trained weights load and serve, so for
accuracy pass `--examples` (SFT configurations only).

Data: synthetic token ids in [1000, 199000) of the configured lengths, deterministic in --seed:
SFT examples of `seq_len` tokens with the first 20% as prompt; OPSD rollouts whose teacher prompt is
256 tokens longer; GRPO rollouts of 80% output with advantages +1 / -1. Memory and speed depend on
the lengths, not on the content. QLoRA / quantised bases, expert or router LoRA and fused kernels are
not in the matrix: they are candidates only once their equivalence and serving are shown on Inkling.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REFERENCE: dict[str, Any] = {
    "trainer": "sft", "rank": 16, "seq_len": 4096, "batch_size": 1, "grad_accum": 1, "gc_keep_layers": 0,
    "gradient_checkpointing": "unsloth", "head": "full", "head_chunk": None, "lora_modules": None,
    "lora_layers": None, "packing": False, "docs_per_row": 1, "old_logps": "used", "rollouts": 0}

# name -> (changes against REFERENCE, equality group: same model and examples, so the same first step)
MATRIX: dict[str, tuple[dict[str, Any], str | None]] = {
    "sft_ref": ({}, "sft4096"),
    "sft_gc_unsloth_default": ({"gc_keep_layers": None}, "sft4096"),
    "sft_gc_off": ({"gradient_checkpointing": False}, "sft4096"),
    "sft_head_positions": ({"head": "positions"}, "sft4096"),
    "sft_head_chunk1024": ({"head_chunk": 1024}, "sft4096"),
    "sft_head_chunk256": ({"head_chunk": 256}, "sft4096"),
    "sft_rank8": ({"rank": 8}, None),
    "sft_rank32": ({"rank": 32}, None),
    "sft_rank64": ({"rank": 64}, None),
    "sft_layers_full_attention": ({"lora_layers": [5, 11, 17, 23]}, None),
    "sft_layers_last12": ({"lora_layers": list(range(12, 24))}, None),
    "sft_modules_qkv": ({"lora_modules": ["q_proj", "k_proj", "v_proj"]}, None),
    "sft_seq1024": ({"seq_len": 1024}, None),
    "sft_seq2048": ({"seq_len": 2048}, None),
    "sft_seq8192": ({"seq_len": 8192}, None),
    "sft_2048_bs1_accum4": ({"seq_len": 2048, "grad_accum": 4}, "sft2048x4"),
    "sft_2048_bs4_accum1": ({"seq_len": 2048, "batch_size": 4}, "sft2048x4"),
    "sft_1024x4_padded": ({"seq_len": 1024, "batch_size": 4}, "sft1024x4"),
    "sft_1024x4_packed": ({"seq_len": 1024, "packing": True, "docs_per_row": 4}, "sft1024x4"),
    "opsd_ref": ({"trainer": "opsd"}, "opsd4096"),
    "opsd_head_positions": ({"trainer": "opsd", "head": "positions"}, "opsd4096"),
    "opsd_head_chunk1024": ({"trainer": "opsd", "head_chunk": 1024}, "opsd4096"),
    # 256 rollouts, 10 steps x 8 micro-batches of one: 80 of them are used (the round of `train_grpo`'s defaults)
    "grpo_ref": ({"trainer": "grpo", "grad_accum": 8, "rollouts": 256}, "grpo4096"),
    "grpo_old_logps_all": ({"trainer": "grpo", "grad_accum": 8, "rollouts": 256, "old_logps": "all"}, "grpo4096"),
    "grpo_head_chunk1024": ({"trainer": "grpo", "grad_accum": 8, "rollouts": 256, "head_chunk": 1024}, "grpo4096"),
}

COLUMNS = ("name", "trainer", "change", "load_s", "reuse_s", "peak_gb", "step_s", "tok_s", "loss_tok_s",
           "gpu_h_1m", "gpu_h_1m_reused", "old_logp_s", "dloss", "dgrad", "check", "error")


def config(name: str) -> dict[str, Any]:
    change, group = MATRIX[name]
    return {**REFERENCE, **change, "name": name, "group": group, "change": change}


# ---------------------------------------------------------------- data (synthetic, deterministic)

def _ids(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(1000, 199000) for _ in range(n)]


def build_batches(cfg: dict[str, Any], steps: int, seed: int) -> list[list[Any]]:
    """The micro-batches of `steps` optimiser steps (lists of encoded items)."""
    from rsi.train.data import IGNORE_INDEX, EncodedExample, EncodedRollout

    rng = random.Random(seed)
    n_micro = steps * cfg["grad_accum"]
    L = cfg["seq_len"]
    out: list[list[Any]] = []
    if cfg["trainer"] == "sft":
        per = cfg["batch_size"] * cfg["docs_per_row"]
        for _ in range(n_micro):
            batch = []
            for _ in range(per):
                ids = _ids(rng, L)
                n_p = L // 5
                batch.append(EncodedExample(tuple(ids), tuple([IGNORE_INDEX] * n_p + ids[n_p:]), n_p))
            out.append(batch)
    elif cfg["trainer"] == "opsd":
        for _ in range(n_micro):
            batch = []
            for _ in range(cfg["batch_size"]):
                n_p, n_out = L // 5, L - L // 5
                prompt, extra, outp = _ids(rng, n_p), _ids(rng, 256), _ids(rng, n_out)
                batch.append(EncodedRollout(tuple(prompt + outp[:-1]), tuple(prompt + extra + outp[:-1]), n_p,
                                            n_p + 256, tuple(outp)))
            out.append(batch)
    else:
        raise ValueError(f"build_batches: {cfg['trainer']}")
    return out


def grpo_rollouts(cfg: dict[str, Any], seed: int) -> list[Any]:
    from rsi.train.grpo import EncodedGRPO

    rng = random.Random(seed)
    L = cfg["seq_len"]
    out = []
    for i in range(cfg["rollouts"]):
        n_p = L // 5
        prompt, outp = _ids(rng, n_p), _ids(rng, L - n_p)
        out.append(EncodedGRPO(tuple(prompt + outp[:-1]), n_p, tuple(outp), 1.0 if i % 2 == 0 else -1.0, f"g{i}"))
    return out


# ---------------------------------------------------------------- one configuration (child process)

def run_one(cfg: dict[str, Any], *, base: str, steps: int, seed: int, out_dir: Path, save_adapter: bool,
            examples: str | None) -> dict[str, Any]:
    from rsi.train import _runtime as rt  # (imports unsloth first, inside load_model)

    row: dict[str, Any] = {k: cfg[k] for k in ("name", "trainer", "group")} | {"change": cfg["change"]}
    lora = rt.lora_options(cfg["lora_modules"], cfg["lora_layers"], cfg["gradient_checkpointing"], reuse=True)
    max_len = cfg["seq_len"] * cfg["docs_per_row"] + 512
    kw = {"max_seq_len": max_len, "rank": cfg["rank"], "seed": seed, "gc_keep_layers": cfg["gc_keep_layers"], **lora}
    model, tok, info = rt.load_model(base, **kw)
    import torch

    row.update(load_s=info["load_s"], vram_after_load_gb=info.get("vram_after_load_gb"),
               trainable_params=info.get("trainable_params"), versions=info.get("versions"))
    t0 = time.perf_counter()
    model, tok, info2 = rt.load_model(base, **kw)
    row["reuse_s"] = round(time.perf_counter() - t0, 2)
    if not info2.get("base_reused"):
        row["error"] = "the second load did not reuse the base"

    if cfg["trainer"] == "grpo":
        extra, loop, loss_tokens = _run_grpo(model, cfg, steps=steps, seed=seed, out_dir=out_dir)
        row.update(extra)
        _speed(row, loop, loss_tokens)
        return row
    if examples is not None and cfg["trainer"] == "sft":
        micro = _real_sft_batches(tok, examples, cfg, steps, seed)
    else:
        micro = build_batches(cfg, steps, seed)
    loss_fn, norm_fn, check = _loss(model, cfg, micro)
    if check is not None:
        row["check"] = check
        if check.get("ok") is False:
            return row | {"error": f"packing refused: {check['reason']}"}
    first = _first_step(model, micro[:cfg["grad_accum"]], loss_fn, norm_fn)
    torch.save(first, out_dir / f"{cfg['name']}.first.pt")
    model.zero_grad(set_to_none=True)
    loop = rt.run_loop(model, micro, loss_fn, lr=1e-5, grad_accum=cfg["grad_accum"], warmup_steps=0,
                       schedule="constant", norm_fn=norm_fn, log=lambda s: None)
    _speed(row, loop, sum(norm_fn(mb) for mb in micro))
    if save_adapter:
        row["adapter"] = rt.save_adapter(model, out_dir / cfg["name"])["adapter_dir"]
    return row


def _real_sft_batches(tok: Any, path: str, cfg: dict[str, Any], steps: int, seed: int) -> list[list[Any]]:
    from rsi.train.data import drop_too_long, encode_example, epoch_batches, load_examples, make_encoder

    enc, _ = drop_too_long([encode_example(e, make_encoder(tok)) for e in load_examples(path)], cfg["seq_len"])
    idx = epoch_batches([len(e) for e in enc], cfg["batch_size"], seed=seed, n_batches=steps * cfg["grad_accum"])
    return [[enc[i] for i in b] for b in idx]


def _loss(model: Any, cfg: dict[str, Any], micro: list[list[Any]]):
    """(loss_fn, norm_fn, check) of the configuration; the check runs on the real model."""
    import torch

    from rsi.train import heads as hd
    from rsi.train import opsd, sft

    head = {"head": cfg["head"], "head_chunk": cfg["head_chunk"]}
    check = None
    if cfg["trainer"] == "sft":
        if cfg["packing"]:
            check = sft.check_packing(model, [list(e.input_ids)[:512] for e in micro[0][:4]])
            fn = sft.sft_packed_loss
        else:
            fn = sft.sft_batch_loss
        if not cfg["packing"] and not hd.is_reference(**head):
            b = micro[0][:1]
            ids = torch.tensor([list(b[0].input_ids)], device=model.device)
            lab = torch.tensor([list(b[0].labels)], device=model.device)
            rows, cols = (lab[:, 1:] != -100).nonzero(as_tuple=True)
            check = hd.verify_head(model, ids, None, rows, cols, **head)
        return (lambda mb: fn(model, mb, denominator=1.0, **head)), sft.sft_batch_weight, check
    if not hd.is_reference(**head):
        r = micro[0][0]
        rows, cols = opsd._positions([r], "student_pos", model.device)
        check = hd.verify_head(model, *opsd._padded([r.student_ids], model.device), rows, cols, **head)
    return (lambda mb: opsd.opsd_batch_loss(model, mb, denominator=1.0, **head)), opsd.rollout_batch_weight, check


def _first_step(model: Any, group: list[Any], loss_fn: Any, norm_fn: Any) -> dict[str, Any]:
    """Loss and LoRA gradient of the first optimiser step (as `run_loop` forms it), on the CPU."""
    total = float(sum(norm_fn(mb) for mb in group))
    loss = 0.0
    for mb in group:
        lo, _, _ = loss_fn(mb)
        (lo / total).backward()
        loss += float(lo) / total
    grads = {n: p.grad.detach().float().cpu() for n, p in model.named_parameters() if p.grad is not None}
    return {"loss": loss, "grads": grads}


def _speed(row: dict[str, Any], loop: dict[str, Any], loss_tokens: float) -> None:
    train_s = max(loop["train_s"], 1e-9)
    row.update(step_s=loop["step_s_median"], peak_gb=loop["peak_vram_gb"],
               peak_reserved_gb=loop.get("peak_vram_reserved_gb"), train_s=loop["train_s"], steps=loop["steps"],
               tokens=loop["tokens"], loss_tokens=loss_tokens,
               tok_s=round(loop["tokens"] / train_s, 1), loss_tok_s=round(loss_tokens / train_s, 1))
    per_m = 1e6 / max(row["loss_tok_s"], 1e-9)
    row["gpu_h_1m"] = round((row["load_s"] + per_m) / 3600, 4)
    row["gpu_h_1m_reused"] = round((row["reuse_s"] + per_m) / 3600, 4)


def _run_grpo(model: Any, cfg: dict[str, Any], *, steps: int, seed: int, out_dir: Path):
    """(row fields, run_loop result, loss tokens) of one GRPO round on synthetic rollouts."""
    import torch

    from rsi.train import grpo as G
    from rsi.train import heads as hd

    row: dict[str, Any] = {}
    encoded = grpo_rollouts(cfg, seed)
    head = {"head": cfg["head"], "head_chunk": cfg["head_chunk"]}
    if not hd.is_reference(**head):
        ids, mask, rows, cols, _ = G._batch_tensors(model, encoded[:1])
        row["check"] = hd.verify_head(model, ids, mask, rows, cols, **head)
    idx = G.epoch_batches([len(e) for e in encoded], cfg["batch_size"], seed=seed, n_batches=cfg["grad_accum"])
    first_rows = G.used_rows(idx)
    old = dict(zip(first_rows, G.round_start_logps(model, [encoded[i] for i in first_rows], **head)))
    group = G.micro_batches(idx, encoded, [old.get(i) for i in range(len(encoded))])
    first = _first_step(model, group, lambda mb: G.grpo_batch_loss(model, mb.items, mb.old_logps, n_tokens=1, **head),
                        lambda mb: mb.n_output)
    torch.save(first, out_dir / f"{cfg['name']}.first.pt")
    model.zero_grad(set_to_none=True)
    loop, stats = G.grpo_round(model, encoded, steps=steps, lr=1e-6, seed=seed, batch_size=cfg["batch_size"],
                               grad_accum=cfg["grad_accum"], old_logps=cfg["old_logps"], log=lambda s: None, **head)
    row.update(old_logp_s=stats["old_logp_s"], old_logp_rows=stats["old_logp_rows"],
               rollouts_unused=stats["rollouts_unused"])
    all_idx = G.epoch_batches([len(e) for e in encoded], cfg["batch_size"], seed=seed,
                              n_batches=steps * cfg["grad_accum"])
    return row, loop, float(sum(encoded[i].n_output for b in all_idx for i in b))


# ---------------------------------------------------------------- the parent: run, compare, print

def compare(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """dloss / dgrad of every row against the first row of its equality group that ran."""
    import torch

    ref: dict[str, tuple[str, dict]] = {}
    for row in rows:
        group, path = row.get("group"), out_dir / f"{row['name']}.first.pt"
        if group is None or row.get("error") or not path.is_file():
            continue
        cur = torch.load(path, weights_only=False)
        if group not in ref:
            ref[group] = (row["name"], cur)
            row["dloss"] = row["dgrad"] = "-"
            continue
        name, want = ref[group]
        if want["grads"].keys() != cur["grads"].keys():
            row["dgrad"] = f"other tensors than {name}"
            continue
        scale = max(float(g.abs().max()) for g in want["grads"].values()) or 1.0
        row["dloss"] = abs(cur["loss"] - want["loss"])
        row["dgrad"] = max(float((cur["grads"][k] - g).abs().max()) for k, g in want["grads"].items()) / scale
        row["compared_with"] = name


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, dict):
        if "max_abs_diff" in v:
            return f"head ok {v['max_abs_diff']:.2g}"
        if "ok" in v:
            return "pack ok" if v["ok"] else "pack refused"
        return ",".join(f"{k}={x}" for k, x in v.items())
    return str(v)


def table(rows: list[dict[str, Any]]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        lines.append("| " + " | ".join(_cell(r.get(c)).replace("|", "/") for c in COLUMNS) + " |")
    return "\n".join(lines)


def diagnostic_table(sizes=(100, 300, 1000), samples=(16, 32, 64, 128), rounds=2000, seed=0) -> str:
    from rsi.train.opsd import simulate_diagnostic

    rows = [r for n in sizes for r in simulate_diagnostic(n, list(samples), rounds=rounds, seed=seed)]
    cols = list(rows[0])
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(_cell(r[c]) for c in cols) + " |" for r in rows])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="bench_trainers", help="directory for results.jsonl, first-step files, adapters")
    ap.add_argument("--base", default=None, help="model (default: rsi.train._runtime.DEFAULT_BASE)")
    ap.add_argument("--configs", default=None, help="comma-separated names (default: all, in table order)")
    ap.add_argument("--steps", type=int, default=10, help="optimiser steps per configuration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-adapters", action="store_true")
    ap.add_argument("--examples", default=None, help="SFT JSONL to train the SFT configurations on")
    ap.add_argument("--list", action="store_true", help="print the configurations and exit")
    ap.add_argument("--diagnostic", action="store_true", help="print the OPSD diagnostic-sample simulation and exit")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)  # internal: run one configuration
    a = ap.parse_args(argv)

    if a.diagnostic:
        print(diagnostic_table())
        return 0
    names = a.configs.split(",") if a.configs else list(MATRIX)
    unknown = [n for n in names if n not in MATRIX]
    if unknown:
        ap.error(f"unknown configurations: {unknown}; --list shows them")
    if a.list:
        for n in names:
            c = config(n)
            print(f"{n:28s} group={c['group'] or '-':10s} {json.dumps(c['change'])}")
        return 0
    from rsi.train import _runtime as rt

    base = a.base or rt.DEFAULT_BASE
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.one is not None:
        cfg = config(a.one)
        try:
            row = run_one(cfg, base=base, steps=a.steps, seed=a.seed, out_dir=out, save_adapter=a.save_adapters,
                          examples=a.examples)
        except Exception as e:  # noqa: BLE001 - one row per configuration, whatever happened
            name = type(e).__name__
            row = {"name": cfg["name"], "trainer": cfg["trainer"], "group": cfg["group"], "change": cfg["change"],
                   "error": "OOM" if "OutOfMemory" in name else f"{name}: {str(e)[:200]}"}
        print("BENCH_JSON " + json.dumps(row, default=str), flush=True)
        return 0

    rows = []
    results = out / "results.jsonl"
    for n in names:
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, __file__, "--one", n, "--out", str(out), "--base", base,
                            "--steps", str(a.steps), "--seed", str(a.seed),
                            *(["--save-adapters"] if a.save_adapters else []),
                            *(["--examples", a.examples] if a.examples else [])],
                           capture_output=True, text=True)
        found = [line for line in p.stdout.splitlines() if line.startswith("BENCH_JSON ")]
        if found:
            row = json.loads(found[-1][len("BENCH_JSON "):])
        else:
            c = config(n)
            row = {"name": n, "trainer": c["trainer"], "group": c["group"], "change": c["change"],
                   "error": f"exit {p.returncode}: {(p.stderr or '').strip().splitlines()[-1:]}"}
        row["process_s"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        with open(results, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(f"{n}: {row.get('error') or 'ok'} ({row['process_s']} s)", file=sys.stderr, flush=True)
    compare(rows, out)
    (out / "table.md").write_text(table(rows) + "\n")
    print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
