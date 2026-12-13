"""Loop self-distillation, Track B (docs/PLAN.md §4.7 item 3).

For a looped checkpoint whose core layers can run r = 1..5 times with the same
weights (`thinkingmachines/TML-d24-varloop-research`), distil the many-pass
behaviour into few-pass inference of the SAME weights with a LoRA adapter:

    L = (1/T) Σ_t KL( p_θ^{r=r_s}(·|x, y_<t) ‖ sg[ p_teacher^{r=r_t}(·|x, y_<t) ] )

on student rollouts y ~ p_θ^{r=r_s}(·|x) (on-policy), r_s = 1 and r_t = 3 by
default. One copy of the base weights is loaded; the pass count is switched per
forward (`rsi.train.loop_utils.loop_passes`). The student forward runs with the
trainable adapter at r_s passes; the teacher forward runs under `no_grad` at r_t
passes. The KL uses the teacher's top-K tokens plus one tail bucket, exactly as
`rsi.train.opsd` (`top_k=None`: exact).

Is the adapter active in the teacher forward? Three choices (`teacher=`):

  "base"      (default) adapter DISABLED: the teacher is the released weights at
              r_t passes. A fixed target, the one whose accuracy was measured, and
              cacheable (teacher top-K is computed once per rollout per round).
  "snapshot"  LoOPSD-style: the teacher is a frozen copy of the student's adapter
              as it was at the START OF THE ROUND, run at r_t passes; rebuilt from
              the updated student every round. In round 1 of a fresh adapter this
              equals "base" (LoRA B = 0). Cached like "base".
  "live"      the current student weights at r_t passes, stop-gradient, recomputed
              at every step. Not cacheable.

"snapshot" and "live" let the target improve with the student, but nothing ties
the adapted r_t-pass model to the measured base teacher: the adapter is trained
only through the 1-pass forward, and in passes >= 2 it also changes the inputs
of the message gates. The held-out metrics therefore always include the KL to
the BASE teacher and how far the adapter moved the r_t-pass model
(`kl_teacher_adapter_to_base`); watch both before trusting a non-base teacher.

Rounds: each round uses a fixed rollout set and `steps` optimiser steps. Records
without an output are prompts; their rollouts are sampled in-process from the
current student before every round (Transformers `generate`: about 90 tokens/s
with 8 rows per batch, far below vLLM). For real runs export the adapter, sample
with vLLM at r_s passes and call this once per round with `init_adapter` (and
`teacher="snapshot"`, which then starts from that adapter).

Measured on one RTX PRO 6000 (r=16, batch 2, rollouts of ~290 tokens, 2,048
held-out rollout tokens, see /data/runs/loop_sd_smoke): the untrained 1-pass
student is 0.0690 nats from the base 3-pass teacher; 40 steps with
teacher="base" give 0.0547 (all 8 held-out rollouts improve). A step is 0.33 s
when the teacher is cached, about 1 s when its forward is computed, 0.67 s with
teacher="live"; peak VRAM during the steps 52 GB with given rollouts and 60 GB in
the runs that had sampled in-process first (the cause was not isolated). In a
2 x 20 step "snapshot" run the second round moved the student AWAY from the base
teacher (0.0558 -> 0.0671) while the adapted 3-pass model drifted 0.046 nats
from the base one: too short to judge the method, enough to keep "base" the
default.

Only attention-only adapters are servable (see `rsi.train._runtime`).

    python scripts/train_loop_sd.py train DATA.jsonl OUT_DIR --steps 200
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.train import _runtime as rt
from rsi.train import heads as hd
from rsi.train import loop_utils as lu
from rsi.train.data import (
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    EncodedRollout,
    Rollout,
    check_against_template,
    effort_value,
    encode_rollout,
    epoch_batches,
    fit_rollouts,
    make_encoder,
    pad_batch,
    render_prompt,
    write_jsonl,
)
from rsi.train.opsd import (
    DEFAULT_TOP_K,
    kl_from_teacher,
    rollout_batch_weight,
    teacher_topk,
)

TEACHER_KINDS = ("base", "snapshot", "live")


# ---------------------------------------------------------------- pure logic

@dataclass(frozen=True)
class LoopPrompt:
    """A task without an output: its rollout is sampled from the student."""
    messages: tuple[dict[str, Any], ...]
    reasoning_effort: str | float | None = None
    weight: float = 1.0
    id: str = ""

    def __post_init__(self):
        if not isinstance(self.messages, (list, tuple)) or not self.messages:
            raise ValueError("messages must be a non-empty list")
        if self.messages[-1].get("role") == "assistant":
            raise ValueError("messages must not end with an assistant message")
        object.__setattr__(self, "messages", tuple(dict(m) for m in self.messages))
        if not self.weight >= 0:
            raise ValueError("weight must be >= 0")
        effort_value(self.reasoning_effort)

    def prompt_text(self) -> str:
        return render_prompt(self.messages, self.reasoning_effort)


_OUTPUT_FIELDS = ("output_token_ids", "answer", "reasoning")


def parse_record(d: dict[str, Any], *, allow_privileged: bool = False) -> Rollout | LoopPrompt:
    """One JSONL record -> a `Rollout` (it has an output) or a `LoopPrompt`.

    `teacher_messages` defaults to `messages`. A record whose teacher sees other
    messages (privileged context) is OPSD combined with loop distillation, not the
    strict self-distillation of Track B, and is rejected unless `allow_privileged`.
    """
    if not isinstance(d, dict):
        raise TypeError("record must be an object")
    if any(d.get(k) for k in _OUTPUT_FIELDS):
        d = dict(d)
        d.setdefault("teacher_messages", d.get("messages"))
        r = Rollout.from_dict(d)
        if not allow_privileged and (
                r.teacher_messages != r.messages
                or r.teacher_reasoning_effort not in (None, r.reasoning_effort)):
            raise ValueError("teacher prompt differs from the student prompt (privileged context); "
                             "pass allow_privileged=True to combine OPSD with loop distillation")
        return r
    unknown = set(d) - {"id", "messages", "reasoning_effort", "weight", "teacher_messages",
                        "complete", "teacher_reasoning_effort", *_OUTPUT_FIELDS}
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    if d.get("teacher_messages") not in (None, d.get("messages")):
        raise ValueError("a prompt record cannot carry different teacher_messages")
    return LoopPrompt(messages=d.get("messages"), reasoning_effort=d.get("reasoning_effort"),
                      weight=d.get("weight", 1.0), id=str(d.get("id", "")))


def load_loop_data(path: str | Path, *, allow_privileged: bool = False) -> list[Rollout | LoopPrompt]:
    out: list[Rollout | LoopPrompt] = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(parse_record(json.loads(line), allow_privileged=allow_privileged))
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return out


def split_holdout(ids: Sequence[str], n_heldout: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """(train indices, held-out indices). The held-out ones are the `n_heldout`
    records with the smallest sha256(seed, id): stable when records are added or
    reordered. Ids must be unique and non-empty, otherwise the split is ambiguous."""
    if n_heldout < 0 or n_heldout >= max(1, len(ids)):
        raise ValueError(f"n_heldout must be in [0, {len(ids)}), got {n_heldout}")
    if n_heldout and (len(set(ids)) != len(ids) or not all(ids)):
        raise ValueError("splitting off a held-out set needs unique, non-empty ids")
    order = sorted(range(len(ids)),
                   key=lambda i: (hashlib.sha256(f"{seed}\0{ids[i]}".encode()).hexdigest(), i))
    held = sorted(order[:n_heldout])
    held_set = set(held)
    return [i for i in range(len(ids)) if i not in held_set], held


def cut_at_eos(tokens: Sequence[int], eos: int = EOS_TOKEN_ID) -> tuple[list[int], bool]:
    """Sampled tokens up to and including the first EOS (what follows is padding).
    Returns (tokens, complete)."""
    toks = list(tokens)
    if eos in toks:
        return toks[: toks.index(eos) + 1], True
    return toks, False


def check_setup(student_passes: int, teacher_passes: int, teacher: str, rounds: int, steps: int,
                top_k: int | None = DEFAULT_TOP_K) -> None:
    lu.check_passes(student_passes)
    lu.check_passes(teacher_passes)
    if teacher not in TEACHER_KINDS:
        raise ValueError(f"teacher must be one of {TEACHER_KINDS}, got {teacher!r}")
    if student_passes == teacher_passes and teacher != "snapshot":
        # base: the target would be the untrained student itself; live: the loss is 0
        raise ValueError("student and teacher use the same pass count: nothing to distil "
                         f"with teacher={teacher!r}")
    if rounds < 1 or steps < 0:
        raise ValueError("need rounds >= 1 and steps >= 0")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1 or None")


def is_varloop_config(config: dict[str, Any]) -> bool:
    """True when a checkpoint's raw config.json declares a variable-loop model."""
    loop = (config.get("text_config") or {}).get("loop_config") or {}
    return bool(loop.get("is_varloop"))


def check_checkpoint(config: dict[str, Any], student_passes: int, teacher_passes: int) -> None:
    """A fixed-loop checkpoint (Inkling 2 Mini) was trained with one pass count only.
    Transformers would run it with any count, silently out of distribution, and vLLM
    refuses to serve it at another count: reject that here."""
    loop = (config.get("text_config") or {}).get("loop_config")
    if not loop:
        raise ValueError("checkpoint has no text_config.loop_config: not a looped model")
    if is_varloop_config(config):
        return
    n = loop.get("num_passes")
    if student_passes != n or teacher_passes != n:
        raise ValueError(f"checkpoint is a fixed-loop model trained with {n} passes "
                         f"(is_varloop=false); passes {student_passes}/{teacher_passes} are untrained")


# ---------------------------------------------------------------- torch

def _positions(batch: Sequence[EncodedRollout], which: str, dev: Any):
    import torch

    rows = [i for i, r in enumerate(batch) for _ in range(r.n_output)]
    cols = [p for r in batch for p in getattr(r, which)]
    return torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)


def _logits_at(model: Any, seqs: Sequence[Sequence[int]], rows: Any, cols: Any, passes: int):
    import torch

    dev = model.device
    ids = torch.tensor(pad_batch(seqs, PAD_TOKEN_ID), device=dev)
    mask = torch.tensor(pad_batch([[1] * len(s) for s in seqs], 0), device=dev)
    with lu.loop_passes(model, passes):
        return model(input_ids=ids, attention_mask=mask).logits[rows, cols]


def _apply_at(model: Any, seqs: Sequence[Sequence[int]], rows: Any, cols: Any, passes: int,
              fn: Callable[..., Any], extra: Sequence[Any] = (), *, head: str = "full",
              head_chunk: int | None = None):
    """`fn(logits at (rows, cols) at `passes` passes, *extra)`; the reference head is
    `fn(_logits_at(...), *extra)`, the others go through `rsi.train.heads.apply_at` (the head of a
    chunk is recomputed outside the pass-count context: it does not depend on the pass count)."""
    import torch

    if hd.is_reference(head, head_chunk):
        return fn(_logits_at(model, seqs, rows, cols, passes), *extra)
    dev = model.device
    ids = torch.tensor(pad_batch(seqs, PAD_TOKEN_ID), device=dev)
    mask = torch.tensor(pad_batch([[1] * len(s) for s in seqs], 0), device=dev)
    with lu.loop_passes(model, passes):
        return hd.apply_at(model, ids, mask, rows, cols, fn, extra=extra, head=head, head_chunk=head_chunk)


@contextmanager
def teacher_weights(model: Any, kind: str) -> Iterator[None]:
    """Weights of the teacher forward: adapter disabled ("base"), the frozen teacher
    adapter ("snapshot"), or the student's current adapter ("live")."""
    if kind == "live":
        yield
    elif kind in ("base", "snapshot"):
        with rt.teacher_mode(model, frozen_adapter=kind == "snapshot"):
            yield
    else:
        raise ValueError(f"unknown teacher kind: {kind}")


def attach_snapshot_teacher(model: Any) -> None:
    """Add the frozen teacher adapter (same shape as the student's), zero-initialised
    B, i.e. equal to the base model until `sync_snapshot_teacher` is called."""
    if rt.TEACHER_ADAPTER in model.peft_config:
        return
    model.add_adapter(rt.TEACHER_ADAPTER, model.peft_config[rt.STUDENT_ADAPTER])
    model.set_adapter(rt.STUDENT_ADAPTER)
    rt._set_trainable(model)
    sync_snapshot_teacher(model)


def sync_snapshot_teacher(model: Any) -> int:
    """Copy the student's current LoRA weights into the frozen teacher adapter.
    Returns the number of tensors copied."""
    import torch

    n = 0
    with torch.no_grad():
        for m in model.modules():
            for name in ("lora_A", "lora_B"):
                d = getattr(m, name, None)
                if d is not None and rt.STUDENT_ADAPTER in d and rt.TEACHER_ADAPTER in d:
                    d[rt.TEACHER_ADAPTER].weight.copy_(d[rt.STUDENT_ADAPTER].weight)
                    n += 1
    if n == 0:
        raise RuntimeError("no LoRA tensors found to copy into the teacher adapter")
    return n


def teacher_targets(model: Any, batch: Sequence[EncodedRollout], *, teacher_passes: int,
                    teacher: str = "base", top_k: int | None = DEFAULT_TOP_K,
                    cache: dict[int, tuple] | None = None, head: str = "full", head_chunk: int | None = None):
    """Teacher forward (no grad) at `teacher_passes`: the `teacher_topk` triple for all
    rollout positions of the batch. With `cache` (keyed by `id(rollout)`, valid while
    the teacher weights are fixed) each rollout is scored once, alone, and kept on CPU
    (about 2 kB per rollout token at K=256). The cache is not used for the exact KL
    (`top_k=None`: a full-vocabulary row per token) or for a live teacher."""
    import torch

    dev = model.device

    def score(rs):
        rows, cols = _positions(rs, "teacher_pos", dev)
        with torch.no_grad(), teacher_weights(model, teacher):
            return _apply_at(model, [r.teacher_ids for r in rs], rows, cols, teacher_passes,
                             lambda z: teacher_topk(z, top_k), head=head, head_chunk=head_chunk)

    if cache is None or top_k is None or teacher == "live":
        return score(list(batch))
    parts = []
    for r in batch:
        if id(r) not in cache:
            idx, top, tail = score([r])
            # keeping `r` itself pins its id for the lifetime of the cache
            cache[id(r)] = (idx.to("cpu", torch.int32), top.cpu(), tail.cpu(), r)
        parts.append(cache[id(r)])
    return (torch.cat([p[0] for p in parts]).to(dev, torch.long),
            torch.cat([p[1] for p in parts]).to(dev), torch.cat([p[2] for p in parts]).to(dev))


def loop_sd_batch_loss(model: Any, batch: Sequence[EncodedRollout], *, student_passes: int = 1,
                       teacher_passes: int = 3, teacher: str = "base",
                       top_k: int | None = DEFAULT_TOP_K, cache: dict[int, tuple] | None = None,
                       denominator: float | None = None, head: str = "full", head_chunk: int | None = None):
    """Weighted KL(student at `student_passes` ‖ teacher at `teacher_passes`) over the rollout
    tokens of one batch, Σ_i w_i Σ_t KL_it divided by `denominator`; None: by this batch's own
    Σ_i w_i T_i (its weighted token mean). Training passes 1 and lets `run_loop` divide by the
    whole optimiser step's Σ w_i T_i (`rsi.train.opsd.rollout_batch_weight`). `head` /
    `head_chunk`: where the LM head runs (`rsi.train.heads`).
    Returns (loss, input tokens, extras)."""
    import torch

    idx, t_top, t_tail = teacher_targets(model, batch, teacher_passes=teacher_passes, teacher=teacher,
                                         top_k=top_k, cache=cache, head=head, head_chunk=head_chunk)
    rows, cols = _positions(batch, "student_pos", model.device)
    kl = _apply_at(model, [r.student_ids for r in batch], rows, cols, student_passes, kl_from_teacher,
                   (idx, t_top, t_tail), head=head, head_chunk=head_chunk)
    w = torch.tensor([r.weight for r in batch], device=kl.device, dtype=torch.float32)[rows]
    loss = (kl * w).sum() / (w.sum().clamp_min(1e-8) if denominator is None else denominator)
    return loss, sum(len(r.student_ids) for r in batch), {}


def evaluate_loop_kl(model: Any, rollouts: Sequence[EncodedRollout], *, student_passes: int = 1,
                     teacher_passes: int = 3, teacher: str = "base", student: str = "adapter",
                     top_k: int | None = DEFAULT_TOP_K, head: str = "full",
                     head_chunk: int | None = None) -> dict[str, Any]:
    """Token-mean KL(student ‖ teacher) and top-1 agreement over a rollout set, no
    gradients, unweighted. `student="adapter"` uses the current adapter,
    `student="base"` disables it (the untrained student at `student_passes`).
    `per_rollout` holds each rollout's own token-mean KL, in input order."""
    import torch

    def kl_and_best(z, i, t, tl):
        return kl_from_teacher(z, i, t, tl), z.argmax(-1)

    was_training = model.training
    model.eval()
    kl_sum, agree, n = 0.0, 0, 0
    per: list[float] = []
    try:
        with torch.no_grad():
            for r in rollouts:
                idx, t_top, t_tail = teacher_targets(model, [r], teacher_passes=teacher_passes,
                                                     teacher=teacher, top_k=top_k, head=head, head_chunk=head_chunk)
                rows, cols = _positions([r], "student_pos", model.device)
                with teacher_weights(model, "base" if student == "base" else "live"):
                    kl_v, s_best = _apply_at(model, [r.student_ids], rows, cols, student_passes, kl_and_best,
                                             (idx, t_top, t_tail), head=head, head_chunk=head_chunk)
                kl_r = float(kl_v.sum())
                kl_sum += kl_r
                per.append(kl_r / max(1, r.n_output))
                t_best = t_top.argmax(-1) if idx is None else idx[:, 0]
                agree += int((s_best == t_best).sum())
                n += r.n_output
    finally:
        model.train(was_training)
    return {"kl": kl_sum / max(1, n), "top1_agreement": agree / max(1, n), "tokens": n,
            "per_rollout": per}


def generation_batches(prompt_lengths: Sequence[int], samples_per_prompt: int,
                       batch_rows: int) -> list[list[int]]:
    """Batches of prompt indices for unpadded batched sampling: every batch holds
    prompts of ONE token length, and at most `batch_rows` rows once each prompt is
    repeated `samples_per_prompt` times (always at least one prompt). Prompts keep
    their order inside a length group; groups are ordered by first appearance."""
    if samples_per_prompt < 1 or batch_rows < 1:
        raise ValueError("samples_per_prompt and batch_rows must be >= 1")
    per_batch = max(1, batch_rows // samples_per_prompt)
    groups: dict[int, list[int]] = {}
    for i, n in enumerate(prompt_lengths):
        groups.setdefault(n, []).append(i)
    return [g[s:s + per_batch] for g in groups.values() for s in range(0, len(g), per_batch)]


def generate_rollouts(model: Any, tok: Any, prompts: Sequence[LoopPrompt], *, passes: int = 1,
                      max_new_tokens: int = 512, temperature: float = 1.0, seed: int = 0,
                      samples_per_prompt: int = 1, batch_rows: int = 16, use_adapter: bool = True,
                      log: Callable[[str], None] = print) -> tuple[list[Rollout], dict[str, Any]]:
    """Sample rollouts from the model at `passes` passes with Transformers `generate`
    (full-vocabulary sampling at `temperature`, like the server's default).

    Transformers decodes this model at only a few tokens/s per step whatever the
    batch size, so rows are batched; to avoid padding (untested with this model's
    sliding windows and convolution states) a batch only holds prompts of the same
    token length (`generation_batches`). A rollout that hits `max_new_tokens` is
    kept with `complete=False`. Returns (rollouts in prompt order, statistics)."""
    import torch

    encode = make_encoder(tok)
    enc = [encode(p.prompt_text()) for p in prompts]
    was_training = model.training
    model.eval()
    got: dict[tuple[int, int], Rollout] = {}
    n_tok, t0 = 0, time.perf_counter()
    try:
        for b, idxs in enumerate(generation_batches([len(e) for e in enc], samples_per_prompt, batch_rows)):
            owners = [(i, j) for i in idxs for j in range(samples_per_prompt)]
            ids = torch.tensor([enc[i] for i, _ in owners], device=model.device)
            rt.seed_everything(seed * 1_000_003 + b)
            with torch.no_grad(), lu.loop_passes(model, passes), \
                    teacher_weights(model, "live" if use_adapter else "base"):
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   do_sample=temperature > 0,
                                   temperature=temperature if temperature > 0 else None,
                                   top_k=0, top_p=1.0, max_new_tokens=max_new_tokens,
                                   eos_token_id=EOS_TOKEN_ID, pad_token_id=PAD_TOKEN_ID)
            for (i, j), row in zip(owners, g[:, ids.shape[1]:].tolist()):
                toks, complete = cut_at_eos(row)
                if len(toks) < 2:
                    continue
                n_tok += len(toks)
                p = prompts[i]
                got[(i, j)] = Rollout(
                    id=p.id if samples_per_prompt == 1 else f"{p.id}#{j}", messages=p.messages,
                    teacher_messages=p.messages, output_token_ids=tuple(toks), complete=complete,
                    reasoning_effort=p.reasoning_effort, weight=p.weight)
    finally:
        model.train(was_training)
    out = [got[k] for k in sorted(got)]
    dt = time.perf_counter() - t0
    info = {"n_rollouts": len(out), "tokens": n_tok, "seconds": round(dt, 1),
            "tok_per_s": round(n_tok / dt, 1) if dt > 0 else None,
            "n_complete": sum(r.complete for r in out), "passes": passes,
            "adapter": bool(use_adapter)}
    log(f"generated {len(out)} rollouts, {n_tok} tokens at {passes} pass(es) in {dt:.0f}s")
    return out, info


def _read_checkpoint_config(base: str) -> dict[str, Any]:
    p = Path(base) / "config.json"
    if p.is_file():
        return json.loads(p.read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(base, "config.json")).read_text())


def _next_token_top(model: Any, tok: Any, context_ids: Sequence[int], passes: int, use_adapter: bool,
                    k: int = 5) -> list[list]:
    import torch

    tk = getattr(tok, "tokenizer", tok)
    ids = torch.tensor([list(context_ids)], device=model.device)
    with torch.no_grad(), teacher_weights(model, "live" if use_adapter else "base"), \
            lu.loop_passes(model, passes):
        lp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1)
    top = lp.topk(k)
    return [[tk.decode([int(i)]), int(i), round(float(v), 4)] for v, i in zip(top.values, top.indices)]


def _token_logprobs(model: Any, ids: Sequence[int], n_prompt: int, passes: int,
                    use_adapter: bool) -> list[float]:
    """log p(ids[t] | ids[<t]) for every rollout position t >= n_prompt."""
    import torch

    t = torch.tensor([list(ids)], device=model.device)
    with torch.no_grad(), teacher_weights(model, "live" if use_adapter else "base"), \
            lu.loop_passes(model, passes):
        lp = torch.log_softmax(model(input_ids=t).logits[0, n_prompt - 1:-1].float(), -1)
    return [round(float(v), 4) for v in lp.gather(-1, t[0, n_prompt:, None])[:, 0]]


def serve_reference(model: Any, tok: Any, rollouts: Sequence[Rollout], *, student_passes: int,
                    teacher_passes: int, prefix_tokens: int = 12, limit: int = 8) -> dict[str, Any]:
    """Reference values to compare a vLLM server with this process
    (`scripts/probe_varloop.py serve-check`), for the untrained student
    (`base_p{student}`), the trained student (`adapter_p{student}`) and the base
    teacher (`base_p{teacher}`), per rollout:

      `token_logprobs`  log-prob of every rollout token given its prefix (`ids`,
                        `n_prompt`); the server returns the same through `prompt_logprobs`
      `*_top`           top next-token log-probs after the prompt plus the first
                        `prefix_tokens` rollout tokens (`prompt`). The first token of a
                        turn is always `<|message_model|>`, hence the prefix. Omitted
                        when the prefix does not survive decode -> encode.
    """
    tk = getattr(tok, "tokenizer", tok)
    encode = make_encoder(tok)
    was_training = model.training
    model.eval()
    settings = ((f"base_p{student_passes}", student_passes, False),
                (f"adapter_p{student_passes}", student_passes, True),
                (f"base_p{teacher_passes}", teacher_passes, False))
    rows = []
    try:
        for r in list(rollouts)[:limit]:
            prompt_ids = encode(r.prompt_text())
            out = list(r.output_token_ids) if r.output_token_ids else encode(r.output_text())
            ids = prompt_ids + out
            row = {"id": r.id, "messages": [dict(m) for m in r.messages],
                   "reasoning_effort": r.reasoning_effort, "ids": ids, "n_prompt": len(prompt_ids),
                   "token_logprobs": {name: _token_logprobs(model, ids, len(prompt_ids), p, ad)
                                      for name, p, ad in settings}}
            ctx = prompt_ids + out[:prefix_tokens]
            text = r.prompt_text() + tk.decode(out[:prefix_tokens])
            if encode(text) == ctx:
                row.update(prompt=text, n_prompt_tokens=len(ctx))
                row.update({f"{name}_top": _next_token_top(model, tok, ctx, p, ad)
                            for name, p, ad in settings})
            rows.append(row)
    finally:
        model.train(was_training)
    return {"student_passes": student_passes, "teacher_passes": teacher_passes,
            "prefix_tokens": prefix_tokens, "rows": rows}


def train_loop_sd(data_path: str | Path, out_dir: str | Path, *, base: str = lu.VARLOOP_BASE,
                  student_passes: int = 1, teacher_passes: int = 3, teacher: str = "base",
                  rounds: int = 1, steps: int = 200, heldout_path: str | Path | None = None,
                  n_heldout: int = 0, rank: int = 16, alpha: int | None = None, lr: float = 1e-4,
                  batch_size: int = 1, grad_accum: int = 1, max_batch_tokens: int | None = None,
                  max_seq_len: int = 4096, max_output_tokens: int | None = None,
                  top_k: int | None = DEFAULT_TOP_K, warmup_steps: int = 5, schedule: str = "cosine",
                  weight_decay: float = 0.0, max_grad_norm: float | None = 1.0, seed: int = 0,
                  init_adapter: str | Path | None = None, teacher_adapter: str | Path | None = None,
                  gen_max_new_tokens: int = 512, gen_temperature: float = 1.0,
                  samples_per_prompt: int = 1, gen_batch_rows: int = 16, regenerate: bool = False,
                  cache_teacher: bool = True,
                  allow_privileged: bool = False, gc_keep_layers: str | int | None = 0,
                  n_reference: int = 8, lora_modules: Sequence[str] | None = None,
                  lora_layers: Sequence[int] | None = None, gradient_checkpointing: str | bool = "unsloth",
                  head: str = "full", head_chunk: int | None = None,
                  log: Callable[[str], None] = print) -> dict[str, Any]:
    """Loop self-distillation of an attention-only LoRA adapter; writes
    `out_dir/adapter`, `out_dir/metrics.json`, `out_dir/serve_reference.json`, the
    rollouts it trained and evaluated on (`rollouts_round_K.jsonl`,
    `heldout_rollouts.jsonl`, reusable as `data_path` / `heldout_path`) and, for rounds
    before the last, `out_dir/round_K/adapter`.

    `data_path` / `heldout_path`: JSONL of rollouts (records with `output_token_ids`
    or `answer`/`reasoning`; `teacher_messages` optional) and/or prompts (no output:
    sampled in-process from the student at `student_passes` before each round).
    Without `heldout_path`, `n_heldout` records are split off `data_path` by id hash.
    Held-out prompts are sampled ONCE from the untrained student and then kept fixed,
    so the held-out KL is comparable across rounds.

    `rounds` × `steps` optimiser steps. Rounds after the first need on-policy data:
    prompt records are re-sampled from the updated student; given rollouts are reused
    unless `regenerate` (then their prompts are re-sampled too, from round 2 on).

    `teacher`: "base" | "snapshot" | "live" (see the module docstring).
    `teacher_adapter`: with "snapshot", the frozen adapter of round 1 (default: the
    student's start, i.e. `init_adapter` or the base model). `steps=0` only evaluates.
    `gc_keep_layers` as in `train_sft` (0 = lowest VRAM). The rounds share one loaded base (no
    reload per round; `load_s` is that one load). `lora_modules`, `lora_layers`,
    `gradient_checkpointing`: as in `rsi.train._runtime.load_model`; `head` / `head_chunk`: where
    the LM head runs (`rsi.train.heads`). Returns the metrics dict.
    """
    t_wall = time.perf_counter()
    config = {k: v for k, v in locals().items() if k not in ("log", "t_wall")}
    check_setup(student_passes, teacher_passes, teacher, rounds, steps, top_k)
    hd.check_head(head, head_chunk)
    if teacher_adapter is not None and teacher != "snapshot":
        raise ValueError("teacher_adapter needs teacher='snapshot'")
    if steps == 0 and rounds != 1:
        raise ValueError("steps=0 (evaluation only) needs rounds=1")
    check_checkpoint(_read_checkpoint_config(base), student_passes, teacher_passes)

    data = load_loop_data(data_path, allow_privileged=allow_privileged)
    if heldout_path is not None:
        train_items, held_items = data, load_loop_data(heldout_path, allow_privileged=allow_privileged)
    else:
        tr, he = split_holdout([d.id for d in data], n_heldout, seed)
        train_items, held_items = [data[i] for i in tr], [data[i] for i in he]
    if not train_items:
        raise ValueError("no training records")

    model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, alpha=alpha,
                                     attention_only=True, seed=seed, init_adapter=init_adapter,
                                     gc_keep_layers=gc_keep_layers,
                                     **rt.lora_options(lora_modules, lora_layers, gradient_checkpointing))
    info["loop"] = lu.loop_info(model)
    default_passes = lu.get_passes(model)
    head_kw = {} if hd.is_reference(head, head_chunk) else {"head": head, "head_chunk": head_chunk}
    if teacher == "snapshot":
        attach_snapshot_teacher(model)
        if teacher_adapter is not None:
            rt.load_adapter_weights(model, teacher_adapter, rt.TEACHER_ADAPTER)
            rt._set_trainable(model)
    check = check_against_template(tok, [d for d in data if isinstance(d, Rollout)][:8])
    if not check.ok:
        raise RuntimeError(f"rollout prompts differ from the chat template: {check.mismatches[:3]}")
    encode = make_encoder(tok)

    def encode_all(rollouts: Sequence[Rollout]) -> tuple[list[EncodedRollout], int]:
        """Rollouts cut to `max_seq_len` (`fit_rollouts`); the count of those dropped (prompt too long)."""
        kept, _, n_dropped = fit_rollouts([encode_rollout(r, encode, max_output_tokens=max_output_tokens)
                                           for r in rollouts], max_seq_len)
        return kept, n_dropped

    def sample(prompts: Sequence[LoopPrompt], seed_: int, use_adapter: bool = True):
        return generate_rollouts(model, tok, prompts, passes=student_passes,
                                 max_new_tokens=gen_max_new_tokens, temperature=gen_temperature,
                                 seed=seed_, samples_per_prompt=samples_per_prompt,
                                 batch_rows=gen_batch_rows, use_adapter=use_adapter, log=log)

    def as_prompt(it: Rollout | LoopPrompt) -> LoopPrompt:
        return it if isinstance(it, LoopPrompt) else LoopPrompt(
            messages=it.messages, reasoning_effort=it.reasoning_effort, weight=it.weight, id=it.id)

    # held-out rollouts: fixed, sampled from the untrained student where not given
    held_rollouts = [h for h in held_items if isinstance(h, Rollout)]
    held_gen = None
    held_prompts = [h for h in held_items if isinstance(h, LoopPrompt)]
    if held_prompts:
        sampled, held_gen = sample(held_prompts, seed + 7919, use_adapter=False)
        held_rollouts += sampled
    held, held_dropped = encode_all(held_rollouts)
    out_dir = Path(out_dir)
    if held_rollouts:
        write_jsonl(out_dir / "heldout_rollouts.jsonl", held_rollouts)

    def heldout_eval() -> dict[str, Any] | None:
        if not held:
            return None
        kw = {"student_passes": student_passes, "teacher_passes": teacher_passes, "top_k": top_k, **head_kw}
        res = {"to_base_teacher": evaluate_loop_kl(model, held, teacher="base", **kw),
               # how far the adapter moved the teacher_passes model itself
               "kl_teacher_adapter_to_base": evaluate_loop_kl(
                   model, held, student_passes=teacher_passes, teacher_passes=teacher_passes,
                   teacher="base", top_k=top_k, **head_kw)["kl"]}
        if teacher != "base":
            res["to_training_teacher"] = evaluate_loop_kl(model, held, teacher=teacher, **kw)
        return res

    probe_r = held[0] if held else None

    def base_teacher_probe():
        import torch

        if probe_r is None:
            return None
        rows, cols = _positions([probe_r], "teacher_pos", model.device)
        with torch.no_grad(), teacher_weights(model, "base"):
            return _logits_at(model, [probe_r.teacher_ids], rows[:64], cols[:64], teacher_passes).float().cpu()

    probe_before = base_teacher_probe()
    untrained = None
    if held:
        untrained = evaluate_loop_kl(model, held, student="base", teacher="base",
                                     student_passes=student_passes, teacher_passes=teacher_passes,
                                     top_k=top_k, **head_kw)
    eval_before = heldout_eval()
    if eval_before:
        log(f"held-out before: KL to base {teacher_passes}-pass teacher "
            f"{eval_before['to_base_teacher']['kl']:.4f} over {eval_before['to_base_teacher']['tokens']} tokens")

    round_records: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    last_rollouts: list[Rollout] = []
    saved: dict[str, Any] = {}
    for rnd in range(1, rounds + 1):
        rec: dict[str, Any] = {"round": rnd}
        fresh = rnd > 1 and regenerate
        given = [] if fresh else [d for d in train_items if isinstance(d, Rollout)]
        prompts = [as_prompt(d) for d in train_items if fresh or isinstance(d, LoopPrompt)]
        rollouts = list(given)
        if prompts and steps:  # an evaluation-only call needs no training rollouts
            sampled, rec["generation"] = sample(prompts, seed + rnd)
            rollouts += sampled
        last_rollouts = rollouts
        if rollouts:
            write_jsonl(out_dir / f"rollouts_round_{rnd}.jsonl", rollouts)
        encoded, rec["n_dropped_too_long"] = encode_all(rollouts)
        if not encoded and steps:
            raise ValueError(f"round {rnd}: no rollouts left")
        if teacher == "snapshot" and (rnd > 1 or teacher_adapter is None):
            rec["teacher_tensors_synced"] = sync_snapshot_teacher(model)
        cache: dict[int, tuple] | None = {} if cache_teacher and teacher != "live" else None
        lengths = [len(r) for r in encoded] or [0]
        micro = [[encoded[i] for i in b] for b in epoch_batches(
            lengths, batch_size, seed=seed + rnd - 1, n_batches=steps * grad_accum,
            max_batch_tokens=max_batch_tokens)] if steps else []
        log(f"round {rnd}/{rounds}: {len(encoded)} rollouts ({len(given)} given, "
            f"{len(encoded) - len(given)} sampled), {sum(r.n_output for r in encoded)} rollout tokens, "
            f"longest input {max(lengths)}, teacher={teacher} at {teacher_passes} passes, "
            f"student at {student_passes}")
        rt.seed_everything(seed + rnd - 1)
        loop = rt.run_loop(
            model, micro,
            lambda b, cache=cache: loop_sd_batch_loss(
                model, b, student_passes=student_passes, teacher_passes=teacher_passes,
                teacher=teacher, top_k=top_k, cache=cache, denominator=1.0, **head_kw),
            lr=lr, grad_accum=grad_accum, warmup_steps=warmup_steps, schedule=schedule,
            weight_decay=weight_decay, max_grad_norm=max_grad_norm, norm_fn=rollout_batch_weight, log=log)
        for c in loop["curve"]:
            curve.append({"round": rnd, **c})
        rec.update({k: v for k, v in loop.items() if k != "curve"},
                   n_rollouts=len(encoded), rollout_tokens=sum(r.n_output for r in encoded),
                   label_tokens=sum(r.n_output for batch in micro for r in batch),
                   processed_tokens=sum(len(r.student_ids) + len(r.teacher_ids) for batch in micro for r in batch),
                   max_len_tokens=max(lengths),
                   loss_first=loop["curve"][0]["loss"] if loop["curve"] else None,
                   loss_last=loop["curve"][-1]["loss"] if loop["curve"] else None,
                   heldout=heldout_eval())
        saved = rt.save_adapter(model, out_dir if rnd == rounds else out_dir / f"round_{rnd}")
        rec["adapter_dir"] = saved["adapter_dir"]
        if rec["heldout"]:
            log(f"round {rnd}: held-out KL to base teacher {rec['heldout']['to_base_teacher']['kl']:.4f}")
        round_records.append(rec)

    probe_after = base_teacher_probe()
    drift = None if probe_before is None else float((probe_after - probe_before).abs().max())
    if lu.get_passes(model) != default_passes:
        raise RuntimeError("pass count was not restored")
    reference = serve_reference(model, tok, held_rollouts or last_rollouts,
                                student_passes=student_passes, teacher_passes=teacher_passes,
                                limit=n_reference)
    (out_dir / "serve_reference.json").write_text(json.dumps(reference, indent=1, ensure_ascii=False))
    eval_after = round_records[-1]["heldout"]
    improved = None
    if eval_before and eval_after:
        pairs = zip(eval_before["to_base_teacher"]["per_rollout"], eval_after["to_base_teacher"]["per_rollout"])
        improved = sum(after < before for before, after in pairs)
    metrics = {
        "kind": "loop_sd", "config": config, "seed": seed, **info, **saved,
        "student_passes": student_passes, "teacher_passes": teacher_passes, "teacher": teacher,
        "n_train_records": len(train_items), "n_heldout_rollouts": len(held),
        "n_heldout_dropped_too_long": held_dropped, "heldout_generation": held_gen,
        "heldout_tokens": sum(r.n_output for r in held), "template_check": check.n_checked,
        "heldout_untrained_student": untrained, "heldout_before": eval_before, "heldout_after": eval_after,
        "heldout_kl_before": eval_before["to_base_teacher"]["kl"] if eval_before else None,
        "heldout_kl_after": eval_after["to_base_teacher"]["kl"] if eval_after else None,
        "heldout_rollouts_improved": improved,
        "base_teacher_drift_max_abs_logit": drift,
        "steps": sum(r["steps"] for r in round_records),
        "tokens": sum(r["tokens"] for r in round_records),
        "label_tokens": sum(r["label_tokens"] for r in round_records),
        "processed_tokens": sum(r["processed_tokens"] for r in round_records),
        "step_s_median": round_records[-1].get("step_s_median"),
        "peak_vram_gb": max((r["peak_vram_gb"] or 0.0) for r in round_records) or None,
        "rounds": round_records, "wall_s": round(time.perf_counter() - t_wall, 1),
        "loss_curve": curve,
    }
    rt.write_metrics(out_dir, metrics)
    return metrics
