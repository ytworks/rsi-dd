"""GRPO with the DAPO modifications (docs/PLAN.md §4.7 item 5), round-based.

The rollouts of one round are sampled outside (vLLM, serving the adapter the round
starts from) and scored by the verifier; this module does the weight update of
that round. For a task q with rollouts o_1..o_G and rewards R_1..R_G:

    A_i     = (R_i − mean(R)) / (std(R) + eps)
    r_it(θ) = π_θ(o_it | q, o_i,<t) / π_old(o_it | q, o_i,<t)
    L(θ)    = − (1 / Σ_i T_i) Σ_i Σ_t min( r_it A_i, clip(r_it, 1 − ε_low, 1 + ε_high) A_i )

- π_old is the policy at the START of the round (base + `init_adapter`). Its token
  log-probabilities are computed once, without gradients, and cached. They are
  the model's own log-probabilities at temperature 1, the serving default; the
  rollouts must be sampled that way. The micro-batches of the round are fixed by the
  seed first (they depend on the lengths only), and π_old is computed for the rollouts
  they use, once each (`old_logps="used"`, the default): a rollout no micro-batch
  reaches is never in the loss, so leaving it out changes no update. `old_logps="all"`
  scores every rollout, as before, for the cost comparison.
- DAPO: decoupled clip range with a wider upper bound (ε_low 0.2, ε_high 0.28);
  no KL penalty; the loss is the mean over all model-turn tokens of the optimiser
  step (token-level loss, not a mean of per-rollout means); groups whose rewards
  are all equal are dropped (dynamic sampling: their advantages are zero — the
  caller over-samples tasks to make up for them).
- std is the sample standard deviation (n − 1) and eps = 1e-4, as in TRL's
  GRPOTrainer. The group statistics use every rollout of the group that is in the
  file, including rollouts that are later dropped as too long to train on.

The reward (PLAN: R = 1[verified] · (1 − λ_len · tokens / B_std)) is computed by
the caller and read from the file. JSONL, one rollout per line; all rollouts of
one task share `group`:

    {"id": "...", "group": "task-17", "messages": [...],     # what the model saw
     "answer": "...", "reasoning": "..." | null, "reward": 1.0,
     "reasoning_effort": "medium",
     "complete": true, "output_token_ids": [...] | null,     # optional, as in OPSD rollouts
     "tools": [...], "turns": [...]}                         # optional: a function-calling episode

A rollout with `turns` (as in `rsi.train.data.Rollout`) is one sequence: the prompt with the
offered tools, every model turn with the tool results after it, the final reply. Its output
tokens, the ones the ratio and the token mean are taken over, are those of the model turns and
of the final reply; tool results are context.

    python scripts/train_grpo.py ROLLOUTS.jsonl OUT_DIR --steps 25
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rsi.train import _runtime as rt
from rsi.train import heads as hd
from rsi.train.data import (
    PAD_TOKEN_ID,
    Encode,
    Rollout,
    check_against_template,
    drop_too_long,
    episode_tokens,
    epoch_batches,
    make_encoder,
    pad_batch,
    read_jsonl,
)

DEFAULT_CLIP_LOW = 0.2
DEFAULT_CLIP_HIGH = 0.28
ADV_EPS = 1e-4
OLD_LOGPS = ("used", "all")  # which rollouts π_old is computed for


class NoLearningSignal(ValueError):
    """Every group of the round has equal rewards (or nothing is left to train on)."""


# ---------------------------------------------------------------- pure reference

def _by_group(groups: Sequence[Hashable]) -> dict[Hashable, list[int]]:
    members: dict[Hashable, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    return members


def filter_groups(rewards: Sequence[float], groups: Sequence[Hashable], *,
                  min_spread: float = 0.0) -> tuple[list[int], int]:
    """DAPO dynamic sampling: keep the groups with max(R) − min(R) > `min_spread`
    (0.0: drop a group only when all its rewards are equal). Returns (indices of the
    rollouts of kept groups, in input order; number of groups dropped)."""
    if len(rewards) != len(groups):
        raise ValueError("rewards and groups differ in length")
    if min_spread < 0:
        raise ValueError("min_spread must be >= 0")
    keep: list[int] = []
    n_dropped = 0
    for idx in _by_group(groups).values():
        rs = [rewards[i] for i in idx]
        if max(rs) - min(rs) > min_spread:
            keep.extend(idx)
        else:
            n_dropped += 1
    return sorted(keep), n_dropped


def group_advantages(rewards: Sequence[float], groups: Sequence[Hashable], *,
                     eps: float = ADV_EPS) -> list[float]:
    """A_i = (R_i − mean_g) / (std_g + eps) with the sample standard deviation of the
    rollout's group. A group of one rollout, or of equal rewards, gets 0."""
    if len(rewards) != len(groups):
        raise ValueError("rewards and groups differ in length")
    if eps <= 0:
        raise ValueError("eps must be > 0")
    adv = [0.0] * len(rewards)
    for idx in _by_group(groups).values():
        rs = [float(rewards[i]) for i in idx]
        mean = math.fsum(rs) / len(rs)
        std = math.sqrt(math.fsum((r - mean) ** 2 for r in rs) / (len(rs) - 1)) if len(rs) > 1 else 0.0
        for i, r in zip(idx, rs):
            adv[i] = (r - mean) / (std + eps)
    return adv


def check_clip(clip_low: float, clip_high: float) -> None:
    if not (0.0 <= clip_low < 1.0 and clip_high >= 0.0):
        raise ValueError("need 0 <= clip_low < 1 and clip_high >= 0")


def clipped_surrogate_reference(logp_new: Sequence[float], logp_old: Sequence[float], advantage: float, *,
                                clip_low: float = DEFAULT_CLIP_LOW,
                                clip_high: float = DEFAULT_CLIP_HIGH) -> list[float]:
    """Pure-Python definition of the per-token objective of one rollout (to be
    maximised): min(r A, clip(r, 1 − clip_low, 1 + clip_high) A), r = exp(new − old)."""
    check_clip(clip_low, clip_high)
    if len(logp_new) != len(logp_old):
        raise ValueError("logp_new and logp_old differ in length")
    out = []
    for new, old in zip(logp_new, logp_old):
        ratio = math.exp(new - old)
        clipped = min(max(ratio, 1.0 - clip_low), 1.0 + clip_high)
        out.append(min(ratio * advantage, clipped * advantage))
    return out


def grpo_loss_reference(rollouts: Sequence[tuple[Sequence[float], Sequence[float], float]], *,
                        clip_low: float = DEFAULT_CLIP_LOW, clip_high: float = DEFAULT_CLIP_HIGH,
                        n_tokens: int | None = None) -> float:
    """Pure-Python definition of the loss of one optimiser step (used to test the
    torch implementation). `rollouts` holds (logp_new, logp_old, advantage) per
    rollout; the result is −Σ_i Σ_t objective_it / n_tokens, where `n_tokens`
    defaults to the number of tokens given."""
    total = math.fsum(v for new, old, adv in rollouts for v in clipped_surrogate_reference(
        new, old, adv, clip_low=clip_low, clip_high=clip_high))
    n = sum(len(new) for new, _, _ in rollouts) if n_tokens is None else n_tokens
    if n < 1:
        raise ValueError("no tokens")
    return -total / n


# ---------------------------------------------------------------- records

@dataclass(frozen=True)
class GRPORollout:
    group: str | int
    reward: float
    messages: tuple[dict[str, Any], ...]
    answer: str = ""
    reasoning: str | None = None
    complete: bool = True
    output_token_ids: tuple[int, ...] | None = None
    reasoning_effort: str | float | None = None
    id: str = ""
    tools: tuple[dict[str, Any], ...] | None = None  # the tools that were offered
    turns: tuple[dict[str, Any], ...] = ()  # a function-calling episode before the final reply

    def __post_init__(self):
        if isinstance(self.group, bool) or not isinstance(self.group, (str, int)) or self.group == "":
            raise ValueError("'group' must be a non-empty string or an integer")
        if isinstance(self.reward, bool) or not isinstance(self.reward, (int, float)) \
                or not math.isfinite(self.reward):
            raise ValueError("'reward' must be a finite number")
        object.__setattr__(self, "reward", float(self.reward))
        ro = self.rollout()  # validates messages, tools, turns, effort and that there is an output
        for name in ("messages", "output_token_ids", "tools", "turns"):
            object.__setattr__(self, name, getattr(ro, name))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GRPORollout:
        unknown = set(d) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        missing = {"group", "reward", "messages"} - set(d)
        if missing:
            raise ValueError(f"missing fields: {sorted(missing)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        """The record as it is written; `tools` and `turns` only when set."""
        d = asdict(self)
        d["messages"] = list(self.messages)
        if self.output_token_ids is not None:
            d["output_token_ids"] = list(self.output_token_ids)
        if self.tools is None:
            del d["tools"]
        else:
            d["tools"] = list(self.tools)
        if self.turns:
            d["turns"] = list(self.turns)
        else:
            del d["turns"]
        return d

    def rollout(self) -> Rollout:
        """The same rollout as a `rsi.train.data.Rollout` (prompt and output rendering)."""
        return Rollout(messages=self.messages, teacher_messages=self.messages, answer=self.answer,
                       reasoning=self.reasoning, complete=self.complete,
                       output_token_ids=self.output_token_ids,
                       reasoning_effort=self.reasoning_effort, id=self.id, tools=self.tools, turns=self.turns)


def load_grpo_rollouts(path: str | Path) -> list[GRPORollout]:
    return read_jsonl(path, GRPORollout)


@dataclass(frozen=True)
class EncodedGRPO:
    """Model input of one rollout: prompt + output tokens minus the last one. The
    logits at `positions` predict the output tokens. Of an episode the output tokens are
    those of its model turns and final reply (`output_positions`; tool results between
    them are input only)."""
    input_ids: tuple[int, ...]
    n_prompt: int  # tokens before the first output token
    output_ids: tuple[int, ...]
    advantage: float
    id: str = ""
    output_positions: tuple[int, ...] | None = None  # None: the output follows the prompt without a gap

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def n_output(self) -> int:
        return len(self.output_ids)

    @property
    def positions(self) -> Sequence[int]:
        if self.output_positions is not None:
            return self.output_positions
        return range(self.n_prompt - 1, self.n_prompt - 1 + self.n_output)


def encode_grpo(r: GRPORollout, encode: Encode, advantage: float) -> EncodedGRPO:
    ro = r.rollout()
    if ro.turns:
        ids, idx = episode_tokens(ro, encode)
        if not idx or idx[0] < 1:
            raise ValueError(f"rollout {r.id!r}: empty prompt or output")
        # the input ends before the last output token; position j - 1 predicts the token at j
        return EncodedGRPO(tuple(ids[:idx[-1]]), idx[0], tuple(ids[j] for j in idx), float(advantage), r.id,
                           tuple(j - 1 for j in idx))
    out = list(ro.output_token_ids) if ro.output_token_ids else encode(ro.output_text())
    prompt = encode(ro.prompt_text())
    if not prompt or not out:
        raise ValueError(f"rollout {r.id!r}: empty prompt or output")
    return EncodedGRPO(tuple(prompt + out[:-1]), len(prompt), tuple(out), float(advantage), r.id)


@dataclass(frozen=True)
class GRPOBatch:
    """One micro-batch: its rollouts and their cached log π_old."""
    items: tuple[EncodedGRPO, ...]
    old_logps: tuple[Any, ...]  # per item: (T_i,) log π_old of its output tokens

    @property
    def n_output(self) -> int:
        """Model-turn tokens of the batch: what its loss sum is a sum over."""
        return sum(e.n_output for e in self.items)


def micro_batches(micro: Sequence[Sequence[int]], encoded: Sequence[EncodedGRPO],
                  old_logps: Sequence[Any]) -> list[GRPOBatch]:
    """The micro-batches (lists of indices into `encoded`) with their rollouts' cached log π_old."""
    return [GRPOBatch(tuple(encoded[i] for i in b), tuple(old_logps[i] for i in b)) for b in micro]


# ---------------------------------------------------------------- torch

def clipped_surrogate(logp_new: Any, logp_old: Any, advantages: Any, *,
                      clip_low: float = DEFAULT_CLIP_LOW, clip_high: float = DEFAULT_CLIP_HIGH) -> Any:
    """Per-token objective (to be maximised), same shape as the inputs. Gradients
    flow through `logp_new` only where the ratio is not clipped."""
    import torch

    ratio = (logp_new - logp_old).exp()
    return torch.minimum(ratio * advantages, ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * advantages)


def _batch_tensors(model: Any, batch: Sequence[EncodedGRPO]):
    import torch

    dev = model.device
    ids = torch.tensor(pad_batch([e.input_ids for e in batch], PAD_TOKEN_ID), device=dev)
    mask = torch.tensor(pad_batch([[1] * len(e) for e in batch], 0), device=dev)
    rows = torch.tensor([i for i, e in enumerate(batch) for _ in range(e.n_output)], device=dev)
    cols = torch.tensor([p for e in batch for p in e.positions], device=dev)
    tgt = torch.tensor([t for e in batch for t in e.output_ids], device=dev)
    return ids, mask, rows, cols, tgt


def token_logps(model: Any, batch: Sequence[EncodedGRPO], *, head: str = "full",
                head_chunk: int | None = None) -> Any:
    """log π(o_t | prompt, o_<t) of every output token of the batch, float32, shape
    (Σ_i T_i,), rollouts concatenated in batch order. `head` / `head_chunk`: where the LM
    head runs (`rsi.train.heads`)."""
    import torch.nn.functional as F

    ids, mask, rows, cols, tgt = _batch_tensors(model, batch)
    if not hd.is_reference(head, head_chunk):
        return -hd.apply_at(model, ids, mask, rows, cols, hd.nll, extra=(tgt,), head=head, head_chunk=head_chunk)
    # keep only the output positions before the 200k-wide softmax
    logits = model(input_ids=ids, attention_mask=mask).logits[rows, cols]
    return -F.cross_entropy(logits.float(), tgt, reduction="none")


def grpo_batch_loss(model: Any, batch: Sequence[EncodedGRPO], old_logps: Sequence[Any], *,
                    clip_low: float = DEFAULT_CLIP_LOW, clip_high: float = DEFAULT_CLIP_HIGH,
                    n_tokens: int | None = None, head: str = "full", head_chunk: int | None = None):
    """−Σ_i Σ_t objective_it / n_tokens over the output tokens of one batch.
    `n_tokens` defaults to the tokens of this batch; training passes 1 (the sums) and lets
    `run_loop` divide by the output tokens of the whole optimiser step, so the step's loss is
    its token mean however it is split into micro-batches. Returns (loss, input tokens,
    extras); the extras are sums over this batch divided by `n_tokens`:
    clip_frac (tokens whose gradient the clip removes), approx_kl (mean of
    log π_old − log π_θ on the sampled tokens: the usual PPO estimate of the
    policy change, which can be negative) and ratio_mean. `head` / `head_chunk` as in
    `token_logps`."""
    import torch

    logp = token_logps(model, batch, **({} if hd.is_reference(head, head_chunk)
                                        else {"head": head, "head_chunk": head_chunk}))
    old = torch.cat([o.reshape(-1) for o in old_logps]).to(logp.device, torch.float32)
    if old.shape != logp.shape:
        raise ValueError(f"cached log-probs have {old.numel()} tokens, the batch has {logp.numel()}")
    adv = torch.tensor([e.advantage for e in batch], device=logp.device, dtype=torch.float32)
    adv = adv.repeat_interleave(torch.tensor([e.n_output for e in batch], device=logp.device))
    n = logp.numel() if n_tokens is None else n_tokens
    loss = -clipped_surrogate(logp, old, adv, clip_low=clip_low, clip_high=clip_high).sum() / n
    with torch.no_grad():
        log_ratio = logp - old
        ratio = log_ratio.exp()
        clipped = ((ratio < 1.0 - clip_low) & (adv < 0)) | ((ratio > 1.0 + clip_high) & (adv > 0))
        extras = {"clip_frac": float(clipped.sum()) / n, "approx_kl": float(-log_ratio.sum()) / n,
                  "ratio_mean": float(ratio.sum()) / n}
    return loss, sum(len(e) for e in batch), extras


def round_start_logps(model: Any, encoded: Sequence[EncodedGRPO], *, head: str = "full",
                      head_chunk: int | None = None) -> list[Any]:
    """log π_old of every output token under the model's current weights: one
    no-grad forward per rollout (the cached value then does not depend on batch
    partners or padding), kept on CPU as float32."""
    import torch

    kw = {} if hd.is_reference(head, head_chunk) else {"head": head, "head_chunk": head_chunk}
    out = []
    with torch.no_grad():
        for e in encoded:
            out.append(token_logps(model, [e], **kw).detach().float().cpu())
    return out


def used_rows(batches: Sequence[Sequence[int]]) -> list[int]:
    """The rollouts (indices) that at least one micro-batch uses, ascending, each once."""
    return sorted({i for b in batches for i in b})


def grpo_round(model: Any, encoded: Sequence[EncodedGRPO], *, steps: int, lr: float, seed: int,
               clip_low: float = DEFAULT_CLIP_LOW, clip_high: float = DEFAULT_CLIP_HIGH,
               batch_size: int = 1, grad_accum: int = 8, max_batch_tokens: int | None = None,
               warmup_steps: int = 0, schedule: str = "constant", weight_decay: float = 0.0,
               max_grad_norm: float | None = 1.0, old_logps: str = "used", head: str = "full",
               head_chunk: int | None = None,
               log: Callable[[str], None] = print) -> tuple[dict[str, Any], dict[str, Any]]:
    """The update of one round on an already loaded model: fix the micro-batches from the seed,
    cache log π_old of the rollouts they use (`old_logps="used"`; "all": of every rollout), then
    `steps` optimiser steps of `grad_accum` micro-batches each. Returns (`run_loop` result,
    {"old_logp_mean" (over the tokens scored), "old_logp_s", "old_logp_rows", "old_logp_tokens",
    "micro_batches", "rollouts_unused"})."""
    check_clip(clip_low, clip_high)
    if old_logps not in OLD_LOGPS:
        raise ValueError(f"old_logps must be one of {OLD_LOGPS}, got {old_logps!r}")
    hd.check_head(head, head_chunk)
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if not encoded:
        raise NoLearningSignal("no rollouts to train on")
    model.train()
    # the update batch sequence depends on the seed and the lengths only: fix it before any forward
    idx = epoch_batches([len(e) for e in encoded], batch_size, seed=seed, n_batches=steps * grad_accum,
                        max_batch_tokens=max_batch_tokens)
    rows = used_rows(idx) if old_logps == "used" else list(range(len(encoded)))
    t0 = time.perf_counter()
    scored = round_start_logps(model, [encoded[i] for i in rows], head=head, head_chunk=head_chunk)
    old: list[Any] = [None] * len(encoded)
    for i, o in zip(rows, scored):
        old[i] = o
    n_tokens = sum(encoded[i].n_output for i in rows)
    stats = {"old_logp_mean": sum(float(o.sum()) for o in scored) / n_tokens,
             "old_logp_s": round(time.perf_counter() - t0, 2), "old_logp_rows": len(rows),
             "old_logp_tokens": n_tokens, "rollouts_unused": len(encoded) - len(used_rows(idx))}
    micro = micro_batches(idx, encoded, old)
    stats["micro_batches"] = len(micro)
    stats["label_tokens"] = sum(batch.n_output for batch in micro)

    def loss_fn(mb: GRPOBatch):
        # sums over this micro-batch; run_loop divides them by the output tokens of the step
        return grpo_batch_loss(model, mb.items, mb.old_logps, clip_low=clip_low, clip_high=clip_high, n_tokens=1,
                               head=head, head_chunk=head_chunk)

    rt.seed_everything(seed)
    loop = rt.run_loop(model, micro, loss_fn, lr=lr, grad_accum=grad_accum, warmup_steps=warmup_steps,
                       schedule=schedule, weight_decay=weight_decay, max_grad_norm=max_grad_norm,
                       norm_fn=lambda mb: mb.n_output, log=log)
    return loop, stats


def train_grpo(rollouts_path: str | Path, out_dir: str | Path, *, base: str = rt.DEFAULT_BASE,
               init_adapter: str | Path | None = None, steps: int = 25, lr: float = 1e-5, seed: int = 0,
               rank: int = 16, alpha: int | None = None,
               clip_low: float = DEFAULT_CLIP_LOW, clip_high: float = DEFAULT_CLIP_HIGH,
               max_seq_len: int = 4096, max_batch_tokens: int | None = None,
               gc_keep_layers: str | int | None = 0, attention_only: bool = True,
               batch_size: int = 1, grad_accum: int = 8, adv_eps: float = ADV_EPS,
               min_reward_spread: float = 0.0, warmup_steps: int = 0, schedule: str = "constant",
               weight_decay: float = 0.0, max_grad_norm: float | None = 1.0, old_logps: str = "used",
               lora_modules: Sequence[str] | None = None, lora_layers: Sequence[int] | None = None,
               gradient_checkpointing: str | bool = "unsloth", head: str = "full",
               head_chunk: int | None = None, reuse_base: bool = False,
               log: Callable[[str], None] = print) -> dict[str, Any]:
    """One GRPO round: `steps` optimiser steps on a fixed set of scored rollouts, then
    save `out_dir/adapter` + `out_dir/metrics.json`. The caller samples the next
    round's rollouts with the saved adapter and passes it as `init_adapter`.
    `old_logps`: π_old for the rollouts the round's micro-batches use ("used") or for all
    ("all"); the updates are the same. `lora_modules`, `lora_layers`, `gradient_checkpointing`,
    `reuse_base`: as in `rsi.train._runtime.load_model`; `head` / `head_chunk`: where the LM
    head runs (`rsi.train.heads`, verified against the reference on the first rollout).

    The rollouts must have been sampled from base + `init_adapter` (base alone when
    None): that is π_old. One optimiser step is `grad_accum` micro-batches of up to
    `batch_size` rollouts (and `max_batch_tokens` padded tokens); its loss is the
    token mean over all of them. Rollouts longer than `max_seq_len` are dropped
    after the advantages are computed. `min_reward_spread` > 0 also drops groups
    whose rewards differ by no more than that. Raises `NoLearningSignal` when no
    group is left, `FloatingPointError` on a non-finite loss.
    `attention_only=False`: NOT SERVABLE YET. `gc_keep_layers` as in `train_sft`.
    The defaults of steps, lr, batch_size and grad_accum are untuned.
    Returns the metrics dict.
    """
    t_wall = time.perf_counter()
    config = {k: v for k, v in locals().items() if k not in ("log", "t_wall")}
    check_clip(clip_low, clip_high)
    hd.check_head(head, head_chunk)
    if old_logps not in OLD_LOGPS:
        raise ValueError(f"old_logps must be one of {OLD_LOGPS}, got {old_logps!r}")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    rollouts = load_grpo_rollouts(rollouts_path)
    rewards, groups = [r.reward for r in rollouts], [r.group for r in rollouts]
    keep, n_groups_dropped = filter_groups(rewards, groups, min_spread=min_reward_spread)
    n_groups = len(set(groups))
    if not keep:
        raise NoLearningSignal(f"all {n_groups} groups have equal rewards: nothing to learn from this round")
    adv = group_advantages(rewards, groups, eps=adv_eps)

    model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, alpha=alpha,
                                     attention_only=attention_only, seed=seed,
                                     init_adapter=init_adapter, gc_keep_layers=gc_keep_layers,
                                     **rt.lora_options(lora_modules, lora_layers, gradient_checkpointing,
                                                       reuse_base))
    check = check_against_template(tok, [rollouts[i].rollout() for i in keep])
    if not check.ok:
        raise RuntimeError(f"rollout prompts differ from the chat template: {check.mismatches[:3]}")
    encode = make_encoder(tok)
    encoded, n_dropped = drop_too_long([encode_grpo(rollouts[i], encode, adv[i]) for i in keep], max_seq_len)
    if not encoded:
        raise NoLearningSignal("no rollouts left: all are longer than max_seq_len")
    lengths = [len(e) for e in encoded]
    log(f"GRPO: {len(encoded)} rollouts of {n_groups - n_groups_dropped} groups "
        f"({n_groups_dropped} of {n_groups} groups dropped for equal rewards, {n_dropped} rollouts "
        f"dropped as too long), longest input {max(lengths)} tokens")
    if not hd.is_reference(head, head_chunk):
        ids, mask, rows, cols, _ = _batch_tensors(model, encoded[:1])
        stats_head = {"head_check": hd.verify_head(model, ids, mask, rows, cols, head=head, head_chunk=head_chunk)}
    else:
        stats_head = {}

    loop, stats = grpo_round(model, encoded, steps=steps, lr=lr, seed=seed, clip_low=clip_low,
                             clip_high=clip_high, batch_size=batch_size, grad_accum=grad_accum,
                             max_batch_tokens=max_batch_tokens, warmup_steps=warmup_steps,
                             schedule=schedule, weight_decay=weight_decay, max_grad_norm=max_grad_norm,
                             old_logps=old_logps, head=head, head_chunk=head_chunk, log=log)
    stats.update(stats_head)
    saved = rt.save_adapter(model, out_dir)
    first, last = loop["curve"][0], loop["curve"][-1]
    metrics = {
        "kind": "grpo", "config": config, "seed": seed, **info, **saved,
        "n_rollouts": len(encoded), "n_rollouts_read": len(rollouts),
        "n_groups": n_groups, "n_groups_dropped_equal_reward": n_groups_dropped,
        "n_rollouts_dropped_equal_reward": len(rollouts) - len(keep),
        "n_dropped_too_long": n_dropped,
        "max_len_tokens": max(lengths), "rollout_tokens": sum(e.n_output for e in encoded),
        "template_check": check.n_checked,
        "reward_mean": math.fsum(rewards) / len(rewards),
        "reward_mean_trained": math.fsum(rewards[i] for i in keep) / len(keep),
        **stats,
        **{k: v for k, v in loop.items() if k != "curve"},
        "loss_first": first["loss"], "loss_last": last["loss"],
        "approx_kl_first": first["approx_kl"], "approx_kl_last": last["approx_kl"],
        "clip_frac_first": first["clip_frac"], "clip_frac_last": last["clip_frac"],
        "wall_s": round(time.perf_counter() - t_wall, 1),
        "loss_curve": loop["curve"],
    }
    rt.write_metrics(out_dir, metrics)
    return metrics
