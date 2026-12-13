"""TRAIN: an attention-only LoRA adapter from the selected experiences (docs/PLAN.md §4.6, §4.7).

Generation g+1 continues from generation g's adapter, so every checkpoint is one adapter on
the unchanged base. What is trained is chosen by the strategy:

    train.learning_rate            peak learning rate (the state machine halves it for the one retry)
    train.params.loss              sft (default) | opsd | sft_then_opsd | srt | srt_then_opsd | grpo
        sft            NLL on the verified solutions (`rsi.train.sft.train_sft`)
        srt            SD-Zero phase 1: generation + revision examples built from the student's
                       failed answers, the verifier's feedback and the verified solution
                       (`rsi.train.srt.build_srt_examples`), trained with `train_sft`. A
                       tool-use experience keeps its tools and its episode in both examples;
                       a failed episode is shown as the teacher ladder's revision request shows
                       it, by its final reply
        opsd           on-policy rounds of `rsi.train.opsd.train_opsd`; the teacher is the
                       adapter the generation started from, shown the verified solution
                       (or, with `teacher_sync_steps`, a copy of the student refreshed at that interval)
        sft_then_opsd  sft, then the opsd rounds from its result
        srt_then_opsd  SD-Zero in two phases: srt, then the opsd rounds from its result (the teacher
                       of the rounds is still the adapter the generation started from). A strategy
                       file may name it; the meta-controller does not search it.
        grpo           on-policy rounds of `rsi.train.grpo.train_grpo`; the samples of a task are
                       a group, R = 1[verified] * (1 - lambda_len * tokens / B_std)
    train.params.rank | lora_rank  LoRA rank of a new adapter (an adapter that is continued keeps its rank)
    train.params.<train_sft args>  `PASS_THROUGH`, for the sft / srt phase
    train.params.lora_modules, lora_layers, gradient_checkpointing, head, head_chunk, reuse_base
                                   `TRAINER_OPTIONS`, for the sft / srt phase and every round (rsi.train:
                                   attention projections and layers adapted, checkpointing, LM head only at
                                   the positions a loss reads, base kept loaded between calls); checked
                                   before training (`trainer_options`)
    train.params.rounds (3), steps_per_round (200), top_k (256)     the on-policy rounds
    train.params.teacher_sync_steps (none)  OPSD rounds only: every this many optimiser updates the
                                   teacher becomes the student as it is then (SD-Zero's teacher sync;
                                   PLAN §8 E4). The teacher of the first round is the adapter the
                                   rounds start from (after an sft / srt phase: that phase's result).
                                   A multiple of steps_per_round, so a sync falls between two rounds.
                                   Unset: the teacher stays the adapter the generation started from
    train.params.rollouts_per_task (opsd 1, grpo 4), lambda_len (0.1), privileged_reasoning (false),
                 teacher_cache (false)
    train.params.opsd / grpo       further keyword arguments of that trainer, e.g. {max_output_tokens: 4096};
                                   `lr` in there replaces train.learning_rate for the rounds
    train.params.train_proposer    also train on SELECT's `proposer_examples.jsonl` (sft / srt phase)
    train.params.est_gpu_s         expected GPU seconds of the training: checked against the budget
                                   before it starts, and what gradient selection is capped by
    stop.params.early_stop (false) stop the rounds after `patience` rounds without a better probe score. Off by
                                   default: every configured round runs from the latest weights, since a
                                   lineage may go flat for a while before it improves (review of 2026-12-07)
    stop.params.patience (2)       with early_stop: rounds without a better probe score before the rounds stop
    select.params.gradient_mode    none (default) | lora | last4_layers | random_projection: select the
                                   experiences by gradient alignment (`rsi.select`) before training;
                                   the modes are a@4, b and c@4 of `rsi.select.grad_align`.
                                   random: the control of that selection (PLAN §8 E7) - a seeded random
                                   subset of the same size (`fraction`, `max_examples`), no gradient and
                                   no model; a strategy file may name it, the meta-controller does not.
    select.params.fraction (1.0), max_examples, w_align, w_novelty, w_brevity, w_redundancy, w_harm,
                  sketch_dim, fallback_modes, reference_max (64), retain_max (32), previous_max (256)

Defaults in brackets; those of fields the meta-controller may search are the defaults of
its whitelist (`rsi.meta.strategy_schema`), except `gradient_mode`, which is off unless set.

The work is done as sub-steps (`ctx.steps`, see `rsi.orchestrator.stages`), each in the
container that can do it; a completed one is never repeated:

    select        [train]  S = w_a*align + w_n*novelty + w_b*brevity - w_r*redundancy - w_h*harm on
                           the current student. Candidates: the selected set (with a gradient mode
                           SELECT makes no size cut of its own); the best `fraction` by S is kept,
                           at most `max_examples`. Reference set: tasks the student failed in
                           every sample and the teacher solved; retain set: tasks the student
                           solved in every sample (both from SELECT's `experiences.jsonl`, else
                           from the registry); novelty is measured against what earlier
                           generations trained on. GPU time capped at 20% of
                           the estimated training time: `rsi.select.scorer` falls back to a cheaper
                           gradient, then to cluster representatives, and says so in its report.
                           Scores and report are written next to the experiences:
                           <root>/pipeline/gen_NNNN/experience_scores-<input hash>.jsonl / .report.json
                           With gradient_mode random the sub-step runs anywhere and only draws.
    sft           [train]  the sft / srt phase
    rN.rollouts   [dev]    round N: the current adapter is loaded into the replicas and samples
                           the selected tasks at the standard config through their families
                           (`rsi.pipeline.rollout`: a tool-use task's sample is a function-calling
                           episode with the tool-call cap of `with_tool_calls`, trained as one
                           sequence with its tools). While the current adapter is still the one
                           the STUDENT stage sampled with, that stage's samples are used and
                           nothing is requested. Samples that cannot become records are counted
                           by reason (`left_out`) and named in the notes.
    rN.train      [train]  `steps_per_round` updates from the current adapter (OPSD: against the
                           round's teacher, recorded per round in train_record.json). A GRPO round in
                           which every task's samples have the same reward has nothing to learn
                           from and is skipped; the next round samples again.
    rN.probe      [dev]    accuracy of the round's adapter on procedural dev-split tasks (never
                           the gate); only with more than one round. Every configured round runs
                           from the latest weights and the LAST round's adapter is the result (what
                           the next round and the next generation train from); the best-probe round
                           and its adapter are recorded beside it (`best_probe_adapter`). Only with
                           `stop.params.early_stop` do the rounds stop after `patience` rounds without
                           a better probe. With a target domain the domain's train_dev set instead
                           (`rsi.pipeline.domain_dev`: its operator items and `domain_dev_calls`
                           (32) tasks the proposer writes from train_dev material, made once),
                           with the accuracy per skill, so the rounds that improved the domain
                           are on record.

After every training call the adapter is installed under its hash and converted for vLLM, so
the next sub-step in the dev image can load it and BUILD has nothing left to convert. The
stage returns the hashes of the served form; the state machine registers the candidate
`Checkpoint` with them when TRAIN completes. `train_record.json` next to the adapter holds
the configuration, every phase, the probe scores and the GPU seconds of the sub-steps.

Not done here: an adapter cannot change its rank between generations (`StageFailure`); the
gradient of a candidate is always that of its SFT loss, also when the rounds use another loss.

Track B (`ctx.track`): none of the above. The stage is `rsi.pipeline.trackb.train_trackb` - loop
self-distillation of the student pass count towards the teacher pass count on the student's own
rollouts (losses loop_sd, loop_sd_then_sft; settings in the run config's `track_b.train`), with the
same sub-step names and the same result (`TrainOutput`, `train_record.json`).
"""
from __future__ import annotations

import gc
import json
import math
import os
import shutil
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.meta.strategy_schema import WHITELIST
from rsi.orchestrator.budget import MeteredRun
from rsi.orchestrator.config import StrategySpec
from rsi.orchestrator.stages import (
    StageContext,
    StageFailure,
    State,
    TrainDiverged,
    TrainInput,
    TrainOutput,
)
from rsi.pipeline import rollout as ro
from rsi.pipeline.build import checkpoint_hashes, convert_adapter
from rsi.pipeline.runtime import Runtime, adapter_name, adapter_rel, write_json_atomic
from rsi.serve import binding
from rsi.store.schemas import Attempt, DistillKind, Experience, Role, Task, Track, content_hash, derive_seed
from rsi.train.adapter_convert import UnsupportedAdapter
from rsi.train.data import SFTExample, load_examples, served_effort_name

# train.params keys handed to train_sft unchanged
PASS_THROUGH = ("base", "rank", "alpha", "epochs", "max_steps", "batch_size", "grad_accum", "max_batch_tokens",
                "max_seq_len", "warmup_steps", "schedule", "weight_decay", "max_grad_norm", "gc_keep_layers")
# of those, the ones every trainer and the gradient selection of a generation share (model and memory)
SHARED = ("base", "alpha", "max_seq_len", "gc_keep_layers")
# what the sft / srt phase and every round's trainer take besides (rsi.train: the LoRA targets and layers,
# checkpointing, where the LM head runs, keeping the base loaded between calls); checked by `trainer_options`
TRAINER_OPTIONS = ("lora_modules", "lora_layers", "gradient_checkpointing", "head", "head_chunk", "reuse_base")
N_LAYERS = 24  # decoder layers of Inkling 2 Mini (and the varloop checkpoint)
# padded tokens per SFT micro-batch when the strategy sets no `max_batch_tokens`: the base takes ~49 GB of a
# 96 GB card and each 1,000 padded tokens ~4.5 GB more with the full LM head (docs/compat.md: batch 1 x 2,037
# tokens 58.4 GB, batch 4 85.6 GB); 4 x 3,792 tokens ran out of memory (COST experiment, 2026-12-05). A longer
# example trains alone. The loss does not depend on the split (rsi.train.sft).
SFT_MAX_BATCH_TOKENS = 8192


def trainer_options(params: Mapping[str, Any]) -> dict[str, Any]:
    """`TRAINER_OPTIONS` of `train.params`, checked before anything trains. `lora_modules` may name only
    attention projections the server can load (`rsi.train.adapter_convert.ATTN_MODULES`, by their full
    suffix such as "self_attn.q_proj.linear": a short name like "gate_proj" would also adapt the experts)."""
    from rsi.train.adapter_convert import ATTN_MODULES

    out = {k: params[k] for k in TRAINER_OPTIONS if k in params and params[k] is not None}
    mods = out.get("lora_modules")
    if mods is not None:
        if not isinstance(mods, (list, tuple)) or not mods or any(m not in ATTN_MODULES for m in mods):
            raise StageFailure(f"strategy train.params.lora_modules: {mods!r}; the servable LoRA targets are "
                               f"{sorted(ATTN_MODULES)} (a non-empty list of them)")
    layers = out.get("lora_layers")
    if layers is not None:
        if not isinstance(layers, (list, tuple)) or not layers or any(
                type(x) is not int or not 0 <= x < N_LAYERS for x in layers) or len(set(layers)) != len(layers):
            raise StageFailure(f"strategy train.params.lora_layers: {layers!r}; distinct layer indices in "
                               f"[0, {N_LAYERS})")
    if out.get("head", "full") not in ("full", "positions"):
        raise StageFailure(f"strategy train.params.head: {out['head']!r} is not full or positions")
    if "head_chunk" in out and (type(out["head_chunk"]) is not int or out["head_chunk"] < 1):
        raise StageFailure(f"strategy train.params.head_chunk: {out['head_chunk']!r} is not a positive integer")
    if out.get("gradient_checkpointing", "unsloth") not in ("unsloth", True, False):
        raise StageFailure(f"strategy train.params.gradient_checkpointing: {out['gradient_checkpointing']!r} "
                           "is not unsloth, true or false")
    if "reuse_base" in out and not isinstance(out["reuse_base"], bool):
        raise StageFailure(f"strategy train.params.reuse_base: {out['reuse_base']!r} is not true or false")
    return out

LOSSES = ("sft", "opsd", "sft_then_opsd", "srt", "grpo")  # what the meta-controller may choose (its whitelist)
EXTRA_LOSSES = ("srt_then_opsd", "dapt_then_sft")  # compositions a strategy file may name as well
SFT_PHASE = ("sft", "sft_then_opsd", "srt", "srt_then_opsd", "dapt_then_sft")
DAPT_PHASE = ("dapt_then_sft",)  # continued pretraining on the domain's training documents, then the sft phase
SRT_PHASE = ("srt", "srt_then_opsd")  # the sft phase trains on generation + revision examples
ROUND_TRAINER = {"opsd": "opsd", "sft_then_opsd": "opsd", "srt_then_opsd": "opsd", "grpo": "grpo"}
# strategy value of select.params.gradient_mode -> gradient plan of rsi.select.grad_align.GradConfig.parse:
# (a) LoRA tensors of the last 4 layers, (b) all parameters of the last 4 layers, (c) sketch of (a)
GRADIENT_MODES: dict[str, str | None] = {"none": None, "lora": "a@4", "last4_layers": "b",
                                         "random_projection": "c@4"}
RANDOM_MODE = "random"  # select.params.gradient_mode of the random-selection control; not a gradient plan
SELECT_COST_FRACTION = 0.2  # PLAN §4.6: selection may use this share of the training GPU time
# written by SELECT into its work directory (rsi/pipeline/select.py)
PROPOSER_EXAMPLES = "proposer_examples.jsonl"
EXPERIENCES = "experiences.jsonl"

# Estimate of the training time (only gradient selection's cap depends on it). One example in an
# optimiser step costs about fixed + per_1k * tokens / 1000 seconds: 1.21 s at 2,037 tokens for SFT and
# 1.60 s for OPSD with its teacher pass (docs/compat.md; the same model as rsi.select.scorer.DEFAULT_COSTS).
STEP_COST_S = (0.30, 0.48)
OPSD_COST_FACTOR = 1.35
MODEL_LOAD_S = 25.0
CHARS_PER_TOKEN = 3.5


# ---------------------------------------------------------------- strategy

def _param(section: str, params: Mapping[str, Any], key: str, kind: type, default: Any, lo: float | None = None) -> Any:
    """`params[key]` as `kind` (bool, int or float), `default` when absent; `StageFailure` when it is not one."""
    if key not in params:
        return default
    v = params[key]
    if kind is bool:
        ok = isinstance(v, bool)
    elif kind is int:
        ok = isinstance(v, int) and not isinstance(v, bool)
    else:
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if not ok or (lo is not None and v < lo):
        need = {bool: "true or false", int: "an integer", float: "a number"}[kind]
        raise StageFailure(f"strategy {section}.params.{key}: expected {need}"
                           + (f" >= {lo:g}" if lo is not None else "") + f", got {v!r}")
    return kind(v)


@dataclass(frozen=True)
class TrainSettings:
    loss: str
    rank: int | None  # of a new adapter; None: the trainer's default
    rounds: int
    steps_per_round: int
    teacher_sync_steps: int | None  # None: the OPSD teacher is the generation's starting adapter throughout
    top_k: int | None
    patience: int
    early_stop: bool  # stop the rounds on a probe plateau (off: every round runs, the last one is the result)
    rollouts_per_task: int
    lambda_len: float
    privileged_reasoning: bool
    teacher_cache: bool
    train_proposer: bool
    srt_failures_per_task: int
    probe_items_per_template: int
    probe_seeds: int
    domain_dev_calls: int
    gradient_mode: str
    reference_max: int
    retain_max: int
    previous_max: int

    @classmethod
    def from_spec(cls, spec: StrategySpec) -> TrainSettings:
        t, s, stop = spec.train.params, spec.select.params, spec.stop.params
        loss = t.get("loss", WHITELIST["train.loss"].default)
        if loss not in LOSSES + EXTRA_LOSSES:
            raise StageFailure(f"strategy train.params.loss: {loss!r} is not one of "
                               f"{', '.join(LOSSES + EXTRA_LOSSES)}")
        mode = s.get("gradient_mode", "none")
        if mode not in GRADIENT_MODES and mode != RANDOM_MODE:
            raise StageFailure(f"strategy select.params.gradient_mode: {mode!r} is not one of "
                               f"{', '.join([*GRADIENT_MODES, RANDOM_MODE])}")
        ranks = {_param("train", t, k, int, None, 1) for k in ("rank", "lora_rank") if k in t}
        if len(ranks) > 1:
            raise StageFailure(f"strategy train.params: rank ({t['rank']}) and lora_rank ({t['lora_rank']}) disagree")
        for name in ("opsd", "grpo", "dapt"):
            if not isinstance(t.get(name, {}), dict):
                raise StageFailure(f"strategy train.params.{name}: expected a mapping of trainer arguments")
        trainer_options(t)  # refused before anything trains
        top_k = t.get("top_k", WHITELIST["train.top_k"].default)
        if top_k is not None:
            top_k = _param("train", t, "top_k", int, top_k, 1)
        steps = _param("train", t, "steps_per_round", int, WHITELIST["train.steps_per_round"].default, 1)
        sync = None if t.get("teacher_sync_steps") is None else _param("train", t, "teacher_sync_steps", int, None, 1)
        if sync is not None:
            if ROUND_TRAINER.get(loss) != "opsd":
                raise StageFailure(f"strategy train.params.teacher_sync_steps: only OPSD rounds have a teacher to "
                                   f"sync, and loss {loss!r} has none")
            if sync % steps:
                raise StageFailure(f"strategy train.params.teacher_sync_steps ({sync}) must be a multiple of "
                                   f"steps_per_round ({steps}): the teacher is refreshed between rounds")
        return cls(
            loss=loss, rank=next(iter(ranks), None),
            rounds=_param("train", t, "rounds", int, WHITELIST["train.rounds"].default, 1),
            steps_per_round=steps, teacher_sync_steps=sync,
            top_k=top_k, patience=_param("stop", stop, "patience", int, WHITELIST["stop.patience"].default, 1),
            early_stop=_param("stop", stop, "early_stop", bool, False),
            rollouts_per_task=_param("train", t, "rollouts_per_task", int, 4 if loss == "grpo" else 1, 1),
            lambda_len=_param("train", t, "lambda_len", float, 0.1, 0.0),
            privileged_reasoning=_param("train", t, "privileged_reasoning", bool, False),
            teacher_cache=_param("train", t, "teacher_cache", bool, False),
            train_proposer=_param("train", t, "train_proposer", bool, False),
            srt_failures_per_task=_param("train", t, "srt_failures_per_task", int, 1, 0),
            probe_items_per_template=_param("train", t, "probe_items_per_template", int, 2, 1),
            probe_seeds=_param("train", t, "probe_seeds", int, 1, 1),
            domain_dev_calls=_param("train", t, "domain_dev_calls", int, 32, 0),
            gradient_mode=mode, reference_max=_param("select", s, "reference_max", int, 64, 1),
            retain_max=_param("select", s, "retain_max", int, 32, 0),
            previous_max=_param("select", s, "previous_max", int, 256, 0))


def grad_select_params(select_params: Mapping[str, Any]) -> dict[str, Any] | None:
    """Arguments for `rsi.select.scorer.SelectConfig.from_params` from a strategy's `select.params`;
    None when gradient selection is off. The cost cap is not a strategy field."""
    mode = GRADIENT_MODES[select_params.get("gradient_mode", "none")]
    if mode is None:
        return None
    out: dict[str, Any] = {"mode": mode, "max_train_fraction": SELECT_COST_FRACTION,
                           "top_fraction": float(select_params.get("fraction", WHITELIST["select.fraction"].default))}
    for w in ("align", "novelty", "brevity", "redundancy", "harm"):
        out[f"w_{w}"] = float(select_params.get(f"w_{w}", WHITELIST[f"select.w_{w}"].default))
    if "max_examples" in select_params:
        out["top_k"] = int(select_params["max_examples"])
    for key in ("sketch_dim", "fallback_modes"):
        if key in select_params:
            out[key] = select_params[key]
    return out


def estimate_train_gpu_s(cfg: TrainSettings, params: Mapping[str, Any], example_tokens: Sequence[float]) -> float:
    """Expected GPU seconds of the training that follows: `train.params.est_gpu_s` when given, else
    examples seen x seconds per example (`STEP_COST_S`) plus one model load per training call."""
    if "est_gpu_s" in params:
        return float(params["est_gpu_s"])
    if not example_tokens:
        return 0.0
    per_example = STEP_COST_S[0] + STEP_COST_S[1] * statistics.fmean(example_tokens) / 1000.0
    total = 0.0
    if cfg.loss in DAPT_PHASE:  # the documents are not known here: train.params.dapt.est_gpu_s, else one load
        total += float((params.get("dapt") or {}).get("est_gpu_s", MODEL_LOAD_S))
    if cfg.loss in SFT_PHASE:
        if params.get("max_steps") is not None:
            seen = params["max_steps"] * params.get("batch_size", 4) * params.get("grad_accum", 1)
        else:
            seen = params.get("epochs", 3) * len(example_tokens)
        total += MODEL_LOAD_S + seen * per_example
    kind = ROUND_TRAINER.get(cfg.loss)
    if kind is not None:
        own = params.get(kind) or {}
        per_step = own.get("batch_size", 1) * own.get("grad_accum", 1 if kind == "opsd" else 8)
        factor = OPSD_COST_FACTOR if kind == "opsd" else 1.0
        total += cfg.rounds * (MODEL_LOAD_S + cfg.steps_per_round * per_step * per_example * factor)
    return total


# ---------------------------------------------------------------- data from the registry

def reference_items(items: Sequence[ro.Item], limit: int) -> tuple[list[ro.Item], str]:
    """Experiences for g_ref: tasks the student failed in every sample (their solution is the
    teacher's); if there is none, tasks whose solution is the teacher's although the student
    solved it sometimes. Lowest student pass rate first."""
    order = sorted(range(len(items)), key=lambda i: (items[i].p_s if items[i].p_s is not None else 1.0, i))
    failed = [items[i] for i in order if items[i].p_s is not None and items[i].p_s <= 0.0]
    if failed:
        return failed[:limit], "student failed every sample"
    teacher = [items[i] for i in order if items[i].from_student is False]
    return teacher[:limit], "solution from the teacher" if teacher else "none"


def retain_examples(rt: Runtime, gen: int, student_ckpt: str, effort: str, limit: int, seed: int) -> list[SFTExample]:
    """Verified answers to tasks the student solved in every sample of the STUDENT stage (the
    shortest one per task that called no tool; it declares the tools its family offered), at
    most `limit` tasks, chosen by a seeded hash of the task id."""
    if limit <= 0:
        return []
    verdicts = rt.verdict_index(gen)
    by_task: dict[str, list[tuple[Attempt, bool]]] = {}
    for att in rt.registry.iter_records(Attempt, gen):
        v = verdicts.get(att.attempt_id)
        if v is not None and att.role == Role.student and att.level == 0 and att.ckpt == student_ckpt \
                and att.config == rt.standard and not att.tool_calls:  # no tool turns in training text
            by_task.setdefault(att.task_id, []).append((att, v.passed))
    solved = sorted((tid for tid, rows in by_task.items() if all(ok for _, ok in rows)),
                    key=lambda tid: content_hash([seed, tid]))
    out = []
    for tid in solved:
        task = rt.registry.get(Task, tid)
        if task is None:
            continue
        att = min((a for a, _ in by_task[tid]), key=lambda a: (a.out_tokens, a.attempt_id))
        req = (ro.recorded_requests(rt, att) or [att])[-1]  # a family loop's request keeps the reasoning
        reasoning = rt.extras.load(gen, [req.attempt_id]).get(req.attempt_id, {}).get("reasoning") or None
        if att.text or reasoning:
            out.append(SFTExample(messages=({"role": "user", "content": task.prompt},), answer=att.text,
                                  reasoning=reasoning, reasoning_effort=effort, id=f"retain:{tid}",
                                  tools=ro.task_tools(task)))
        if len(out) == limit:
            break
    return out


def srt_records(rt: Runtime, gen: int, items: Sequence[ro.Item], failures_per_task: int) -> list[dict]:
    """Records for `rsi.train.srt.build_srt_examples`: per experience up to `failures_per_task` of
    the student's failed answers, each with the revision instruction the teacher ladder would
    send for it, and the verified solution. A task without a usable failed answer gives a
    record with the solution alone (generation objective only).

    A task whose family offers tools: the record carries them and the solution's episode
    (`tools`, `solution_turns`), and a failed answer is the final reply of the failed attempt,
    which is what the ladder's revision request shows of a function-calling episode. Of any
    other task a failed answer is a single request without tool calls."""
    verdicts = rt.verdict_index(gen)
    out = []
    for item in items:
        base = {"task_prompt": item.task.prompt, "solution_answer": item.answer,
                "solution_reasoning": item.reasoning}
        if item.tools:
            base["tools"] = [dict(t) for t in item.tools]
        if item.turns:
            base["solution_turns"] = [dict(m) for m in item.turns]
        failed = []
        for aid in item.student_attempt_ids:
            att, v = rt.registry.get(Attempt, aid), verdicts.get(aid)
            if att is not None and v is not None and not v.passed and att.text.strip() \
                    and (item.tools or (att.n_api_calls <= 1 and not att.tool_calls)):
                failed.append((att, v))
        for j, (att, v) in enumerate(failed[:failures_per_task]):
            out.append({**base, "failed_answer": att.text, "feedback": ro.revision_feedback(item.task, v),
                        "id": f"{item.exp_id}:{j}"})
        if not failed[:failures_per_task]:
            out.append({**base, "failed_answer": None, "feedback": None, "id": item.exp_id})
    return out


def previous_examples(rt: Runtime, gen: int, limit: int) -> list[SFTExample]:
    """What earlier generations were given to train on (the selected sets of their completed TRAIN
    stages), the latest generation first, at most `limit` examples. Novelty is measured against it."""
    from rsi.orchestrator.state_machine import read_envelope

    out: list[SFTExample] = []
    seen: set[str] = set()
    for g in range(gen - 1, -1, -1):
        for state, _, ref in rt.registry.done_states(g):
            if len(out) >= limit:
                return out[:limit]
            env = read_envelope(rt.artifacts, ref) if state == State.TRAIN.value else None
            if env is None or env["status"] != "ok" or env["input"]["selected_set_ref"] in seen:
                continue
            seen.add(env["input"]["selected_set_ref"])
            out += [ex for ex, _ in _read_with_meta(rt.artifacts.get_path(env["input"]["selected_set_ref"]))]
    return out[:limit]


def select_work_dir(rt: Runtime, ctx: StageContext, inp: TrainInput) -> Path | None:
    """Work directory of the SELECT execution that produced `inp.selected_set_ref`, where SELECT
    leaves `experiences.jsonl` and `proposer_examples.jsonl`; None when the examples do not come
    from a SELECT of this generation (a fixed training set). When no SELECT of the generation
    has a completion record at all (the stages were called without the state machine) it is
    the generation's only SELECT work directory."""
    from rsi.orchestrator.state_machine import read_envelope

    work = rt.root / "work" / f"gen_{ctx.gen:04d}"
    recorded = [(ihash, ref) for state, ihash, ref in rt.registry.done_states(ctx.gen) if state == State.SELECT.value]
    for ihash, ref in recorded:
        env = read_envelope(rt.artifacts, ref)
        if env["status"] == "ok" and env["output"]["selected_set_ref"] == inp.selected_set_ref:
            return work / f"{State.SELECT.value}-{ihash}"
    found = sorted(d for d in work.glob(f"{State.SELECT.value}-*") if d.is_dir())
    return found[0] if not recorded and len(found) == 1 else None


def _read_with_meta(path: Path) -> list[tuple[SFTExample, dict]]:
    """(example, meta) per line of an SFT examples file; keys an `SFTExample` does not have are ignored."""
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                out.append((SFTExample(**{k: d[k] for k in SFTExample.__dataclass_fields__ if k in d}),
                            d.get("meta") or {}))
            except (ValueError, TypeError) as e:
                raise StageFailure(f"{path}:{n}: not an SFT example ({e})") from e
    return out


def _write_lines(path: Path, lines: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n" for d in lines)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _clean_lines(lines: Sequence[dict], rt: Runtime) -> list[dict]:
    """The records of a trainer's input file (SFT examples, OPSD rollouts, GRPO lines) without those
    whose text - everything the trainer reads of them: every message, reasoning, tool call and tool
    result, the teacher's privileged context, the answer (`rsi.pipeline.select.record_text`) - is a
    near-duplicate of a benchmark item or carries a benchmark canary. Silent, as SELECT's check is
    (`rsi.pipeline.select.trainable`): nothing records which records or why; `StageFailure` when a
    registered benchmark cannot be covered. With a target domain also against its exclusion index
    (`Runtime.domain_exclusion`)."""
    from rsi.pipeline.select import clean_records

    return clean_records(lines, stage="TRAIN", extra=rt.domain_exclusion())


def _tokens(ex: SFTExample) -> float:
    return (len(ex.prompt_text()) + len(ex.target_text())) / CHARS_PER_TOKEN


# ---------------------------------------------------------------- training image

def _free_gpu() -> None:
    """Give back the GPU memory of a finished call before the next model is loaded in this process."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def gradient_select(candidates_path: str | Path, reference_path: str | Path, retain_path: str | Path, *,
                    select_params: Mapping[str, Any], train_gpu_s: float, init_adapter: str | Path | None,
                    previous_path: str | Path | None = None, rank: int = 16, alpha: int | None = None,
                    base: str | None = None, max_seq_len: int = 4096, seed: int = 0,
                    gc_keep_layers: str | int | None = 0, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Score the candidates on the current student (base + `init_adapter`) with `rsi.select` and
    select within `SELECT_COST_FRACTION * train_gpu_s` GPU seconds (the model load counts).

    Candidates are SFT examples, one per line, with an extra key "meta": {"task_id": ...};
    the other files are plain SFT examples (`previous_path`: what was trained on before).
    Returns ids, scores (the `Experience.scores` shape), selected, rank, order and the report
    of `rsi.select.scorer.select_experiences`. Training image only.
    """
    from rsi.select.scorer import CandidateItem, SelectConfig, select_experiences
    from rsi.train import _runtime as trt

    cands, task_ids = [], []
    with open(candidates_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            task_ids.append(str((d.pop("meta", None) or {}).get("task_id", "")))
            cands.append(SFTExample.from_dict(d))
    cfg = SelectConfig.from_params(dict(select_params))
    model, tok, info = trt.load_model(base or trt.DEFAULT_BASE, max_seq_len=max_seq_len, rank=rank, alpha=alpha,
                                      seed=seed, init_adapter=init_adapter, gc_keep_layers=gc_keep_layers)
    try:
        res = select_experiences(model, tok, [CandidateItem(c, task_id=t) for c, t in zip(cands, task_ids, strict=True)],
                                 load_examples(reference_path), load_examples(retain_path), cfg,
                                 previous=load_examples(previous_path) if previous_path is not None else (),
                                 train_gpu_s=train_gpu_s, spent_gpu_s=info["load_s"], max_seq_len=max_seq_len,
                                 log=log)
    finally:
        del model, tok
        _free_gpu()
    res.report.pop("task_ids", None)
    return {"ids": res.ids, "scores": res.scores, "selected": res.selected, "rank": res.rank, "order": res.order,
            "report": res.report}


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


def _slim(metrics: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    """A trainer's metrics as stored with the sub-step: without the loss curve, and with the
    adapter's hash and servability filled in from the saved adapter if the trainer left them out."""
    from rsi.train import _runtime as trt

    m = {k: v for k, v in metrics.items() if k != "loss_curve"}
    adapter = Path(out_dir) / "adapter"
    if "adapter_sha256" not in m:
        m["adapter_sha256"] = trt.tensors_sha256(adapter)
    if "servable" not in m:
        m["servable"] = trt.is_servable(adapter)
    return json.loads(json.dumps(m, default=str))


@dataclass(frozen=True)
class _Adapter:
    sha: str
    peft: Path  # the PEFT directory; its sibling `vllm` is the converted form


# ---------------------------------------------------------------- the stage

class Train:
    """`trainers` replaces the functions that need the training image, by name: "sft", "opsd",
    "grpo" (the signatures of `train_sft`, `train_opsd`, `train_grpo`), "select"
    (`gradient_select`) and "srt_examples" (`rsi.train.srt.build_srt_examples`).
    `Runtime.train_fn`, when set, is the "sft" trainer."""

    def __init__(self, rt: Runtime, *, trainers: Mapping[str, Callable[..., Any]] | None = None):
        self.rt = rt
        self.trainers = dict(trainers or {})

    def __call__(self, ctx: StageContext, inp: TrainInput) -> TrainOutput:
        if ctx.track == Track.b:  # loop self-distillation: its own losses, rounds and sub-steps
            # imported here: only a Track B run needs rsi.train.loop_sd
            from rsi.pipeline import trackb

            return trackb.train_trackb(self.rt, ctx, inp, trainers=self.trainers)
        return _Execution(self, ctx, inp).run()


class _Execution:
    def __init__(self, stage: Train, ctx: StageContext, inp: TrainInput):
        self.stage, self.rt, self.ctx, self.inp = stage, stage.rt, ctx, inp
        spec = self.rt.strategy(ctx)
        self.params = dict(spec.train.params)
        self.select_params = dict(spec.select.params)
        self.cfg = TrainSettings.from_spec(spec)
        self.steps = ctx.steps
        self.effort = served_effort_name(self.rt.standard.reasoning_effort)
        # Who is trained: the generation's parent, unless the run config gives the student role to
        # another checkpoint (`roles.student`). The STUDENT stage sampled with the same one.
        roles = getattr(self.rt.config, "roles", None)
        self.student_ckpt = (roles.get("student") if roles is not None else None) or inp.parent_ckpt
        self.notes: list[str] = []

    # ------------------------------------------------------------------ flow

    def run(self) -> TrainOutput:
        cfg, rt = self.cfg, self.rt
        start = self._start_adapter()
        selected = load_examples(rt.artifacts.get_path(self.inp.selected_set_ref))
        selection = None
        if cfg.gradient_mode == RANDOM_MODE:
            selection, selected = self._select_random(selected)
        elif cfg.gradient_mode != "none":
            selection, selected = self._select(selected, start)
        items = self._items(selected)

        phases: list[dict] = []
        current = start
        if cfg.loss in DAPT_PHASE:
            current = self._dapt(current, phases)
        if cfg.loss in SFT_PHASE:
            current = self._sft(selected, items, current, phases, changed=selection is not None)
        best, rounds = current, None
        if cfg.loss in ROUND_TRAINER:
            best, rounds = self._rounds(items, start, current, phases)
        return self._finish(start, best, phases, rounds, selection)

    def _start_adapter(self) -> _Adapter | None:
        """The adapter training continues from (None: the base model)."""
        h = self.rt.lineage.checkpoint(self.student_ckpt).adapter_hash
        if h is None:
            return None
        peft = self.rt.adapter_dir(h) / "peft"
        if not (peft / "adapter_config.json").is_file():
            raise StageFailure(f"parent adapter {peft} is missing; it is needed to continue training")
        have = self._rank(peft)
        if self.cfg.rank is not None and self.cfg.rank != have:
            raise StageFailure(f"the strategy asks for LoRA rank {self.cfg.rank}, but training continues from the "
                               f"adapter of {self.student_ckpt}, which has rank {have}; changing the rank of an "
                               "adapter between generations is not implemented")
        return _Adapter(h, peft)

    @staticmethod
    def _rank(peft: Path) -> int:
        return int(json.loads((peft / "adapter_config.json").read_text())["r"])

    def _items(self, examples: Sequence[SFTExample]) -> list[ro.Item]:
        """The examples that are experiences of the registry (their id is an `exp_id`), with the
        tools they declare and the episode between the task prompt and the answer."""
        rt, out = self.rt, []
        for ex in examples:
            exp = rt.registry.get(Experience, ex.id) if ex.id else None
            task = rt.registry.get(Task, exp.task_id) if exp is not None else None
            if exp is None or task is None:
                continue
            if ex.messages[0] != {"role": "user", "content": task.prompt}:
                raise StageFailure(f"example {ex.id} of the selected set does not start with the prompt of its "
                                   f"task {task.task_id}")
            origin = exp.scores.get("from_student")
            out.append(ro.Item(exp_id=ex.id, task=task, answer=ex.answer, reasoning=ex.reasoning,
                               p_s=exp.scores.get("p_s"), from_student=None if origin is None else bool(origin),
                               student_attempt_ids=tuple(exp.student_attempt_ids), tools=ex.tools,
                               turns=tuple(ex.messages[1:])))
        return out

    # ---------------------------------------------------------------- trainers

    def _trainer(self, kind: str) -> Callable[..., Any]:
        if kind in self.stage.trainers:
            return self.stage.trainers[kind]
        if kind == "sft" and self.rt.train_fn is not None:
            return self.rt.train_fn
        try:  # imported when first needed, so that a strategy only needs the modules it uses
            if kind == "sft":
                from rsi.train.sft import train_sft as fn
            elif kind == "opsd":
                from rsi.train.opsd import train_opsd as fn
            elif kind == "grpo":
                from rsi.train.grpo import train_grpo as fn
            elif kind == "srt_examples":
                from rsi.train.srt import build_srt_examples as fn
            elif kind == "dapt":
                from rsi.train.dapt import train_dapt as fn
            elif kind == "select":
                fn = gradient_select
            else:
                raise KeyError(kind)
        except ImportError as e:
            raise StageFailure(f"strategy train.params.loss={self.cfg.loss}: the {kind} trainer cannot be "
                               f"imported ({type(e).__name__}: {e})") from e
        return fn

    def _call(self, kind: str, data: Path, out_dir: Path, **kw) -> dict[str, Any]:
        """One training call, metrics as stored with the sub-step. Its wall time on one GPU is
        settled under its own execution id when it ends - also when it diverged, failed or went
        past the limit; a completed call made again is reused, an interrupted one resumes from
        its checkpoint (`rsi.pipeline.metered.train_call`)."""
        from rsi.pipeline.metered import train_call

        return train_call(self.ctx, kind, self._trainer(kind), data, out_dir, kw, slim=_slim, cleanup=_free_gpu)

    def _trained(self, name: str, m: Mapping[str, Any], out_dir: Path, phases: list[dict]) -> _Adapter:
        """Checks on a completed training sub-step (from its recorded metrics, so a rerun repeats
        the verdict without training again), then the adapter under its hash, converted for vLLM."""
        loss = m.get("loss_last")
        if loss is not None and not math.isfinite(float(loss)):
            raise TrainDiverged(f"final loss is {loss}")
        if not m.get("servable", False):
            raise StageFailure("the trained adapter has tensors vLLM cannot load (not attention-only)")
        sha, src = m["adapter_sha256"], out_dir / "adapter"
        try:
            if self.ctx.replay:  # a replay writes under its work directory only
                convert_adapter(src)
                peft = src
            else:
                peft = self.rt.ckpt_dir / adapter_rel(sha) / "peft"
                _install(src, peft)
                convert_adapter(peft)
                # what the adapter belongs to: domain and data version, base, template, tools, inference
                binding.write(peft.parent, self.rt.config, peft)
        except (UnsupportedAdapter, FileNotFoundError) as e:
            raise StageFailure(f"cannot convert the trained adapter for serving: {e}") from e
        except binding.BindingError as e:
            raise StageFailure(str(e)) from e
        phases.append({"name": name, "adapter_hash": sha, "steps": int(m.get("steps") or 0),
                       "loss_last": None if loss is None else float(loss), "metrics": dict(m)})
        return _Adapter(sha, peft)

    def _shared(self, current: _Adapter | None) -> dict[str, Any]:
        """Keyword arguments every model load of this generation gets."""
        kw = {k: self.params[k] for k in SHARED if k in self.params}
        rank = self._rank(current.peft) if current is not None else self.cfg.rank
        if rank is not None:
            kw["rank"] = rank
        return kw

    # ---------------------------------------------------------------- select

    def _select_sets(self, selected: Sequence[SFTExample]):
        """(candidates as (example, task id), reference examples, retain examples or None, where from).

        The candidates are the selected examples that are experiences. Reference and retain set
        come from SELECT's `experiences.jsonl` (its labels); without that file (a SELECT run
        before it existed) from the registry, and the retain set, which then needs a pass over
        the generation's attempts, is left to the sub-step (None)."""
        cfg = self.cfg
        items = self._items(selected)
        by_id = {e.id: e for e in selected}
        cands = [(by_id[it.exp_id], it.task.task_id) for it in items]
        d = select_work_dir(self.rt, self.ctx, self.inp)
        if d is not None and (d / EXPERIENCES).is_file():
            pool = _read_with_meta(d / EXPERIENCES)
            reference = [ex for ex, meta in pool
                         if meta.get("label") == "student_failed" and meta.get("solved_by") == "teacher"]
            retain = [ex for ex, meta in pool if meta.get("label") == "student_solved"]
            return cands, reference[:cfg.reference_max], retain[:cfg.retain_max], f"{EXPERIENCES} of SELECT"
        reference, tier = reference_items(items, cfg.reference_max)
        return cands, [by_id[it.exp_id] for it in reference], None, f"registry ({tier})"

    def _select(self, selected: Sequence[SFTExample], start: _Adapter | None) -> tuple[dict | None, list[SFTExample]]:
        """(the selection, the examples to train on). The selection is None, and the examples
        are SELECT's, when there is nothing to align with."""
        cfg, rt, ctx = self.cfg, self.rt, self.ctx
        cands, reference, retain, source = self._select_sets(selected)
        if not reference or not cands:
            self.notes.append("gradient selection skipped: no experience of a task the student failed in every "
                              "sample and the teacher solved")
            return None, list(selected)

        def fn() -> dict:
            d = ctx.work_dir / "select"
            kept = retain if retain is not None else retain_examples(
                rt, ctx.gen, self.student_ckpt, self.effort, cfg.retain_max, ctx.seed)
            _write_lines(d / "candidates.jsonl", [{**ex.to_dict(), "meta": {"task_id": tid}} for ex, tid in cands])
            _write_lines(d / "reference.jsonl", [ex.to_dict() for ex in reference])
            _write_lines(d / "retain.jsonl", [ex.to_dict() for ex in kept])
            previous = previous_examples(rt, ctx.gen, cfg.previous_max)
            _write_lines(d / "previous.jsonl", [ex.to_dict() for ex in previous])
            est = estimate_train_gpu_s(cfg, self.params, [_tokens(ex) for ex, _ in cands])
            # settled with its wall time (one GPU) however it ends, as a training call is
            with MeteredRun(ctx.budget, ctx.work_dir, "select", est_gpu_s=SELECT_COST_FRACTION * est):
                try:
                    res = self._trainer("select")(
                        d / "candidates.jsonl", d / "reference.jsonl", d / "retain.jsonl",
                        previous_path=d / "previous.jsonl", select_params=grad_select_params(self.select_params),
                        train_gpu_s=est, init_adapter=None if start is None else start.peft, seed=ctx.seed,
                        **self._shared(start))
                except ModuleNotFoundError as e:
                    raise StageFailure(f"gradient selection cannot import {e.name!r}: it needs the training "
                                       "image") from e
                finally:
                    _free_gpu()
            out = {**{k: res[k] for k in ("ids", "scores", "selected", "rank", "report")},
                   "est_train_gpu_s": est, "budget_gpu_s": SELECT_COST_FRACTION * est, "sets": source,
                   "n_candidates": len(cands), "n_reference": len(reference), "n_retain": len(kept),
                   "n_previous": len(previous)}
            return json.loads(json.dumps(out, default=str))  # whatever the report holds, the record can be written

        res = self.steps.run("select", fn, container="train")
        self._write_scores(res, {ex.id: tid for ex, tid in cands})
        by_id = {ex.id: ex for ex, _ in cands}
        chosen = sorted((r, i) for i, ok, r in zip(res["ids"], res["selected"], res["rank"], strict=True) if ok)
        examples = [by_id[i] for _, i in chosen]  # best first
        examples += [e for e in selected if e.id not in by_id]  # not an experience: nothing to score it with
        return res, examples

    def _select_random(self, selected: Sequence[SFTExample]) -> tuple[dict | None, list[SFTExample]]:
        """The control of gradient selection: a random subset of the candidates, as large as a gradient
        mode would keep (`fraction` of them, at most `max_examples`: `rsi.select.scorer.n_to_select`).
        The draw is a hash of the stage seed and the experience id, so it does not depend on the
        order of the candidates and a rerun repeats it. Examples that are no experiences are kept,
        as `_select` keeps them."""
        ctx, params = self.ctx, self.select_params
        fraction = _param("select", params, "fraction", float, float(WHITELIST["select.fraction"].default))
        if not 0.0 < fraction <= 1.0:
            raise StageFailure(f"strategy select.params.fraction: expected a number in (0, 1], got {fraction!r}")
        cap = _param("select", params, "max_examples", int, None, 0) if params.get("max_examples") is not None else None
        task_of = {it.exp_id: it.task.task_id for it in self._items(selected)}
        ids = list(task_of)
        if not ids:
            self.notes.append("random selection skipped: none of the examples is an experience of the registry")
            return None, list(selected)

        def fn() -> dict:
            keep = min(len(ids), math.ceil(fraction * len(ids) - 1e-9))
            if cap is not None:
                keep = min(keep, cap)
            draw = {i: int(content_hash([ctx.seed, "random-select", i])[:12], 16) / 16 ** 12 for i in ids}
            order = sorted(ids, key=lambda i: (draw[i], i))[:keep]
            rank = {i: n for n, i in enumerate(order)}
            return {"ids": ids, "scores": [{"random": draw[i]} for i in ids], "selected": [i in rank for i in ids],
                    "rank": [rank.get(i) for i in ids], "n_candidates": len(ids), "sets": "none (random control)",
                    "report": {"used_mode": RANDOM_MODE, "fallback": "none", "top_fraction": fraction, "top_k": cap,
                               "n_selected": len(order), "gpu_s": 0.0}}

        res = self.steps.run("select", fn)
        self._write_scores(res, task_of)
        by_id = {e.id: e for e in selected}
        chosen = sorted((r, i) for i, ok, r in zip(res["ids"], res["selected"], res["rank"], strict=True) if ok)
        examples = [by_id[i] for _, i in chosen]
        examples += [e for e in selected if e.id not in task_of]  # not an experience: kept, as `_select` keeps it
        return res, examples

    def _write_scores(self, res: Mapping[str, Any], task_of: Mapping[str, str]) -> None:
        """Scores and report of a selection, next to the experiences (their records are immutable)."""
        rt, ctx, cfg = self.rt, self.ctx, self.cfg
        path = rt.root / "pipeline" / f"gen_{ctx.gen:04d}" / f"experience_scores-{ctx.input_hash}.jsonl"
        if ctx.replay or path.is_file():
            return
        write_json_atomic(path.with_suffix(".report.json"), {
            "train_input_hash": ctx.input_hash, "gradient_mode": cfg.gradient_mode,
            **{k: v for k, v in res.items() if k not in ("ids", "scores", "selected", "rank")}})
        _write_lines(path, [{"exp_id": i, "task_id": task_of.get(i), "scores": sc, "selected": ok, "rank": r,
                             "train_input_hash": ctx.input_hash, "gradient_mode": cfg.gradient_mode}
                            for i, sc, ok, r in zip(res["ids"], res["scores"], res["selected"], res["rank"], strict=True)])

    # ------------------------------------------------------------------- sft

    def _sft_examples(self, selected: Sequence[SFTExample], items: Sequence[ro.Item], changed: bool) -> tuple[Path, dict]:
        """The examples file of the sft / srt phase and what went into it.

        Right before the file is written every example is checked against the benchmarks on all
        the text the trainer reads of it (`_clean_lines`): SELECT checked the selected set, but a
        revision example adds the student's failed answer, and a benchmark may have been
        registered since SELECT. An example that fails is left out silently, as SELECT leaves one
        out: nothing records which one or why."""
        cfg, rt, ctx = self.cfg, self.rt, self.ctx
        info: dict[str, Any] = {"n_selected": len(selected)}
        extra: list[SFTExample] = []
        if cfg.train_proposer:
            d = select_work_dir(rt, ctx, self.inp)
            src = None if d is None or not (d / PROPOSER_EXAMPLES).is_file() else d / PROPOSER_EXAMPLES
            extra = [ex for ex, _ in _read_with_meta(src)] if src is not None else []
            info["proposer_examples"] = {"path": None if src is None else str(src), "n": len(extra)}
        records: list[dict] = []
        if cfg.loss in SRT_PHASE:
            experiences = {it.exp_id for it in items}
            records = srt_records(rt, ctx.gen, items, cfg.srt_failures_per_task)
            lines = list(self._trainer("srt_examples")(records, reasoning_effort=self.effort))
            lines += [e.to_dict() for e in selected if e.id not in experiences]  # no experience: generation only
        else:
            lines = [e.to_dict() for e in selected]
        lines += [e.to_dict() for e in extra]
        clean = _clean_lines(lines, rt)
        if self.select_params.get("retention_bank") and self.select_params.get("retain_mix"):
            from rsi.pipeline.select import retention_minimum

            prefix = f"retain-mix:{self.select_params['retention_bank']}:"
            retained = len({row["id"] for row in clean if str(row.get("id", "")).startswith(prefix)})
            minimum = retention_minimum(len(clean) - retained, float(self.select_params["retain_mix"]))
            if (retained < max(1, minimum) or len(clean) != len(lines)
                    or self.params.get("max_steps") is not None):
                raise StageFailure("fixed retention comparison requires every selected example and complete epochs")
            info["retention_examples"] = retained
        if cfg.loss in SRT_PHASE:
            info.update(n_srt_records=len(records),
                        n_revision=sum(str(d.get("id", "")).endswith(":rev") for d in clean))
        elif not extra and not changed and len(clean) == len(lines):
            return rt.artifacts.get_path(self.inp.selected_set_ref), info  # the selected set as SELECT wrote it
        path = ctx.work_dir / "data" / "sft_examples.jsonl"
        _write_lines(path, clean)
        return path, {**info, "n_examples": len(clean)}

    def _sft(self, selected: Sequence[SFTExample], items: Sequence[ro.Item], current: _Adapter | None,
             phases: list[dict], changed: bool) -> _Adapter:
        ctx, out_dir = self.ctx, self.ctx.work_dir / "sft"

        def fn() -> dict:
            path, info = self._sft_examples(selected, items, changed)
            ctx.budget.check(gpu_s=float(self.params.get("est_gpu_s", 0.0)))
            kw = ({k: self.params[k] for k in PASS_THROUGH if k in self.params} | self._shared(current)
                  | trainer_options(self.params))
            if kw.get("max_batch_tokens") is None:
                kw["max_batch_tokens"] = SFT_MAX_BATCH_TOKENS
            lane = int(self.select_params.get("long_lane_max_seq_len", 0) or 0)
            if lane > int(kw.get("max_seq_len", 4096)):  # SELECT kept long examples for the long-sequence lane
                kw["max_seq_len"] = lane
            m = self._call("sft", path, out_dir, lr=self.inp.learning_rate, seed=ctx.seed, attention_only=True,
                           init_adapter=None if current is None else current.peft, **kw)
            if info.get("retention_examples") and m.get("n_dropped_too_long", 0):
                raise StageFailure("incomplete fixed retention mix: SFT dropped examples")
            return {**m, "data": info}

        m = self.steps.run("sft", fn, container="train")
        return self._trained("srt" if self.cfg.loss in SRT_PHASE else "sft", m, out_dir, phases)

    def _dapt(self, current: _Adapter | None, phases: list[dict]) -> _Adapter:
        """Continued pretraining (`rsi.train.dapt`) on the target domain's licensed training documents: the
        `train` role's documents (and tables, one JSON row per line) of trainable sources, checked like
        every trainer input (benchmarks, the domain's exclusion index). `train.params.dapt`: further
        `train_dapt` arguments (lr 1e-4, epochs 1, max_seq_len 2048, ...)."""
        rt, ctx, out_dir = self.rt, self.ctx, self.ctx.work_dir / "dapt"
        if rt.domain() is None:
            raise StageFailure(f"strategy train.params.loss={self.cfg.loss}: continued pretraining reads a target "
                               "domain's training documents; the run configuration names no domain")
        own = dict(self.params.get("dapt") or {})
        own.pop("est_gpu_s", None)  # read by `estimate_train_gpu_s`, not a trainer argument

        def fn() -> dict:
            docs = []
            for m in rt.domain_materials("train"):
                if m.kind == "document" and (m.text or "").strip():
                    docs.append({"id": m.id, "text": m.text})
                elif m.kind == "table" and m.rows:
                    docs.append({"id": m.id, "text": "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True)
                                                               for r in m.rows)})
            docs = _clean_lines(docs, rt)
            if not docs:
                raise StageFailure(f"domain {rt.domain()[0].id}: no training document to continue pretraining on")
            path = ctx.work_dir / "dapt_documents.jsonl"
            _write_lines(path, docs)
            lr = float(own.pop("lr", 1e-4)) * self.inp.lr_scale
            kw = self._shared(current) | trainer_options(self.params) | own
            m = self._call("dapt", path, out_dir, lr=lr, seed=ctx.seed, attention_only=True,
                           init_adapter=None if current is None else current.peft, **kw)
            return {**m, "data": {"n_documents": len(docs)}}

        m = self.steps.run("dapt", fn, container="train")
        return self._trained("dapt", m, out_dir, phases)

    # ---------------------------------------------------------------- rounds

    def _model(self, adapter: _Adapter | None) -> str:
        return self.rt.config.base_model if adapter is None else adapter_name(adapter.sha)

    def _label(self, adapter: _Adapter | None, start: _Adapter | None) -> str:
        """`Attempt.ckpt` of samples: the student's checkpoint, plus the adapter once it has been trained on."""
        if adapter is None or (start is not None and adapter.sha == start.sha):
            return self.student_ckpt
        return f"{self.student_ckpt}+{adapter_name(adapter.sha)}"

    def _serve(self, adapter: _Adapter | None) -> None:
        if adapter is None:
            self.rt.ensure_served(base=True)
        else:
            self.rt.ensure_served(adapter_hashes=[adapter.sha])

    def _rollouts(self, r: int, kind: str, items: Sequence[ro.Item], current: _Adapter | None,
                  start: _Adapter | None, may_reuse: bool) -> dict:
        cfg, rt, ctx = self.cfg, self.rt, self.ctx
        name, d = f"r{r}.rollouts", ctx.work_dir / "rounds" / f"r{r}"
        reuse = None
        if may_reuse and not self.steps.done(name):  # the STUDENT stage's samples, while they are on-policy
            reuse = ro.student_samples(rt, ctx.gen, items, cfg.rollouts_per_task,
                                       None if current is None else current.sha, rt.standard,
                                       need_verdicts=kind == "grpo")
        ran: list[bool] = []

        def fn() -> dict:
            ran.append(True)
            if reuse is not None:
                samples = reuse
            else:
                self._serve(current)
                samples = ro.sample_rollouts(
                    rt, ctx, model=self._model(current), ckpt=self._label(current, start),
                    tasks=[it.task for it in items], k=cfg.rollouts_per_task, config=rt.standard,
                    seed=derive_seed(ctx.seed, "round", r), verify=kind == "grpo", cache_dir=d / "samples",
                    family_loop=True)
            left: Counter[str] = Counter()
            if kind == "grpo":
                lines = ro.grpo_rollouts(items, samples, effort=self.effort, round_no=r,
                                         b_std=rt.standard.max_tokens, lambda_len=cfg.lambda_len, left_out=left)
            else:
                lines = [x.to_dict() for x in ro.opsd_rollouts(
                    items, samples, effort=self.effort, round_no=r, privileged_reasoning=cfg.privileged_reasoning,
                    left_out=left)]
            # the samples are the student's own text (the STUDENT stage's or new ones): checked against the
            # benchmarks before the trainer can read them; GRPO's groups are judged on what is left
            lines = _clean_lines(lines, rt)
            _write_lines(d / "rollouts.jsonl", lines)
            judged = [s for s in samples if s["passed"] is not None]
            return {"path": str((d / "rollouts.jsonl").relative_to(ctx.work_dir)), "n_rollouts": len(lines),
                    "n_samples": len(samples), "n_tasks": len({s["task_id"] for s in samples}),
                    "n_truncated": sum(not s["complete"] for s in samples),
                    "n_episodes": sum(bool(s.get("turns")) for s in samples),
                    "left_out": dict(sorted(left.items())),
                    "pass_rate": round(sum(s["passed"] for s in judged) / len(judged), 6) if judged else None,
                    "mixed_groups": ro.mixed_groups(lines) if kind == "grpo" else None,
                    "source": "student_stage" if reuse is not None else "sampled", "model": self._model(current)}

        res = self.steps.run(name, fn, container=None if reuse is not None else "dev")
        if not ran and res.get("n_rollouts") and not self.steps.done(f"r{r}.train"):
            # written by an earlier call (a resumed stage, an older version, a benchmark registered since):
            # checked again before the trainer reads it, and the GRPO groups judged again on what is left
            path = ctx.work_dir / res["path"]
            lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
            clean = _clean_lines(lines, rt)
            if len(clean) != len(lines):
                _write_lines(path, clean)
                res = {**res, "n_rollouts": len(clean),
                       "mixed_groups": ro.mixed_groups(clean) if kind == "grpo" else None}
        if res.get("left_out"):
            self.notes.append(f"round {r}: {sum(res['left_out'].values())} of {res['n_samples']} samples became no "
                              f"{kind} record: " + ", ".join(f"{n} {why}" for why, n in res["left_out"].items()))
        return res

    def _round_train(self, r: int, kind: str, roll: Mapping[str, Any], current: _Adapter | None,
                     teacher: _Adapter | None) -> dict:
        """`teacher`: the OPSD teacher's weights for this round (None: the base model)."""
        cfg, ctx = self.cfg, self.ctx

        def fn() -> dict:
            kw = self._shared(current) | trainer_options(self.params) | dict(self.params.get(kind) or {})
            lr = float(kw.pop("lr")) * self.inp.lr_scale if "lr" in kw else self.inp.learning_rate
            if kind == "opsd":
                kw.setdefault("top_k", cfg.top_k)
                kw["teacher_adapter"] = None if teacher is None else teacher.peft
                if cfg.teacher_cache:
                    kw["teacher_cache_dir"] = ctx.work_dir / "teacher_cache"
            try:
                return self._call(kind, ctx.work_dir / roll["path"], ctx.work_dir / "rounds" / f"r{r}" / "train",
                                  steps=cfg.steps_per_round, lr=lr, seed=derive_seed(ctx.seed, "round", r),
                                  attention_only=True, init_adapter=None if current is None else current.peft, **kw)
            except ValueError as e:
                if type(e).__name__ != "NoLearningSignal":  # rsi.train.grpo: every group has equal rewards
                    raise
                return {"no_signal": str(e)}

        return self.steps.run(f"r{r}.train", fn, container="train")

    def _probe(self, r: int, adapter: _Adapter | None, start: _Adapter | None) -> float:
        cfg, rt, ctx = self.cfg, self.rt, self.ctx
        if rt.domain() is not None:  # the specialised target: the domain's train_dev set, not procedural tasks
            return self._domain_probe(r, adapter, start)

        def fn() -> dict:
            self._serve(adapter)
            tasks = ro.probe_tasks(derive_seed(ctx.seed, "probe"), cfg.probe_items_per_template)
            seeds = [derive_seed(ctx.seed, "probe-infer", i) for i in range(cfg.probe_seeds)]
            return ro.run_probe(rt, ctx, model=self._model(adapter), ckpt=self._label(adapter, start), tasks=tasks,
                                seeds=seeds)

        return float(self.steps.run(f"r{r}.probe", fn, container="dev")["accuracy"])

    def _domain_probe(self, r: int, adapter: _Adapter | None, start: _Adapter | None) -> float:
        """Accuracy of the round's adapter on the domain's train_dev set (`rsi.pipeline.domain_dev`: the
        operator's items of that role and tasks the generation's proposer wrote from its materials, made
        once per stage execution), with the accuracy per skill in the sub-step's record."""
        from rsi.pipeline import domain_dev

        cfg, rt, ctx = self.cfg, self.rt, self.ctx

        def fn() -> dict:
            path = ctx.work_dir / "domain_dev" / "train_dev_tasks.jsonl"
            built = domain_dev.build_tasks(rt, ctx, "train_dev", n_calls=cfg.domain_dev_calls,
                                           proposer_ckpt=rt.role_ckpt(ctx, "proposer"), path=path,
                                           seed=derive_seed(ctx.seed, "train_dev"))
            tasks = domain_dev.load_tasks(path)
            if not tasks:
                raise StageFailure("the domain's train_dev set has no task to pick rounds on: give the profile "
                                   "train_dev material (splits.train_dev), raise train.params.domain_dev_calls, or "
                                   "train one round (train.params.rounds: 1)")
            self._serve(adapter)
            seeds = [derive_seed(ctx.seed, "probe-infer", i) for i in range(cfg.probe_seeds)]
            res = domain_dev.evaluate(rt, ctx, model=self._model(adapter), ckpt=self._label(adapter, start),
                                      tasks=tasks, seeds=seeds)
            return {**domain_dev.summary(res), "set": "domain:train_dev", "built": built}

        return float(self.steps.run(f"r{r}.probe", fn, container="dev")["accuracy"])

    def _rounds(self, items: Sequence[ro.Item], start: _Adapter | None, current: _Adapter | None,
                phases: list[dict]) -> tuple[_Adapter, dict]:
        cfg = self.cfg
        kind = ROUND_TRAINER[cfg.loss]
        if not items:
            raise StageFailure(f"strategy train.params.loss={cfg.loss} needs experiences of the registry, and "
                               "none of the examples to train on is one")
        probing = cfg.rounds > 1  # with one round there is nothing to choose between and nothing to stop
        candidates: list[_Adapter] = []  # what the stage may return, with one probe score each when probing
        scores: list[float] = []
        info: dict[str, Any] = {"trainer": kind, "rounds": [], "stopped": "all rounds done"}
        # OPSD's teacher: the frozen weights of generation g, or (teacher_sync_steps) the student as it
        # was at the last sync point; the count of updates is a function of the recorded rounds, so a
        # resumed stage reconstructs the same teacher for every round.
        sync = cfg.teacher_sync_steps if kind == "opsd" else None
        teacher, updates = (start if sync is None else current), 0
        if sync is not None:
            info["teacher_sync_steps"] = sync
        if phases:  # the sft phase's adapter is a result too
            candidates.append(current)
            if probing:
                scores.append(self._probe(0, current, start))
        skipped = False
        for r in range(1, cfg.rounds + 1):
            # After a round that had nothing to learn from, the same samples would say the same again.
            roll = self._rollouts(r, kind, items, current, start, may_reuse=not skipped)
            m = None
            if roll["n_rollouts"] == 0:
                why = "no sample with any text"
            elif roll["mixed_groups"] == 0:
                why = "every task's samples have the same reward"
            else:
                m = self._round_train(r, kind, roll, current, teacher)
                why = m.get("no_signal")
            if why is not None:  # not a failure: the round is skipped and the next one samples again
                skipped = True
                info["rounds"].append({"round": r, "rollouts": dict(roll), "skipped": why})
                continue
            current = self._trained(f"r{r}", m, self.ctx.work_dir / "rounds" / f"r{r}" / "train", phases)
            candidates.append(current)
            info["rounds"].append({"round": r, "rollouts": dict(roll), "adapter_hash": current.sha,
                                   **({"teacher_adapter": None if teacher is None else teacher.sha}
                                      if kind == "opsd" else {})})
            updates += cfg.steps_per_round
            if sync is not None and updates % sync == 0:
                teacher = current
            if probing:
                scores.append(self._probe(r, current, start))
                if cfg.early_stop and ro.stop_after(scores, cfg.patience):
                    info["stopped"] = f"round {r}: no better probe score for {cfg.patience} round(s) (early_stop)"
                    break
        if not candidates:
            raise StageFailure(f"TRAIN ({cfg.loss}) produced no adapter: " + "; ".join(
                f"round {x['round']}: {x['skipped']}" for x in info["rounds"]))
        # the result is the latest weights (what training goes on from); the best probe is a record beside it
        last = candidates[-1]
        best = candidates[ro.best_round(scores)] if probing else last
        info.update(probe_scores=scores if probing else None, best_adapter=last.sha, last_adapter=last.sha,
                    best_probe_adapter=best.sha, best_probe_round=ro.best_round(scores) if probing else None)
        return last, info

    # ---------------------------------------------------------------- result

    def _finish(self, start: _Adapter | None, best: _Adapter, phases: list[dict], rounds: dict | None,
                selection: dict | None) -> TrainOutput:
        rt, ctx, inp = self.rt, self.ctx, self.inp
        master_hash, served_hash = checkpoint_hashes(rt.config.base_model, best.sha, best.peft.parent / "vllm")
        phase = next(p for p in phases if p["adapter_hash"] == best.sha)
        if not ctx.replay:
            gpu_s, tokens = self.steps.usage()
            write_json_atomic(rt.adapter_dir(best.sha) / "train_record.json", {
                "gen": ctx.gen, "adapter_hash": best.sha, "parent_ckpt": inp.parent_ckpt,
                "student_ckpt": self.student_ckpt, "parent_adapter_hash": None if start is None else start.sha,
                "selected_set_ref": inp.selected_set_ref, "learning_rate": inp.learning_rate,
                "lr_scale": inp.lr_scale, "seed": ctx.seed, "strategy_id": ctx.strategy_id,
                "code_version": ctx.code_version, "loss": self.cfg.loss, "master_hash": master_hash,
                "served_hash": served_hash, "train_gpu_s": gpu_s, "train_tokens": tokens,
                "substeps": self.steps.names(), "metrics": phase["metrics"],
                "phases": [{k: v for k, v in p.items() if k != "metrics"} for p in phases], "rounds": rounds,
                "selection": None if selection is None else {
                    k: v for k, v in selection.items() if k not in ("ids", "scores", "selected", "rank")},
                "notes": self.notes})
        return TrainOutput(adapter_hash=best.sha, adapter_path=f"{adapter_rel(best.sha)}/peft",
                           distill_kind=DistillKind.self_, n_steps=sum(p["steps"] for p in phases),
                           final_loss=phase["loss_last"], master_hash=master_hash, served_hash=served_hash)
