"""Keep Inkling's native opening policy while learning verified MedChem turns."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from rsi.train import _runtime as rt
from rsi.train.data import CONTENT_TEXT, CONTENT_THINKING, MESSAGE_MODEL

from . import train
from .turns import forecast_evidence, verified_turn

PROFILE = "m0-opening-and-verified-turns-v1"
# These are per-example masses, independent of JSON length and number of windows.
OPENING = 0.10
TRACE = 0.40


def learning_rate(nominal):
    # Keep the relative search space in the meta trial, reduce the actual step
    # size when transitioning a live AdamW state to a different loss.
    return nominal * 0.3


def final_only(verified):
    """Remove the evidence instruction only after replay and token checks."""
    task = verified.task
    if "evidence_format" in task.verifier_spec and not task.verifier_spec.get(
        "visible_steps"
    ):
        from .structured_evidence import original

        task = original(task)
    return replace(verified, task=task, reasoning=None, sampled_ids=None)


def target(proc, verified):
    """Only accept a raw trajectory attached to the same verified final answer."""
    turn = (
        verified_turn(proc, verified)
        if verified.task.kind in {"medchem", "medchem_revision"}
        else None
    )
    if turn is not None:
        # A pending reservation bypasses queue replay. Validate at the loss
        # boundary without changing the reserved example IDs or its checksum.
        if verified.task.kind == "medchem":
            from .stream import _hidden

            if (
                _hidden(verified.task)
                and forecast_evidence(verified.task, verified.reasoning) <= 0
            ):
                return final_only(verified), 0
        ids, n = turn
        return replace(verified, sampled_ids=ids), n
    return final_only(verified), 0


def example_masses(examples, objective):
    """Mix equal per-example and equal per-group loss. Keep planners separate."""
    n = len(examples)
    if objective == "example":
        return [1 / n] * n
    if objective not in ("skill", "family"):
        raise ValueError("unknown weighting objective")

    def group(ex):
        spec = ex.task.verifier_spec
        if ex.task.kind == "medchem_plan":
            return "planner"
        return spec["skills"][0] if objective == "skill" else spec["family"]

    groups = list(map(group, examples))
    counts = Counter(groups)
    return [0.5 / n + 0.5 / (len(counts) * counts[g]) for g in groups]


def active_subset(params, targets):
    """Names of trainable projections for both optimization and gradient sampling."""
    if targets == "all":
        return set(params)
    allowed = {
        "qv": {"q_proj", "v_proj"},
        "attention": {"q_proj", "k_proj", "v_proj", "o_proj"},
    }
    if targets not in allowed:
        raise ValueError("unknown LoRA target set")
    # Inkling nests the gate under o_proj. Match the exact linear submodule
    # before the PEFT suffix, so attention never trains o_proj.gate_proj.
    selected = {f".self_attn.{p}.linear." for p in allowed[targets]}
    active = {name for name in params if any(p in "." + name for p in selected)}
    if len(active) == len(params) or not all(
        any(p in "." + name for name in active) for p in selected
    ):
        raise ValueError("unavailable LoRA subset")
    return active


def mask_gradients(params, targets):
    """Skip AdamW including momentum and weight decay outside the tested LoRA subset."""
    active = active_subset(params, targets)
    for name, param in params.items():
        if name not in active:
            param.grad = None
    return len(active)


def partition(size, thinking, trace_mass=TRACE):
    """Return masses on the opening, thinking and final text respectively."""
    import torch

    # [model, thinking, ...thought..., end, model, text, ...answer..., end, eos]
    # or [model, text, ...answer..., end, eos]. No empty thinking block is inserted.
    start = 2
    end = 3 + thinking if thinking else start
    if thinking < 0 or size <= end or not 0 < trace_mass < 1 - OPENING:
        raise ValueError("invalid turn layout")
    weights = torch.empty(size, dtype=torch.float32)
    weights[:start] = OPENING / start
    trace = trace_mass if thinking else 0.0
    if thinking:
        weights[start:end] = trace / (end - start)
    weights[end:] = (1 - OPENING - trace) / (size - end)
    return weights


def opening_policy(model, proc, encoded, thinking):
    """Frozen M0 distribution at both decisions. Never condition it on an answer."""
    import torch

    first, second = proc.tokenizer.convert_tokens_to_ids(
        [MESSAGE_MODEL, CONTENT_THINKING if thinking else CONTENT_TEXT]
    )
    if encoded["labels"][:2].tolist() != [first, second]:
        raise ValueError("unexpected Inkling assistant prefix")
    # Predict positions 0 and 1 from the user prompt and the model marker only.
    n = encoded["ids"].shape[1] - len(encoded["labels"])
    prefix = {**encoded, "ids": encoded["ids"][:, : n + 1], "cols": encoded["cols"][:2]}
    with torch.no_grad(), rt.teacher_mode(model, False):
        return train.positions(model, prefix, lambda z: z.float().softmax(-1), ())


def weighted_loss(logits, labels, weights, prior):
    """Forward KL for the opening instead of ever teaching a text-only decision."""
    import torch
    import torch.nn.functional as F

    n = len(prior)
    body = F.cross_entropy(logits[n:].float(), labels[n:], reduction="none")
    if n:
        anchor = F.kl_div(
            logits[:n].float().log_softmax(-1), prior, reduction="none"
        ).sum(-1)
        body = torch.cat((anchor, body))
    return body * weights


def window_loss(model, student, weights, prior, offset, *, pieces=None):
    device = next(model.parameters()).device
    labels = student["labels"].to(device)
    n = labels.numel()
    # heads.apply_at slices every extra independently. Only the first two
    # positions across the entire answer ever receive a nonempty prior.
    extra = (
        labels,
        weights[offset : offset + n].to(device),
        prior[offset : offset + n],
    )
    values = train.positions(model, student, weighted_loss, extra)
    if pieces is not None:
        pieces.append(values.detach())
    return values.sum(), n
