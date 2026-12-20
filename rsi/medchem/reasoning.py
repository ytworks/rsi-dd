"""Keep Inkling's native opening policy while learning verified MedChem turns."""

from __future__ import annotations

from dataclasses import replace

from rsi.train import _runtime as rt
from rsi.train.data import CONTENT_TEXT, CONTENT_THINKING, MESSAGE_MODEL

from . import train
from .turns import verified_turn

PROFILE = "m0-opening-and-verified-turns-v1"
# These are per-example masses, independent of JSON length and number of windows.
OPENING = 0.10
TRACE = 0.40


def learning_rate(nominal):
    # Keep the relative search space in the meta trial, reduce the actual step
    # size when transitioning a live AdamW state to a different loss.
    return nominal * 0.3


def target(proc, verified):
    """Only accept a raw trajectory attached to the same verified final answer."""
    turn = verified_turn(proc, verified) if verified.task.kind == "medchem" else None
    if turn is not None:
        ids, n = turn
        return replace(verified, sampled_ids=ids), n
    return replace(verified, reasoning=None, sampled_ids=None), 0


def partition(size, thinking):
    """Return masses on the opening, thinking and final text respectively."""
    import torch

    # [model, thinking, ...thought..., end, model, text, ...answer..., end, eos]
    # or [model, text, ...answer..., end, eos]. No empty thinking block is inserted.
    start = 2
    end = 3 + thinking if thinking else start
    if thinking < 0 or size <= end:
        raise ValueError("invalid turn layout")
    weights = torch.empty(size, dtype=torch.float32)
    weights[:start] = OPENING / start
    trace = TRACE if thinking else 0.0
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


def window_loss(model, student, weights, prior, offset):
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
    return train.positions(model, student, weighted_loss, extra).sum(), n
