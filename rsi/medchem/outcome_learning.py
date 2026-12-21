"""Whole-trace preference gradients from independent, scored native turns."""

from __future__ import annotations

from dataclasses import dataclass, replace

from rsi.train import _runtime as rt
from rsi.train import heads

from . import train
from .turns import verified_turn


@dataclass(frozen=True)
class Plan:
    winner: dict | None = None
    loser: dict | None = None
    teacher: dict | None = None
    rollout: dict | None = None


def validated_trials(proc, ex):
    """Bind sampled IDs to the exact answer, prompt, images and verifier result."""
    from .blind import trial_valid

    trials = []
    if not ex.native or ex.task.kind != "medchem":
        return trials
    seen = set()
    for trial in ex.native["trials"]:
        try:
            if not trial["valid"] or not trial_valid(ex.task, trial):
                continue
            proposed = replace(
                ex,
                answer=trial["answer"],
                reasoning=trial["reasoning"],
                sampled_ids=trial["sampled_ids"],
                native=None,
            )
            turn = verified_turn(proc, proposed)
            if turn is None or turn[0] != trial["sampled_ids"]:
                continue
            if trial["seed"] in seen:
                continue
            seen.add(trial["seed"])
            trials.append({**trial, "thinking": turn[1]})
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            IndexError,
        ):
            continue
    return trials


def plan(proc, ex):
    """Compare the largest genuine credit gap. Use draw order for tied candidates."""
    trials = validated_trials(proc, ex)
    if not trials:
        return Plan()
    if len({(t["question_id"], t["inference_config_hash"]) for t in trials}) != 1:
        return Plan()
    teacher = next(
        (
            t
            for t in trials
            if t["checkpoint"] == ex.native.get("teacher")
            and t["exact"]
            and t["confirmed"]
            and t["role"] == "specialist"
            and t["checkpoint"] != "M0"
        ),
        None,
    )
    rollout = next((t for t in trials if t["role"] == "student"), teacher)
    pairs = (
        (a, b)
        for a in trials
        for b in trials
        if a["credit"] > b["credit"] and a["reasoning"] != b["reasoning"]
    )
    winner, loser = max(
        pairs, key=lambda ab: ab[0]["credit"] - ab[1]["credit"], default=(None, None)
    )
    return Plan(winner, loser, teacher, rollout if teacher else None)


def reasoning_windows(encoded, trial, limit):
    """Exactly the native history up to each thought token. No final answer IDs."""
    import torch

    prompt = encoded["ids"][:, : -len(encoded["labels"])]
    n = prompt.shape[1]
    size = trial["thinking"]
    if size <= 0 or n + 2 >= limit:
        raise train.TooLong("no room for native reasoning after the prompt")
    labels = torch.tensor(trial["sampled_ids"][: size + 2], dtype=torch.long)
    branch = {
        **encoded,
        "ids": torch.cat((prompt, labels[None]), dim=1),
        "labels": labels,
        "cols": torch.arange(n - 1, n - 1 + len(labels)),
    }
    remaining = size
    for i, (batch, _) in enumerate(train.training_windows(branch, None, limit)):
        if not i:
            batch = {**batch, "cols": batch["cols"][2:], "labels": batch["labels"][2:]}
        remaining -= len(batch["labels"])
        yield batch
    if remaining:
        raise RuntimeError("incomplete native reasoning supervision")


def preference(margin, gap, beta=1.0):
    """Loss on the difference of length-normalized policy-to-reference log ratios."""
    import torch.nn.functional as F

    if not 0 < gap <= 1 or not beta > 0:
        raise ValueError("invalid preference coefficients")
    return -gap * F.logsigmoid(beta * margin)


def _mean_logp(model, batch, size):
    targets = batch["labels"].to(next(model.parameters()).device)
    return -train.positions(model, batch, heads.nll, (targets,)).sum() / size


def backward(model, encoded, winner, loser, limit, scale, *, frozen=False, beta=1.0):
    """Differentiate the global pair objective while retaining only one window.

    The first pass computes a scalar margin without retaining activations. Replay
    each student's window with its exact derivative. RNG replay makes both
    passes use the same dropout draws without allocating a second graph.
    """
    import torch

    gap = winner["credit"] - loser["credit"]
    device = next(model.parameters()).device
    devices = [device] if device.type == "cuda" else []
    paths = ((winner, 1), (loser, -1))
    with torch.no_grad(), rt.teacher_mode(model, frozen):
        reference = sum(
            sign * _mean_logp(model, batch, trial["thinking"])
            for trial, sign in paths
            for batch in reasoning_windows(encoded, trial, limit)
        )
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        student = sum(
            sign * _mean_logp(model, batch, trial["thinking"])
            for trial, sign in paths
            for batch in reasoning_windows(encoded, trial, limit)
        )
        margin = student - reference
        loss = preference(margin, gap, beta) * scale
        derivative = -gap * beta * torch.sigmoid(-beta * margin) * scale
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite preference loss")
    windows = 0
    for trial, sign in paths:
        for batch in reasoning_windows(encoded, trial, limit):
            (sign * derivative * _mean_logp(model, batch, trial["thinking"])).backward()
            windows += 1
    return loss.item(), windows
