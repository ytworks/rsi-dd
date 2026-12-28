"""Whole-trace preference gradients from independent, scored native turns."""

from __future__ import annotations

from dataclasses import replace

from rsi.train import _runtime as rt
from rsi.train import heads

from . import train
from .common import dumps
from .trace_candidates import Plan, select
from .turns import verified_layout


def validated_trials(proc, ex, *, answers=False):
    """Bind sampled IDs to the exact answer, prompt, images and verifier result."""
    from .blind import trial_valid

    trials = []
    if not ex.native or (ex.task.kind != "medchem" and not answers):
        return trials
    seen = set()
    for trial in ex.native["trials"]:
        try:
            if answers and not trial["exact"]:
                continue
            if not trial["valid"] or not trial_valid(ex.task, trial):
                continue
            proposed = replace(
                ex,
                answer=trial["answer"],
                reasoning=trial["reasoning"],
                sampled_ids=trial["sampled_ids"],
                native=None,
            )
            turn = verified_layout(proc, proposed)
            if turn is None or turn.ids != trial["sampled_ids"]:
                continue
            if not answers and not turn.thinking:
                continue
            if trial["seed"] in seen:
                continue
            seen.add(trial["seed"])
            trials.append(
                {**trial, "thinking": turn.thinking, "answer_start": turn.answer_start}
            )
            if answers:
                break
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


def admit_answer(proc, ex):
    """Select the first independently correct, token-verified response in draw order."""
    if ex.native["answer_source"] is None:
        return ex
    trials = validated_trials(proc, ex, answers=True)
    if not trials:
        raise ValueError("no verifiable sampled answer")
    trial = trials[0]
    return replace(
        ex,
        task=ex.task.model_copy(update={"proposer_ckpt": trial["checkpoint"]}),
        answer=trial["answer"],
        native=dict(ex.native, answer_source=trial["response_hash"]),
    )


def _verified_answer_trial(proc, ex, cfg):
    """Revalidate the reserved response and return its verified trial record."""
    from .blind import trial_valid
    from .native_io import policy_hash

    native = ex.native
    if (
        not isinstance(native, dict)
        or not isinstance(native.get("trials"), list)
        or not native["trials"]
        or any(not isinstance(t, dict) for t in native["trials"])
    ):
        raise ValueError("malformed native trial record")
    # Older reservations nominated the first exact draw implicitly. A missing
    # ID stream for that draw must never turn it into a rendered label.
    trials = native["trials"]
    first = next((t for t in trials if t.get("exact")), None)
    comparison = native.get("comparison_only") is True
    if first is None or comparison:
        if (
            ex.task.kind != "medchem"
            or native.get("answer_source") is not None
            or ex.answer != dumps(ex.task.verifier_spec["expected"])
            or any(not trial_valid(ex.task, t) for t in trials)
            or comparison
            and [t["role"] for t in trials] != ["student", "teaching"]
        ):
            raise ValueError("non-reference native label")
        return None
    source = native.get("answer_source", first.get("response_hash"))
    trials = validated_trials(proc, ex, answers=True)
    if (
        not trials
        or trials[0]["response_hash"] != source
        or trials[0]["answer"] != ex.answer
        or (
            "answer_source" in native
            and trials[0]["checkpoint"] != ex.task.proposer_ckpt
        )
        or trials[0]["inference_config_hash"] != policy_hash(cfg, ex.task.kind)
    ):
        raise ValueError("unverified sampled answer")
    return trials[0]


def answer_ids(proc, ex, cfg):
    """Revalidate the reserved response and slice its sampled final message only."""
    trial = _verified_answer_trial(proc, ex, cfg)
    return None if trial is None else trial["sampled_ids"][trial["answer_start"] :]


def conditioned_answer_turn(proc, ex, cfg):
    """Revalidate the reserved response and keep its sampled thinking context."""
    trial = _verified_answer_trial(proc, ex, cfg)
    return None if trial is None else (trial["sampled_ids"], trial["answer_start"])


def plan(proc, ex, *, policy=None) -> Plan:
    """Compare the largest genuine credit gap. Use draw order for tied candidates."""
    trials = validated_trials(proc, ex)
    policy = policy or {}
    spec = ex.task.verifier_spec if ex.task.kind == "medchem" else {}
    return select(
        trials,
        ex.native.get("teacher") if ex.native else None,
        min_credit=policy.get("pair_min_credit", 0.0),
        min_gap=policy.get("pair_min_gap", 0.0),
        structure_shaping=bool(policy.get("structure_shaping", False)),
        estimation_threshold=policy.get("estimation_pass_threshold", 1.0),
        topic=spec.get("topic"),
        family=spec.get("family"),
        prefer_best_rollout=bool(policy.get("kd_prefer_best_rollout", False)),
    )


def reasoning_windows(encoded, trial, limit, *, include_end=False):
    """Exactly the native history up to each thought token. No final answer IDs."""
    import torch

    n = train.prompt_length(encoded)
    prompt = encoded["ids"][:, :n]
    size = trial["thinking"]
    extra = 1 if include_end else 0
    if size <= 0 or n + 2 >= limit:
        raise train.TooLong("no room for native reasoning after the prompt")
    labels = torch.tensor(trial["sampled_ids"][: size + 2 + extra], dtype=torch.long)
    branch = {
        **encoded,
        "ids": torch.cat((prompt, labels[None]), dim=1),
        "labels": labels,
        "cols": torch.arange(n - 1, n - 1 + len(labels)),
    }
    branch.pop("cot_prefix", None)
    branch.pop("prompt_len", None)
    remaining = size + extra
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


def backward(
    model,
    encoded,
    winner,
    loser,
    limit,
    scale,
    *,
    frozen=False,
    beta=1.0,
    gap=None,
    include_end=False,
):
    """Differentiate the global pair objective while retaining only one window.

    The first pass computes a scalar margin without retaining activations. Replay
    each student's window with its exact derivative. RNG replay makes both
    passes use the same dropout draws without allocating a second graph.
    """
    import torch

    if gap is None:
        gap = winner["credit"] - loser["credit"]
    extra = 1 if include_end else 0
    device = next(model.parameters()).device
    devices = [device] if device.type == "cuda" else []
    paths = (
        (winner, 1, winner["thinking"] + extra),
        (loser, -1, loser["thinking"] + extra),
    )
    with torch.no_grad(), rt.teacher_mode(model, frozen):
        reference = sum(
            sign * _mean_logp(model, batch, tokens)
            for trial, sign, tokens in paths
            for batch in reasoning_windows(
                encoded, trial, limit, include_end=include_end
            )
        )
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        student = sum(
            sign * _mean_logp(model, batch, tokens)
            for trial, sign, tokens in paths
            for batch in reasoning_windows(
                encoded, trial, limit, include_end=include_end
            )
        )
        margin = student - reference
        loss = preference(margin, gap, beta) * scale
        derivative = -gap * beta * torch.sigmoid(-beta * margin) * scale
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite preference loss")
    windows = 0
    for trial, sign, tokens in paths:
        for batch in reasoning_windows(encoded, trial, limit, include_end=include_end):
            (sign * derivative * _mean_logp(model, batch, tokens)).backward()
            windows += 1
    return loss.item(), windows
