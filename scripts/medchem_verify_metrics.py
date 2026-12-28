"""Read-only evidence for the two isolated, one-step native training runs."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from rsi.continuous.experiments import fingerprint
from rsi.continuous.ledger import Ledger
from scripts.continuous_archive import KEY, validate
from scripts.continuous_reader import ledger_reader

PROFILE = "native-outcome-and-kd-v4"
BATCH = 16
ORIGINS = {"reference", "self", "proposal", "review", "revision"}
QUEUE_REASONS = {
    "admitted",
    "capacity",
    "category_quota",
    "component_disabled",
    "difficulty",
    "disabled",
    "duplicate",
    "excluded",
    "first_update",
    "invalid",
    "processor_unavailable",
    "proposal_quota",
    "protected_quota",
    "recent_drawing",
    "recovery_disabled",
    "reference_overflow",
    "reverification_failed",
    "review_quota",
    "rotation",
    "skill_quota",
    "source_collision",
    "turn_quota",
}


def _example_key(example):
    # Task.digest and Example.key on the serialized MedChem record. Importing
    # those classes on a bare host would require Pydantic, PIL and RDKit.
    task = json.dumps(
        example["task"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    parts = [hashlib.sha256(task.encode()).hexdigest()[:16]]
    for field in ("answer", "reasoning", "privileged", "sampled_ids", "feedback"):
        parts.append(example[field])
    if example["native"] is not None:
        parts.append(example["native"])
    return fingerprint(parts)


def _training_counts(row, examples):
    metrics, audit = row["metrics"], row["audit"]
    origins, by_origin, totals = Counter(), Counter(), Counter()
    learned = []
    if (
        len(examples) != BATCH
        or list(map(_example_key, examples)) != row["ordered_ids"]
    ):
        raise ValueError("training examples differ from reserved batch")
    for ex, admission, detail in zip(
        examples, audit["admissions"], metrics["per_example"], strict=True
    ):
        task = ex["task"]
        origin = admission["origin"]
        if (
            origin not in ORIGINS
            or admission["source_id"] != task["group_id"]
            or admission["task_id"] != task["task_id"]
        ):
            raise ValueError("inconsistent training admission")
        origins[origin] += 1
        if ex["native"]:
            trials = ex["native"]["trials"]
            totals["native_examples"] += 1
            totals["native_draws"] += len(trials)
            totals["invalid_draws"] += sum(not t["valid"] for t in trials)
            all_failed = not any(t["exact"] for t in trials)
            totals["all_failed"] += int(all_failed)
            totals["training_failed"] += int(
                admission.get("training_failed", all_failed)
            )

        # A queued draw or a generated thought need not survive token
        # validation, teacher checks or OOM fallback in the final backward.
        components = detail.get("reasoning_components", {})
        thinking = 0
        for name, part in components.items():
            size = part["tokens"]
            if (
                name not in ("pair", "kd")
                or type(size) is not int
                or size <= 0
                or not 0 < part["weight"] < math.inf
            ):
                raise ValueError("invalid reasoning component")
            thinking += size
            totals[name + "_examples"] += 1
            totals[name + "_tokens"] += size
        if thinking != detail["thinking_tokens"] or (thinking and not ex["native"]):
            raise ValueError("invalid trained reasoning token count")
        if thinking:
            learned.append(task["group_id"])
            by_origin[origin] += 1
    tokens = totals["pair_tokens"] + totals["kd_tokens"]
    if (
        origins != row["counts"]
        or learned != metrics["native_learned"]
        or len(learned) != metrics["thinking_examples"]
        or tokens != metrics["thinking_tokens"]
        or any(
            totals[k] != metrics.get(k, 0)
            for k in ("pair_tokens", "pair_examples", "kd_tokens", "kd_examples")
        )
    ):
        raise ValueError("training totals disagree with per-example evidence")
    reasons = Counter(event["reason"] for event in audit["queue_events"])
    if reasons != audit["queue_reasons"] or reasons.keys() - QUEUE_REASONS:
        raise ValueError("inconsistent training queue counts")
    return {
        "counts": dict(origins),
        "learned_by_origin": dict(by_origin),
        "queue_reasons": dict(reasons),
        "native_learned": len(learned),
        "reasoning_tokens": tokens,
        **{
            k: totals[k]
            for k in (
                "native_examples",
                "native_draws",
                "invalid_draws",
                "all_failed",
                "training_failed",
            )
        },
    }


def _summary(root, row, examples):
    metrics = row["metrics"]
    if (
        row["recipe"]["native_learning"] is not True
        or row["loss_profile"] != PROFILE
        or metrics["loss_profile"] != PROFILE
        or metrics["step"] != row["step"]
        or metrics["steps"] != 1
        or metrics["examples"] != BATCH
    ):
        raise ValueError("expected a single native v4 update on 16 examples")
    summary = _training_counts(row, examples)
    for name in ("loss", "grad_norm", "parameter_delta_l2"):
        value = metrics[name]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or (name != "loss" and value <= 0)
        ):
            raise ValueError(f"invalid training {name}")
        summary[name] = value

    # Hash the on-disk adapter and Adam state without deserializing tensors.
    binding = validate(root / "ckpt" / row["key"], row, full=True)
    metadata = binding["metadata"]
    if (
        binding["ordered_ids"] != row["ordered_ids"]
        or binding["metrics"] != metrics
        or binding["examples"] != BATCH
        or binding["dropped"] != 0
        or metadata["batch"] != row["key"]
        or any(
            metadata[k] != row[k]
            for k in (
                "generation",
                "identity",
                "recipe",
                "reference_key",
                "loss_profile",
            )
        )
    ):
        raise ValueError("checkpoint does not match committed training batch")
    for name in (
        "tokens",
        "answer_tokens",
        "train_s",
        "peak_vram_gb",
        "peak_vram_reserved_gb",
        "trace_weight",
        "pair_examples",
        "pair_tokens",
        "pair_weight",
        "pair_loss",
        "kd_examples",
        "kd_tokens",
        "kd_weight",
        "kd_loss",
        "kd_same_weights",
        "kd_unavailable",
        "native_prompt_too_long",
        "kd_oom_fallback",
        "pair_oom_fallback",
        "numeric_distance_oom_fallback",
        "discarded_turns",
        "windowed_examples",
        "cot_conditioned_examples",
        "reference_damped_examples",
        "pair_beta",
        "reference_ce_scale",
        "weight_decay",
    ):
        value = metrics.get(name, 0)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid training {name}")
        summary[name] = value
    return {
        **{k: row[k] for k in ("step", "generation", "key", "parent")},
        "peft": metrics["peft"],
        "examples": BATCH,
        "dropped": binding["dropped"],
        "native_learning": True,
        "oom_retry": metrics["oom_retry_index"] is not None,
        **summary,
    }


def training_summary(root: Path, step: int) -> dict:
    """Verify every commit from M0 to the stopped tip, returning only tip statistics."""
    if type(step) is not int or step not in (1, 2):
        raise ValueError("expected verification step 1 or 2")
    with ledger_reader(root / "state/ledger.db") as db:
        db.execute("BEGIN")
        if db.execute("SELECT 1 FROM pending").fetchone():
            raise ValueError("pending training reservation")
        state = json.loads(db.execute("SELECT body FROM run WHERE id=1").fetchone()[0])
        rows = db.execute(
            "SELECT step,key,parent,generation,ended,body FROM steps ORDER BY step LIMIT 3"
        ).fetchall()
        if len(rows) != step:
            raise ValueError("unexpected number of training commits")
        parent, epoch, peft = "M0", None, None
        for n, (index, key, previous, generation, ended, body) in enumerate(rows, 1):
            row = json.loads(body)
            boundary = row["state"]
            if (
                not KEY.fullmatch(key)
                or (index, previous, generation, ended) != (n, parent, n, 1)
                or (row["step"], row["key"], row["generation"]) != (n, key, n)
                or row["parent"] != parent
                or row["reference_key"] != parent
                or row["ended"] is not True
                or row["identity"] != state["identity"]
                or "experiment" in row
                or row["metrics"]["peft"] == peft
                or boundary["latest"] != key
                or boundary["generation_start"] != key
                or boundary["identity"] != state["identity"]
                or boundary["step"] != n
                or boundary["completed"] != n
                or boundary["target"] != n
                or boundary["within"] != 0
                or not boundary["epoch"]
                or boundary["epoch"] == epoch
                or boundary["recipe"] != row["recipe"]
                or boundary["metrics"] != row["metrics"]
            ):
                raise ValueError(f"inconsistent training chain at step {n}")
            summary = _summary(root, row, Ledger.read_training_examples(db, n))
            parent, epoch, peft = key, boundary["epoch"], summary["peft"]
        if state != boundary:
            raise ValueError("training state differs from committed tip")
        return summary
