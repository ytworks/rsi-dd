"""A long-lived MedChem optimizer. Training snapshots do not depend on serving.

One train_step consumes one ordered batch, irrespective of the number of
windows. The caller owns the batch cursor and the single-writer lease. It
commits that cursor only after this module has published the whole snapshot.
The export and verification functions can run in the CPU-only image.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

from rsi.train import _runtime as rt

from . import field_loss, numeric_loss, reasoning, trace_objective, train
from .common import MODEL_REV, TRAIN_REV, digest, read, sha, version, write
from .gradient_audit import GradientAudit, format_key
from .gradient_probe import GradientProbe
from .inference import validate_key
from .tasks import MedChemScorer, unique


class InvalidExample(ValueError):
    """Zero-based index of a rejected example. No update was committed."""

    def __init__(self, index, reason, *, numeric_aux=False, prose_aux=False):
        self.index = index
        self.numeric_aux = numeric_aux
        self.prose_aux = prose_aux
        super().__init__(f"example {index}: {reason}")


def _training_config(cfg):
    # A changed request for the duration of a run must not reset AdamW.
    return digest(
        {
            k: cfg.get(k)
            for k in (
                "rank",
                "max_seq_len",
                "grad_accum",
                "top_k",
                "effort",
                "plan_effort",
                "max_grad_norm",
                "seed",
                "weight_decay",
            )
        }
    )


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(staging, target):
    for folder, _, files in os.walk(staging, topdown=False):
        for file in files:
            _sync(Path(folder) / file)
        _sync(folder)
    os.rename(staging, target)
    _sync(target.parent)


def verify_checkpoint(root, key, cfg, *, optimizer=True):
    """Verify local training files without deserializing tensors or reading vLLM."""
    validate_key(key)
    folder = Path(root) / key
    record = read(folder / "train_binding.json")
    fingerprint = record.pop("manifest_hash", None)
    if (
        fingerprint != digest(record)
        or record["format"] != 1
        or record["key"] != key
        or record["train_revision"] != TRAIN_REV
        or record["model_revision"] != MODEL_REV
        or record["training_config"] != _training_config(cfg)
        or record["peft_config"] != sha(folder / "adapter/adapter_config.json")
        or record["peft"] != rt.tensors_sha256(folder / "adapter")
        or (optimizer and record["optimizer"] != sha(folder / "optimizer.pt"))
    ):
        raise ValueError(f"invalid training checkpoint {key}")
    record["manifest_hash"] = fingerprint
    return record


def export_adapter(root, key, cfg):
    """Create or repair the derived serving files. Never mutate a training file."""
    record = verify_checkpoint(root, key, cfg, optimizer=False)
    folder = Path(root) / key
    dst = folder / "vllm"
    spec = train.AdapterSpec(rank=cfg["rank"])
    with (folder / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            served = read(folder / "serve_binding.json")
            if (
                served["manifest_hash"] == record["manifest_hash"]
                and served["served_config"] == sha(dst / "adapter_config.json")
                and served["served"]
                == train.check_file(dst / "adapter_model.safetensors", spec).sha256
            ):
                if (
                    not (folder / "binding.json").exists()
                    or read(folder / "binding.json") != served
                ):
                    write(folder / "binding.json", served)
                return served
        except (OSError, ValueError, KeyError, TypeError):
            pass
        with tempfile.TemporaryDirectory(dir=folder, prefix=".serve-") as tmp:
            staging = Path(tmp) / "converted"
            train.convert(folder / "adapter", staging)
            checked = train.check_file(staging / "adapter_model.safetensors", spec)
            served = {
                **record,
                "served_config": sha(staging / "adapter_config.json"),
                "served": checked.sha256,
            }
            if dst.exists():
                os.rename(dst, Path(tmp) / "old")
            _publish(staging, dst)
            write(folder / "serve_binding.json", served)
            write(folder / "binding.json", served)  # original Fleet contract
            _sync(folder)
    return served


def _rng_state():
    # Keep the archive loadable with weights_only=True (no numpy pickle types).
    rng = rt._rng_state()
    if "numpy" in rng:
        name, keys, *args = rng["numpy"]
        rng["numpy"] = (name, keys.tolist(), *args)
    return rng


def _restore_rng(rng):
    if "numpy" in rng:
        import numpy as np

        name, keys, *args = rng["numpy"]
        rng["numpy"] = (name, np.asarray(keys, dtype="uint32"), *args)
    rt._set_rng_state(rng)


def _target(ex, *, keep_turn=False):
    """Verify the answer before independently checking a sampled turn's framing."""
    if ex.task.domain != "medchem":
        raise ValueError("unexpected training domain")
    if ex.supervision != "sft":
        if ex.task.kind != "medchem" or not ex.sampled_ids:
            raise ValueError("OPSD requires a complete sampled turn")
        if (
            ex.privileged is not None
            and not MedChemScorer().score(ex.task.verifier_spec, ex.privileged).passed
        ):
            raise ValueError("invalid privileged solution")
        return ex
    if ex.task.kind == "medchem_plan":
        plan = json.loads(ex.answer, object_pairs_hook=unique)
        if (
            not isinstance(plan, dict)
            or set(plan) != {"target", "variant", "difficulty"}
            or any(type(v) is not int for v in plan.values())
            or not 0 <= plan["target"] < len(ex.task.image_refs)
            or plan["variant"] not in (0, 1)
            or plan["difficulty"] not in (0, 1, 2)
        ):
            raise ValueError("invalid curriculum proposal")
    elif ex.task.kind == "medchem" and ex.task.verifier_spec.get("visible_steps"):
        from .partial_evidence import verify_steps

        if not verify_steps(ex.task, ex.answer):
            raise ValueError("unverified visible evidence")
    elif ex.task.kind == "medchem" and ex.task.verifier_spec.get("stage_aux"):
        from .practice import verify_staged

        if not verify_staged(ex.task, ex.answer):
            raise ValueError("invalid training stage")
    elif ex.task.kind == "medchem" and ex.task.verifier_spec.get("graph_aux"):
        from .practice import verify_structure

        if not verify_structure(ex.task, ex.answer):
            raise ValueError("unverified graph practice answer")
    elif ex.task.kind == "medchem" and ex.task.verifier_spec.get("numeric_aux"):
        from .practice import verify_numeric

        if not verify_numeric(ex.task, ex.answer):
            raise ValueError("unverified numeric practice answer")
    elif (
        ex.task.kind not in {"medchem", "medchem_revision"}
        or not MedChemScorer().score(ex.task.verifier_spec, ex.answer).passed
    ):
        raise ValueError("unverified answer")
    return ex if keep_turn else reasoning.final_only(ex)


def _target_weights(recipe, ex, legacy, tags):
    if not recipe.get("field_loss") or ex.task.kind == "medchem_plan":
        return legacy
    return field_loss.normalized_weights(
        legacy,
        tags,
        numeric=recipe.get("numeric_weighting", "balanced"),
        protect=recipe.get("learning_v3", False),
    )


class TrainerSession(train.Trainer):
    """One model, optimizer and RNG stream across all generations."""

    def __init__(self, root, cfg, seed, *, hf=Path("/hf"), lineage="main"):
        super().__init__(Path(root), cfg, Path(hf), lineage=lineage)
        self.seed = seed
        self.key = self.model = self.optimizer = None
        self.step = 0
        self.code = version()
        self.binding = None
        self.numeric_objective = None

    def _numeric_source(self):
        if self.numeric_objective is None:
            from .live import INPUT

            self.numeric_objective = numeric_loss.NumericObjective.from_public(
                INPUT, self.cfg
            )
        return self.numeric_objective

    def adapter(self, name):
        if name == "M0":
            return None
        if self.binding is None or self.binding["key"] != name:
            raise ValueError("training parent has not been verified")
        return self.root / name / "adapter"

    def start(self, key="M0"):
        validate_key(key)
        self.root.mkdir(parents=True, exist_ok=True)
        binding = None if key == "M0" else verify_checkpoint(self.root, key, self.cfg)
        self.key = self.model = self.optimizer = None
        self.params = {}
        self.binding = binding
        # _load imports Unsloth before torch/transformers and reuses the base.
        retry_short = False
        try:
            self.model, self.info = self._load(key, self.seed)
        except RuntimeError as exc:
            import torch

            if (
                self.lineage != "shadow"
                or not self.long_window_enabled
                or not isinstance(exc, torch.cuda.OutOfMemoryError)
            ):
                raise
            retry_short = True
        import torch

        if retry_short:
            self.long_window_enabled = False
            rt.release_model()
            torch.cuda.empty_cache()
            self.model, self.info = self._load(key, self.seed)
        self.params = {
            n: p for n, p in self.model.named_parameters() if p.requires_grad
        }
        self.layout = [
            (n, tuple(p.shape), str(p.dtype)) for n, p in self.params.items()
        ]
        self.optimizer = torch.optim.AdamW(
            list(self.params.values()),
            lr=self.cfg.get("lr", 1e-4),
            weight_decay=self.cfg.get("weight_decay", 0.0),
        )
        self.step = 0
        if binding is not None:
            state = torch.load(
                self.root / key / "optimizer.pt", map_location="cpu", weights_only=True
            )
            if (
                state["layout"] != self.layout
                or state["step"] != binding["step"]
                or state["request"] != binding["request"]
                or state["peft"] != binding["peft"]
            ):
                raise ValueError("optimizer does not belong to this adapter and batch")
            self.optimizer.load_state_dict(state["optimizer"])
            self.step = state["step"]
            _restore_rng(state["rng"])
        self.key = key
        return self

    def _backward(
        self,
        examples,
        mode,
        *,
        profile=None,
        recipe=None,
        shrink=None,
        extended=False,
        strategy_probe=None,
        gradient_audit=None,
        numeric_fallback=frozenset(),
        prose_fallback=frozenset(),
    ):
        import torch

        count = windowed = 0
        mean_loss = 0.0
        stats = Counter()
        recipe = recipe or {}
        objective = recipe.get("objective", "example")
        masses = reasoning.example_masses(examples, objective)
        trace_mass = recipe.get("trace_mass", reasoning.TRACE)
        trace_weight = 0.0
        details = []
        distance_probe = (strategy_probe or {}).get("field") == "numeric_distance"
        distance = recipe.get("learning_v3") and recipe.get("numeric_distance")
        if distance or distance_probe:
            numeric_source = self._numeric_source()
        # Seventeen is coprime with the four-step anchor schedule. Sampling
        # every 16 updates would systematically miss three out of four forms.
        probe = (
            GradientProbe(self.params, recipe.get("targets", "all"), self.step + 1)
            if profile and self.step % 17 == 0
            else None
        )
        for i, raw in enumerate(examples):
            numeric_aux = prose_aux = False
            trace = trace_status = None
            try:
                ex = _target(raw, keep_turn=bool(profile))
                if profile:
                    # Keep the two paired-order interventions distinct even if
                    # the adaptive strategy changes the default for other data.
                    if (
                        recipe.get("primary_first")
                        or ex.task.verifier_spec.get("panel_view") == "full"
                    ):
                        ex = field_loss.primary_first(ex)
                    ex, thinking = reasoning.target(self.proc, ex)
                if profile and thinking and "evidence_format" in ex.task.verifier_spec:
                    try:
                        trace = trace_objective.layout(self.proc, ex, thinking)
                    except (IndexError, ValueError, TypeError, NotImplementedError):
                        # An unmappable prefix is never a hard supervision target.
                        ex, thinking = reasoning.final_only(ex), 0
                        trace_status = "unmapped"
                try:
                    a = train.encode(self.proc, ex, self.cfg, allow_windows=True)
                except train.TooLong:
                    if not trace:
                        raise
                    ex, thinking = reasoning.final_only(ex), 0
                    trace, trace_status = None, "prompt_too_long"
                    a = train.encode(self.proc, ex, self.cfg, allow_windows=True)
                b = (
                    train.encode(self.proc, ex, self.cfg, True, allow_windows=True)
                    if mode != "sft"
                    else None
                )
                if trace:
                    if i in prose_fallback:
                        trace_status = "oom_fallback"
                    else:
                        prose_aux = True
                        try:
                            b = trace.teacher(self.proc, ex, self.cfg)
                            trace_status = "distilled"
                        except train.TooLong:
                            trace_status = "context_fallback"
                        prose_aux = False
                limit = self.cfg["max_seq_len"]
                if extended:
                    # Both arms use the same prompt eligibility. Only the
                    # amount of answer history in each training window changes.
                    limit = max(limit, train.SHADOW_WINDOW)
                if i == shrink:
                    # Retain both prompts even when the teacher needs more space.
                    prompt = max(
                        item["ids"].shape[1] - len(item["labels"])
                        for item in (a, b)
                        if item is not None
                    )
                    limit = max(limit // 2, prompt + 1)
                windowed += any(
                    item is not None and item["ids"].shape[1] > limit for item in (a, b)
                )
                # Normalize over the full target once, even across many windows.
                n = len(a["labels"])
                if profile:
                    legacy = reasoning.partition(n, thinking, trace_mass)
                    tags = field_loss.target_spans(self.proc, ex, a["labels"], thinking)
                    weights = _target_weights(recipe, ex, legacy, tags)
                    field_active = weights is not legacy
                    numeric = None
                    numeric_status = None
                    spec = ex.task.verifier_spec
                    if (
                        (distance or distance_probe)
                        and ex.task.kind == "medchem"
                        and spec.get("topic") == "estimation"
                        and "value" in spec["expected"]
                    ):
                        if i in numeric_fallback:
                            # Replay from the original, unreserved weights.
                            numeric_status = "oom_fallback"
                        elif "value" in tags:
                            numeric_aux = True
                            numeric, numeric_status = numeric_source.prepare(
                                ex.task, self.proc, self.cfg
                            )
                            numeric_aux = False
                        else:
                            numeric_status = "unmapped"
                        if distance_probe and numeric is not None:
                            stats["strategy_weight_changes"] += int(
                                distance != strategy_probe["previous"]
                            )
                        if not distance:
                            numeric, numeric_status = None, None
                        else:
                            stats["numeric_distance_" + numeric_status] += 1
                            if numeric is not None:
                                numeric_aux = True
                                weights, numeric_mass = numeric_loss.reserve(
                                    weights, tags
                                )
                                numeric_aux = False
                    if strategy_probe and strategy_probe["field"] in (
                        "field_loss",
                        "numeric_weighting",
                    ):
                        # Compare the coefficients on these exact verified labels.
                        # No second forward pass, gradient, or optimizer update.
                        prior_recipe = {
                            **recipe,
                            strategy_probe["field"]: strategy_probe["previous"],
                        }
                        prior_weights = _target_weights(prior_recipe, ex, legacy, tags)
                        if numeric is not None:
                            prior_weights, _ = numeric_loss.reserve(prior_weights, tags)
                        stats["strategy_weight_changes"] += int(
                            not torch.equal(weights, prior_weights)
                        )
                    if trace:
                        # Field weighting and ordinal loss operate on the answer.
                        # Keep all of that mass unchanged. Never fall back to
                        # cloning an unverified prefix when the teacher is absent.
                        share = (
                            recipe.get("prose_share", trace_objective.PROSE_SHARE)
                            if b is not None
                            else 0.0
                        )
                        weights = trace.distribute(weights, share)
                        if (strategy_probe or {}).get("field") == "prose_share":
                            stats["strategy_weight_changes"] += int(
                                b is not None and share != strategy_probe["previous"]
                            )
                    if trace_status:
                        stats["narrative_" + trace_status] += 1
                    pieces = []
                    max_omitted = 0
                    max_window = 0
                    split_at = None
                    if thinking:
                        trace_weight += trace_mass * masses[i]
                    prior = reasoning.opening_policy(self.model, self.proc, a, thinking)
                    stats["branch_examples"] += 1
                    stats["thinking_examples"] += int(thinking > 0)
                    stats["thinking_tokens"] += thinking
                    if "evidence_format" in raw.task.verifier_spec:
                        if raw.task.verifier_spec.get("visible_steps"):
                            stats["structured_partial_examples"] += 1
                        else:
                            stats["structured_forecast_examples"] += 1
                            stats["structured_thinking_examples"] += int(thinking > 0)
                            stats["structured_thinking_tokens"] += thinking
                    stats["answer_tokens"] += n - (7 + thinking if thinking else 4)
                    stats["discarded_turns"] += int(
                        bool(raw.sampled_ids) and not thinking
                    )
                    stats["base_thinking_examples"] += int(
                        thinking > 0 and ex.task.proposer_ckpt == "M0"
                    )
                seen = 0
                for student, teacher in train.training_windows(a, b, limit):
                    if profile:
                        omitted = student.get("omitted_history", 0)
                        max_window = max(max_window, student["ids"].shape[1])
                        if omitted and split_at is None:
                            split_at = seen
                        max_omitted = max(max_omitted, omitted)
                        prose_aux = trace is not None and teacher is not None
                        distillation = {}
                        if prose_aux:
                            distillation = {
                                "teacher": teacher,
                                "prose": trace.span,
                                "top_k": self.cfg["top_k"],
                            }
                            first, last = trace.span
                            stats["narrative_teacher_positions"] += max(
                                0,
                                min(last, seen + len(student["labels"]))
                                - max(first, seen),
                            )
                        value, tokens = reasoning.window_loss(
                            self.model,
                            student,
                            weights,
                            prior,
                            seen,
                            pieces=pieces,
                            **distillation,
                        )
                        scaled = (
                            value / len(examples)
                            if objective == "example"
                            else value * masses[i]
                        )
                    else:
                        value, tokens, _ = train.loss(
                            self.model, student, teacher, top_k=self.cfg["top_k"]
                        )
                        scaled = value / (n * len(examples))
                    if not torch.isfinite(scaled):
                        raise FloatingPointError("non-finite training loss")
                    scaled.backward()
                    prose_aux = False
                    mean_loss += scaled.detach().item()
                    seen += tokens
                    del value, scaled
                if seen != n:
                    raise RuntimeError("incomplete supervision")
                if profile:
                    planner = ex.task.kind == "medchem_plan"
                    family = "planner" if planner else spec["family"]
                    topic = "planner" if planner else spec["topic"]
                    values = torch.cat(pieces).cpu().tolist()
                    coeffs = weights.tolist()
                    fields = field_loss.summarize(tags, coeffs, values, masses[i])
                    if numeric is not None:
                        # This independent position has no gold measurement or
                        # answer prefix, and is supervised exactly once even
                        # for a multi-window trajectory.
                        numeric_aux = True
                        ordinal, error = numeric.loss(self.model)
                        scale = numeric_mass * masses[i]
                        scaled = (ordinal + error) * (scale / 2)
                        if not torch.isfinite(scaled):
                            raise FloatingPointError("non-finite numeric loss")
                        scaled.backward()
                        contribution = scaled.detach().item()
                        mean_loss += contribution
                        fields["numeric_distance"] = {
                            "tokens": 1,
                            "weight": scale,
                            "loss": contribution,
                        }
                        stats["ordinal_loss"] += ordinal.detach().item() * scale / 2
                        stats["distance_loss"] += error.detach().item() * scale / 2
                        max_window = max(max_window, numeric.batch["ids"].shape[1])
                        count += 1
                        del ordinal, error, scaled
                        numeric_aux = False
                    if probe is not None:
                        probe.observe(family)
                    if gradient_audit is not None:
                        gradient_audit.observe(family, format_key(family, topic, spec))
                    detail = {
                        "family": family,
                        "topic": topic,
                        "difficulty": ex.task.est_difficulty,
                        "turn_status": "trained"
                        if thinking
                        else "invalid_ids"
                        if raw.sampled_ids
                        else "answer_only",
                        "composite": bool(spec.get("stage_aux"))
                        or bool(spec.get("graph_aux"))
                        or bool(spec.get("numeric_aux"))
                        or len(spec.get("skills", [])) > 1,
                        "mass": masses[i],
                        "thinking_tokens": thinking,
                        "answer_tokens": n - (7 + thinking if thinking else 4),
                        "windows": len(pieces) + int(numeric is not None),
                        "max_window_tokens": max_window,
                        "max_omitted_history": max_omitted,
                        "primary_first": raw.answer != ex.answer,
                        "field_loss": field_active,
                        "field_fallback": "unmapped" in tags,
                        "loss": sum(x["loss"] for x in fields.values()),
                        "fields": fields,
                    }
                    if "evidence_format" in raw.task.verifier_spec:
                        detail["evidence_format"] = raw.task.verifier_spec[
                            "evidence_format"
                        ]
                    if trace_status:
                        detail["narrative_status"] = trace_status
                    if trace:
                        # A disjoint breakdown within fields.thinking, not
                        # additional training tokens or a second loss.
                        parts = trace.summary(coeffs, values, masses[i])
                        detail["reasoning_components"] = parts
                        for component, metrics in parts.items():
                            for key, number in metrics.items():
                                stats[f"trace_{component}_{key}"] += number
                    if numeric_status:
                        detail["numeric_distance"] = numeric_status
                    if split_at is not None:
                        # A subset of fields, not extra tokens or loss.
                        detail["after_omission"] = field_loss.summarize(
                            tags[split_at:],
                            coeffs[split_at:],
                            values[split_at:],
                            masses[i],
                        )
                    details.append(detail)
                count += n
            except (ValueError, OverflowError, torch.cuda.OutOfMemoryError) as exc:
                raise InvalidExample(
                    i,
                    str(exc) or type(exc).__name__,
                    numeric_aux=numeric_aux,
                    prose_aux=prose_aux,
                ) from exc
        audit = {
            "per_example": details,
            "max_window_tokens": max(
                (d["max_window_tokens"] for d in details), default=0
            ),
            "long_window_examples": sum(
                d["max_window_tokens"] > self.cfg["max_seq_len"] for d in details
            ),
            "training_windows": sum(d["windows"] for d in details),
            "field_fallbacks": sum(d["field_fallback"] for d in details),
            "field_loss_examples": sum(d["field_loss"] for d in details),
            "primary_first_examples": sum(d["primary_first"] for d in details),
        }
        if probe is not None:
            audit["gradient_probe"] = probe.summary()
        if distance:
            audit["numeric_source"] = numeric_source.identity
        return (
            mean_loss,
            count,
            windowed,
            dict(stats, trace_weight=trace_weight, **audit),
        )

    def train_step(self, examples, lr, *, key, parent, metadata):
        import torch

        validate_key(key)
        if key == "M0" or key == parent or not examples or not (0 < lr < math.inf):
            raise ValueError("invalid update")
        if self.key not in (parent, key) or self.key is None:
            raise ValueError("call start with the expected training parent")
        modes = {ex.supervision for ex in examples}
        if len(modes) != 1:
            raise ValueError("one supervision mode per update")
        mode = modes.pop()
        profile = metadata.get("loss_profile")
        recipe = metadata.get("recipe", {}) if profile else {}
        if profile is not None and (profile != reasoning.PROFILE or mode != "sft"):
            raise ValueError("unsupported training objective")
        clip_limit = recipe.get("max_grad_norm", self.cfg.get("max_grad_norm", 1.0))
        if type(clip_limit) not in (int, float) or not 0 < clip_limit < math.inf:
            raise ValueError("invalid clipping limit")
        if any(
            type(recipe.get(k, False)) is not bool
            for k in (
                "field_loss",
                "primary_first",
                "long_window",
                "learning_v3",
                "numeric_distance",
                "gradient_audit",
            )
        ):
            raise ValueError("invalid field loss settings")
        ids = [ex.key() for ex in examples]
        parts = [self.lineage, key, parent, self.seed, lr, ids, metadata]
        if recipe.get("learning_v3") and recipe.get("numeric_distance"):
            parts.append(self._numeric_source().identity)
        request = digest(parts)
        target = self.root / key
        if target.exists():
            record = verify_checkpoint(self.root, key, self.cfg)
            if record["request"] != request:
                raise ValueError("checkpoint key reused for a different update")
            if self.key != key:
                self.start(key)
            return record["metrics"]
        if self.key != parent:
            raise ValueError("stale parent")
        if mode != "sft" and parent == "M0":
            raise ValueError("OPSD requires a frozen SFT parent")
        model, opt = self.model, self.optimizer
        cuda = next(iter(self.params.values())).is_cuda
        t0 = time.monotonic()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        self.key = None  # a failed step must restore the parent before retrying
        if rt.TEACHER_ADAPTER in getattr(model, "peft_config", {}):
            model.delete_adapter(rt.TEACHER_ADAPTER)
            model.set_adapter(rt.STUDENT_ADAPTER)
        if mode != "sft":
            rt.add_frozen_teacher(model, self.adapter(parent))
        model.train()
        if {n: id(p) for n, p in model.named_parameters() if p.requires_grad} != {
            n: id(p) for n, p in self.params.items()
        }:
            raise RuntimeError("trainable parameter set changed")
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = lr
        try:
            before_rng = _rng_state()
            retry = None
            requested = self.lineage == "shadow" and recipe.get("long_window", False)
            extended = requested and self.long_window_enabled
            shrink = None
            numeric_fallback = set()
            prose_fallback = set()
            while True:
                gradient_audit = (
                    GradientAudit(self.params, recipe.get("targets", "all"))
                    if recipe.get("learning_v3")
                    and recipe.get("gradient_audit")
                    and self.step % 17 == 0
                    else None
                )
                try:
                    loss, tokens, windowed, stats = self._backward(
                        examples,
                        mode,
                        profile=profile,
                        recipe=recipe,
                        shrink=shrink,
                        extended=extended,
                        strategy_probe=metadata.get("strategy_probe"),
                        gradient_audit=gradient_audit,
                        numeric_fallback=numeric_fallback,
                        prose_fallback=prose_fallback,
                    )
                    break
                except InvalidExample as exc:
                    if not isinstance(exc.__cause__, torch.cuda.OutOfMemoryError):
                        raise
                    retry = exc.index
                    if exc.numeric_aux and retry not in numeric_fallback:
                        # The ordinal input is independent of the answer window.
                        # Bound retries to one fallback per affected example.
                        numeric_fallback.add(retry)
                    elif exc.prose_aux and retry not in prose_fallback:
                        # Retry the whole update with zero prefix CE and
                        # supervision of verified steps and the final answer.
                        prose_fallback.add(retry)
                    elif shrink is not None:
                        raise
                    elif extended:
                        extended = False
                    else:
                        shrink = retry
                # Leave the exception scope to drop the failed graph, then
                # replay the entire accumulation with no duplicated gradient.
                del gradient_audit
                opt.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.empty_cache()
                _restore_rng(before_rng)
            targets = recipe.get("targets", "all")
            if profile:
                stats.update(
                    targets=targets,
                    active_tensors=reasoning.mask_gradients(self.params, targets),
                    objective=recipe.get("objective", "example"),
                    long_window_requested=requested,
                    long_window_fallback=requested and not extended,
                    mix=metadata.get("mix", {}),
                )
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    self.params.values(),
                    clip_limit,
                    error_if_nonfinite=True,
                )
            )
            if not norm or not math.isfinite(norm):
                raise FloatingPointError("zero or invalid gradient")
            before = [p.detach().clone() for p in self.params.values()]
            optimizer_start = time.monotonic()
            opt.step()
            with torch.no_grad():
                changed = torch.stack(
                    [
                        (p != ref).any()
                        for p, ref in zip(self.params.values(), before, strict=True)
                    ]
                ).any()
                finite = torch.stack(
                    [p.isfinite().all() for p in self.params.values()]
                ).all()
                if not changed or not finite:
                    raise FloatingPointError("unchanged or non-finite training weights")
                delta_norm = math.sqrt(
                    float(
                        torch.stack(
                            [
                                (p.detach().float() - ref.float()).square().sum()
                                for p, ref in zip(
                                    self.params.values(), before, strict=True
                                )
                            ]
                        ).sum()
                    )
                )
            if gradient_audit is not None:
                stats["gradient_audit"] = gradient_audit.finish(before)
            del before
        finally:
            opt.zero_grad(set_to_none=True)
        metrics = {
            "step": self.step + 1,
            "steps": 1,
            "examples": len(examples),
            "tokens": tokens,
            "loss": loss,
            **({"loss_profile": profile, **stats} if profile else {}),
            "grad_norm": norm,
            "parameter_delta_l2": delta_norm,
            "optimizer_and_check_s": time.monotonic() - optimizer_start,
            "prepare_and_backward_s": optimizer_start - t0,
            "clip_limit": clip_limit,
            "clipped": norm > clip_limit,
            "clip_scale": min(1.0, clip_limit / (norm + 1e-6)),
            "windowed_examples": windowed,
            "oom_retry_index": retry,
            "lr": lr,
            "train_s": round(time.monotonic() - t0, 4),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if cuda
            else 0,
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3)
            if cuda
            else 0,
        }
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".step-") as tmp:
            staging = Path(tmp)
            checkpoint_start = time.monotonic()
            saved = rt.save_adapter(model, staging)
            metrics["peft"] = saved["adapter_sha256"]
            if self.binding and self.binding["peft"] == metrics["peft"]:
                raise FloatingPointError("unchanged adapter on disk")
            torch.save(
                {
                    "step": metrics["step"],
                    "layout": self.layout,
                    "request": request,
                    "optimizer": rt._to_cpu(opt.state_dict()),
                    "rng": _rng_state(),
                    "peft": metrics["peft"],
                },
                staging / "optimizer.pt",
            )
            metrics["serialize_checkpoint_s"] = time.monotonic() - checkpoint_start
            record = {
                "format": 1,
                "key": key,
                "parent": parent,
                "code": self.code,
                "lineage": self.lineage,
                "step": metrics["step"],
                "seed": self.seed,
                "train_revision": TRAIN_REV,
                "model_revision": MODEL_REV,
                "peft_config": sha(staging / "adapter/adapter_config.json"),
                "peft": metrics["peft"],
                "optimizer": sha(staging / "optimizer.pt"),
                "config": digest(self.cfg),
                "training_config": _training_config(self.cfg),
                "request": request,
                "ordered_ids": ids,
                "metadata": metadata,
                "examples": len(examples),
                "windowed_examples": windowed,
                "runtime": self.info,
                "metrics": metrics,
                "dropped": 0,
                "loss": "sft" if mode == "sft" else "opsd",
                "supervision": mode,
                "normalization": "per_" + recipe.get("objective", "example"),
                "trained_topics": dict(
                    Counter(
                        ex.task.verifier_spec.get("topic", "unknown")
                        for ex in examples
                        if ex.task.kind == "medchem"
                    )
                ),
                "training_kinds": dict(Counter(ex.task.kind for ex in examples)),
            }
            record["manifest_hash"] = digest(record)
            write(staging / "train_binding.json", record)
            _publish(staging, target)
        self.step = metrics["step"]
        self.binding = record
        self.key = key
        return metrics
