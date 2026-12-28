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

from . import (
    field_loss,
    native_distillation,
    numeric_loss,
    outcome_learning,
    reasoning,
    trace_objective,
    train,
)
from .common import MODEL_REV, TRAIN_REV, digest, read, sha, version, write
from .gradient_audit import GradientAudit, format_key
from .gradient_probe import GradientProbe
from .inference import validate_key
from .tasks import MedChemScorer, unique


def step_lr(base_lr, step, warmup_steps=0):
    """Deterministic linear warmup computed purely from the committed step."""
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("invalid warmup steps")
    if not warmup_steps or step >= warmup_steps:
        return float(base_lr)
    return float(base_lr) * (step + 1) / warmup_steps


class InvalidExample(ValueError):
    """Zero-based index of a rejected example. No update was committed."""

    def __init__(
        self, index, reason, *, numeric_aux=False, branch="answer", prompt=None
    ):
        self.index = index
        self.numeric_aux = numeric_aux
        self.branch = branch
        self.prompt = prompt
        super().__init__(f"example {index}: {reason}")


class _WindowLimits:
    """Keep independent context budgets across replays of one ordered batch."""

    def __init__(self, base, extended=False):
        self.base = base
        self.default = max(base, train.SHADOW_WINDOW) if extended else base
        self.reduced = {}

    def get(self, index, branch):
        return self.reduced.get((index, branch), self.default)

    def shrink(self, failure):
        if failure.prompt is None:
            return False
        # A thought needs both native header tokens plus a scored position.
        minimum = failure.prompt + (1 if failure.branch == "answer" else 3)
        limit = self.get(failure.index, failure.branch)
        if limit <= minimum:
            return False
        if limit > self.base:
            shorter = self.base
        else:
            shorter = limit // 2
            if shorter <= minimum:
                # For image-heavy prompts, halve the remaining room instead
                # of jumping straight to one supervised token per forward.
                shorter = (limit + minimum) // 2
        self.reduced[failure.index, failure.branch] = max(shorter, minimum)
        return True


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
    return verify_folder(Path(root) / key, key, cfg, optimizer=optimizer)


def verify_folder(folder, key, cfg, *, optimizer):
    """Verify local training files without deserializing tensors or reading vLLM."""
    validate_key(key)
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
        raise ValueError("private context is prohibited")
    if (
        ex.task.kind in {"medchem_retry", "medchem_revision"}
        or "evidence_format" in ex.task.verifier_spec
    ):
        raise ValueError("assisted task cannot be supervised")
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
        ex.task.kind != "medchem"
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
        if binding and binding["metadata"].get("loss_profile") not in (
            None,
            reasoning.PROFILE,
        ):
            raise ValueError("incompatible training checkpoint loss profile")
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
        self.numeric_head = numeric_loss.make_head(self.model)
        base_lr = self.cfg.get("lr", 1e-4)
        param_groups = [
            {
                "params": list(self.params.values()),
                "lr": base_lr,
                "weight_decay": self.cfg.get("weight_decay", 0.0),
            }
        ]
        if self.numeric_head is not None:
            param_groups.append(
                {
                    "params": list(self.numeric_head.parameters()),
                    "lr": base_lr * 10.0,
                    "weight_decay": 0.0,
                }
            )
        self.optimizer = torch.optim.AdamW(param_groups)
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
            if self.numeric_head is not None:
                self.numeric_head.load_state_dict(state["numeric_head"])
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
        limits=None,
        strategy_probe=None,
        gradient_audit=None,
        numeric_fallback=frozenset(),
        pair_fallback=frozenset(),
        kd_fallback=frozenset(),
        frozen=None,
        reference="M0",
    ):
        import torch

        count = windowed = 0
        mean_loss = 0.0
        stats = Counter()
        limits = limits or _WindowLimits(self.cfg["max_seq_len"])
        recipe = recipe or {}
        objective = recipe.get("objective", "example")
        masses = reasoning.example_masses(examples, objective)
        native_learned = []
        trace_weight = 0.0
        details = []
        distance_probe = (strategy_probe or {}).get("field") == "numeric_distance"
        distance = recipe.get("learning_v3") and recipe.get("numeric_distance")
        cot_answer_ce = bool(recipe.get("cot_answer_ce", False))
        include_end = cot_answer_ce
        pair_beta = float(recipe.get("pair_beta", 1.0))
        reference_ce_scale = float(recipe.get("reference_ce_scale", 1.0))
        structure_shaping = bool(recipe.get("structure_shaping", False))
        detach_numeric = bool(
            recipe.get("lr_warmup_steps", 0) and self.step < recipe["lr_warmup_steps"]
        )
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
            numeric_aux, branch = False, "answer"
            prompt = None
            try:
                ex = _target(raw)
                if profile and cot_answer_ce:
                    a = train.encode(
                        self.proc,
                        ex,
                        self.cfg,
                        allow_windows=True,
                        cot_context=True,
                    )
                else:
                    a = train.encode(self.proc, ex, self.cfg, allow_windows=True)
                cot_conditioned = bool(a.get("cot_prefix", 0))
                n = len(a["labels"])
                prompt = train.prompt_length(a)
                answer_limit = limits.get(i, "answer")
                thinking = 0
                native_windows = 0
                native_fields = {}
                max_omitted = 0
                max_window = 0
                if profile:
                    if recipe.get("native_learning") and ex.task.verifier_spec.get(
                        "visible_steps"
                    ):
                        raise ValueError("legacy evidence cannot enter native learning")
                    if raw.native:
                        from .native_io import policy_hash

                        if not isinstance(raw.native, dict) or not isinstance(
                            raw.native.get("trials"), list
                        ):
                            raise ValueError("malformed native trial record")
                        bound = policy_hash(self.cfg, ex.task.kind)
                        if any(
                            not isinstance(t, dict)
                            or t.get("inference_config_hash") != bound
                            for t in raw.native["trials"]
                        ):
                            raise ValueError("native inference configuration changed")
                    plan = (
                        outcome_learning.plan(self.proc, ex, policy=recipe)
                        if raw.native
                        else outcome_learning.Plan()
                    )
                    pair = bool(
                        plan.winner
                        and recipe.get("pair_learning", True)
                        and i not in pair_fallback
                    )
                    kd = bool(
                        plan.teacher
                        and recipe.get("kd_learning", True)
                        and i not in kd_fallback
                    )
                    if kd:
                        try:
                            kd = frozen.distinct(plan.teacher["checkpoint"])
                        except FileNotFoundError:
                            kd = False
                            stats["kd_unavailable"] += 1
                        else:
                            stats["kd_same_weights"] += int(not kd)
                    if prompt + 2 >= limits.default:
                        stats["native_prompt_too_long"] += int(pair or kd)
                        pair = kd = False
                    pair_mass, kd_mass = trace_objective.coefficients(
                        recipe, pair=pair, kd=kd
                    )
                    probe_field = (strategy_probe or {}).get("field")
                    if probe_field in (
                        "trace_mass",
                        "pair_share",
                        "comparison_reference",
                    ):
                        prior_recipe = {
                            **recipe,
                            probe_field: strategy_probe["previous"],
                        }
                        old_mass = trace_objective.coefficients(
                            prior_recipe, pair=pair, kd=kd
                        )
                        stats["strategy_weight_changes"] += int(
                            old_mass != (pair_mass, kd_mass)
                            or (
                                probe_field == "comparison_reference"
                                and pair
                                and reference != "M0"
                            )
                        )
                    elif probe_field == "pair_beta":
                        stats["strategy_weight_changes"] += int(
                            pair and pair_beta != strategy_probe["previous"]
                        )
                    elif probe_field == "cot_answer_ce":
                        stats["strategy_weight_changes"] += int(
                            bool(
                                raw.native
                                and raw.native.get("answer_source") is not None
                            )
                            and cot_answer_ce != strategy_probe["previous"]
                        )
                    elif probe_field == "reference_ce_scale":
                        stats["strategy_weight_changes"] += int(
                            (not cot_conditioned)
                            and reference_ce_scale != strategy_probe["previous"]
                        )
                    for name, component in (("pair", pair_mass), ("kd", kd_mass)):
                        if not component:
                            continue
                        branch = name
                        limit = limits.get(i, name)
                        scale = component * masses[i]
                        if name == "pair":
                            from .trace_candidates import trial_score

                            fam = (
                                ex.task.verifier_spec.get("family")
                                if ex.task.kind == "medchem"
                                else None
                            )
                            pair_gap = trial_score(
                                plan.winner,
                                structure_shaping=structure_shaping,
                                family=fam,
                            ) - trial_score(
                                plan.loser,
                                structure_shaping=structure_shaping,
                                family=fam,
                            )
                            loss, windows = outcome_learning.backward(
                                self.model,
                                a,
                                plan.winner,
                                plan.loser,
                                limit,
                                scale,
                                frozen=frozen.select(reference),
                                beta=pair_beta,
                                gap=pair_gap,
                                include_end=include_end,
                            )
                            traces = [plan.winner, plan.loser]
                        else:
                            loss, windows = native_distillation.backward(
                                self.model,
                                a,
                                plan.rollout,
                                limit,
                                scale,
                                top_k=self.cfg["top_k"],
                                frozen=frozen.select(plan.teacher["checkpoint"]),
                                include_end=include_end,
                            )
                            traces = [plan.rollout]
                        if frozen.memory_pressure:
                            # A reference from this or any earlier example must
                            # not take space needed by the next loss component.
                            frozen.release()
                        branch = "answer"
                        size = sum(t["thinking"] + int(include_end) for t in traces)
                        for t in traces:
                            length = prompt + 2 + t["thinking"] + int(include_end)
                            max_window = max(max_window, min(limit, length))
                            max_omitted = max(max_omitted, length - limit)
                        native_fields[name] = {
                            "tokens": size,
                            "windows": windows,
                            "loss": loss,
                            "weight": scale,
                        }
                        stats[name + "_examples"] += 1
                        stats[name + "_tokens"] += size
                        stats[name + "_weight"] += scale
                        stats[name + "_loss"] += loss
                        thinking += size
                        native_windows += windows
                        mean_loss += loss
                        trace_weight += scale
                    if native_fields:
                        native_learned.append(ex.task.group_id)
                        if hasattr(gradient_audit, "mark_phase"):
                            gradient_audit.mark_phase("reasoning")
                    count += thinking
                    legacy = trace_objective.answer_weights(
                        n,
                        pair_mass,
                        kd_mass,
                        cot_conditioned=cot_conditioned,
                        reference_ce_scale=reference_ce_scale,
                    )
                    damped_mass = (
                        (1 - reasoning.OPENING - pair_mass - kd_mass)
                        * (1.0 - reference_ce_scale)
                        if not cot_conditioned and reference_ce_scale < 1.0
                        else 0.0
                    )
                    tags = field_loss.target_spans(
                        self.proc,
                        ex,
                        a["labels"],
                        0,
                        cot_conditioned=cot_conditioned,
                    )
                    weights = _target_weights(recipe, ex, legacy, tags)
                    field_active = weights is not legacy
                    numeric = None
                    numeric_status = None
                    spec = ex.task.verifier_spec
                    if (distance or distance_probe) and numeric_loss.supports(ex.task):
                        if i in numeric_fallback:
                            # Replay from the original, unreserved weights.
                            numeric_status = "oom_fallback"
                        elif numeric_loss.has_tags(tags):
                            numeric_aux = True
                            numeric, numeric_status = numeric_source.prepare(
                                ex.task, self.proc, self.cfg, encoded=a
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
                    pieces = []
                    split_at = None
                    prior = reasoning.opening_policy(
                        self.model, self.proc, a, int(cot_conditioned)
                    )
                    stats["branch_examples"] += 1
                    stats["cot_conditioned_examples"] += int(cot_conditioned)
                    stats["reference_damped_examples"] += int(damped_mass > 0.0)
                    stats["thinking_examples"] += int(thinking > 0)
                    stats["thinking_tokens"] += thinking
                    answer_tokens = field_loss.answer_size(
                        self.proc, a["labels"], cot_conditioned=cot_conditioned
                    )
                    stats["answer_tokens"] += answer_tokens
                    stats["discarded_turns"] += int(
                        bool(raw.sampled_ids) and not thinking
                    )
                    stats["base_thinking_examples"] += int(
                        thinking > 0 and ex.task.proposer_ckpt == "M0"
                    )
                seen = 0
                windowed += int(a["ids"].shape[1] > answer_limit or max_omitted > 0)
                for student, teacher in train.training_windows(a, None, answer_limit):
                    if profile:
                        omitted = student.get("omitted_history", 0)
                        max_window = max(max_window, student["ids"].shape[1])
                        if omitted and split_at is None:
                            split_at = seen
                        max_omitted = max(max_omitted, omitted)
                        value, tokens = reasoning.window_loss(
                            self.model,
                            student,
                            weights,
                            prior,
                            seen,
                            pieces=pieces,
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
                    if native_fields:
                        fields["thinking"] = {
                            k: sum(part[k] for part in native_fields.values())
                            for k in ("tokens", "weight", "loss")
                        }
                    if damped_mass > 0.0:
                        fields["damped"] = {
                            "tokens": 0,
                            "weight": masses[i] * damped_mass,
                            "loss": 0.0,
                        }
                    if numeric is not None:
                        # This independent position has no gold measurement or
                        # answer prefix, and is supervised exactly once even
                        # for a multi-window trajectory.
                        numeric_aux = True
                        if detach_numeric:
                            ordinal, error = numeric.loss(
                                self.model,
                                self.numeric_head,
                                detach_backbone=True,
                            )
                        else:
                            ordinal, error = numeric.loss(self.model, self.numeric_head)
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
                        first, second = numeric.metrics
                        stats[first] += ordinal.detach().item() * scale / 2
                        stats[second] += error.detach().item() * scale / 2
                        max_window = max(max_window, numeric.batch["ids"].shape[1])
                        count += 1
                        del ordinal, error, scaled
                        numeric_aux = False
                    if probe is not None:
                        probe.observe(family)
                    if gradient_audit is not None:
                        if hasattr(gradient_audit, "mark_phase"):
                            gradient_audit.mark_phase("answer")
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
                        "answer_tokens": answer_tokens,
                        "windows": len(pieces)
                        + int(numeric is not None)
                        + native_windows,
                        "max_window_tokens": max_window,
                        "max_omitted_history": max_omitted,
                        "primary_first": raw.answer != ex.answer,
                        "field_loss": field_active,
                        "field_fallback": "unmapped" in tags,
                        "cot_conditioned": cot_conditioned,
                        "reference_damped": damped_mass > 0.0,
                        "loss": sum(x["loss"] for x in fields.values()),
                        "fields": fields,
                    }
                    if native_fields:
                        detail["reasoning_components"] = native_fields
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
                    branch=branch,
                    prompt=prompt,
                ) from exc
        audit = {
            "per_example": details,
            "native_learned": native_learned,
            "pair_oom_fallback": len(pair_fallback),
            "kd_oom_fallback": len(kd_fallback),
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
            "pair_beta": pair_beta,
            "reference_ce_scale": reference_ce_scale,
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
        if mode != "sft" or (profile is not None and profile != reasoning.PROFILE):
            raise ValueError("unsupported training objective")
        if not profile and any(x.native is not None for x in examples):
            raise ValueError("native samples require a versioned loss profile")
        if self.binding and self.binding["metadata"].get("loss_profile") not in (
            None,
            profile,
        ):
            raise ValueError("incompatible loss profile at parent")
        if recipe.get("comparison_reference", "M0") not in ("generation", "M0"):
            raise ValueError("invalid comparison reference")
        reference = (
            metadata["reference_key"]
            if recipe.get("comparison_reference") == "generation"
            else "M0"
        )
        validate_key(reference)
        if recipe.get("gradient_mode", "plain") not in ("plain", "pcgrad"):
            raise ValueError("invalid gradient mode")
        project = recipe.get("gradient_mode") == "pcgrad"
        clip_limit = recipe.get("max_grad_norm", self.cfg.get("max_grad_norm", 1.0))
        if type(clip_limit) not in (int, float) or not 0 < clip_limit < math.inf:
            raise ValueError("invalid clipping limit")
        weight_decay = recipe.get("weight_decay", self.cfg.get("weight_decay", 0.0))
        if type(weight_decay) not in (int, float) or not 0 <= weight_decay < math.inf:
            raise ValueError("invalid weight decay")
        warmup_steps = recipe.get("lr_warmup_steps", 0)
        if type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("invalid warmup steps")
        pair_beta = recipe.get("pair_beta", 1.0)
        if type(pair_beta) not in (int, float) or not 0 < pair_beta < math.inf:
            raise ValueError("invalid preference beta")
        reference_ce_scale = recipe.get("reference_ce_scale", 1.0)
        if (
            type(reference_ce_scale) not in (int, float)
            or not 0 < reference_ce_scale <= 1.0
        ):
            raise ValueError("invalid reference CE scale")
        if any(
            type(recipe.get(k, False)) is not bool
            for k in (
                "field_loss",
                "pair_learning",
                "kd_learning",
                "long_window",
                "learning_v3",
                "numeric_distance",
                "gradient_audit",
                "cot_answer_ce",
                "structure_shaping",
                "kd_prefer_best_rollout",
                "early_stop_draws",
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
        model, opt = self.model, self.optimizer
        cuda = next(iter(self.params.values())).is_cuda
        t0 = time.monotonic()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        self.key = None  # a failed step must restore the parent before retrying
        frozen = native_distillation.FrozenAdapters(self, parent)
        frozen.release()
        model.train()
        if {n: id(p) for n, p in model.named_parameters() if p.requires_grad} != {
            n: id(p) for n, p in self.params.items()
        }:
            raise RuntimeError("trainable parameter set changed")
        effective_lr = step_lr(lr, self.step, warmup_steps)
        opt.zero_grad(set_to_none=True)
        for idx, group in enumerate(opt.param_groups):
            if idx == 1 and self.numeric_head is not None:
                group["lr"] = effective_lr * 10.0
                group["weight_decay"] = 0.0
            else:
                group["lr"] = effective_lr
                group["weight_decay"] = weight_decay
        try:
            before_rng = _rng_state()
            retry = None
            requested = self.lineage == "shadow" and recipe.get("long_window", False)
            extended = requested and self.long_window_enabled
            limits = _WindowLimits(self.cfg["max_seq_len"], extended)
            numeric_fallback = set()
            pair_fallback = set()
            kd_fallback = set()
            while True:
                gradient_audit = (
                    GradientAudit(self.params, recipe.get("targets", "all"))
                    if project
                    or (
                        recipe.get("learning_v3")
                        and recipe.get("gradient_audit")
                        and self.step % 17 == 0
                    )
                    else None
                )
                try:
                    loss, tokens, windowed, stats = self._backward(
                        examples,
                        mode,
                        profile=profile,
                        recipe=recipe,
                        limits=limits,
                        strategy_probe=metadata.get("strategy_probe"),
                        gradient_audit=gradient_audit,
                        numeric_fallback=numeric_fallback,
                        pair_fallback=pair_fallback,
                        kd_fallback=kd_fallback,
                        frozen=frozen,
                        reference=reference,
                    )
                    break
                except InvalidExample as exc:
                    if not isinstance(exc.__cause__, torch.cuda.OutOfMemoryError):
                        raise
                    retry = exc.index
                    # If an unused teacher occupied memory, replay once without
                    # it before shrinking (or rejecting) an otherwise valid input.
                    evict = (
                        not frozen.memory_pressure
                        and frozen.resident
                        and (
                            exc.branch == "answer"
                            or (exc.branch == "pair" and reference == "M0")
                        )
                    )
                    frozen.memory_pressure = True
                    if not evict and exc.numeric_aux and retry not in numeric_fallback:
                        # The ordinal input is independent of the answer window.
                        # Bound retries to one fallback per affected example.
                        numeric_fallback.add(retry)
                    elif not evict and not limits.shrink(exc):
                        # Reallocate mass only after the smallest legal native
                        # window has failed. An answer is never optional.
                        if exc.branch == "pair":
                            pair_fallback.add(retry)
                        elif exc.branch == "kd":
                            kd_fallback.add(retry)
                        else:
                            _restore_rng(before_rng)
                            raise
                # Leave the exception scope to drop the failed graph, then
                # replay the entire accumulation with no duplicated gradient.
                del gradient_audit
                opt.zero_grad(set_to_none=True)
                frozen.release()
                if cuda:
                    torch.cuda.empty_cache()
                _restore_rng(before_rng)
            # Peak optimizer/gradient audit memory never needs a teacher.
            frozen.release()
            targets = recipe.get("targets", "all")
            if profile:
                stats.update(
                    targets=targets,
                    active_tensors=reasoning.mask_gradients(self.params, targets),
                    objective=recipe.get("objective", "example"),
                    long_window_requested=requested,
                    long_window_fallback=requested
                    and (not extended or bool(limits.reduced)),
                    mix=metadata.get("mix", {}),
                )
            if project:
                stats["pcgrad"] = gradient_audit.project_conflicts()
            if self.numeric_head is not None:
                stats["numeric_head_grad_norm"] = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.numeric_head.parameters(),
                        clip_limit,
                        error_if_nonfinite=True,
                    )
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
            frozen.release()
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
            "lr": effective_lr,
            "weight_decay": weight_decay,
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
                    "numeric_head": rt._to_cpu(self.numeric_head.state_dict())
                    if self.numeric_head is not None
                    else None,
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
                "loss": profile or "sft",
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
