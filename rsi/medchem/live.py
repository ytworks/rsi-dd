"""Local service entry points. Only the training service owns the step ledger."""

from __future__ import annotations

import argparse
import fcntl
import json
import struct
import time
import traceback
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from threading import Event, Thread

import yaml

from rsi.continuous import atomic
from rsi.continuous.controller import RunController, steps_for
from rsi.continuous.experiments import (
    CONDITIONAL_FIELDS,
    FULL_LEARNING,
    TRAINING_FIELDS,
    exploration_receipt,
    recipe_fingerprints,
)
from rsi.continuous.experiments import validate as validate_branch
from rsi.continuous.ledger import Ledger
from rsi.continuous.serving import export_job
from rsi.store.schemas import Task

from . import native_meta, reasoning, trace_candidates
from .common import (
    MODEL_REV,
    ROOT,
    SKILLS,
    TRAIN_REV,
    config,
    digest,
    dumps,
    read,
    version,
    write,
)
from .curriculum import Strategy
from .data import load
from .inference import Fleet, wait_for_servers
from .session import InvalidExample, TrainerSession, export_adapter, verify_checkpoint
from .train import Example

STATE = Path("/state")
CKPT = Path("/ckpt")
INPUT = Path("/public")
QUEUE = Path("/incoming")
SERVE = Path("/serve")
META = Path("/meta")
STEER = Path("/steer")
REQUESTS = Path("/requests/continuous")


def settings():
    cfg = yaml.safe_load((ROOT / "configs/continuous.yaml").read_text())
    if cfg["batch_size"] != 16 or not 0 < cfg["meta"]["fraction"] <= 0.20:
        raise ValueError("invalid training profile")
    return cfg


LEARNING_SWITCHES = (
    "retain_student_turns",
    "retain_teacher_turns",
    "component_recovery",
    "numeric_curriculum",
    "structure_curriculum",
    "freshness_weighting",
)
V3_SWITCHES = (
    "structure_graph",
    "forecast_steps",
    "balanced_mix",
    "numeric_distance",
    "partial_evidence",
)
V3_FIELDS = {*V3_SWITCHES, "learning_v3", "gradient_audit"}
V2_FIELDS = {
    *LEARNING_SWITCHES,
    "retain_revision_context",
    "learning_v2",
    "numeric_weighting",
    "effective_lr",
}


NATIVE_FIELDS = {
    "native_learning",
    "pair_share",
    "pair_learning",
    "kd_learning",
    "gradient_mode",
    "exploration",
    "comparison_reference",
}

V4_FIX_FIELDS = {
    "cot_answer_ce",
    "reference_ce_scale",
    "pair_beta",
    "pair_min_credit",
    "pair_min_gap",
    "structure_shaping",
    "estimation_pass_threshold",
    "kd_prefer_best_rollout",
    "early_stop_draws",
    "weight_decay",
    "lr_warmup_steps",
}


AUDIT_SWITCHES = (
    "recover_forecasts",
    "short_series",
    "stagger_anchors",
    "reshuffle_train",
    "structure_practice",
    "numeric_practice",
    "field_loss",
    "adaptive_review",
)


@dataclass(frozen=True)
class Recipe(Strategy):
    self_slots: int = 4
    repair_slots: int = 2
    thought_slots: int = 4
    trace_mass: float = reasoning.TRACE
    # The prose field is read solely to identify historical records.
    prose_share: float = 0.50
    native_learning: bool = False
    pair_share: float = 0.50
    pair_learning: bool = True
    kd_learning: bool = True
    gradient_mode: str = "plain"
    exploration: int = 2
    comparison_reference: str = "M0"
    objective: str = "example"
    targets: str = "all"
    enhanced: bool = False
    recover_forecasts: bool = False
    short_series: bool = False
    stagger_anchors: bool = False
    reshuffle_train: bool = False
    structure_practice: bool = False
    numeric_practice: bool = False
    primary_first: bool = False
    field_loss: bool = False
    adaptive_review: bool = False
    prefer_short: bool = False
    direct_only: bool = False
    long_window: bool = False
    critic: bool = False
    cost_weight: bool = True
    recovery_weight: bool = True
    max_grad_norm: float = 1.0

    learning_v2: bool = False
    retain_student_turns: bool = False
    retain_teacher_turns: bool = False
    retain_revision_context: bool = False
    component_recovery: bool = False
    numeric_curriculum: bool = False
    structure_curriculum: bool = False
    freshness_weighting: bool = False
    numeric_weighting: str = "balanced"
    effective_lr: str = "scaled"

    learning_v3: bool = False
    structure_graph: bool = False
    forecast_steps: bool = False
    balanced_mix: bool = False
    partial_evidence: bool = False
    numeric_distance: bool = False
    gradient_audit: bool = False

    cot_answer_ce: bool = False
    reference_ce_scale: float = 1.0
    pair_beta: float = 1.0
    pair_min_credit: float = 0.0
    pair_min_gap: float = 0.0
    structure_shaping: bool = False
    estimation_pass_threshold: float = 1.0
    kd_prefer_best_rollout: bool = False
    early_stop_draws: bool = False
    weight_decay: float = 0.0
    lr_warmup_steps: int = 0

    def v3_policy(self):
        """Installed once for a fresh M0 lineage, never on an existing ledger."""
        if self.learning_v3:
            return self
        return replace(
            self.main_policy(),
            **dict.fromkeys(V3_FIELDS, True),
            effective_lr="standard",
            prefer_short=False,
        )

    def v4_policy(self):
        if self.native_learning:
            return self
        return replace(
            self.v3_policy(),
            native_learning=True,
            opsd=False,
            revision=False,
            prefer_short=False,
            retain_revision_context=False,
            critic=False,
            primary_first=False,
            partial_evidence=False,
            direct_only=False,
            trace_mass=0.40,
            pair_share=0.50,
            structure_graph=False,
            forecast_steps=False,
            numeric_distance=False,
            numeric_weighting="balanced",
            cot_answer_ce=True,
            reference_ce_scale=0.25,
            pair_beta=4.0,
            pair_min_credit=0.50,
            pair_min_gap=0.15,
            structure_shaping=True,
            estimation_pass_threshold=0.50,
            kd_prefer_best_rollout=True,
            early_stop_draws=True,
            weight_decay=0.01,
            lr_warmup_steps=8,
        )

    def actual_lr(self):
        return {
            "scaled": reasoning.learning_rate(self.lr),
            "low": 1.5e-5,
            "standard": 3e-5,
            "high": 5e-5,
            "one": 1e-5,
            "two": 2e-5,
        }[self.effective_lr]

    def upgraded(self):
        """Opt in on a fresh reservation only. Never overwrite later strategy decisions."""
        current = (
            self
            if self.enhanced
            else replace(self, enhanced=True, **dict.fromkeys(AUDIT_SWITCHES, True))
        )
        if current.learning_v2:
            return current
        features = settings()["learning"]
        if set(features) != set(LEARNING_SWITCHES) or any(
            type(v) is not bool for v in features.values()
        ):
            raise ValueError("incomplete learning settings")
        return replace(current, learning_v2=True, **features)

    def main_policy(self):
        """Use the full recipe on first upgrade, preserving later learned choices."""
        if self.learning_v2:
            return self
        return replace(self.upgraded(), **FULL_LEARNING)

    @classmethod
    def choices(cls):
        return {
            **super().choices(),
            **{
                k: [False, True]
                for k in (
                    *AUDIT_SWITCHES,
                    "retain_revision_context",
                    "primary_first",
                    "prefer_short",
                    "native_learning",
                    "pair_learning",
                    "kd_learning",
                    *sorted(V3_FIELDS),
                    *LEARNING_SWITCHES,
                    "learning_v2",
                    "enhanced",
                    "critic",
                    "direct_only",
                    "long_window",
                    "cost_weight",
                    "recovery_weight",
                    "cot_answer_ce",
                    "structure_shaping",
                    "kd_prefer_best_rollout",
                    "early_stop_draws",
                )
            },
            "max_grad_norm": [0.5, 1.0, 2.0],
            "self_slots": [0, 2, 4, 6, 8],
            "numeric_weighting": ["balanced", "value", "auxiliary"],
            "effective_lr": ["scaled", "low", "standard", "high", "one", "two"],
            "repair_slots": [0, 1, 2, 3],
            "thought_slots": [2, 4, 6, 8],
            "trace_mass": [0.25, 0.40, 0.60],
            "prose_share": [0.25, 0.50, 0.75],
            "pair_share": [0.25, 0.50, 0.75],
            "reference_ce_scale": [0.25, 0.50, 1.0],
            "pair_beta": [1.0, 2.0, 4.0, 8.0],
            "pair_min_credit": [0.0, 0.50, 0.75],
            "pair_min_gap": [0.0, 0.15, 0.30],
            "estimation_pass_threshold": [0.50, 0.75, 1.0],
            "weight_decay": [0.0, 0.01, 0.05],
            "lr_warmup_steps": [0, 8, 16],
            "comparison_reference": ["M0", "generation"],
            "exploration": [1, 2, 3],
            "gradient_mode": ["plain", "pcgrad"],
            "objective": ["example", "skill", "family"],
            "targets": ["all", "attention", "qv"],
        }

    @classmethod
    def parse(cls, text):
        raw = json.loads(text)
        # Only a complete legacy record is migrated. A malformed proposal
        # cannot silently acquire defaults for omitted fields.
        base = set(Strategy.choices()) | {"self_slots", "repair_slots"}
        loss = {"trace_mass", "thought_slots", "objective", "targets"}
        all_keys = set(cls.choices())
        pre_v4_fix = all_keys - V4_FIX_FIELDS
        historical = (
            base,
            base | loss,
            pre_v4_fix - V3_FIELDS,
            pre_v4_fix - V3_FIELDS - loss,
            pre_v4_fix - V3_FIELDS - V2_FIELDS,
            pre_v4_fix - V3_FIELDS - V2_FIELDS - loss,
            pre_v4_fix - loss,
            pre_v4_fix - V2_FIELDS,
            pre_v4_fix - V2_FIELDS - loss,
            pre_v4_fix,
            all_keys - V3_FIELDS,
            all_keys - V3_FIELDS - loss,
            all_keys - V3_FIELDS - V2_FIELDS,
            all_keys - V3_FIELDS - V2_FIELDS - loss,
            all_keys - loss,
            all_keys - V2_FIELDS,
            all_keys - V2_FIELDS - loss,
        )
        if (
            isinstance(raw, dict)
            and raw.get("native_learning")
            and set(raw) not in (all_keys, pre_v4_fix)
        ):
            raise ValueError("incomplete native policy")
        if isinstance(raw, dict) and not NATIVE_FIELDS.intersection(raw):
            historical += tuple(
                keys - NATIVE_FIELDS for keys in (*historical, all_keys)
            )
        if isinstance(raw, dict) and (
            set(raw) in historical
            or (set(raw) | {"prose_share"}) in (*historical, all_keys)
        ):
            text = dumps({**asdict(cls()), **raw})
        recipe = super().parse(text)
        if recipe.native_learning and (
            not recipe.learning_v3
            or not recipe.learning_v2
            or recipe.primary_first
            or recipe.retain_revision_context
            or recipe.prefer_short
            or recipe.critic
            or recipe.opsd
            or recipe.revision
            or recipe.partial_evidence
            or recipe.direct_only
            or recipe.prose_share != 0.50
        ):
            raise ValueError("assisted or incompatible native learning policy")
        return recipe


def optional(path, default=None):
    try:
        return read(path)
    except FileNotFoundError:
        return default


def latest_weak():
    # No gate or final mount on this service.
    weak = dict.fromkeys(SKILLS, 0.5)
    try:
        last = max(STEER.glob("steer-*.json"), default=None)
        if last:
            stats = read(last)["stats"]
            weak.update(stats["components"])
            weak["diagnostic"] = last.stem
            weak["families"] = {
                k: v["primary_credit"]
                for k, v in stats["families"].items()
                if v["primary_credit"] is not None
            }
            weak["support"] = {k: v["sources"] for k, v in stats["families"].items()}
    except (KeyError, OSError, ValueError, TypeError):
        traceback.print_exc()
    return weak


def recipe_for(state, *, evidence=None):
    current = Recipe.parse(dumps(state["recipe"]))
    seen = state["last_trial"]
    if state.get("strategy_origin"):
        # E8 is one experiment on a fixed parent. Its receipt is handled by
        # the reservation and is published only with the committed update.
        return current, seen
    if state["within"] == 0 and not state.get("fixed"):
        try:
            decision = optional(META / "decision.json")
            if (
                decision
                and "strategy_experiment" not in decision
                # All horizons share the same generation. Only the terminal
                # decision can consume it, even if the learner has moved on.
                and decision.get("status") != "shortlisted"
                and seen < decision["generation"] <= state["completed"]
            ):
                seen = decision["generation"]
                if (
                    decision["parent_recipe"]
                    in recipe_fingerprints(asdict(current)) | {digest(state["recipe"])}
                    and decision["status"] == "adopted"
                    and (not current.native_learning or native_meta.witnessed(decision))
                ):
                    candidate = Recipe.parse(dumps(decision["winner"]))
                    diff = {
                        k
                        for k, v in asdict(candidate).items()
                        if getattr(current, k) != v
                    }
                    if len(diff) == 1 and diff <= set(ONLINE_FIELDS):
                        if (
                            current.native_learning
                            and decision.get("intervention") not in diff
                        ):
                            return current, seen
                        if evidence is not None and state.get("adaptive_strategy"):
                            evidence.update(
                                trial_id=decision["trial_id"],
                                decision=native_meta.adoption_identity(decision)
                                if current.native_learning
                                else digest(decision),
                                field=next(iter(diff)),
                            )
                        current = candidate
        except (KeyError, TypeError, ValueError, OSError):
            traceback.print_exc()
    return current, seen


def branch_strategy(state, current):
    """Apply a confirmed E8 winner to the next unreserved batch, once."""
    origin = state.get("strategy_origin")
    if (
        not origin
        or state.get("strategy_configured")
        or state.get("strategy_applied")
        or state.get("fixed")
    ):
        return current, None
    try:
        decision = optional(META / "decision.json", {})
        parents = recipe_fingerprints(asdict(current))
        if (
            decision.get("status") != "adopted"
            or decision.get("role") != "strategy"
            or decision.get("strategy_experiment") != state["experiment"]
            or decision.get("parent") != origin["key"]
            or decision.get("generation") != origin["generation"]
            or decision.get("steps") != 128
            or decision.get("parent_recipe") not in parents
            or not decision.get("trial_id")
        ):
            return current, None
        candidate = Recipe.parse(dumps(decision["winner"]))
        changes = {k for k, v in asdict(candidate).items() if getattr(current, k) != v}
        if len(changes) == 1 and changes <= set(ONLINE_FIELDS):
            return candidate, {
                "trial_id": decision["trial_id"],
                "decision": digest(decision),
                "field": changes.pop(),
            }
    except (KeyError, TypeError, ValueError, OSError):
        traceback.print_exc()
    return current, None


def _record_strategy(batch, state, change, ready, recipe, examples, select):
    """Record the first affected reservation. Only ledger commit publishes it."""
    configured = state.get("strategy_configured")
    if change:
        field = change["field"]
        configured = batch["strategy_configured"] = {
            **change,
            "previous": getattr(Recipe.parse(dumps(state["recipe"])), field),
            "limit": getattr(recipe, field),
            "configured_step": batch["step"],
        }
    if not configured or (state.get("strategy_applied") and not change):
        return
    field = configured["field"]
    if field == "exploration":
        # The worker fixed the draw count at issue time. Reselecting from
        # the same queue cannot reconstruct a different exploration policy.
        if recipe.native_learning and not change:
            receipt = exploration_receipt(configured, batch)
            if receipt:
                batch["strategy_applied"] = receipt
        return
    if field != "teacher":
        previous = replace(recipe, **{field: configured["previous"]})
        receipt = {**configured, "first_step": batch["step"]}
        if field in TRAINING_FIELDS:
            if (
                field in {"lr", "effective_lr"}
                and previous.actual_lr() == recipe.actual_lr()
            ):
                return
            if field == "objective" and reasoning.example_masses(
                examples, previous.objective
            ) == reasoning.example_masses(examples, recipe.objective):
                return
            if field in CONDITIONAL_FIELDS:
                batch["strategy_probe"] = receipt
                return
        else:
            if not ready and field in {"self_slots", "repair_slots", "thought_slots"}:
                return
            # Same cursor, snapshot of ready rows, seed, exclusions and history.
            # Discard the control cursor and every admission/retirement action.
            control, _, _ = select(previous)
            ids = [x.key() for x in control]
            if ids == batch["ordered_ids"]:
                return
            receipt.update(
                control_ids=digest(ids), batch_ids=digest(batch["ordered_ids"])
            )
        batch["strategy_applied"] = receipt
        return
    if change:
        return  # The workers have not seen the new retry limit yet.
    consumed = set(batch["used"])
    evidence = []
    for row in ready:
        if row.get("id") not in consumed or row["origin"] not in ("self", "revision"):
            continue
        mark = row["recipe"].get("retry_exposure")
        if (
            isinstance(mark, dict)
            and mark.get("policy") == digest(configured)
            and type(mark.get("step")) is int
            and configured["configured_step"] <= mark["step"] <= state["step"]
            and type(mark.get("retries")) is int
            and (
                configured["previous"] < mark["retries"] <= configured["limit"]
                or (
                    row["origin"] == "revision"
                    and mark["retries"] == configured["limit"] < configured["previous"]
                )
            )
        ):
            evidence.append(row["id"])
    if evidence:
        batch["strategy_applied"] = {
            **configured,
            "first_step": batch["step"],
            "row_ids": sorted(set(evidence)),
        }


# These parameters actually affect streaming SFT. OPSD stays a separate trial.
ONLINE_FIELDS = (
    "structure_graph",
    "numeric_distance",
    *LEARNING_SWITCHES,
    "numeric_weighting",
    "effective_lr",
    "teacher",
    "lr",
    "schedule",
    "self_slots",
    "repair_slots",
    "focus",
    "select",
    "thought_slots",
    "trace_mass",
    "pair_share",
    "pair_beta",
    "reference_ce_scale",
    "weight_decay",
    "exploration",
    "objective",
    "targets",
    "field_loss",
    "stagger_anchors",
    "max_grad_norm",
    "structure_practice",
    "numeric_practice",
    "short_series",
    "recover_forecasts",
    "cost_weight",
    "recovery_weight",
)


def dump_example(ex):
    return {
        "task": ex.task.model_dump(mode="json"),
        "answer": ex.answer,
        "reasoning": ex.reasoning,
        "sampled_ids": ex.sampled_ids,
        "feedback": ex.feedback,
        "privileged": ex.privileged,
        "native": ex.native,
    }


def load_example(raw):
    if raw.get("privileged") is not None or raw.get("feedback") is not None:
        raise ValueError("assisted example cannot enter training")
    return Example(**{**raw, "task": Task.model_validate(raw["task"])})


def identity(cfg):
    data = read(INPUT / "manifest.json")
    # A separate schema ID prevents opening a stopped v1 ledger. Scheduling
    # knobs are bound to each reservation, independent of the asset identity.
    layout = settings()
    for section in ("learning", "vision", "evaluation"):
        layout.pop(section, None)
    layout["meta"] = {
        "interval": 3,
        "min_gpu_hours": 2,
        "fraction": 0.10,
        "max_gpu_hours_per_seed": 2,
        "train_seeds": [417, 733],
        "eval_seeds": [53, 97],
        "steps": 2,
    }
    return digest(
        [
            "continuous-native-v4",
            MODEL_REV,
            TRAIN_REV,
            data,
            cfg["seed"],
            cfg["rank"],
            cfg["max_seq_len"],
            layout,
        ]
    )


def status(stage, **data):
    obj = dict(stage=stage, time=time.time(), **data)
    write(STATE / "status.json", obj)
    print(dumps(obj), flush=True)


def pulse(done):
    while not done.is_set():
        atomic.write(STATE / "heartbeat.json", {"time": time.time()})
        done.wait(15)


def ingest(ledger):
    # The queue holds only train cases. Use order of arrival across GPUs.
    files = []
    for p in QUEUE.glob("*/ready/*.json"):
        try:
            files.append((p.stat().st_mtime_ns, p))
        except FileNotFoundError:
            pass
    for _, p in sorted(files):
        if ledger.used(p.stem):
            p.unlink(missing_ok=True)
            continue
        try:
            item = read(p)
            if item["id"] != p.stem:
                raise ValueError("queue identity mismatch")
            yield item
        except (KeyError, ValueError, OSError, TypeError):
            traceback.print_exc()
            p.rename(p.with_suffix(".invalid"))


def observations():
    result = []
    for p in QUEUE.glob("*/last.json"):
        row = optional(p)
        # The anchor supplies examples, not a measure of student competence.
        if row and (
            row.get("role", "student") != "student"
            or (p.parent.name == "0" and row.get("key") == "M0")
        ):
            continue
        if row and "by_topic" in row:
            result.append(row)
    return sorted(result, key=lambda row: row["time"])


class MedChemProvider:
    def __init__(
        self,
        ledger,
        session,
        stream,
        code,
        *,
        enhanced=False,
        supply_path=None,
        legacy_writer_epoch=None,
    ):
        self.legacy_writer_epoch = legacy_writer_epoch
        self.enhanced = enhanced
        self.supply_path = supply_path
        self.ledger, self.session, self.stream, self.code = (
            ledger,
            session,
            stream,
            code,
        )

    def _observations(self, state, gen, weak, *, indexed, skip):
        history = state["history"]
        observation_delta = {}
        if skip:
            # M0 preparation runs off the ledger thread and uses only measured
            # examples. The first normal reservation reads all arrivals.
            windows = []
        elif indexed:
            from .teacher_effect import migrated_history, observations_since

            windows = observations_since(
                QUEUE,
                history,
                gen,
                ledger=self.ledger,
                updates=observation_delta,
                legacy_writers_stopped=bool(self.legacy_writer_epoch)
                and self.legacy_writer_epoch == state.get("epoch"),
            )
            history = migrated_history(history, observation_delta)
        else:
            windows = observations()
        for obs in windows:
            if not any(h.get("block") == obs["block"] for h in history):
                history = [
                    *history,
                    {
                        "block": obs["block"],
                        "weak": weak,
                        "collection": {
                            "by_topic": obs["by_topic"],
                            "trained_topics": {},
                        },
                    },
                ][-12:]
        return history, observation_delta

    @staticmethod
    def _with_training(history, state, weak, trained, recipe, examples):
        # Attach exposures to the last observation without counting a reference
        # label as a successful unaided attempt.
        if not history or not state["within"]:
            history = [
                *history,
                {"weak": weak, "collection": {"by_topic": {}, "trained_topics": {}}},
            ][-12:]
        else:
            # Retrying a failed commit must start from the same exposures.
            history = [*history[:-1], json.loads(dumps(history[-1]))]
        topics = history[-1]["collection"].setdefault("trained_topics", {})
        for topic, count in trained.items():
            topics[topic] = topics.get(topic, 0) + count
        if recipe.learning_v2:
            traces = history[-1]["collection"].setdefault("thought_topics", {})
            for ex in examples:
                if ex.reasoning and not recipe.native_learning:
                    topic = ex.task.verifier_spec["topic"]
                    traces[topic] = traces.get(topic, 0) + 1
        return history

    def refresh_observations(self, state, batch):
        """Reconcile a pending step without changing its checkpoint binding.

        Rebuild both receipts and history from the last committed cursor.
        Reuse only exposure facts from the exact reserved batch. A missing
        or locked log must never cause a fallback to its provisional score.
        """
        previous = batch.get("history") or [{}]
        weak = previous[-1].get("weak", dict.fromkeys(SKILLS, 0.5))
        history, delta = self._observations(
            state,
            batch["generation"],
            weak,
            indexed=True,
            skip="observation_delta" not in batch
            and (not state["step"] or state.get("measured_only", False)),
        )
        recipe = Recipe.parse(dumps(batch["recipe"]))
        examples = (
            (load_example(x) for x in batch["examples"])
            if recipe.learning_v2 and not recipe.native_learning
            else ()
        )
        trained = batch["cursor"].get("last", {}).get("trained_topics", {})
        return self._with_training(
            history, state, weak, trained, recipe, examples
        ), delta

    def reserve(self, state, excluded):
        adopted = {}
        recipe, trial = recipe_for(state, evidence=adopted)
        if self.enhanced and not state.get("fixed"):
            recipe = (
                recipe.upgraded() if state.get("experiment") else recipe.main_policy()
            )
        recipe, change = branch_strategy(state, recipe)
        gen, step = state["completed"] + 1, state["step"] + 1
        measured = state.get("measured_only", False)
        weak = dict.fromkeys(SKILLS, 0.5) if measured else latest_weak()
        history, observation_delta = self._observations(
            state,
            gen,
            weak,
            indexed=recipe.learning_v3,
            skip=measured or (recipe.learning_v3 and not state["step"]),
        )
        ready = list(ingest(self.ledger)) if state["step"] and not measured else []

        if recipe.native_learning and state["step"]:
            self.stream.proc = getattr(self.session, "proc", None)
            self.stream.current_key = state["latest"]

        start_cursor = dict(state["cursor"])
        if recipe.native_learning and "native_exposure" in start_cursor:
            start_cursor["native_exposure"] = native_meta.screened_history(
                start_cursor["native_exposure"]
            )
        if (
            recipe.native_learning
            and trial != state["last_trial"]
            and not state.get("fixed")
        ):
            decision = optional(META / "decision.json", {})
            if (
                native_meta.witnessed(decision)
                and decision.get("generation") == trial
                and decision.get("winner") == asdict(recipe)
            ):
                # An absent or damaged auxiliary comparison cannot block an
                # update, nor can the confirmation scores substitute for it.
                try:
                    screening = optional(
                        META / f"trial-strategy-64-{trial:09}.json", {}
                    )
                    start_cursor["native_exposure"] = native_meta.transfer(
                        start_cursor.get("native_exposure", {}), decision, screening
                    )
                except (OSError, ValueError):
                    traceback.print_exc()

        waiting = (
            {}
            if recipe.native_learning and self.supply_path and state["step"]
            else None
        )

        def select(policy):
            return self.stream.reserve_batch(
                gen,
                state["within"],
                dict(start_cursor, applied_steps=state["step"])
                if policy.learning_v2 and state["step"]
                else start_cursor,
                ready,
                policy,
                weak=weak,
                history=history,
                exclude=excluded,
                **(
                    {"waiting": waiting}
                    if waiting is not None and policy is recipe
                    else {}
                ),
            )

        examples, cursor, used = select(recipe)
        if len(examples) != 16:
            raise ValueError("incomplete train batch")
        b = {
            "step": step,
            "used": used,
            "ordered_ids": [x.key() for x in examples],
            "cursor": cursor,
        }
        if observation_delta:
            b["observation_delta"] = observation_delta
            b["observation_epoch"] = state.get("epoch")
        if state.get("experiment"):
            b["experiment"] = state["experiment"]
        if state.get("experiment") or state.get("adaptive_strategy"):
            _record_strategy(
                b, state, change or adopted or None, ready, recipe, examples, select
            )
        info = cursor["last"]
        for rid in info.get("retired_ids", []):
            if isinstance(rid, str) and rid.isalnum():
                for p in QUEUE.glob("*/ready/" + rid + ".json"):
                    p.unlink(missing_ok=True)
        for rid in info.get("rejected_ids", []):
            if isinstance(rid, str) and rid.isalnum():
                for p in QUEUE.glob("*/ready/" + rid + ".json"):
                    p.rename(p.with_suffix(".invalid"))
        history = self._with_training(
            history, state, weak, info["trained_topics"], recipe, examples
        )
        b = {
            **b,
            "loss_profile": reasoning.PROFILE,
            "dedicated_queues": not state.get("fixed", False),
            "parent": state["latest"],
            "generation": gen,
            "recipe": asdict(recipe),
            "last_trial": trial,
            "code": self.code,
            "identity": state["identity"],
            "history": history,
            "counts": info["origins"],
        }
        if recipe.native_learning:
            b["reference_key"] = (
                state["latest"] if not state["within"] else state["generation_start"]
            )
        b["key"] = digest(b)
        b["examples"] = [dump_example(x) for x in examples]
        if waiting is not None:
            self._publish_inventory(state, b, waiting)
        return json.loads(dumps(b))

    def _publish_inventory(self, state, batch, waiting):
        from .native_distillation import FrozenAdapters

        frozen = FrozenAdapters(self.session, state["latest"])

        @cache
        def verified_weight(key):
            try:
                if frozen.distinct(key):
                    return frozen.verified[key][1]
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                struct.error,
                OverflowError,
            ):
                # A retired or incompatible teacher cannot supply a KD slot.
                return None
            return None

        try:
            atomic.write(
                self.supply_path,
                trace_candidates.inventory(state, batch, waiting, verified_weight),
            )
        except (OSError, ValueError):
            # This is disposable scheduling state. Losing it defers META only.
            traceback.print_exc()
            try:
                self.supply_path.unlink(missing_ok=True)
            except OSError:
                traceback.print_exc()

    @staticmethod
    def _validate_batch(b):
        if b.get("loss_profile") != reasoning.PROFILE:
            raise ValueError(
                "incompatible reserved loss profile, use the original build"
            )
        if (
            digest({k: v for k, v in b.items() if k not in ("key", "examples")})
            != b["key"]
        ):
            raise ValueError("reservation checksum mismatch")
        recipe = Recipe.parse(dumps(b["recipe"]))
        if recipe.native_learning and "reference_key" not in b:
            raise ValueError("missing generation reference")
        examples = [load_example(raw) for raw in b["examples"]]
        if [x.key() for x in examples] != b["ordered_ids"]:
            raise ValueError("reservation checksum mismatch")
        if recipe.native_learning and any(
            x.task.kind == "medchem_plan" and not x.native for x in examples
        ):
            # Previous planner reservations retained only the parsed JSON.
            # Unlike a measured label, a plan cannot be rebuilt from the source.
            raise ValueError("missing native planner response")
        return recipe, examples

    def recover(self, b):
        self._validate_batch(b)
        if not (CKPT / b["key"]).exists():
            return None
        record = verify_checkpoint(CKPT, b["key"], self.session.cfg)
        if (
            record["parent"] != b["parent"]
            or record["ordered_ids"] != b["ordered_ids"]
            or record["metadata"]["batch"] != b["key"]
            or record["metadata"].get("loss_profile") != b["loss_profile"]
        ):
            raise ValueError("published batch mismatch")
        self.session.start(b["key"])
        return record["metrics"]

    def update(self, b):
        recipe, examples = self._validate_batch(b)
        if self.session.key != b["parent"]:
            self.session.start(b["parent"])
        profile = b["loss_profile"]
        info = b.get("cursor", {}).get("last", {})
        mix = {
            k: info[k]
            for k in (
                "reference_slots",
                "transfer_topics",
                "historical_reviews",
                "historical_blind",
                "blind_examples",
                "blind_references",
                "structure_recoveries",
            )
            if k in info
        }
        if b.get("dedicated_queues"):
            # The reservation, not the installed code on recovery, identifies
            # the first update made under the dedicated routing policy.
            mix["dedicated_queues"] = True
        return self.session.train_step(
            examples,
            recipe.actual_lr(),
            key=b["key"],
            parent=b["parent"],
            metadata={
                "loss_profile": profile,
                "reference_key": b.get("reference_key", "M0"),
                "batch": b["key"],
                "generation": b["generation"],
                "recipe": b["recipe"],
                "identity": b["identity"],
                **(
                    {"strategy_probe": b["strategy_probe"]}
                    if "strategy_probe" in b
                    else {}
                ),
                **({"mix": mix} if mix else {}),
            },
        )


def _trial_cursor(state):
    """Only training progression, never examples or sealed evaluation data."""
    cursor = state.get("cursor") or {}
    snapshot = {
        k: cursor[k]
        for k in ("curriculum_steps", "recent_drawings", "exposure", "native_exposure")
        if k in cursor
    }
    if "native_exposure" in snapshot:
        snapshot["native_exposure"] = native_meta.screened_history(
            snapshot["native_exposure"]
        )
    return snapshot


def publish_step(row):
    key = row["key"]
    out = export_job(row)
    write(STATE / "jobs" / f"{row['step']:012}.json", out)
    if row["ended"]:
        write(
            STATE / "generations" / f"{row['generation']:09}.json",
            dict(out, trial_cursor=_trial_cursor(row.get("state", {}))),
        )
    # Job file is the durable notification, never the authority for resuming.
    write(STATE / "published.json", {"step": row["step"], "key": key})


def restore(provider, state):
    """Recreate a damaged tip only from an identical, logged update."""
    key = state["latest"]
    session = provider.session
    if key == "M0":
        return session.start(key)
    try:
        verify_checkpoint(CKPT, key, session.cfg)
    except (ValueError, KeyError, OSError):
        batch = provider.ledger.last_batch()
        expected = state["metrics"].get("peft")
        if (
            not batch
            or batch["key"] != key
            or not expected
            or provider.code != batch["code"]
        ):
            raise
        parent = batch["parent"]
        if parent != "M0":
            verify_checkpoint(CKPT, parent, session.cfg)
        session.start(parent)
        broken = CKPT / key
        if broken.exists():
            broken.rename(CKPT / f".damaged-{key}-{time.time_ns()}")
        result = provider.update(batch)
        if result["peft"] != expected:
            broken.rename(CKPT / f".mismatch-{key}-{time.time_ns()}")
            raise ValueError("replayed update differs from the recorded weights")
        with provider.ledger.db:
            provider.ledger.event("repaired", {"step": batch["step"], "key": key})
        publish_step(next(provider.ledger.since(batch["step"] - 1)))
        return session
    return session.start(key)


def retire_optimizer(ledger, step, *, keep=None):
    # Only disposable intermediate optimizer states. Keep all weights, all
    # generation boundaries and the last two complete recoverable updates.
    row = ledger.db.execute(
        "SELECT key FROM steps WHERE step=? AND ended=0", (step - 2,)
    ).fetchone()
    if row:
        key = row[0]
        if key != keep and len(key) == 64 and all(c in "0123456789abcdef" for c in key):
            folder = CKPT / key
            if not folder.is_symlink():
                (folder / "optimizer.pt").unlink(missing_ok=True)


def branch_recipe(recipe, branch):
    """Isolate each change from the full pre-upgrade MedChem recipe."""
    validate_branch(branch)
    if branch["split"] == "skills-dev-v1":
        return replace(recipe.v4_policy(), **branch["overrides"])
    if any(getattr(recipe, name) for name in V3_FIELDS):
        # A legacy arm may inherit weights and Adam state from a v3 tip.
        # Rebuild its policy, including the pre-v3 slot and brevity defaults.
        recipe = Recipe(lr=recipe.lr)
    baseline = replace(
        recipe.upgraded(),
        **dict.fromkeys(LEARNING_SWITCHES, False),
        numeric_weighting="balanced",
        effective_lr="scaled",
    )
    if branch["arm"] == "E10":
        baseline = replace(baseline, **settings()["learning"])
    return Recipe.parse(dumps(asdict(replace(baseline, **branch["overrides"]))))


def initialize_policy(ledger, state, branch):
    if branch:
        validate_branch(branch)
        if state["step"] == branch["start_step"]:
            if state["latest"] != branch["parent"]:
                raise ValueError("wrong experiment parent")
            state["recipe"] = asdict(
                branch_recipe(Recipe.parse(dumps(state["recipe"])), branch)
            )
            if branch["arm"] in {"measured", "measured_graph", "measured_numeric"}:
                state["measured_only"] = True
            state["experiment"] = branch["experiment"]
            state["experiment_seed"] = branch["seed"]
            state["inherited_generations"] = state["completed"]
            if branch["meta_trials"] and branch["split"] == "skills-dev-v1":
                state["adaptive_strategy"] = True
            if branch["arm"] == "E8":
                state["strategy_origin"] = {
                    "key": branch["parent"],
                    "generation": state["completed"],
                    "trial_cursor": _trial_cursor(state),
                }
        if (
            state.get("experiment") != branch["experiment"]
            or state["step"] < branch["start_step"]
        ):
            raise ValueError("experiment changed during resume")
    elif state.get("experiment"):
        raise ValueError("missing experiment policy")
    elif not state.get("fixed") and not ledger.pending():
        # Make the same policy visible to the first generators and the trainer.
        state["recipe"] = asdict(Recipe.parse(dumps(state["recipe"])).main_policy())
    with ledger.db:
        ledger._set(state)


def mainline():
    with (STATE / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = Event()
        heartbeat = Thread(target=pulse, args=(done,), daemon=True)
        heartbeat.start()
        try:
            return _run_lineage()
        finally:
            done.set()
            heartbeat.join()


def _run_lineage():
    from .prepare import stage_cache
    from .stream import TrainStream

    cfg = config()
    opts = settings()
    spec = read(STATE / "command.json")
    atomic.write(STATE / "policy.json", opts)
    initial = Recipe(lr=cfg["lr"])
    if spec.get("native_learning"):
        initial = initial.v4_policy()
    elif spec.get("learning_v3") and not spec.get("fixed"):
        initial = initial.v3_policy()
    ledger = Ledger(STATE / "ledger.db", identity(cfg), asdict(initial))
    if spec.get("native_learning") and not ledger.state()["recipe"].get(
        "native_learning"
    ):
        raise ValueError("native runs require a new M0 lineage")
    s = ledger.begin(spec["epoch"], spec["count"], resume=spec["resume"])
    code = version()
    if spec.get("fixed"):
        s["fixed"] = True
    elif spec.get("native_learning"):
        s["adaptive_strategy"] = True
    branch = optional(STATE / "branch.json")
    if branch:
        if s.get("experiment_code", code) != code:
            raise ValueError("development code changed during resume")
        s["experiment_code"] = code
    initialize_policy(ledger, s, branch)
    end_step = branch["start_step"] + branch["updates"] if branch else None
    if branch:
        opts["experiment"] = branch
        write(STATE / "policy.json", opts)
    for row in ledger.since(optional(STATE / "published.json", {}).get("step", 0)):
        publish_step(row)

    def stopped():
        return (STATE / "stop").exists()

    def complete():
        return s["completed"] == s["target"] or (
            end_step is not None and s["step"] >= end_step
        )

    def announce(s):
        write(
            STATE / "current.json",
            dict(
                s,
                history=s["history"][-6:],
                cursor=None,
                steer_best=(s.get("cursor") or {}).get("steer_best", {}),
                trial_cursor=_trial_cursor(s),
                limit=steps_for(s["completed"] + 1, opts),
                code=code,
            ),
        )

    announce(s)
    if stopped() or complete():
        status("stopped", step=s["step"])
        return
    status("loading", step=s["step"], generation=s["completed"] + 1)
    stage_cache(Path("/hf"), Path("/tmp/worker-hf"))
    records = load(INPUT, "train", cfg)
    if s["recipe"].get("learning_v3"):
        from . import development_split

        records, held, confirmation = development_split.partition(records)
        signature = development_split.manifest(records, held, confirmation)
        path = STATE / "skills-dev.json"
        if path.exists() and read(path) != signature:
            raise ValueError("development partition changed during resume")
        write(path, signature)
    stream = TrainStream(cfg, records)
    if branch:
        # Preserve the referenced source permutation/cursor and Adam state.
        # Independently seed batch choices, not the frozen data manifest.
        stream.experiment_seed = branch["seed"]
    session = TrainerSession(CKPT, cfg, branch["seed"] if branch else cfg["seed"])
    if s["recipe"].get("learning_v3"):
        from .numeric_objective import NumericObjective

        session.numeric_objective = NumericObjective(records)
    provider = MedChemProvider(
        ledger,
        session,
        stream,
        code,
        enhanced=True,
        supply_path=STATE / trace_candidates.RECEIPT,
        legacy_writer_epoch=spec.get("legacy_writer_epoch"),
    )
    controller = RunController(ledger, provider, opts)
    excluded = set()
    # Prepare labels and load the model concurrently, without any vLLM call.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as executor:
        future = None
        if not s["step"] and not ledger.pending() and not stopped():
            future = executor.submit(provider.reserve, s, excluded)
        restore(provider, s)
        if future and not stopped():
            ledger.reserve(future.result())
    while not stopped() and not complete():
        status(
            "training",
            generation=s["completed"] + 1,
            step=s["step"] + 1,
            within=s["within"] + 1,
            limit=steps_for(s["completed"] + 1, opts),
            parent=s["latest"],
        )
        try:
            row = controller.tick(stopped, excluded)
        except InvalidExample as exc:
            b = ledger.pending()
            if b is None or (CKPT / b["key"]).exists():
                raise
            bad = b["ordered_ids"][exc.index]
            if bad in excluded:
                raise
            excluded.add(bad)
            ledger.abandon({"error": str(exc), "example": bad})
            status("replacing", reason=str(exc), item=bad)
            continue
        if not row:
            break
        excluded.clear()
        s = ledger.state()
        publish_step(row)
        announce(s)
        try:
            retire_optimizer(
                ledger, s["step"], keep=s.get("strategy_origin", {}).get("key")
            )
        except OSError:
            traceback.print_exc()
        status(
            "committed",
            generation=row["generation"],
            step=s["step"],
            end=row["ended"],
            metrics=row["metrics"],
        )
    status("stopped", step=s["step"], completed=s["completed"], manual=stopped())


def post_request(role, gen, key, **extra):
    write(
        REQUESTS / f"{role}-{gen:09}.json",
        dict(role=role, generation=gen, key=key, **extra),
    )


def dispatch():
    cfg = config()
    development = (SERVE / "development.json").exists()
    if not development:
        post_request("steer", 0, "M0")
        post_request("gate", 0, "M0")
    # Failed exports cannot keep newer jobs from being served.
    retry = {}
    attempts = {}
    while True:
        for p in sorted((STATE / "jobs").glob("*.json")):
            item = read(p)
            key = item["key"]
            if time.time() < retry.get(key, 0):
                continue
            try:
                export_adapter(CKPT, key, cfg)
                g = item["generation"]
                if item["ended"] and not development:
                    post_request("steer", g, key)
                    post_request("gate", g, key)
                if item["step"] >= optional(SERVE / "latest.json", {"step": 0})["step"]:
                    write(SERVE / "latest.json", item)
                p.unlink()
                retry.pop(key, None)
                attempts.pop(key, None)
            except Exception as exc:  # noqa: BLE001 - isolate failures at the job boundary
                traceback.print_exc()
                retry[key] = time.time() + 15
                # The last error alone can hide other broken exports. Only
                # the assessment-only host bounds retries, never this worker.
                attempts[key] = attempts.get(key, 0) + 1
                write(
                    SERVE / "error.json",
                    {
                        "key": key,
                        "reason": str(exc),
                        "time": time.time(),
                        "attempts": attempts,
                    },
                )
        time.sleep(1)


def rollout_training(records):
    """Wait for a committed policy before exposing any potential holdout rows."""
    from .development_split import training

    while not (STATE / "current.json").exists():
        if (STATE / "stop").exists():
            raise SystemExit(0)
        time.sleep(0.5)
    policy = read(STATE / "current.json")["recipe"]
    return training(records) if policy.get("learning_v3") else records


def generate(replica):
    from .stream import rollout

    cfg = config()
    records = rollout_training(load(INPUT, "train", cfg))
    directory = QUEUE / str(replica)
    ready = directory / "ready"
    ready.mkdir(exist_ok=True, parents=True)
    fleet = Fleet(cfg, CKPT, Path("/tmp/rollout"))
    fleet.urls = [f"http://vllm{replica}:8000/v1"]
    fleet.limit = cfg["concurrency"]
    wait_for_servers(fleet)
    tracking = optional(
        directory / "counter.json",
        {"sequence": 0, "gpu_seconds": 0, "tokens": 0, "calls": 0},
    )
    nmax = settings()["queue_per_replica"]
    while True:
        if len(list(ready.glob("*.json"))) >= nmax:
            time.sleep(3)
            continue
        state = optional(STATE / "current.json", {})
        model = optional(SERVE / "latest.json", {})
        # A frozen copy of our own initial checkpoint continues supplying
        # successful native turns while the student recovers its opening policy.
        key = "M0" if replica == 0 else model.get("key", "M0")
        g = state.get("completed", 0) + 1
        seq = 5 * tracking["sequence"] + replica
        start = time.monotonic()

        def progress(stats, seq=seq, key=key, g=g):
            write(
                directory / "progress.json",
                dict(stats, block=seq, key=key, generation=g, time=time.time()),
            )

        def publish(item):
            write(ready / (item["id"] + ".json"), item)

        progress({"tasks": 16, "completed": 0})
        try:
            result = rollout(
                cfg,
                records,
                fleet,
                key,
                g,
                seq,
                Recipe(**state.get("recipe", {})),
                publish,
                lambda: None,
                weak=latest_weak(),
                history=state.get("history", []),
                on_progress=progress,
            )
            write(
                directory / "last.json",
                dict(result, block=seq, key=key, generation=g, time=time.time()),
            )
            tracking["sequence"] += 1
            for k in ("tokens", "calls"):
                tracking[k] += result.get(k, 0) + result.get("planning", {}).get(k, 0)
            counts = tracking.setdefault("counts", {})
            for k in (
                "tasks",
                "first_correct",
                "retries",
                "revisions",
                "verified_count",
                "published",
                "reasoning_published",
                "recovered",
                "unresolved",
                "first_truncated",
                "corrected",
            ):
                counts[k] = counts.get(k, 0) + result.get(k, 0)
            tracking.pop("failure", None)
        except Exception as exc:  # noqa: BLE001 - isolate failures at the job boundary
            traceback.print_exc()
            tracking["failure"] = str(exc)[:300]
            tracking["sequence"] += 1
            time.sleep(5)
        tracking["gpu_seconds"] += time.monotonic() - start
        write(directory / "counter.json", tracking)


def entry():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "role",
        choices=["train", "generate", "dispatch", "shadow", "fork", "branch-export"],
    )
    parser.add_argument("--replica", type=int, choices=range(5))
    parser.add_argument("--gen", type=int)
    parser.add_argument("--key")
    a = parser.parse_args()
    if a.role == "train":
        try:
            mainline()
        except Exception as exc:
            status("recovering", error=type(exc).__name__, message=str(exc)[:500])
            raise
    elif a.role == "generate":
        # Keep the original pinned-block worker for the fixed-policy control.
        command = optional(STATE / "command.json", {})
        if command.get("fixed") and not command.get("native_learning"):
            generate(a.replica)
        else:
            from .online import serve

            serve(a.replica)
    elif a.role == "branch-export":
        branch = validate_branch(read(SERVE / "development.json"))
        for key in dict.fromkeys((branch["parent"], a.key)):
            if key != "M0":
                export_adapter(CKPT, key, config())
    elif a.role == "dispatch":
        dispatch()
    elif a.role == "shadow":
        from .shadow import compare

        compare()
    elif a.role == "fork":
        cfg = config()
        ident = identity(cfg)
        initial = asdict(Recipe(lr=cfg["lr"]))
        source = Ledger(Path("/source/ledger.db"), ident, initial)
        if not a.gen and source.state()["recipe"].get("learning_v3"):
            initial = asdict(Recipe(lr=cfg["lr"]).v4_policy())
        target = Ledger(STATE / "ledger.db", ident, initial)
        target.branch(source, a.gen)
        for row in target.since(0):
            if row["ended"]:
                publish_step(row)


if __name__ == "__main__":
    entry()
