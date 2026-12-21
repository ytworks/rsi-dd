"""Immutable, verifier-free wire identities for one independent model draw."""

from __future__ import annotations

from dataclasses import dataclass

from .common import VERSION, digest

PROTOCOL = "native-io-v4"


@dataclass(frozen=True)
class NativeQuestion:
    question_id: str
    prompt: str
    image_hashes: tuple[str, ...]
    specification_hash: str
    inference_config_hash: str


@dataclass(frozen=True)
class NativeResponse:
    question_id: str
    checkpoint_id: str
    seed: int
    reasoning: str
    answer: str
    generated_ids: tuple[int, ...] | None
    finish_reason: str
    response_hash: str


@dataclass(frozen=True)
class Outcome:
    response_hash: str
    exact: bool
    credit: float
    component_scores: tuple[tuple[str, float], ...]
    error_categories: tuple[str, ...]


def policy(cfg, kind):
    from rsi.train.data import effort_value

    from .inference import ContextWindowInference

    effort = cfg["plan_effort" if kind == "medchem_plan" else "effort"]
    return ContextWindowInference(reasoning_effort=effort_value(effort))


def policy_hash(cfg, kind):
    return digest([PROTOCOL, policy(cfg, kind).model_dump(mode="json")])


def question(task, config_hash):
    # Exclude verifier, target and checkpoint from the identity. Bind the exact
    # public bytes and their order, including the generation settings.
    spec = digest([PROTOCOL, VERSION, task.kind, task.prompt, task.image_refs])
    return NativeQuestion(
        digest([spec, config_hash]),
        task.prompt,
        tuple(task.image_refs),
        spec,
        config_hash,
    )


def response(
    question_id, checkpoint, seed, reasoning, answer, ids, finish_reason="stop"
):
    if not all(isinstance(v, str) for v in (reasoning, answer, finish_reason)):
        raise ValueError("non-text model response")
    data = (
        question_id,
        checkpoint,
        seed,
        reasoning,
        answer,
        tuple(ids) if ids is not None else None,
        finish_reason,
    )
    return NativeResponse(*data, digest([PROTOCOL, *data]))


def bind(q, key, seed, row):
    draw = response(
        q.question_id,
        key,
        seed,
        row["reasoning"],
        row["answer"],
        row["ids"],
        row["finish_reason"],
    )
    return {
        "question_id": q.question_id,
        "checkpoint": key,
        "seed": seed,
        "inference_config_hash": q.inference_config_hash,
        "response_hash": draw.response_hash,
        "completion_hash": digest(
            [draw.response_hash, row.get("tool_calls", []), row["truncated"]]
        ),
    }


def verify(q, key, seed, row):
    if any(row.get(k) != v for k, v in bind(q, key, seed, row).items()):
        raise ValueError("native reply or question changed")
    return row


def complete(row):
    return (
        row.get("finish_reason", "stop") == "stop"
        and not row.get("truncated")
        and not row.get("tool_calls")
    )


def score(spec, row):
    from .tasks import MedChemScorer

    # An incomplete response is a failed observation even if it ends in JSON.
    verdict = MedChemScorer().score(
        spec, row["answer"], tool_calls=() if complete(row) else ({"invalid": True},)
    )
    return Outcome(
        row.get("response_hash", ""),
        verdict.passed,
        verdict.credit,
        tuple(verdict.component_scores.items()),
        tuple(verdict.flags),
    )
