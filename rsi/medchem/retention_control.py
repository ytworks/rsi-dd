"""Offline train-only contrast between old verified targets and a fresh teacher.

The caller supplies cases from the hash-checked train split and joins receipts
to the corresponding committed examples in the private training history.
No replay target, trajectory, image or prompt is stored in a public receipt.
"""

from __future__ import annotations

import json

from rsi.store.schemas import derive_seed

from . import blind, stream, structured_evidence, syllabus
from .common import VERSION, digest, dumps
from .inference import validate_key
from .tasks import unique

FORMAT = "medchem-train-replay-v1"
PANEL_FORMAT = "medchem-panel-replay-v1"
SHORT_FORMAT = "medchem-short-replay-v4"
NATIVE_FORMAT = "medchem-native-replay-v4"
NATIVE_PANEL_FORMAT = "medchem-native-panel-replay-v4"
_NATIVE = (SHORT_FORMAT, NATIVE_FORMAT, NATIVE_PANEL_FORMAT)
_FIELDS = {
    "format",
    "version",
    "source_id",
    "row_id",
    "task_hash",
    "answer_hash",
    "generation",
    "teacher_key",
    "origin",
    "role",
    "seed",
    "family",
    "form",
    "level",
    "variant",
    "short_series",
    "target_index",
    "draft_level",
}


def _check_case(case):
    if any(case.get(k, "train") != "train" for k in ("split", "role")) or (
        "max_public_similarity" in case
    ):
        raise ValueError("expected a public train source")


def _source(case):
    # Production group IDs are already anonymized. Never copy an unsanitized
    # source name from an unversioned legacy training fixture into the receipt.
    group = case["group"]
    return (
        group
        if len(group) == 64 and all(c in "0123456789abcdef" for c in group)
        else digest(group)
    )


def capture(case, row, *, admitted=None):
    """Return a receipt for an original verified draw or a legacy reference.

    Native draws can use non-canonical representations. Legacy controls lack
    sampled history and can only reconstruct their measured reference.
    """
    _check_case(case)
    if (
        row["split"] != "train"
        or row["source_id"] != case["group"]
        or row["version"] != VERSION
        or row["id"] != digest({k: row[k] for k in stream._FIELDS})
        or row["answer_hash"] != digest(row["answer"])
    ):
        raise ValueError("invalid training row")
    if row["origin"] not in ("self", "revision"):
        return None
    validate_key(row["teacher_key"])
    ex = stream._restore(case, row, effort=None)
    recipe = row["recipe"]
    role = recipe.get("role", "unknown")
    if recipe.get("native_learning"):
        # A later verified draw can supersede a malformed first correct draw.
        chosen = admitted if admitted is not None else ex
        source = chosen.native["answer_source"]
        trial = next(
            (t for t in ex.native["trials"] if t["response_hash"] == source), None
        )
        if (
            not trial
            or not trial["exact"]
            or trial["answer"] != chosen.answer
            or chosen.native != dict(ex.native, answer_source=source)
            or chosen.task
            != ex.task.model_copy(update={"proposer_ckpt": trial["checkpoint"]})
        ):
            raise ValueError("admitted answer is not an original verified draw")
        ex, role = chosen, trial["role"]
        task = ex.task
    else:
        task = structured_evidence.original(ex.task)
        if dumps(task.verifier_spec["expected"]) != ex.answer:
            return None
    if task.kind != "medchem":
        return None
    slot = syllabus.Slot(**recipe["slot"])
    planned = "plan" in recipe
    plan = json.loads(recipe["plan"], object_pairs_hook=unique) if planned else {}
    if planned and recipe.get("panel_plan"):
        fmt = NATIVE_PANEL_FORMAT if recipe.get("native_learning") else PANEL_FORMAT
    elif recipe.get("native_learning"):
        fmt = SHORT_FORMAT if recipe.get("short_series") else NATIVE_FORMAT
    else:
        fmt = FORMAT
    body = {
        "format": fmt,
        "version": VERSION,
        "source_id": _source(case),
        "row_id": row["id"],
        "task_hash": digest(task.model_dump(mode="json")),
        "answer_hash": digest(ex.answer),
        "generation": task.gen,
        "teacher_key": task.proposer_ckpt,
        "origin": row["origin"],
        "role": role,
        "seed": task.seed,
        "family": slot.family,
        "form": slot.form,
        "level": int(task.est_difficulty),
        "variant": plan.get("variant", slot.form % 2),
        "short_series": recipe.get("short_series", False),
        "target_index": plan.get("target"),
        "draft_level": recipe["level"] if planned else None,
    }
    receipt = dict(body, checksum=digest(body))
    _validate(case, receipt, task.gen + 1)
    return receipt


def _validate(case, record, generation):
    _check_case(case)
    if (
        set(record) != _FIELDS | {"checksum"}
        or record["checksum"] != digest({k: record[k] for k in _FIELDS})
        or record["format"] not in (FORMAT, PANEL_FORMAT, *_NATIVE)
        or record["format"] == SHORT_FORMAT
        and (
            record["family"] not in ("prediction", "ranking")
            or not record["short_series"]
        )
        or record["format"] in (PANEL_FORMAT, NATIVE_PANEL_FORMAT)
        and (record["family"] != "structure" or record["target_index"] is None)
        or record["version"] != VERSION
        or record["source_id"] != _source(case)
        or record["origin"] not in ("self", "revision")
        or record["role"]
        not in ("student", "specialist", "historical", "general", "teaching", "unknown")
        or record["family"] not in syllabus.FAMILIES
        or any(
            type(record[k]) is not int
            for k in ("generation", "form", "seed", "level", "variant")
        )
        or type(generation) is not int
        or not 1 <= record["generation"] < generation
        or record["form"] not in range(4)
        or record["variant"] not in (0, 1)
        or record["level"] not in range(3)
        or type(record["short_series"]) is not bool
    ):
        raise ValueError("invalid past training receipt")
    idx, level = record["target_index"], record["draft_level"]
    if (idx, level) != (None, None) and not (
        type(idx) is int
        and 0 <= idx < 8
        and type(level) is int
        and level in range(3)
        and not record["short_series"]
    ):
        raise ValueError("invalid past plan")
    for k in ("teacher_key", "task_hash", "row_id", "answer_hash"):
        validate_key(record[k])


def _build(case, record, generation, key, seed):
    family, form = record["family"], record["form"]
    slot = syllabus.Slot(family, form, "review", syllabus.FORMS[family][form])
    target = None
    if record["target_index"] is not None:
        draft = stream._make(
            case,
            slot,
            seed,
            generation,
            key,
            level=record["draft_level"],
            variant=0,
            native=record["format"] in _NATIVE,
        )
        if record["format"] in (PANEL_FORMAT, NATIVE_PANEL_FORMAT):
            from .teacher import planning_panel

            draft = planning_panel(draft, case)
        drawings = draft.verifier_spec["draw"]
        if record["target_index"] >= len(drawings):
            raise ValueError("unavailable training target")
        target = drawings[record["target_index"]]
    return stream._make(
        case,
        slot,
        seed,
        generation,
        key,
        target=target,
        level=record["level"],
        variant=record["variant"],
        short_series=record["short_series"],
        native=record["format"] in _NATIVE,
    )


def replay(case, record, *, generation, original=None):
    """A native draw requires the exact committed example, including its IDs."""
    _validate(case, record, generation)
    task = _build(
        case, record, record["generation"], record["teacher_key"], record["seed"]
    )
    if digest(task.model_dump(mode="json")) != record["task_hash"]:
        raise ValueError("training question changed")
    if record["format"] in _NATIVE:
        if (
            original is None
            or original.task != task
            or original.supervision != "sft"
            or digest(original.answer) != record["answer_hash"]
            or not original.native
            or not original.native.get("answer_source")
            or not any(
                t["response_hash"] == original.native["answer_source"]
                and t["exact"]
                and t["answer"] == original.answer
                and t["checkpoint"] == record["teacher_key"]
                and t["role"] == record["role"]
                and blind.trial_valid(task, t)
                for t in original.native["trials"]
            )
        ):
            raise ValueError("missing or invalid committed draw")
        return original
    if original is not None:
        raise ValueError("unexpected draw for legacy reference")
    ex = stream._verified(task, dumps(task.verifier_spec["expected"]))
    if digest(ex.answer) != record["answer_hash"]:
        raise ValueError("past answer cannot be reproduced")
    return ex


def paired(
    case,
    record,
    *,
    generation,
    teacher_key,
    seed,
    ask,
    proc=None,
    cfg=None,
    original=None,
):
    """One matched pair for two separate arms, or None if either arm is unusable.

    Record the number of skipped pairs in the trial. The new draw is performed
    exactly once, without exposing the verifier, answer, or previous reasoning.
    """
    if record["format"] in _NATIVE:
        if cfg is None or proc is None or original is None:
            return None
        from .outcome_learning import answer_ids

        if answer_ids(proc, original, cfg) is None:
            return None
    past = replay(case, record, generation=generation, original=original)
    validate_key(teacher_key)
    if type(seed) is not int or seed == record["seed"]:
        raise ValueError("fresh training seed required")
    new = _build(case, record, generation, teacher_key, seed)
    if new.verifier_spec["topic"] != past.task.verifier_spec[
        "topic"
    ] or stream._identity(new, "self") == stream._identity(past.task, "self"):
        return None
    draw = derive_seed(seed, "historical", 0)
    reply = ask(teacher_key, (blind.view(new), draw, ""))
    if not stream._complete(reply):
        return None
    try:
        fresh = stream._verified(new, reply["answer"])
        if cfg is not None:
            from dataclasses import replace

            from .outcome_learning import admit_answer

            trial = blind.sample(new, teacher_key, "historical", draw, reply, cfg)
            native = {
                "trials": [trial],
                "teacher": None,
                "answer_source": trial["response_hash"],
            }
            fresh = admit_answer(proc, replace(fresh, native=native))
    except stream._INVALID:
        return None
    return {"past_verified": past, "historical_teacher": fresh}
