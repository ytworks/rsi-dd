"""Versioned, train-only observations inside an original Inkling thinking turn.

The public question specifies the syntax. Only the observed rows in the
question and the visible drawings supply the answers to these checks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from .common import digest
from .tasks import feature_counts, unique

FORMAT = "assay-json-v1"
PREFIX = "MEDCHEM_EVIDENCE_V1 "
INSTRUCTION = (
    "\nIn your thinking, explain the chemical reasoning in words. Cite compound letters "
    "and visible E-numbers. Keep measurements, units and comparison symbols in facts. "
    "Reserve answer fields, lists and booleans for the final answer. "
    "End the thinking block with one line "
    "starting with MEDCHEM_EVIDENCE_V1 followed by a JSON object with exactly two fields: "
    '"unit" (copy the assay unit exactly) and "facts" (an object of supporting observations). '
    "Include at least one visible reading as reading.ROW.ID with its numeric value. "
    "Use the E-number for ROW and the compound letter for ID, separated by dots. "
    'Optional facts: difference.X.Y = X minus Y, higher.X.Y = the higher ID or "equal", '
    "heavy_atoms.ID, nitrogens.ID, oxygens.ID, halogens.ID = integer counts. "
    "Use only displayed measurements and drawings. Keep predictions out of facts. "
    "Return just the originally requested answer JSON in your final response."
)
FEATURES = ("heavy_atoms", "nitrogens", "oxygens", "halogens")
_MARKER = "medchem_evidence"
# Keep v1 immutable: its literal prompt is part of the stored task identity.
CURRENT = "assay-json-v2"
CURRENT_PREFIX = "MEDCHEM_EVIDENCE_V2 "
CURRENT_INSTRUCTION = (
    "\nIn your thinking, reason freely about the structures and the measured series. "
    "Explain which observed compounds inform the prediction and why, including uncertainty. "
    "Finish your thinking with one line starting with MEDCHEM_EVIDENCE_V2 followed by "
    'a JSON object with exactly "unit" (copy the assay unit) and "facts" (an object). '
    "Cite a visible measurement as reading.ROW.ID with its numeric value, using the E-number "
    "and compound letter. For a candidate X and an observed analogue Y, use delta.FEATURE.X.Y "
    "for the signed count in X minus that in Y and include Y's reading. FEATURE is heavy_atoms, "
    "nitrogens, oxygens or halogens. FEATURE.ID gives an individual atom count. "
    "For two observed compounds use difference.X.Y for X minus Y or higher.X.Y for the ID "
    'with the larger value or "equal". Include only facts you used, with no predictions. '
    "Return the requested answer JSON alone in your final response."
)
_FORMATS = {
    FORMAT: (PREFIX, INSTRUCTION),
    CURRENT: (CURRENT_PREFIX, CURRENT_INSTRUCTION),
}


def request(task, recipe):
    """Stamp new forecast tasks only. Old jobs reconstruct the original prompt."""
    if "evidence_format" not in recipe:
        return task
    fmt = recipe["evidence_format"]
    if fmt not in _FORMATS:
        raise ValueError("unknown forecast evidence format")
    spec = task.verifier_spec
    if spec["family"] != "prediction" and not (
        spec["family"] == "ranking" and task.est_difficulty >= 1
    ):
        return task
    prompt = task.prompt + _FORMATS[fmt][1]
    return task.model_copy(
        update={
            "task_id": digest([fmt, task.task_id, prompt]),
            "prompt": prompt,
            "verifier_spec": dict(spec, evidence_format=fmt, original_id=task.task_id),
        }
    )


def original(task):
    """Final-only and auxiliary exercises never ask for a missing thinking block."""
    if "evidence_format" not in task.verifier_spec:
        return task
    spec = dict(task.verifier_spec)
    fmt = spec.pop("evidence_format")
    if fmt not in _FORMATS or not task.prompt.endswith(_FORMATS[fmt][1]):
        raise ValueError("inconsistent forecast evidence request")
    original_id = spec.pop("original_id")
    if task.task_id != digest([fmt, original_id, task.prompt]):
        raise ValueError("forecast evidence request mismatch")
    return task.model_copy(
        update={
            "task_id": original_id,
            "prompt": task.prompt.removesuffix(_FORMATS[fmt][1]),
            "verifier_spec": spec,
        }
    )


@dataclass(frozen=True)
class Table:
    observed: dict
    drawings: dict
    recorded: str
    endpoint: str
    unit: str
    rows: dict


def visible_table(task):
    """Bind every E-number to exactly one displayed label and decimal literal."""
    from .turns import forecast_drawings

    drawings = forecast_drawings(task)
    spec = task.verifier_spec
    observed = {k: v for k, v in spec["values"].items() if k not in spec["labels"]}
    prefix = "Same assay. Recorded "
    (recorded,) = (s for s in task.prompt.splitlines() if s.startswith(prefix))
    header, sep, body = recorded.removeprefix(prefix).partition("): ")
    endpoint, opening, unit = header.partition(" (")
    if not (sep and endpoint and opening and unit and body.endswith(".")):
        raise ValueError("invalid assay header")
    rows = {}
    for item in body[:-1].split("; "):
        name, sep, value = item.partition(" = ")
        tag, label = name.split()
        if (
            not sep
            or not tag.startswith("E")
            or not tag[1:].isascii()
            or not tag[1:].isdigit()
            or tag[1] == "0"
            or tag in rows
            or label not in observed
            or value != str(observed[label])
        ):
            raise ValueError("unbound observed measurement")
        rows[tag] = label
    if (
        not observed
        or len(rows) != len(observed)
        or set(rows.values()) != observed.keys()
    ):
        raise ValueError("invalid observed measurement set")
    return Table(observed, drawings, recorded, endpoint, unit, rows)


@dataclass(frozen=True)
class Proof:
    keys: tuple[str, ...]
    payload: str

    @property
    def support(self):
        # Derived differences are useful exercises, not additional observations.
        return sum(not k.startswith("difference.") for k in self.keys)


def _number(value):
    # JSON true == 1 in Python. Never coerce booleans or numeric strings.
    if type(value) not in (int, Decimal) or not Decimal(value).is_finite():
        raise ValueError("invalid observation number")
    return Decimal(value)


def _constant(_):
    raise ValueError("non-finite observation")


def verify_payload(task, payload):
    """Verify every field. No verifier instructions or guessed labels from the model."""
    return _verify(
        visible_table(task),
        payload,
        partial=False,
        fmt=task.verifier_spec["evidence_format"],
    )


def _verify(table, payload, *, partial, fmt):
    if not isinstance(payload, str) or not payload or len(payload.splitlines()) != 1:
        raise ValueError("expected a single evidence line")
    data = json.loads(
        payload, object_pairs_hook=unique, parse_float=Decimal, parse_constant=_constant
    )
    observed, drawings, rows = table.observed, table.drawings, table.rows
    if (
        type(data) is not dict
        or set(data) != {"unit", "facts"}
        or data["unit"] != table.unit
        or type(data["facts"]) is not dict
        or not data["facts"]
    ):
        raise ValueError("invalid observation envelope")
    seen, accepted = set(), {}
    for name, value in data["facts"].items():
        match name.split("."):
            case ["reading", tag, label] if rows.get(tag) == label:
                key = f"reading.{label}"
                valid = _number(value) == Decimal(str(observed[label]))
            case ["difference" | "higher" as op, a, b] if (
                a != b and a in observed and b in observed
            ):
                x, y = Decimal(str(observed[a])), Decimal(str(observed[b]))
                if op == "difference":
                    key = name
                    valid = _number(value) == Fraction(x) - Fraction(y)
                else:
                    key = ".".join((op, *sorted((a, b))))
                    valid = value == (a if x > y else b if x < y else "equal")
            case ["delta", feature, candidate, anchor] if (
                fmt == CURRENT
                and feature in FEATURES
                and candidate in drawings
                and candidate not in observed
                and anchor in observed
            ):
                key = name
                valid = type(value) is int and value == feature_delta(
                    drawings, feature, candidate, anchor
                )
            case [feature, label] if feature in FEATURES and label in drawings:
                key = name
                valid = (
                    type(value) is int
                    and value == feature_counts(drawings[label])[feature]
                )
            case _:
                raise ValueError("unknown or hidden observation")
        if key in seen:
            raise ValueError("duplicate observation")
        seen.add(key)
        if valid:
            accepted[key] = (name, value)
        elif not partial:
            raise ValueError("incorrect observation")
    if not any(key.startswith("reading.") for key in accepted):
        raise ValueError("missing source reading")
    for key in tuple(accepted):
        if key.startswith("delta.") and "reading." + key.split(".")[-1] not in accepted:
            if not partial:
                raise ValueError("missing measured analogue")
            del accepted[key]
    if len(accepted) != len(seen):
        # A miss supplies only independently correct observations. Preserve
        # decimal precision, never serialize the failed assertion or prose.
        facts = ",".join(
            json.dumps(k) + ":" + (str(v) if isinstance(v, Decimal) else json.dumps(v))
            for k, v in accepted.values()
        )
        payload = '{"unit":' + json.dumps(table.unit) + ',"facts":{' + facts + "}}"
    return Proof(tuple(sorted(accepted)), payload)


def feature_delta(drawings, feature, candidate, anchor):
    return (
        feature_counts(drawings[candidate])[feature]
        - feature_counts(drawings[anchor])[feature]
    )


class InvalidNarrative(ValueError):
    """No narrative channel. Its scientific content is never graded as a label."""


def _channels(task, reasoning):
    if not isinstance(reasoning, str):
        raise TypeError("invalid thinking field")
    original(task)
    fmt = task.verifier_spec["evidence_format"]
    prefix = _FORMATS[fmt][0]
    prose, sep, last = reasoning.rstrip().rpartition("\n")
    if (
        not sep
        or _MARKER in prose.lower()
        or not last.startswith(prefix)
        or "<|" in reasoning
    ):
        raise ValueError("missing or ambiguous evidence line")
    return prose, last.removeprefix(prefix)


def verified_facts(task, reasoning):
    """Authenticate the envelope independently of narrative eligibility."""
    _, payload = _channels(task, reasoning)
    return verify_payload(task, payload)


def split_turn(task, reasoning, *, partial=False):
    """Parse only the declared evidence channel. Free text is not an oracle.

    Free text is a sampled prefix for self-distillation, never a hard target.
    Genuine sampled IDs are kept even for unusual chemical notation.
    """
    if not isinstance(reasoning, str):
        raise TypeError("invalid thinking field")
    if "evidence_format" not in task.verifier_spec:
        if (
            _MARKER in reasoning.lower()
            or _MARKER in task.prompt.lower()
            or "original_id" in task.verifier_spec
        ):
            raise ValueError("unexpected evidence format")
        return reasoning, None
    prose, payload = _channels(task, reasoning)
    proof = _verify(
        visible_table(task),
        payload,
        partial=partial,
        fmt=task.verifier_spec["evidence_format"],
    )
    if not partial and not prose.strip():
        raise InvalidNarrative("missing thinking prefix")
    return prose, proof


def signals_for_keys(keys):
    """Capabilities, not the number of easy rows copied or paraphrased."""
    found = {"anchor"}
    for key in keys:
        op = key.partition(".")[0]
        if op in FEATURES:
            found.add("structure")
        elif op in ("higher", "difference"):
            found.add("contrast")
        elif op == "delta":
            found.update(("structure", "transfer"))
    return tuple(sorted(found))


def learning_signals(task, reasoning):
    if "evidence_format" not in task.verifier_spec:
        return ()
    return signals_for_keys(verified_facts(task, reasoning).keys)


def skill_priority(skills):
    if "transfer" in skills:
        return 3
    return int("structure" in skills) + int("contrast" in skills)


def comparison_key(task, reasoning):
    """Tie-break between independently correct samples, never certify prose.

    Verified operations take precedence over any surface cue. Only on a tie
    distinguish a phrase from a one-word acknowledgement or repetition.
    """
    prose, proof = split_turn(task, reasoning)
    explanation = (
        len(
            {
                word.casefold()
                for word in prose.split()
                if any(c.isalpha() for c in word)
            }
        )
        > 1
    )
    return (skill_priority(signals_for_keys(proof.keys)) if proof else 0, explanation)
