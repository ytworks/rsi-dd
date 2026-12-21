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


def request(task, recipe):
    """Stamp new forecast tasks only. Old jobs reconstruct the original prompt."""
    if "evidence_format" not in recipe:
        return task
    if recipe["evidence_format"] != FORMAT:
        raise ValueError("unknown forecast evidence format")
    spec = task.verifier_spec
    if spec["family"] != "prediction" and not (
        spec["family"] == "ranking" and task.est_difficulty >= 1
    ):
        return task
    prompt = task.prompt + INSTRUCTION
    return task.model_copy(
        update={
            "task_id": digest([FORMAT, task.task_id, prompt]),
            "prompt": prompt,
            "verifier_spec": dict(
                spec, evidence_format=FORMAT, original_id=task.task_id
            ),
        }
    )


def original(task):
    """Final-only and auxiliary exercises never ask for a missing thinking block."""
    if "evidence_format" not in task.verifier_spec:
        return task
    spec = dict(task.verifier_spec)
    if spec.pop("evidence_format") != FORMAT or not task.prompt.endswith(INSTRUCTION):
        raise ValueError("inconsistent forecast evidence request")
    original_id = spec.pop("original_id")
    if task.task_id != digest([FORMAT, original_id, task.prompt]):
        raise ValueError("forecast evidence request mismatch")
    return task.model_copy(
        update={
            "task_id": original_id,
            "prompt": task.prompt.removesuffix(INSTRUCTION),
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
    return _verify(visible_table(task), payload, partial=False)


def _verify(table, payload, *, partial):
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
    if len(accepted) != len(seen):
        # A miss supplies only independently correct observations. Preserve
        # decimal precision, never serialize the failed assertion or prose.
        facts = ",".join(
            json.dumps(k) + ":" + (str(v) if isinstance(v, Decimal) else json.dumps(v))
            for k, v in accepted.values()
        )
        payload = '{"unit":' + json.dumps(table.unit) + ',"facts":{' + facts + "}}"
    return Proof(tuple(sorted(accepted)), payload)


class InvalidNarrative(ValueError):
    """The body violates the channel contract, even if the facts are valid."""


def _check_references(table, prose):
    """Check reserved syntax, never count natural language as verified facts.

    Chemical terms like sp2, CF3 and donors/acceptors are ordinary words.
    Numeric literals and structured predictions belong in their own channels.
    A verbatim quotation of a displayed measurement earns no additional credit.
    """
    if not any(c.isalpha() for c in prose) or any(c in prose for c in "{}[]"):
        raise InvalidNarrative("expected a narrative, not another answer")
    separators = str.maketrans({c: " " for c in ",;:!?\n\t()\"'‘’“”"})
    tokens = prose.translate(separators).split()
    i = 0
    while i < len(tokens):
        token = tokens[i].rstrip(".")
        i += 1
        if token in table.rows:
            label = table.rows[token]
            if (
                i < len(tokens)
                and tokens[i].rstrip(".") in table.drawings
                and tokens[i].rstrip(".") != label
            ):
                raise InvalidNarrative("mismatched source label")
            if i + 1 < len(tokens) and tokens[i + 1] == "=":
                quote = [label, "=", str(table.observed[label]), *table.unit.split()]
                actual = tokens[i : i + len(quote)]
                actual[-1] = actual[-1].rstrip(".")
                if actual != quote:
                    raise InvalidNarrative("inconsistent source quotation")
                i += len(quote)
            continue
        if token == table.endpoint:
            continue
        stem = token.lstrip("+−-.")
        if (
            token.lower() in {"true", "false"}
            or token.startswith("E")
            and token[1:].isdecimal()
            or stem[:1].isnumeric()
            or any(c in "=<>≤≥≈≃%µμ" for c in token)
            or token == table.unit
            or token.partition("/")[0]
            in {
                "M",
                "mM",
                "uM",
                "nM",
                "pM",
                "fM",
                "mol",
                "mmol",
                "nmol",
                "g",
                "mg",
                "ug",
                "ng",
            }
            or token.lower().endswith(("molar", "moles", "grams", "liters", "litres"))
        ):
            raise InvalidNarrative("reserved quantity or answer outside evidence block")


def split_turn(task, reasoning, *, partial=False):
    """Keep full-turn and projected-fact eligibility separate.

    Never rewrite the original string or the sampled IDs. Malformed or missing
    evidence on a new prompt cannot fall back to parsing prose for credit.
    """
    if not isinstance(reasoning, str):
        raise TypeError("invalid thinking field")
    if "evidence_format" not in task.verifier_spec:
        if (
            _MARKER in reasoning.lower()
            or INSTRUCTION in task.prompt
            or "original_id" in task.verifier_spec
        ):
            raise ValueError("unexpected evidence format")
        return reasoning, None
    original(task)
    prose, sep, last = reasoning.rstrip().rpartition("\n")
    if (
        not sep
        or _MARKER in prose.lower()
        or not last.startswith(PREFIX)
        or "<|" in reasoning
    ):
        raise ValueError("missing or ambiguous evidence line")
    table = visible_table(task)
    proof = _verify(table, last.removeprefix(PREFIX), partial=partial)
    if not partial:
        _check_references(table, prose)
    return prose, proof
