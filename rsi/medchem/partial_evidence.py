"""Independent train exercises projected from the visible parts of a missed forecast.

No sampled prose, guessed measurement or hidden-derived predicate is a target.
Persist validated structured facts, never the narrative of a miss. Rebind
selectors to the source at replay and to the rendered images and observations
at the supervision boundary.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal

from . import structured_evidence as structured
from .common import digest, dumps
from .tasks import feature_counts, images, unique
from .turns import _claim_text, assay_claims

VERSION = "visible-facts-v1"
STEP_VERIFIER = "visible-claims-v5"


@dataclass(frozen=True, order=True)
class VerifiedStep:
    operation: str
    labels: tuple[str, ...]

    @property
    def key(self):
        return ".".join((self.operation, *self.labels))


def _limit(prompt):
    _, sep, rest = prompt.partition("at most ")
    value, suffix, _ = rest.partition(" non-hydrogen atoms")
    return int(value) if sep and suffix and value.isdecimal() else None


def extract_verified_steps(task, reasoning):
    return verified_projection(task, reasoning)[0]


def verified_projection(task, reasoning):
    """Recognize only explicitly correct clauses. Never copy text from a failed turn."""
    if not isinstance(reasoning, str) or not reasoning.strip() or "<|" in reasoning:
        return (), None
    try:
        prose, proof = structured.split_turn(task, reasoning, partial=True)
    except (ArithmeticError, KeyError, TypeError, ValueError, RecursionError):
        return (), None
    if proof is not None:
        return _proof_steps(task, proof), proof.payload
    return _legacy_steps(task, prose), None


def _proof_steps(task, proof):
    steps = set()
    for key in proof.keys:
        op, *labels = key.split(".")
        steps.add(VerifiedStep(op, tuple(labels)))
        if (
            op == "heavy_atoms"
            and labels[0] in task.verifier_spec["labels"]
            and _limit(task.prompt) is not None
        ):
            steps.add(VerifiedStep("within_limit", tuple(labels)))
    return tuple(sorted(steps))


def _legacy_steps(task, reasoning):
    table = structured.visible_table(task)
    observed, drawings = table.observed, table.drawings
    claims = assay_claims(_claim_text(reasoning), table.unit, table.endpoint)
    accepted, contradicted = set(), set()

    def check(step, ok):
        (accepted if ok else contradicted).add(step)

    if claims.unit_declared:
        check(VerifiedStep("unit", ()), claims.units_valid)
    for claim in claims.quantities:
        a, b, label = claim.left, claim.right, claim.label
        if a in observed and b in observed and a != b:
            step = VerifiedStep("difference", (a, b))
            expected = Decimal(str(observed[a])) - Decimal(str(observed[b]))
        elif label in observed:
            step = VerifiedStep("reading", (label,))
            expected = Decimal(str(observed[label]))
        else:
            continue
        check(
            step,
            claim.value == expected
            and claims.units_valid
            and (not claim.eid or f"E{claim.eid} {label} = " in task.prompt),
        )
    for a, op, b, valid in claims.comparisons:
        if a in observed and b in observed and a != b:
            step = VerifiedStep("higher", tuple(sorted((a, b))))
            check(
                step,
                valid
                and (
                    observed[a] > observed[b]
                    if op == ">"
                    else observed[a] < observed[b]
                ),
            )
    for label, n, feature in claims.counts:
        if label in drawings:
            name = "heavy_atoms" if "atom" in feature else feature.rstrip("s") + "s"
            check(
                VerifiedStep(name, (label,)),
                feature_counts(drawings[label])[name] == int(n),
            )
    if _limit(task.prompt) is not None:
        for step in accepted - contradicted:
            if (
                step.operation == "heavy_atoms"
                and step.labels[0] in task.verifier_spec["labels"]
            ):
                accepted.add(VerifiedStep("within_limit", step.labels))
    return tuple(sorted(accepted - contradicted))


def _project(task, keys):
    table = structured.visible_table(task)
    observed, drawings, recorded, unit = (
        table.observed,
        table.drawings,
        table.recorded,
        table.unit,
    )
    if (
        type(keys) is not list
        or not keys
        or len(keys) > 128
        or any(type(k) is not str for k in keys)
        or keys != sorted(set(keys))
    ):
        raise ValueError("invalid observation selectors")
    facts = {}
    limit = _limit(task.prompt)
    for key in keys:
        operation, *labels = key.split(".")
        if key == "unit":
            facts[key] = unit
        elif len(labels) == 1 and operation == "reading":
            facts[key] = observed[labels[0]]
        elif len(labels) == 1 and operation == "within_limit":
            if limit is None or labels[0] not in task.verifier_spec["labels"]:
                raise ValueError("unbound size constraint")
            facts[key] = feature_counts(drawings[labels[0]])["heavy_atoms"] <= limit
        elif (
            operation == "delta"
            and len(labels) == 3
            and labels[0] in structured.FEATURES
            and labels[1] in task.verifier_spec["labels"]
            and labels[2] in observed
            and task.verifier_spec.get("evidence_format") == structured.CURRENT
        ):
            facts[key] = structured.feature_delta(drawings, *labels)
        elif len(labels) == 1 and operation in structured.FEATURES:
            facts[key] = feature_counts(drawings[labels[0]])[operation]
        elif (
            len(labels) == 2
            and labels[0] != labels[1]
            and operation in ("higher", "difference")
        ):
            a, b = (observed[k] for k in labels)
            if operation == "difference":
                facts[key] = float(Decimal(str(a)) - Decimal(str(b)))
            else:
                facts[key] = labels[0] if a > b else labels[1] if b > a else "equal"
        else:
            raise ValueError("invalid observation operation")
    prompt = "\n".join(
        (
            task.prompt.splitlines()[0],
            recorded,
            'Return "observations" as an object with exactly these keys: '
            + dumps(keys)
            + ".",
            (
                f"reading.ID asks for the observed number in {unit}. higher.X.Y asks for the ID "
                "with the higher measurement or equal. difference.X.Y asks for X minus Y. "
                "For heavy_atoms, nitrogens, oxygens and halogens (F, Cl, Br, I), count "
                "the indicated atoms in the drawing. unit asks for the reported measurement unit. "
                "Do not infer withheld measurements."
                + (
                    " delta.FEATURE.X.Y asks for the feature count in X minus that in Y."
                    if any(k.startswith("delta.") for k in keys)
                    else ""
                )
                + (
                    f" within_limit.ID asks whether the drawing has at most {limit} non-hydrogen atoms."
                    if any(k.startswith("within_limit.") for k in keys)
                    else ""
                )
            ),
        )
    )
    return prompt, {"observations": facts}


def _verify_payload_keys(task, keys, payload):
    fmt = task.verifier_spec.get("evidence_format")
    if fmt is None and payload is None and "original_id" not in task.verifier_spec:
        return
    if fmt not in (structured.FORMAT, structured.CURRENT):
        raise ValueError("unsupported structured evidence format")
    proof = structured.verify_payload(task, payload)
    if sorted(s.key for s in _proof_steps(task, proof)) != keys:
        raise ValueError("selectors do not match verified facts")


def project_steps(task, keys, *, payload=None):
    _verify_payload_keys(task, keys, payload)
    spec = dict(task.verifier_spec)
    if payload is not None:
        spec["step_proof"] = payload
    prompt, expected = _project(task, keys)
    return task.model_copy(
        update={
            "task_id": digest([VERSION, task.task_id, prompt, task.image_refs]),
            "prompt": prompt,
            "est_difficulty": 1.0,
            "verifier_spec": dict(
                spec,
                visible_steps=True,
                step_verifier=STEP_VERIFIER,
                expected=expected,
                skills=[spec["family"]],
            ),
        }
    )


def verify_steps(task, answer):
    """Reconstruct the exact exercise including prompts. Fail closed on malformed JSON."""
    try:
        spec = task.verifier_spec
        decoded = json.loads(answer, object_pairs_hook=unique)
        keys = sorted(decoded["observations"])
        _verify_payload_keys(task, keys, spec.get("step_proof"))
        prompt, expected = _project(task, keys)
        return bool(
            spec.get("visible_steps") is True
            and spec.get("step_verifier") == STEP_VERIFIER
            and prompt == task.prompt
            and dumps(decoded) == dumps(expected) == dumps(spec["expected"])
            and images(task)
        )
    except (
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        ArithmeticError,
        RecursionError,
        RuntimeError,
    ):
        return False
