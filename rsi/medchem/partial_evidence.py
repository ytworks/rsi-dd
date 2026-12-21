"""Independent train exercises projected from the visible parts of a missed forecast.

No sampled prose, guessed measurement or hidden-derived predicate is a target.
Persist only selectors for observed facts. Rebind all selectors to the source at
replay and to the rendered images and observations at the supervision boundary.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal

from .common import digest, dumps
from .tasks import feature_counts, images, unique
from .turns import (
    _CLAIM,
    _COUNT,
    _ORDER,
    _UNIT_SUFFIX,
    _calculation,
    _claim_text,
    forecast_drawings,
)

VERSION = "visible-facts-v1"
_RECORDED = re.compile(r"Same assay\. Recorded .*? \((.+?)\): (.+)\.")
_DIFFERENCE = re.compile(r"\b([A-H])\s*[-−]\s*([A-H])\s*=")
_OBSERVED_UNIT = re.compile(
    r"""\bunits?["']?\s*(?:=|:|is\b)\s*["']?([\w/%µμ-]+)""", re.IGNORECASE
)
_LIMIT = re.compile(r"at most (\d+) non-hydrogen atoms")
_FEATURES = ("heavy_atoms", "nitrogens", "oxygens", "halogens")


@dataclass(frozen=True, order=True)
class VerifiedStep:
    operation: str
    labels: tuple[str, ...]

    @property
    def key(self):
        return ".".join((self.operation, *self.labels))


def _visible(task):
    drawings = forecast_drawings(task)
    spec = task.verifier_spec
    observed = {k: v for k, v in spec["values"].items() if k not in spec["labels"]}
    (recorded,) = (
        s for s in task.prompt.splitlines() if s.startswith("Same assay. Recorded ")
    )
    parsed = _RECORDED.fullmatch(recorded)
    if not parsed or not observed:
        raise ValueError("missing observations")
    rows = {}
    for item in parsed[2].split("; "):
        name, sep, literal = item.partition(" = ")
        tag, label = name.split()
        if not sep or not re.fullmatch(r"E\d+", tag) or label in rows:
            raise ValueError("invalid recorded measurement")
        rows[label] = literal
    if rows != {k: str(v) for k, v in observed.items()}:
        raise ValueError("unbound observed measurements")
    return observed, drawings, recorded, parsed[1]


def extract_verified_steps(task, reasoning):
    """Recognize only explicitly correct clauses. Never copy text from a failed turn."""
    if not isinstance(reasoning, str) or not reasoning.strip() or "<|" in reasoning:
        return ()
    observed, drawings, _, unit = _visible(task)
    plain = _claim_text(reasoning)
    accepted, contradicted = set(), set()

    def check(step, ok):
        (accepted if ok else contradicted).add(step)

    for declared in _OBSERVED_UNIT.findall(plain):
        check(VerifiedStep("unit", ()), declared == unit)
    differences = {c.start(2) for c in _DIFFERENCE.finditer(plain)}
    for claim in _CLAIM.finditer(plain):
        eid, label, _ = claim.groups()
        if label not in observed or claim.start() in differences:
            continue
        step = VerifiedStep("reading", (label,))
        try:
            value, end = _calculation(plain, claim.end(), standalone=False)
            suffix = _UNIT_SUFFIX.match(plain, end)
            check(
                step,
                value == Decimal(str(observed[label]))
                and (not suffix or suffix[1] == unit)
                and (not eid or f"E{eid} {label} = " in task.prompt),
            )
        except (ArithmeticError, ValueError):
            contradicted.add(step)
    for a, op, b in _ORDER.findall(plain):
        if a in observed and b in observed and a != b:
            step = VerifiedStep("higher", tuple(sorted((a, b))))
            check(
                step,
                observed[a] > observed[b] if op == ">" else observed[a] < observed[b],
            )
    for label, n, feature in _COUNT.findall(plain):
        if label in drawings:
            name = "heavy_atoms" if "atom" in feature else feature.rstrip("s") + "s"
            check(
                VerifiedStep(name, (label,)),
                feature_counts(drawings[label])[name] == int(n),
            )
    for claim in _DIFFERENCE.finditer(plain):
        a, b = claim.groups()
        if a not in observed or b not in observed or a == b:
            continue
        step = VerifiedStep("difference", (a, b))
        try:
            value, end = _calculation(plain, claim.end(), standalone=False)
            suffix = _UNIT_SUFFIX.match(plain, end)
            check(
                step,
                value == Decimal(str(observed[a])) - Decimal(str(observed[b]))
                and (not suffix or suffix[1] == unit),
            )
        except (ArithmeticError, ValueError):
            contradicted.add(step)
    limit = _LIMIT.search(task.prompt)
    if limit:
        for step in accepted - contradicted:
            if (
                step.operation == "heavy_atoms"
                and step.labels[0] in task.verifier_spec["labels"]
            ):
                accepted.add(VerifiedStep("within_limit", step.labels))
    return tuple(sorted(accepted - contradicted))


def _project(task, keys):
    observed, drawings, recorded, unit = _visible(task)
    if (
        type(keys) is not list
        or not keys
        or len(keys) > 128
        or any(type(k) is not str for k in keys)
        or keys != sorted(set(keys))
    ):
        raise ValueError("invalid observation selectors")
    facts = {}
    limit = _LIMIT.search(task.prompt)
    for key in keys:
        operation, *labels = key.split(".")
        if key == "unit":
            facts[key] = unit
        elif len(labels) == 1 and operation == "reading":
            facts[key] = observed[labels[0]]
        elif len(labels) == 1 and operation == "within_limit":
            if not limit or labels[0] not in task.verifier_spec["labels"]:
                raise ValueError("unbound size constraint")
            facts[key] = feature_counts(drawings[labels[0]])["heavy_atoms"] <= int(
                limit[1]
            )
        elif len(labels) == 1 and operation in _FEATURES:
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
                    f" within_limit.ID asks whether the drawing has at most {limit[1]} non-hydrogen atoms."
                    if any(k.startswith("within_limit.") for k in keys)
                    else ""
                )
            ),
        )
    )
    return prompt, {"observations": facts}


def project_steps(task, keys):
    spec = task.verifier_spec
    prompt, expected = _project(task, keys)
    return task.model_copy(
        update={
            "task_id": digest([VERSION, task.task_id, prompt, task.image_refs]),
            "prompt": prompt,
            "est_difficulty": 1.0,
            "verifier_spec": dict(
                spec, visible_steps=True, expected=expected, skills=[spec["family"]]
            ),
        }
    )


def verify_steps(task, answer):
    """Reconstruct the exact exercise including prompts. Fail closed on malformed JSON."""
    try:
        spec = task.verifier_spec
        decoded = json.loads(answer, object_pairs_hook=unique)
        keys = sorted(decoded["observations"])
        prompt, expected = _project(task, keys)
        return bool(
            spec.get("visible_steps") is True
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
