"""Retrospective comparison under simulated reporting limits or incomplete context.

Only the source endpoint, unit and underlying numbers come from the selected
series. A card is a what-if redaction or annotation, never assay metadata.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal

# Reference term, equivalent description, non-equivalent quantity and two
# settings. A difference is a reason to withhold *direct* comparison, not a
# claim about the magnitude or direction of an effect.
_SPECIES = ("human", "rat")
_PH = ("pH 7.4", "pH 6.5")
_TERMS = {
    "LogD": (
        "logD",
        "log10 distribution ratio over all forms",
        "logP of the neutral form",
        _PH,
    ),
    "LogP": (
        "logP of the neutral form",
        "log10 neutral partition ratio",
        "logD over all forms at pH 7.4",
        ("octanol/water", "cyclohexane/water"),
    ),
    "Solubility": (
        "equilibrium solubility",
        "thermodynamic solubility",
        "kinetic solubility",
        _PH,
    ),
    "LogS": (
        "log10 equilibrium solubility",
        "log10 thermodynamic solubility",
        "log10 kinetic solubility",
        _PH,
    ),
    "CLint": (
        "CLint,app",
        "apparent intrinsic clearance",
        "unbound intrinsic clearance",
        _SPECIES,
    ),
    "Papp": (
        "Papp",
        "apparent permeability coefficient",
        "intrinsic passive permeability",
        ("apical to basolateral", "basolateral to apical"),
    ),
    "PPB": (
        "plasma protein binding",
        "proportion bound in plasma",
        "proportion free in plasma",
        _SPECIES,
    ),
    "Fu": (
        "plasma fu",
        "proportion free in plasma",
        "proportion bound in plasma",
        _SPECIES,
    ),
    "T1/2": (
        "terminal half-life",
        "terminal-phase half-life",
        "distribution-phase half-life",
        _SPECIES,
    ),
    "Vdss": (
        "Vss",
        "steady-state volume of distribution",
        "terminal-phase volume of distribution",
        _SPECIES,
    ),
}


def _order(lower, upper):
    if lower > 0:
        return "higher"
    if upper < 0:
        return "lower"
    if lower == upper == 0:
        return "equal"
    return "unresolved"


def _intervals(values, ids, target, rng):
    """Convexly coarsen the recorded numbers without extrapolating outside their range."""
    peers = [k for k in values if values[k] != values[target]]
    peer = rng.choice(peers or [k for k in values if k != target])
    gap = abs(values[target] - values[peer])
    floor, ceiling = min(values.values()), max(values.values())
    bands = {}
    cards = []
    for k, x in values.items():
        # Include overlap, touching boundaries and strict separation.
        radius = gap * rng.choice((2, 5, 8)) / 10
        lo, hi = max(floor, x - radius), min(ceiling, x + radius)
        bands[k] = lo, hi
        cards.append(f"{ids[k]} {k} [{lo}, {hi}]")
    lower = bands[target][0] - bands[peer][1]
    upper = bands[target][1] - bands[peer][0]
    question = (
        " Assume each simulated closed interval is a hard bound, with any combination "
        "possible. No probabilistic interpretation is intended. "
        + ". ".join(cards)
        + f". For {target} minus {peer} on the stated scale, give the tight numeric "
        '"lower" and "upper" difference bounds (0.1% relative tolerance, zero exact), '
        f'"evidence" as the two report IDs in subtraction order, and "order" of {target} '
        f"relative to {peer} (higher, lower or equal only if guaranteed, else unresolved)."
    )
    return question, {
        "lower": float(lower),
        "upper": float(upper),
        "evidence": [ids[target], ids[peer]],
        "order": _order(lower, upper),
    }


def _report(x, ref, mode, rng):
    """The underlying equality satisfies every displayed inequality."""
    if mode == "exact" or (mode == "decisive" and x == ref):
        return f"= {x}", _order(x - ref, x - ref)
    if mode == "decisive":
        strict, inclusive = (">", ">=") if x > ref else ("<", "<=")
        return rng.choice((f"{strict} {ref}", f"{inclusive} {x}")), _order(
            x - ref, x - ref
        )
    # Inclusive at the reference permits a tie. An upper bound above the
    # reference or a lower bound below it also permits a reversal.
    if x == ref:
        return rng.choice((f"<= {ref}", f">= {ref}")), "unresolved"
    options = (f">= {ref}", f"<= {x}") if x > ref else (f"<= {ref}", f">= {x}")
    return rng.choice(options), "unresolved"


def _audit(values, ids, target, endpoint, rng, context, censor):
    ref = values[target]
    others = [k for k in values if k != target]
    rng.shuffle(others)
    name, alias, alternate, settings = _TERMS[endpoint]
    setting, other = rng.sample(settings, 2)
    choices = ["quantity", "condition", "missing"]
    rng.shuffle(choices)
    cards, result = [], {}
    for i, k in enumerate(others):
        reason = choices[(i - 2) % len(choices)] if context and i >= 2 else None
        mode = (
            ("decisive", "ambiguous")[i]
            if i < 2
            else rng.choice(("exact", "decisive", "ambiguous"))
        )
        text, outcome = _report(values[k], ref, mode if censor else "exact", rng)
        if context:
            term = alternate if reason == "quantity" else rng.choice((name, alias))
            condition = {"condition": other, "missing": "unspecified"}.get(
                reason, setting
            )
            text += f" ({term}, {condition})"
        cards.append(f"{ids[k]} {k} {text}")
        result[ids[k]] = reason or outcome
    rng.shuffle(cards)
    prompt = f" Reference {ids[target]} {target} = {ref}"
    if context:
        prompt += f" ({name}, {setting})"
    prompt += ". " + ". ".join(cards) + ". "
    prompt += f'Return "audit" mapping every non-reference report ID to one code comparing its row with {target}. '
    if context:
        prompt += (
            "For this audit direct comparison requires the same quantity and documented "
            "matching conditions. Other factors are fixed. Do not convert quantities. "
            "Use quantity for a different measurand, condition for changed conditions, "
            "missing for an unspecified condition. Otherwise use the comparison codes. "
        )
    prompt += "Use higher, lower or equal only if guaranteed by the visible numbers on this scale."
    if censor:
        prompt += " Use unresolved otherwise. Treat inequalities as bounds on real numbers, with no further assumptions."
    return prompt, {"audit": result}


def build(rows, endpoint, unit, target, rng, difficulty, variant):
    values = {k: Decimal(str(v["value"])) for k, v in rows.items()}
    ids = {k: f"E{i + 1}" for i, k in enumerate(rng.sample(list(rows), len(rows)))}
    header = (
        f"Underlying same-assay series of {endpoint} in {json.dumps(unit, ensure_ascii=False)}. "
        "Reporting limits and metadata below are hypothetical teaching annotations. "
        "Reason from the displayed reports alone."
    )
    if difficulty < 2 and not variant:
        prompt, expected = _intervals(values, ids, target, rng)
        topic = "measurement_bounds"
    else:
        context = difficulty >= 2
        prompt, expected = _audit(
            values, ids, target, endpoint, rng, context, bool(variant)
        )
        topic = (
            ("censored_comparability" if variant else "comparability")
            if context
            else "reporting_limits"
        )
    return (
        header + prompt + ' Include "unit" exactly as given.',
        dict(expected, unit=unit),
        topic,
    )


def _close(x, ref):
    if type(x) not in (float, int):
        return False
    try:
        return math.isfinite(x) and abs(x - ref) <= 0.001 * abs(ref)
    except OverflowError:
        return False


def score(answer, expected):
    if type(answer) is not dict or answer.keys() != expected.keys():
        return 0.0
    if answer["unit"] != expected["unit"]:
        return 0.0
    if "audit" in expected:
        a, b = answer["audit"], expected["audit"]
        if type(a) is not dict or a.keys() != b.keys():
            return 0.0
        return sum(a[k] == v for k, v in b.items()) / len(b)
    return (
        sum(
            (
                answer["evidence"] == expected["evidence"],
                answer["order"] == expected["order"],
                _close(answer["lower"], expected["lower"]),
                _close(answer["upper"], expected["upper"]),
            )
        )
        / 4
    )
