"""Pareto audit of a published series under two specified comparison policies."""

from __future__ import annotations

import math
from decimal import Decimal

from rdkit import Chem


def frontier(costs):
    """Two minimisation objectives. Equal pairs are distinct undominated records."""
    witnesses = {
        a: sorted(
            b for b, (u, v) in costs.items() if u <= x and v <= y and (u < x or v < y)
        )
        for a, (x, y) in costs.items()
    }
    return [k for k in sorted(costs) if not witnesses[k]], witnesses


def build(rows, endpoint, unit, target, rng, difficulty, variant, *, panel=None):
    """Select the comparison axes without ever fitting preferences to assay outcomes."""
    labels = list(rows)
    x = {k: Decimal(str(c["value"])) for k, c in rows.items()}
    source = [
        f"Panel X, observed {endpoint} ({unit}): "
        + ", ".join(f"{k}={x[k]}" for k in labels)
    ]
    if panel:
        y = {k: Decimal(str(panel["values"][c["smiles"]])) for k, c in rows.items()}
        source.append(
            f"Panel Y, separately measured {panel['endpoint']} ({panel['unit']}) on these same "
            "structures in the same paper: "
            + ", ".join(f"{k}={y[k]}" for k in labels)
            + ". Each panel comes from one assay. Conditions may differ across panels."
        )
        # Target-window comparison, not an implicit claim that larger/smaller is better.
        ref = rng.choice([k for k in labels if k != target])
        second = {k: abs(v - y[ref]) for k, v in y.items()}
        objective = f"absolute deviation of Y from Y of {ref}"
        topic = "paired_endpoints"
    else:
        second = {
            k: Chem.MolFromSmiles(c["smiles"]).GetNumHeavyAtoms()
            for k, c in rows.items()
        }
        objective = "number of non-hydrogen atoms in the drawing (a size descriptor, not an assay result)"
        topic = "measured_vs_size"
    reference = x[target]
    # The second policy changes one axis only. Always choose the anchor
    # independently of endpoint magnitude, including duplicates.
    other = rng.choice([k for k in labels if k != target])
    if variant % 2:
        reference = (reference + x[other]) / 2
    first = {k: abs(v - reference) for k, v in x.items()}
    costs = {k: (first[k], second[k]) for k in labels}
    front, dominated = frontier(costs)
    probe = rng.choice(labels)
    prompt = source + [
        (
            f"Use the following hypothetical retrospective comparison policy for all rows. Minimise "
            f"(1) absolute deviation of X from {reference} and (2) {objective}. "
            "Use displayed scales, without exponentiation, rounding or weighting. "
            "One row dominates another if no worse on both axes and strictly better on at least one. "
            "Equal pairs do not dominate one another."
        ),
        (
            f'Return "frontier", all undominated IDs, and "dominators", all IDs dominating {probe} '
            "in this original comparison. Use arrays of distinct IDs in any order, [] if none."
        ),
    ]
    expected = {"frontier": front, "dominators": dominated[probe]}
    if difficulty >= 1:
        # The withdrawal is independent of membership on the frontier.
        removed = rng.choice([k for k in labels if k != probe])
        rest = {k: cost for k, cost in costs.items() if k != removed}
        expected["revised"] = frontier(rest)[0]
        prompt.append(
            f'If only row {removed} is withdrawn, give all undominated remaining IDs in "revised". '
            "Keep the original objectives and any numerical targets fixed."
        )
    if difficulty >= 2:
        # Test which part of the result actually depends on the second axis.
        expected["first_only"] = sorted(
            k for k in labels if first[k] == min(first.values())
        )
        expected["axis_two"] = float(second[probe])
        prompt.append(
            'Also give "first_only", the IDs minimising objective 1 alone on the full original set, including ties. '
            f'Report the numerical cost of objective 2 for {probe} in "axis_two" (absolute tolerance 1e-8).'
        )
    return "\n".join(prompt), expected, topic


def score(answer, expected):
    marks = []
    for field, correct in expected.items():
        ids = answer[field]
        if field == "axis_two":
            marks.append(
                type(ids) in (int, float)
                and math.isclose(ids, correct, abs_tol=1e-8, rel_tol=0)
            )
            continue
        if (
            type(ids) is not list
            or not all(type(k) is str for k in ids)
            or len(ids) != len(set(ids))
        ):
            return 0.0
        marks.append(set(ids) == set(correct))
    # Omitting all comparisons must not pass as reasoning.
    return sum(marks) / len(marks)
