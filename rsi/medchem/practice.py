"""Deterministic, training-only MedChem variations. No change to v3 tasks."""

from __future__ import annotations

import json
import math
import random
import re
from decimal import Decimal

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from rsi.store.schemas import derive_seed

from .common import digest, dumps
from .tasks import (
    MedChemScorer,
    canonical,
    feature_counts,
    images,
    split_drawing,
    unique,
)

_LIMIT = re.compile(r"and with at most ([0-9]+) non-hydrogen atoms")
_GRAPH = "structure-practice-v1"
_NUMERIC = "scale-and-abstention-v1"


def short_case(case, seed, target):
    """Sample short contexts without choosing a target by the measured value.

    One third of seeds are short. Retain natural ties in half the short
    contexts. The rest sample distinct measurements when the series allows.
    """
    if any(case.get(k, "train") != "train" for k in ("split", "role")):
        raise ValueError("short series require train sources")
    rng = random.Random(derive_seed(seed, "short-series-v1"))
    if rng.randrange(3):
        return case
    compounds = list(case["compounds"])
    rng.shuffle(compounds)
    if target is not None:
        compounds.sort(key=lambda x: x["smiles"] != target)
    if rng.randrange(2):
        distinct = {}
        for compound in compounds:
            distinct.setdefault(compound["value"], compound)
        if len(distinct) >= 3:
            compounds = list(distinct.values())
    if len(compounds) < 3:
        raise ValueError("incomplete training series")
    return dict(case, compounds=compounds[:3])


def _sizes(spec):
    return {
        k: feature_counts(s)["heavy_atoms"]
        for k, s in zip(spec["values"], spec["draw"], strict=True)
        if k in spec["labels"]
    }


def active_constraint(task):
    """Vary a vacuous upper bound only for short training subset exercises."""
    spec = task.verifier_spec
    if (
        spec["topic"] != "subset"
        or len(spec["values"]) != 3
        or task.est_difficulty < 1
        or derive_seed(task.seed, "active-limit") % 2
    ):
        return task
    sizes = _sizes(spec)
    if len(set(sizes.values())) == 1:
        return task
    limit = min(sizes.values())
    prompt, count = _LIMIT.subn(
        f"and with at most {limit} non-hydrogen atoms", task.prompt
    )
    if count != 1:
        raise ValueError("missing training subset constraint")
    # The criterion on the observed measurement is unchanged.
    allowed = [k for k in spec["expected"]["selected"] if sizes[k] <= limit]
    expected = dict(spec["expected"], selected=allowed)
    return task.model_copy(
        update={
            "task_id": digest(["active-limit-v1", task.task_id, prompt]),
            "prompt": prompt,
            "verifier_spec": dict(spec, expected=expected),
        }
    )


def _graph(smiles, drawings):
    """Use graph invariants, never atom indices from a particular SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid structure")
    bonds = list(mol.GetBonds())
    result = {
        "heavy": mol.GetNumHeavyAtoms(),
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "double": sum(b.GetBondType() == Chem.BondType.DOUBLE for b in bonds),
        "aromatic": sum(b.GetIsAromatic() for b in bonds),
        "charge": Chem.GetFormalCharge(mol),
    }
    if len(drawings) == 2:
        # A round-trip checked cut has one isotope-marked dummy per panel.
        fragments = [Chem.MolFromSmiles(s) for s in drawings]
        result["panels"] = [m.GetNumHeavyAtoms() for m in fragments]
        result["join"] = [
            next(a for a in m.GetAtoms() if a.GetAtomicNum() == 0)
            .GetNeighbors()[0]
            .GetSymbol()
            for m in fragments
        ]
    return result


def structures(task):
    spec = task.verifier_spec
    if spec["family"] != "structure" or set(spec["expected"]) != {"smiles"}:
        raise ValueError("expected a dedicated structure exercise")
    expected = spec["expected"]
    graph = _graph(expected["smiles"], spec["draw"])
    instruction = (
        '\nAlso give "graph" with integer counts "heavy" (non-hydrogen atoms), '
        '"rings" (symmetrized SSSR), "double" (non-aromatic double bonds), '
        '"aromatic" (aromatic bonds), and "charge" (net formal charge) '
        "for the whole molecule."
    )
    if "join" in graph:
        instruction += (
            ' Include "panels" (non-hydrogen atom counts excluding stars) and '
            '"join" (element symbols directly attached to the stars), '
            "both arrays in panel order."
        )
    prompt = task.prompt + instruction
    return task.model_copy(
        update={
            "task_id": digest([_GRAPH, task.task_id, prompt]),
            "prompt": prompt,
            "verifier_spec": dict(
                spec, graph_aux=_GRAPH, expected=dict(expected, graph=graph)
            ),
        }
    )


def verify_structure(task, answer):
    """Independently verify both chemical identity and the graph exercise."""
    spec = task.verifier_spec
    try:
        data = json.loads(answer, object_pairs_hook=unique)
        if (
            spec["graph_aux"] != _GRAPH
            or spec["family"] != "structure"
            or not isinstance(data, dict)
            or set(data) != {"smiles", "graph"}
            or set(spec["expected"]) != set(data)
        ):
            return False
        original = spec["expected"]["smiles"]
        drawings = split_drawing(original) if len(spec["draw"]) == 2 else [original]
        if drawings != spec["draw"] or not images(task):
            return False
        graph = _graph(original, drawings)
        return canonical(original) == canonical(data["smiles"]) and dumps(
            graph
        ) == dumps(spec["expected"]["graph"]) == dumps(data["graph"])
    except (
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        OverflowError,
        RecursionError,
    ):
        return False


def _numeric_field(spec):
    expected = spec["expected"]
    if spec["family"] == "prediction" and spec["topic"] == "estimation":
        (target,) = spec["labels"]
        value = spec["values"][target]
        if value != expected["value"]:
            raise ValueError("mismatched training measurement")
        # Decimal.adjusted avoids rounding a value just below a power of ten.
        magnitude = math.floor(value) if spec["log"] else Decimal(str(value)).adjusted()
        return "magnitude", magnitude
    if spec["family"] == "evidence" and "audit" in expected:
        codes = {"quantity", "condition", "missing", "unresolved"}
        return "abstain", sorted(k for k, v in expected["audit"].items() if v in codes)
    raise ValueError("unsupported training exercise")


def numeric(task):
    """Retain the measured label or full audit while varying the question."""
    spec = task.verifier_spec
    key, value = _numeric_field(spec)
    if key == "magnitude":
        quantity = (
            "the reported value"
            if spec["log"]
            else "log10 of the value in the reported unit"
        )
        instruction = (
            '\nAlso predict integer "magnitude", the floor of '
            + quantity
            + ". Keep the original value and unit unchanged."
        )
    else:
        instruction = (
            '\nAlso give "abstain" as a lexicographically sorted array of report IDs '
            "where comparison must be withheld because the quantity or conditions differ, "
            "required metadata are missing, or the bounds are inconclusive."
        )
    prompt = task.prompt + instruction
    return task.model_copy(
        update={
            "task_id": digest([_NUMERIC, task.task_id, prompt]),
            "prompt": prompt,
            "verifier_spec": dict(
                spec, numeric_aux=_NUMERIC, expected={**spec["expected"], key: value}
            ),
        }
    )


def verify_numeric(task, answer):
    spec = task.verifier_spec
    try:
        if spec.get("numeric_aux") != _NUMERIC:
            return False
        key, value = _numeric_field(spec)
        data = json.loads(answer, object_pairs_hook=unique)
        if not isinstance(data, dict):
            return False
        expected = dict(spec["expected"])
        if dumps(data.pop(key)) != dumps(value) or dumps(expected.pop(key)) != dumps(
            value
        ):
            return False
        return MedChemScorer().score(dict(spec, expected=expected), dumps(data)).passed
    except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
        return False


def admission(ex, row, slot, origin, category, hidden):
    """Minimal exposure description, without any prompt, target or trace."""
    task = ex.task
    spec = task.verifier_spec
    row = row or {}
    recipe = row.get("recipe", {})
    result = recipe.get("forecast_result", {})
    pair = recipe.get("blind", {})
    labels = spec.get("labels", []) if hidden else []
    values = [spec["values"][k] for k in labels]
    limit = _LIMIT.search(task.prompt) if hidden and spec["topic"] == "subset" else None
    threshold = spec.get("threshold")
    if limit:
        # The unchanged v3 subset verifier stores its threshold in the prompt.
        threshold = task.prompt.partition(
            'Give "selected", all candidate IDs at or above '
        )[2].partition(" ")[0]
    # Stable under cosmetic changes and ID permutations. Only digests leave
    # the trainer. Map labels before JSON sorting can reorder the value keys.
    drawings = sorted(spec["draw"])
    target = visible = None
    if hidden:
        by_id = dict(zip(spec["values"], spec["draw"], strict=True))
        target = digest(sorted(by_id[k] for k in labels))
        visible = digest(sorted(v for k, v in by_id.items() if k not in labels))
    exercise = digest(
        [
            task.group_id,
            spec["topic"],
            drawings,
            target,
            visible,
            threshold,
            limit[1] if limit else None,
            "structure" in spec["skills"],
            spec.get("graph_aux"),
            spec.get("numeric_aux"),
            task.kind,
        ]
    )
    return {
        "task_id": task.task_id,
        "original_id": row.get("task_id", task.task_id),
        "source_id": task.group_id,
        "drawing_id": digest(drawings),
        "target_id": target,
        "visible_id": visible,
        "exercise_id": exercise,
        "row_id": row.get("id"),
        "teacher_key": task.proposer_ckpt,
        "student": recipe.get("student"),
        "specialist": pair.get("specialist"),
        "category": category,
        "origin": origin,
        "role": recipe.get("role", "reference"),
        "planned": slot.topic,
        "family": spec["family"],
        "topic": spec["topic"],
        "difficulty": task.est_difficulty,
        "hidden": hidden,
        "candidates": len(labels),
        "rows": len(spec.get("values", {})),
        "constrained": bool(limit and max(_sizes(spec).values()) > int(limit[1])),
        "tied": len(values) != len(set(values)),
        "recovery": result.get("recovery"),
        "trigger": result.get("trigger"),
        "student_passed": result.get("student_passed"),
        "teacher_passed": result.get("teacher_passed"),
        "student_primary": result.get("student_primary"),
        "teacher_primary": result.get("teacher_primary"),
        "student_auxiliary": result.get("student_auxiliary"),
        "teacher_auxiliary": result.get("teacher_auxiliary"),
        "student_invalid": result.get("student_invalid"),
        "teacher_invalid": result.get("teacher_invalid"),
        "graph_aux": bool(spec.get("graph_aux")),
        "numeric_aux": bool(spec.get("numeric_aux")),
    }
