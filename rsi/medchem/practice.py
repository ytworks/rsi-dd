"""Deterministic, training-only MedChem variations. No change to v3 tasks."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from decimal import Decimal

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from rsi.store.schemas import derive_seed

from . import structured_evidence
from .common import digest, dumps
from .data import LOGS
from .tasks import (
    MedChemScorer,
    canonical,
    feature_counts,
    images,
    split_drawing,
    unique,
)
from .turns import forecast_drawings

_LIMIT = re.compile(r"and with at most ([0-9]+) non-hydrogen atoms")
_GRAPH = "structure-practice-v1"
_NUMERIC = "scale-and-abstention-v1"
CAUSAL = "causal-skills-v3"


def short_case(case, seed, target, *, force=False):
    """Sample short contexts without choosing a target by the measured value.

    One third of seeds are short. Retain natural ties in half the short
    contexts. The rest sample distinct measurements when the series allows.
    """
    if any(case.get(k, "train") != "train" for k in ("split", "role")):
        raise ValueError("short series require train sources")
    rng = random.Random(derive_seed(seed, "short-series-v1"))
    if rng.randrange(3) and not force:
        return case
    compounds = list(case["compounds"])
    rng.shuffle(compounds)
    if target is not None:
        compounds.sort(key=lambda x: x["smiles"] != target)
    if not force and rng.randrange(2):
        distinct = {}
        for compound in compounds:
            distinct.setdefault(compound["value"], compound)
        if len(distinct) >= 3:
            compounds = list(distinct.values())
    if len(compounds) < 3:
        raise ValueError("incomplete training series")
    return dict(case, compounds=compounds[:3])


def _sizes(spec, *, drawings=None):
    # An unpersisted task builder still has the original insertion order.
    if drawings is None:
        drawings = dict(zip(spec["values"], spec["draw"], strict=True))
    return {
        k: feature_counts(s)["heavy_atoms"]
        for k, s in drawings.items()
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
    sizes = _sizes(spec, drawings=forecast_drawings(task))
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


def _check_measurement(task, expected):
    """Bind the measured answer to the prompt and the requested drawing."""
    spec = task.verifier_spec
    (label,) = spec["labels"]
    drawings = forecast_drawings(task)
    assay = re.search(
        r"^Same assay\. Recorded (\S+) \((.+)\): ", task.prompt, re.MULTILINE
    )
    if (
        not assay
        or expected["unit"] != assay[2]
        or spec["log"] is not (assay[1] in LOGS)
        or f"Predict the missing {assay[1]} of {label} as numerical " not in task.prompt
        or expected["value"] != spec["values"][label]
    ):
        raise ValueError("measurement does not match the question")
    required = {"value", "unit"}
    skills = ["prediction"]
    if f'Give "smiles" for {label},' in task.prompt:
        required.add("smiles")
        skills.append("structure")
        if expected["smiles"] != drawings[label]:
            raise ValueError("forecast label does not match the target drawing")
    if set(expected) != required or spec["skills"] != skills:
        raise ValueError("incomplete measured target")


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
        if key == "magnitude":
            _check_measurement(task, expected)
            if not images(task):
                return False
        return MedChemScorer().score(dict(spec, expected=expected), dumps(data)).passed
    except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
        return False


def forecast_id(task):
    """Bind the actual withheld molecules, visible evidence, and selection constraints.

    The ordering of drawing labels and the answer's JSON representation are
    immaterial. A different threshold can produce an identical selected set.
    """
    spec = task.verifier_spec
    drawings = forecast_drawings(task)
    labels = set(spec["labels"])
    assay = re.search(
        r"^Same assay\. Recorded (\S+) \((.+)\): ", task.prompt, re.MULTILINE
    )
    if not assay or not labels or not labels <= drawings.keys():
        raise ValueError("missing forecast evidence")
    limit = _LIMIT.search(task.prompt)
    threshold = spec.get("threshold")
    if spec["topic"] == "subset":
        threshold = task.prompt.partition(
            'Give "selected", all candidate IDs at or above '
        )[2].partition(" ")[0]
        if not threshold or not limit:
            raise ValueError("missing subset constraints")
    return digest(
        [
            task.group_id,
            spec["topic"],
            assay.groups(),
            sorted(drawings[k] for k in labels),
            sorted(
                (s, spec["values"][k]) for k, s in drawings.items() if k not in labels
            ),
            threshold,
            limit[1] if limit else None,
            spec["expected"].get("smiles"),
        ]
    )


def admission(
    ex, row, slot, origin, category, hidden, *, forecast=None, reasoning_skills=()
):
    """Minimal exposure description, without any prompt, target or trace."""
    task = ex.task
    spec = task.verifier_spec
    row = row or {}
    recipe = row.get("recipe", {})
    result = forecast or recipe.get("forecast_result", {})
    causal = spec.get("stage_aux") == CAUSAL
    partial = bool(spec.get("visible_steps"))
    if partial:
        result = {}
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
    # the trainer. JSON sorting must never change the label/image association.
    drawings = sorted(spec["draw"])
    target = visible = None
    if hidden:
        by_id = forecast_drawings(task)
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
            *([spec["stage_aux"], spec["stage"]] if spec.get("stage_aux") else []),
            task.kind,
        ]
    )
    if causal or partial:
        exercise = digest([exercise, task.prompt])
    elif hidden and not (spec.get("stage_aux") or spec.get("numeric_aux")):
        exercise = forecast_id(task)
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
        "hidden": hidden and not (causal or partial),
        "candidates": len(labels),
        "rows": len(spec.get("values", {})),
        "constrained": bool(
            limit and max(_sizes(spec, drawings=by_id).values()) > int(limit[1])
        ),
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
        "graph_aux": bool(
            spec.get("graph_aux")
            or spec.get("stage_aux")
            and "graph" in spec["expected"]
        ),
        "numeric_aux": bool(
            spec.get("numeric_aux")
            or spec.get("stage_aux")
            and "calculation" in spec["expected"]
        ),
        "stage": spec.get("stage"),
        **({"curriculum": CAUSAL} if causal else {}),
        **(
            {"panel_id": spec["panel_id"], "panel_view": spec["panel_view"]}
            if "panel_id" in spec
            else {}
        ),
        "issued_step": recipe.get("issued_step"),
        "turn_candidate": "turn" in recipe,
        **(
            {"evidence_format": spec["evidence_format"]}
            if "evidence_format" in spec
            else {}
        ),
        "turn_source": (recipe.get("turn") or {}).get("source", recipe.get("role"))
        if ex.reasoning
        else None,
        **(
            {"reasoning_skills": list(reasoning_skills)}
            if ex.reasoning and reasoning_skills
            else {}
        ),
        "trace_rejection": recipe.get("trace_rejection"),
        "trace_evidence": (recipe.get("turn") or {}).get("evidence_count"),
        "issued_generation": row.get("generation"),
        "projection": recipe.get("projection"),
    }


# Only the training stream calls these variants. They never enter MedChem-Local-v3.
_STAGE = "observed-steps-v2"


def use_stages(task, strategy):
    spec = task.verifier_spec
    enabled = (
        spec["topic"] == "estimation" and getattr(strategy, "numeric_curriculum", False)
    ) or (
        spec["family"] == "structure"
        and getattr(strategy, "structure_curriculum", False)
    )
    # Preserve unmodified exercises including complete multipart questions.
    return enabled and int(digest([_STAGE, task.seed, "variant"])[:8], 16) % 2 == 0


def _number_steps(spec, level):
    """Use visible rows only for the worked calculations. Truth is never in the prompt."""
    (label,) = spec["labels"]
    values = spec["values"]
    actual = values[label]
    if not math.isfinite(actual) or (actual <= 0 and not spec["log"]):
        raise ValueError("invalid measurement scale")
    known = sorted(k for k in values if k != label)
    if len(known) < 2:
        raise ValueError("expected at least two visible measurements")
    expected = spec["expected"]
    if "above" in expected or actual != expected["value"]:
        raise ValueError("wrong forecast record")
    lo = min(values[k] for k in known)
    hi = max(values[k] for k in known)
    first, second = known[:2]
    number = Decimal(str(actual))
    power = number.adjusted() if number else 0
    components = [
        (
            (
                '"sign" (-1, 0, 1), "integer" (floor of absolute value), "exponent" '
                "(base 10 scientific notation of the reported number, zero for 0) and "
                '"mantissa" (signed coefficient)'
            ),
            {
                "sign": int(actual > 0) - int(actual < 0),
                "integer": math.floor(abs(actual)),
                "exponent": power,
                "mantissa": float(number.scaleb(-power)),
            },
        ),
        (
            f'"difference" ({first} minus {second} using the visible observations)',
            {
                "difference": float(
                    Decimal(str(values[first])) - Decimal(str(values[second]))
                )
            },
        ),
        (
            '"lower_ids" and "upper_ids" (all visible IDs at the minimum and maximum, sorted)',
            {
                "lower_ids": [k for k in known if values[k] == lo],
                "upper_ids": [k for k in known if values[k] == hi],
            },
        ),
        (
            (
                '"range" (predict below, inside including equality, or above the visible range) '
                'and "tie" (whether all visible values are equal)'
            ),
            {
                "range": "below"
                if actual < lo
                else "above"
                if actual > hi
                else "inside",
                "tie": lo == hi,
            },
        ),
        (
            (
                '"magnitude" (floor of the reported value on a log scale, otherwise floor of log10)'
                ' and "order" (visible IDs in ascending measurement order, ties by ID)'
            ),
            {
                "magnitude": _numeric_field(spec)[1],
                "order": sorted(known, key=lambda k: (values[k], k)),
            },
        ),
    ]
    selected = components if level == 5 else [components[level]]
    return "calculation", selected


def _structure_steps(spec, level):
    raw = spec["expected"]["smiles"]
    mol = Chem.MolFromSmiles(raw)
    if mol is None or spec["draw"] != (
        split_drawing(raw) if len(spec["draw"]) == 2 else [raw]
    ):
        raise ValueError("wrong graph drawings")
    atoms = list(mol.GetAtoms())
    bonds = list(mol.GetBonds())

    def pair(bond):
        return "-".join(
            sorted((bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()))
        )

    core = _graph(raw, spec["draw"])
    elements = dict(Counter(a.GetSymbol() for a in atoms if a.GetAtomicNum() > 1))
    neighborhoods = sorted(
        a.GetSymbol()
        + ":"
        + ",".join(
            sorted(b.GetSymbol() for b in a.GetNeighbors() if b.GetAtomicNum() > 1)
        )
        for a in atoms
        if a.GetAtomicNum() > 1 and a.GetSymbol() != "C"
    )
    parts = [
        (
            '"elements" (counts by element symbol, omit hydrogens and zero counts)',
            {"elements": elements},
        ),
        (
            '"heavy" and "rings" (heavy atom count and symmetrized SSSR ring count)',
            {k: core[k] for k in ("heavy", "rings")},
        ),
        (
            '"neighbors" (sorted list, one string per non-carbon heavy atom, symbol: followed by comma-separated sorted heavy neighbor symbols)',
            {"neighbors": neighborhoods},
        ),
        (
            '"bonds" (counts by alphabetically sorted element pair X-Y plus colon and bond type SINGLE, DOUBLE, TRIPLE or AROMATIC, heavy atoms only)',
            {
                "bonds": dict(
                    Counter(
                        f"{pair(b)}:{b.GetBondType()}"
                        for b in bonds
                        if min(
                            b.GetBeginAtom().GetAtomicNum(),
                            b.GetEndAtom().GetAtomicNum(),
                        )
                        > 1
                    )
                )
            },
        ),
        (
            '"charge", "isotopes" (sorted nonzero isotope mass numbers), "chiral" (number of specified chiral atoms)',
            {
                "charge": core["charge"],
                "isotopes": sorted(a.GetIsotope() for a in atoms if a.GetIsotope()),
                "chiral": sum(
                    a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in atoms
                ),
            },
        ),
    ]
    if "join" in core:
        parts.append(
            (
                '"join" (element next to each star, in panel order)',
                {"join": core["join"]},
            )
        )
    return "graph", parts if level == 5 else [parts[level]]


def _stage(spec, level):
    if type(level) is not int or not 0 <= level <= 5:
        raise ValueError("invalid stage")
    if spec["family"] == "structure":
        key, parts = _structure_steps(spec, level)
    elif spec["topic"] == "estimation" and spec["family"] == "prediction":
        key, parts = _number_steps(spec, level)
    else:
        raise ValueError("unsupported stage")
    prompt = f'\nInclude a "{key}" object with ' + "; ".join(p[0] for p in parts) + "."
    return prompt, key, {k: v for _, part in parts for k, v in part.items()}


def staged(task, step, strategy):
    """Train all intermediate levels, then revisit them with new drawings and full targets."""
    spec = task.verifier_spec
    upper = min(6, 1 + step // 8)
    level = int(digest([task.seed, "stage", step])[:8], 16) % upper
    suffix, key, data = _stage(spec, level)
    return task.model_copy(
        update={
            "prompt": task.prompt + suffix,
            "task_id": digest([task.task_id, _STAGE, level, suffix]),
            "verifier_spec": dict(
                spec,
                stage_aux=_STAGE,
                stage=level,
                expected={**spec["expected"], key: data},
            ),
        }
    )


def verify_staged(task, answer):
    """Recompute the entire auxiliary label, including after ledger serialization."""
    spec = task.verifier_spec
    try:
        if spec.get("stage_aux") == CAUSAL:
            from .forecast_curriculum import verify_forecast
            from .structure_curriculum import verify_graph

            verify = verify_graph if spec["family"] == "structure" else verify_forecast
            return verify(task, json.loads(answer, object_pairs_hook=unique))
        if spec.get("stage_aux") != _STAGE or not images(task):
            return False
        suffix, key, data = _stage(spec, spec["stage"])
        expected = dict(spec["expected"])
        actual = json.loads(answer, object_pairs_hook=unique)
        if not isinstance(actual, dict) or not task.prompt.endswith(suffix):
            return False
        if not dumps(data) == dumps(actual.pop(key)) == dumps(expected.pop(key)):
            return False
        if key == "calculation":
            _check_measurement(task, expected)
        elif set(expected) != {"smiles"} or spec["skills"] != ["structure"]:
            return False
        return (
            MedChemScorer().score(dict(spec, expected=expected), dumps(actual)).passed
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        OverflowError,
        RecursionError,
    ):
        return False


def reasoning_priority(skills, covered, estimates):
    """Prefer a new verified operation, then revisit useful combinations.

    Compare like operations using train-side mastery and review demand only
    on the adaptive schedule. Repeating a fact never adds another skill.
    """
    if not skills:
        return 0, 0.0, 0
    fresh = tuple(skill for skill in skills if skill not in covered)
    need = 0.0
    if estimates is not None:
        # These are the corresponding foundation exercises in the syllabus.
        for skill, topics in (
            ("structure", ("transcription", "reassembly")),
            ("contrast", ("observation", "ordering")),
            ("transfer", ("local_pairs", "cross_check")),
        ):
            if skill in fresh:
                for topic in topics:
                    signal = estimates[topic]
                    need = max(need, 1 - signal["estimate"] + signal["review"])
    return (
        structured_evidence.skill_priority(fresh),
        need,
        structured_evidence.skill_priority(skills),
    )


def priority(row, strategy, step, has_turn):
    if not getattr(strategy, "freshness_weighting", False):
        return 0.0
    recipe = row["recipe"]
    issued = recipe.get("issued_step")
    stale = 0.0
    if (
        recipe.get("role") != "historical"
        and type(issued) is int
        and 0 <= issued < step
    ):
        lag = step - 1 - issued
        stale = lag / (lag + 32.0)
    result = recipe.get("forecast_result", {})
    scarce = has_turn and (
        row["topic"]
        in ("estimation", "transcription", "reassembly", "identity", "local_pairs")
        or bool(result.get("student_passed")) != bool(result.get("teacher_passed"))
    )
    return (1.0 if scarce else 0.0) - 0.5 * stale
