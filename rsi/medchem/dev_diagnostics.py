"""Train-dev measurements only. No prompts, structures or model text in reports."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from statistics import mean

from rdkit import Chem

from rsi.store.schemas import derive_seed

from .common import digest, dumps
from .tasks import MedChemScorer, canonical, draw, unique

BLIND = ("ordering", "subset", "classification", "estimation")
DIRECT = ("transcription", "reassembly")
CONTROLS = (
    "original",
    "permuted",
    "images_only",
    "redrawn",
    "redrawn_permuted",
    "text",
)
CONTROL_BATCH = 2 * len(CONTROLS)


def _answer(spec, text):
    try:
        obj = json.loads(text, object_pairs_hook=unique)
        if type(obj) is dict and obj.keys() == spec["expected"].keys():
            dumps(obj)
            return obj
    except (TypeError, ValueError, RecursionError, OverflowError):
        pass
    return None


def _graph(value, strip_charge, *, strip_order=False):
    # Compare heavy atom connectivity including bond order. Do not remove
    # stereo by turning off isomeric output: that would also erase isotopes.
    mol = Chem.MolFromSmiles(value)
    Chem.RemoveStereochemistry(mol)
    if strip_charge:
        for atom in mol.GetAtoms():
            atom.SetFormalCharge(0)
            atom.SetIsotope(0)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(True)
            atom.SetNumRadicalElectrons(0)
        mol.UpdatePropertyCache(strict=False)
    if strip_order:
        for atom in mol.GetAtoms():
            atom.SetIsAromatic(False)
        for bond in mol.GetBonds():
            bond.SetIsAromatic(False)
            bond.SetBondType(Chem.BondType.SINGLE)
        mol.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def structure_breakdown(spec, text):
    """First failed check; conditional attributes are counted only after ID success."""
    expected = spec["expected"]
    if "smiles" not in expected and spec["family"] != "analogue":
        return {}
    topic = (
        spec["topic"] if spec["family"] in ("structure", "analogue") else "secondary"
    )
    result = {"kind": topic}
    a = _answer(spec, text)
    if a is None:
        return dict(result, error="json")
    if topic in ("identity", "local_pairs"):
        if a["record"] != expected["record"]:
            return dict(result, error="id")
        result["id_correct"] = True
        for field in ("size", "charge", "tetrahedral"):
            if field in expected:
                result[field] = type(a[field]) is int and a[field] == expected[field]
        if topic == "identity":
            result["second"] = a["second"] == expected["second"]
        else:
            ids = a["partners"]
            result["partners"] = (
                type(ids) is list
                and all(type(i) is str for i in ids)
                and sorted(ids) == expected["partners"]
            )
            result["directions"] = (
                result["partners"] and a["directions"] == expected["directions"]
            )
        error = next((k for k, v in result.items() if v is False), "exact")
        return dict(result, error=error)
    ref = canonical(expected["smiles"])
    try:
        found = canonical(a["smiles"])
        if not found:
            error = "invalid_molecule"
        elif found == ref:
            error = "exact"
        elif _graph(found, True) != _graph(ref, True):
            same_edges = _graph(found, True, strip_order=True) == _graph(
                ref, True, strip_order=True
            )
            error = "bond_order" if same_edges else "connectivity"
        elif _graph(found, False) != _graph(ref, False):
            error = "charge_isotope"
        else:
            error = "stereo"
    except (ValueError, RuntimeError, OverflowError):
        error = "invalid_molecule"
    return dict(result, error=error)


def provenance(family, topic):
    if family == "evidence":
        return "simulated_reporting"
    if family == "physchem" and topic != "log_fold":
        return "idealized_model"
    if family == "structure" or topic == "identity":
        return "recorded_structure"
    return "observed_series"


def cell(task, text, *, endpoint=None, reasoning=None):
    spec = task.verifier_spec
    topic = spec["topic"]
    result = {
        "topic": topic,
        "level": int(task.est_difficulty),
        "endpoint": endpoint,
        "provenance": provenance(spec["family"], topic),
    }
    if isinstance(reasoning, str):
        # Repeated word windows are descriptive only. They may include
        # legitimate recaps and they are not a tokenizer-level loop detector.
        words = reasoning.split()
        if len(words) >= 16:
            result["repeat_16"] = 1 - len(
                {tuple(words[i : i + 16]) for i in range(len(words) - 15)}
            ) / (len(words) - 15)
    if spec["family"] == "evidence" and "audit" in spec["expected"]:
        abstain = {"missing", "condition", "quantity", "unresolved"}
        predicted = (_answer(spec, text) or {}).get("audit")
        counts = Counter()
        for k, v in spec["expected"]["audit"].items():
            p = predicted.get(k) if type(predicted) is dict else None
            if v in abstain:
                counts["required"] += 1
                counts["correct_reason"] += int(p == v)
            else:
                counts["decidable"] += 1
                counts["over_abstain"] += int(type(p) is str and p in abstain)
        result["abstention"] = dict(counts)
    structure = structure_breakdown(spec, text)
    if structure:
        result["structure"] = structure
    if topic not in BLIND:
        return result
    a = _answer(spec, text) or {}
    ref = spec["expected"]
    if topic == "ordering":
        order = a.get("order")
        result["tie"] = isinstance(order, list) and any(
            isinstance(x, list) and len(x) > 1 for x in order
        )
    elif topic == "subset":
        result.update(empty=a.get("selected") == [], target_empty=not ref["selected"])
    elif topic == "classification":
        result.update(positive=ref["above"], predicted_positive=a.get("above") is True)
    else:
        result["unit_error"] = bool(a) and a.get("unit") != ref["unit"]
        v, y = a.get("value"), ref["value"]
        if not result["unit_error"] and type(v) in (float, int):
            try:
                err = abs(v - y) if spec["log"] else abs(math.log10(v) - math.log10(y))
                if math.isfinite(err):
                    result["log_error"] = err
            except (ValueError, OverflowError):
                pass
    return result


def summarize(rows):
    """Permit older 7-column rows. Never impute missing diagnostics as failures."""
    by_structure, by_topic = defaultdict(list), defaultdict(list)
    measured = 0
    for row in rows:
        if len(row) < 8:
            continue
        measured += 1
        data = row[7]
        if "structure" in data:
            by_structure[data["structure"]["kind"]].append(data)
        by_topic[data["topic"]].append(row)
    structures = {}
    for kind, group in by_structure.items():
        checks = [d["structure"] for d in group]
        entry = {
            "n": len(group),
            "errors": dict(Counter(c["error"] for c in checks)),
            "by_level": {
                str(level): dict(
                    Counter(
                        d["structure"]["error"] for d in group if d["level"] == level
                    )
                )
                for level in {d["level"] for d in group}
            },
        }
        if kind in ("identity", "local_pairs"):
            entry["id_correct"] = sum(c.get("id_correct", False) for c in checks)
            entry["given_id"] = {
                field: {"n": len(xs), "correct": sum(xs)}
                for field in (
                    "size",
                    "charge",
                    "tetrahedral",
                    "second",
                    "partners",
                    "directions",
                )
                if (xs := [c[field] for c in checks if field in c])
            }
        structures[kind] = entry
    blind = {}
    for topic in BLIND:
        group = by_topic.get(topic)
        if not group:
            continue
        summary = {
            "n": len(group),
            "credit": mean(r[1] for r in group),
            "primary_exact": sum(r[1] == 1 for r in group),
            "invalid": sum(r[3] for r in group),
            "truncated": sum(r[4] for r in group),
        }
        for field in (
            "tie",
            "empty",
            "target_empty",
            "positive",
            "predicted_positive",
            "unit_error",
        ):
            if field in group[0][7]:
                summary[field] = sum(r[7][field] for r in group)
        if topic == "classification":
            summary["positive_correct"] = sum(
                r[7]["positive"] and r[1] == 1 for r in group
            )
        if topic == "estimation":
            errors = [r[7]["log_error"] for r in group if "log_error" in r[7]]
            summary.update(valid=len(errors), log_mae=mean(errors) if errors else None)
        blind[topic] = summary
    measured_rows = [r for rows_ in by_topic.values() for r in rows_]
    reasons = Counter()
    for row in measured_rows:
        reasons.update(row[7].get("abstention", {}))
    repeated = [r[7]["repeat_16"] for r in measured_rows if "repeat_16" in r[7]]
    report = {
        "measured": measured,
        "structure": structures,
        "blind": blind,
        "abstention": dict(reasons),
        "repeat_16": mean(repeated) if repeated else None,
        "repeat_reported": len(repeated),
    }
    for tag in ("endpoint", "provenance"):
        buckets = defaultdict(list)
        for row in measured_rows:
            if row[7].get(tag):
                buckets[row[7][tag]].append(row[0])
        report[tag] = {
            name: {"n": len(xs), "credit": mean(xs)} for name, xs in buckets.items()
        }
    return report


def controls(task):
    """Change one variable at a time. Never supply reference measurements."""
    spec = task.verifier_spec
    if (
        spec.get("max_public_similarity") is not None
        or spec["family"] not in ("ranking", "prediction", "analogue")
        or "smiles" in spec["expected"]
    ):
        raise ValueError("controls only for standalone forecasts and record matching")
    top, rest = task.prompt.split("\n", 1)
    prefix = "Images in order: "
    ids, suffix = top.removeprefix(prefix).split(".", 1)
    labels = ids.split(", ")
    drawings = spec["draw"]
    if not top.startswith(prefix) or len(labels) != len(drawings) or len(labels) < 2:
        raise ValueError("invalid development image labels")
    altered = {}
    for arm in CONTROLS:
        prompt, updated = task.prompt, dict(spec)
        if arm in ("permuted", "images_only", "redrawn_permuted"):
            updated["draw"] = drawings[1:] + drawings[:1]
        if arm in ("permuted", "redrawn_permuted"):
            prompt = (
                prefix + ", ".join(labels[1:] + labels[:1]) + "." + suffix + "\n" + rest
            )
        if arm in ("redrawn", "redrawn_permuted"):
            updated["style"] = 4 + derive_seed("dev-style", task.task_id) % 4
        if arm == "text":
            prompt += "\nReference drawing identities (SMILES):\n" + "\n".join(
                f"{k}: {s}" for k, s in zip(labels, drawings, strict=True)
            )
        refs = tuple(
            hashlib.sha256(draw(s, updated["style"])).hexdigest()
            for s in updated["draw"]
        )
        altered[arm] = task.model_copy(
            update={
                "task_id": digest(["train-dev-control", task.task_id, arm]),
                "verifier_spec": updated,
                "image_refs": refs,
                "prompt": prompt,
            }
        )
    return altered


def direct_controls(task):
    """Hold the user text fixed. Never put a transcription answer in a control prompt."""
    spec = task.verifier_spec
    if (
        spec.get("max_public_similarity") is not None
        or spec["family"] != "structure"
        or spec["topic"] not in DIRECT
    ):
        raise ValueError("requires a public direct drawing task")
    style = 4 + derive_seed("dev-style", task.task_id) % 4
    if style == spec["style"]:
        style = 4 + (style - 3) % 4
    refs = tuple(hashlib.sha256(draw(s, style)).hexdigest() for s in spec["draw"])
    changed = task.model_copy(
        update={
            "task_id": digest(["redrawn", task.task_id]),
            "image_refs": refs,
            "verifier_spec": dict(spec, style=style),
        }
    )
    return {"redrawn": changed, "no_image": no_image(task)}


def no_image(task):
    """Remove image tokens as well as pixels. Never give the target SMILES for direct tasks."""
    spec = task.verifier_spec
    return task.model_copy(
        update={
            "image_refs": (),
            "verifier_spec": dict(spec, draw=[]),
            "task_id": digest(["no-image", task.task_id]),
        }
    )


def ablate(key, tasks, ask, offset):
    """Rotate two of three families. Image-only swaps measure sensitivity, never accuracy."""
    eligible = [
        t
        for t in tasks
        if t.verifier_spec["family"] in ("ranking", "prediction", "analogue")
        and "smiles" not in t.verifier_spec["expected"]
    ]
    sample = []
    for family in ("analogue", ("ranking", "prediction")[offset % 2]):
        choices = [t for t in eligible if t.verifier_spec["family"] == family]
        position = offset if family == "analogue" else offset // 2
        sample.append(choices[position % len(choices)])
    queries = [
        (
            no_image(probe) if arm == "text" else probe,
            derive_seed("dev-ablation", task.task_id),
            "",
        )
        for task in sample
        for arm, probe in controls(task).items()
    ]
    replies = iter(ask(key, queries))
    result = {}
    for task in sample:
        group = {}
        spec = task.verifier_spec
        for arm in CONTROLS:
            reply = next(replies)
            text = "" if reply["truncated"] else reply["answer"]
            parsed = _answer(spec, text)
            if parsed is not None:
                # Verifier-equivalent permutations are not a changed decision.
                for name in ("selected", "partners"):
                    values = parsed.get(name)
                    if isinstance(values, list) and all(
                        isinstance(v, str) for v in values
                    ):
                        parsed[name] = sorted(values)
                if isinstance(parsed.get("order"), list):
                    parsed["order"] = [
                        sorted(g)
                        if isinstance(g, list) and all(isinstance(v, str) for v in g)
                        else [g]
                        for g in parsed["order"]
                    ]
            if arm == "original":
                baseline = parsed
            # Do not treat two failed parses as invariance.
            group[arm] = {
                "changed": parsed != baseline
                if parsed is not None and baseline is not None
                else None,
                "valid_json": parsed is not None,
            }
            if arm != "images_only":
                group[arm]["credit"] = MedChemScorer().score(spec, text).credit
        result[spec["topic"]] = group
    return result
