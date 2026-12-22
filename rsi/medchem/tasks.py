"""Data-grounded problem constructor and immutable deterministic rubric."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import random
from functools import lru_cache
from itertools import combinations
from statistics import mean

from PIL import Image
from rdkit import Chem, rdBase
from rdkit.Chem.Draw import rdMolDraw2D

from rsi.store.schemas import Task, Verdict, derive_seed

from . import analogue, physchem, tradeoff
from . import evidence as evidence_tasks
from .common import EXTENDED, SKILLS, VERSION, digest, dumps
from .data import LOGS

MODULES = {
    "analogue": analogue,
    "evidence": evidence_tasks,
    "tradeoff": tradeoff,
    "physchem": physchem,
}

# Rotate coordinates before RDKit fits the drawing. No bitmap transforms or
# reflections. Keep styles 0–3 byte-compatible with the evaluation sets.
_TRAIN_STYLES = {
    # degrees, bond width in pixels, monochrome
    4: (15, 1.75, False),
    5: (-15, 2.25, True),
    6: (60, 2.25, False),
    7: (-60, 1.75, True),
}


@lru_cache(maxsize=2048)
def draw(smiles: str, style: int) -> bytes:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("invalid structure")
    drawer = rdMolDraw2D.MolDraw2DCairo(400, 320)
    options = drawer.drawOptions()
    options.includeMetadata = False
    if style in _TRAIN_STYLES:
        options.rotate, options.bondLineWidth, monochrome = _TRAIN_STYLES[style]
        options.padding = 0.10
    else:
        options.rotate = (0, 30, 90, -30)[style]
        monochrome = style % 2
    if monochrome:
        options.useBWAtomPalette()
    drawer.DrawMolecule(molecule)
    drawer.FinishDrawing()
    buf = io.BytesIO()
    with Image.open(io.BytesIO(drawer.GetDrawingText())) as im:
        Image.frombytes("RGB", im.size, im.convert("RGB").tobytes()).save(buf, "PNG")
    return buf.getvalue()


def images(task):
    # Resolve only role-local compound records. No paths or URIs supplied by a model.
    spec = task.verifier_spec
    result = [draw(s, spec["style"]) for s in spec["draw"]]
    if tuple(hashlib.sha256(x).hexdigest() for x in result) != task.image_refs:
        raise ValueError("image content/order mismatch")
    return result


def messages(task):
    parts = [{"type": "text", "text": task.prompt}]
    for img in images(task):
        parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(img).decode("ascii")
                },
            }
        )
    return [{"role": "user", "content": parts}]


def split_drawing(smiles):
    """Two labelled partial drawings from an existing record, with a checked round-trip."""
    mol = Chem.MolFromSmiles(smiles)
    best = None
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if bond.GetBondDir() != Chem.BondDir.NONE:
            continue
        parts = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(1, 1)])
        sizes = [len(idx) - 1 for idx in Chem.GetMolFrags(parts)]
        if len(sizes) != 2 or min(sizes) < 2 or (best and min(sizes) <= best[0]):
            continue
        try:
            encoded = Chem.MolToSmiles(parts, isomericSmiles=True)
            params = Chem.MolzipParams()
            params.label = Chem.MolzipLabel.Isotope
            rebuilt = Chem.molzip(Chem.MolFromSmiles(encoded), params)
            if Chem.MolToSmiles(rebuilt, isomericSmiles=True) == Chem.MolToSmiles(
                mol, isomericSmiles=True
            ):
                best = (min(sizes), encoded.split("."))
        except (ValueError, RuntimeError):
            continue
    return best[1] if best else [smiles]


def feature_counts(smiles):
    mol = Chem.MolFromSmiles(smiles)
    nums = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    return {
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "nitrogens": nums.count(7),
        "oxygens": nums.count(8),
        "halogens": sum(n in (9, 17, 35, 53) for n in nums),
    }


def ranking_candidates(labels, target, rng):
    """Each anchor yields a different group on the same shuffled series (at least four rows)."""
    ring = rng.sample(labels, len(labels))
    start = ring.index(target)
    size = min(3, len(labels) - 1)
    chosen = (ring + ring)[start : start + size]
    return [k for k in labels if k in chosen]


def comparison_pairs(rows, target, counts, rng):
    """Find two disjoint observed comparisons with variation in a common feature.

    Prefer equal-sized changes, then a specific element count over total size.
    Neither the endpoint values nor the direction of their differences select the pairs.
    """
    others = [k for k in rows if k != target]
    matches = []
    for b in others:
        for c, d in combinations((k for k in others if k != b), 2):
            for feature in counts[target]:
                first = counts[target][feature] - counts[b][feature]
                second = counts[c][feature] - counts[d][feature]
                if first and second:
                    priority = (abs(first) == abs(second), feature != "heavy_atoms")
                    matches.append((priority, b, c, d, feature))
    if not matches:
        return None
    best = max(x[0] for x in matches)
    _, b, c, d, feature = rng.choice([x for x in matches if x[0] == best])
    return b, c, d, feature


def oriented_direction(difference, count_delta):
    """Sign of the measurement difference from the lower count to the higher count."""
    return ((difference > 0) - (difference < 0)) * (1 if count_delta > 0 else -1)


class MedChemFamily:
    name = "medchem"
    kinds = ("medchem",)
    scorer = "medchem"

    def make(
        self,
        case,
        skill,
        seed,
        *,
        role="train",
        gen=0,
        parent="M0",
        difficulty=1,
        variant=0,
        target_smiles=None,
        extended=False,
        native_training=False,
    ):
        if skill not in SKILLS:
            raise ValueError("unknown skill")
        if native_training and role != "train":
            raise ValueError("training curriculum on evaluation source")
        rng = random.Random(seed)
        compounds = list(case["compounds"])
        rng.shuffle(compounds)
        compounds = compounds[: min(len(compounds), 4 + difficulty)]
        endpoint, unit = case["endpoint"], case["unit"]
        if target_smiles and not any(c["smiles"] == target_smiles for c in compounds):
            match = next(
                (v for v in case["compounds"] if v["smiles"] == target_smiles), None
            )
            if not match:
                raise ValueError("unavailable target")
            compounds[-1] = match
        labels = list("ABCDEFGH"[: len(compounds)])
        if role in ("sealed", "l2_holdout"):
            # Use a separate permutation so the compound sample is unchanged.
            labels = random.Random(derive_seed(seed, "labels")).sample(
                "ABCDEFGHJKLMNP", len(labels)
            )
        elif role == "train" and gen >= 3:
            # Practise ID tracking without using any assessment-specific prompt or seed.
            permute = random.Random(derive_seed(seed, "practice-order"))
            if permute.random() < (0.25 if gen <= 4 else 0.5):
                permute.shuffle(labels)
        rows = dict(zip(labels, compounds))
        values = {k: v["value"] for k, v in rows.items()}
        style = 3 if role in ("sealed", "l2_holdout") else rng.randrange(3)
        if role == "train":
            # Independent of targets and answers. The proposal and its final
            # question share a seed, even when the proposer changes difficulty.
            render = random.Random(derive_seed(seed, "medchem-drawing"))
            if render.random() < 0.5:
                style = render.choice(tuple(_TRAIN_STYLES))
        target = next(
            (k for k in labels if rows[k]["smiles"] == target_smiles),
            rng.choice(labels),
        )
        # Each task has a primary component. Hard examples also ask for a structure.
        required = [skill]
        if not extended and difficulty >= 2 and skill != "structure":
            required.append("structure")
        shown = labels if extended or skill != "structure" else [target]
        drawings = [rows[k]["smiles"] for k in shown]
        if not extended and skill == "structure" and variant % 2:
            drawings = split_drawing(drawings[0])
        refs = tuple(hashlib.sha256(draw(s, style)).hexdigest() for s in drawings)
        text = [
            f"Images in order: {', '.join(shown)}. Return only one JSON object with the requested keys."
        ]
        if len(drawings) > len(shown):
            text[0] = (
                f"Both panels belong to compound {target}. Replace the two matching starred "
                "attachment marks with one single bond between their neighbours. "
                "Return only one JSON object with the requested keys."
            )
        expected = {}
        if not extended and "structure" in required:
            text.append(
                f'Give "smiles" for {target}, preserving specified stereochemistry and isotopes.'
            )
            expected["smiles"] = rows[target]["smiles"]
        hidden = []
        candidates = labels
        # This is a training task definition, fixed before any model draw.
        # A level-zero exercise exposes all measurements but still asks the
        # learner to inspect the drawings. Leave evaluation panels untouched.
        three_subset = (
            native_training
            and not extended
            and skill == "ranking"
            and variant % 2 == 1
            and len(labels) == 3
        )
        if not extended and skill == "prediction":
            hidden = [target]
        if (
            not extended
            and skill == "ranking"
            and (difficulty >= 1 or target_smiles is not None or three_subset)
        ):
            candidates = ranking_candidates(labels, target, rng)
            if three_subset:
                # Form a meaningful structural contrast before fixing the
                # question. Use only the depicted graphs, never their values.
                sizes = {
                    k: feature_counts(rows[k]["smiles"])["heavy_atoms"] for k in labels
                }
                if len({sizes[k] for k in candidates}) == 1:
                    other = next((k for k in labels if sizes[k] != sizes[target]), None)
                    if other is not None:
                        candidates = [k for k in labels if k in (target, other)]
            if difficulty >= 1:
                hidden = candidates
        measurements = [k for k in labels if k not in hidden]
        if not extended and skill != "structure":
            evidence = {
                k: f"E{i + 1}"
                for i, k in enumerate(rng.sample(measurements, len(measurements)))
            }
            text.append(
                f"Same assay. Recorded {endpoint} ({unit}): "
                + "; ".join(f"{evidence[k]} {k} = {values[k]}" for k in measurements)
                + "."
            )
        family = EXTENDED[skill] if extended else skill
        if extended:
            kwargs = {"panel": case.get("panel")} if skill == "ranking" else {}
            instruction, expected, topic = MODULES[family].build(
                rows, endpoint, unit, target, rng, difficulty, variant, **kwargs
            )
            text.append(instruction)
        elif skill == "rationale":
            # The claim must identify the supporting rows and the direction, with
            # the correct magnitude. A detached quotation cannot earn full credit.
            counts = (
                {k: feature_counts(row["smiles"]) for k, row in rows.items()}
                if difficulty >= 2 and variant % 2
                else {}
            )
            pair = comparison_pairs(rows, target, counts, rng) if counts else None
            topic = "cross_check" if pair else "observation"
            a = target
            b = pair[0] if pair else rng.choice([x for x in labels if x != target])
            delta = values[a] - values[b]
            text.append(
                f'Compare {a} to {b}. Supply "direction" (higher/lower/equal), '
                f'"difference" ({a} minus {b} in the stated unit), "unit", and '
                '"evidence" (the two supporting evidence IDs).'
            )
            expected.update(
                direction="higher" if delta > 0 else "lower" if delta < 0 else "equal",
                difference=delta,
                unit=unit,
                evidence=[evidence[a], evidence[b]],
            )
            if variant % 2 or difficulty >= 2:
                left, right = (
                    counts[t] if counts else feature_counts(rows[t]["smiles"])
                    for t in (a, b)
                )
                text.append(
                    f'Ground the comparison in the two drawings. Give "structural_delta" as '
                    f"an object of signed integer count differences ({a} minus {b}) with keys "
                    "heavy_atoms, nitrogens, oxygens and halogens (F, Cl, Br, I)."
                )
                expected["structural_delta"] = {k: left[k] - right[k] for k in left}
            if pair:
                _, c, d, feature = pair
                change = counts[c][feature] - counts[d][feature]
                contrast = values[c] - values[d]
                first = oriented_direction(delta, expected["structural_delta"][feature])
                description = {
                    "heavy_atoms": "non-hydrogen atoms",
                    "nitrogens": "nitrogen atoms",
                    "oxygens": "oxygen atoms",
                    "halogens": "halogen atoms",
                }[feature]
                text.append(
                    f'Add a "cross_check" object for a separate comparison of {c} minus {d}. '
                    f'Include "change" (signed integer difference in {feature}), '
                    '"difference" (signed measurement difference in the same unit), '
                    '"evidence" (both supporting IDs) and "consistent" (boolean). '
                    f"For each pair compare the member with more {description} to the one with fewer. "
                    "Report true only if the measurement direction (higher, lower or equal) "
                    "matches across pairs. Compare observations only, without inferring causality."
                )
                expected["cross_check"] = {
                    "change": change,
                    "difference": contrast,
                    "evidence": [evidence[c], evidence[d]],
                    "consistent": first == oriented_direction(contrast, change),
                }
        elif skill == "ranking":
            topic = "subset" if variant % 2 else "ordering"
            if hidden:
                text.append(
                    "Infer the withheld measurements from the earlier observations and drawings."
                )
            text.append("Candidates: " + ", ".join(candidates) + ".")
            if variant % 2:
                threshold = values[rng.choice(measurements)]
                constraint = ""
                allowed = candidates
                if difficulty >= 1 or three_subset:
                    sizes = {
                        k: feature_counts(rows[k]["smiles"])["heavy_atoms"]
                        for k in candidates
                    }
                    middle = (
                        (len(sizes) - 1) // 2 if native_training else len(sizes) // 2
                    )
                    cutoff = sorted(sizes.values())[middle]
                    constraint = f" and with at most {cutoff} non-hydrogen atoms"
                    allowed = [k for k in candidates if sizes[k] <= cutoff]
                text.append(
                    f'Give "selected", all candidate IDs at or above {threshold} {unit}{constraint}, as an array.'
                )
                expected["selected"] = [k for k in allowed if values[k] >= threshold]
            else:
                text.append(
                    'Give "order", all candidate IDs highest first. Group ties in a nested array.'
                )
                expected["order"] = []
                for value in sorted({values[k] for k in candidates}, reverse=True):
                    group = [k for k in candidates if values[k] == value]
                    expected["order"].append(group if len(group) > 1 else group[0])
        elif skill == "prediction":
            topic = "classification" if variant % 2 else "estimation"
            if variant % 2:
                threshold = values[rng.choice(measurements)]
                text.append(
                    f'Predict whether {target} is at or above {threshold} {unit}, as boolean "above".'
                )
                expected["above"] = values[target] >= threshold
            else:
                text.append(
                    f'Predict the missing {endpoint} of {target} as numerical "value" and string "unit".'
                )
                expected.update(value=values[target], unit=unit)
        else:
            topic = "reassembly" if len(drawings) == 2 else "transcription"
        if role in ("sealed", "l2_holdout"):
            text.insert(
                0,
                "Interpret this retrospective series using only the supplied observations.",
            )
        spec = {
            "family": family,
            "topic": topic,
            "max_public_similarity": case.get("max_public_similarity"),
            "draw": drawings,
            "style": style,
            "expected": expected,
            "skills": required,
            "values": values,
            "log": endpoint in LOGS,
            "labels": hidden or candidates,
        }
        if topic == "classification":
            spec["threshold"] = threshold
        prompt = "\n".join(text)
        return Task(
            task_id=digest([VERSION, case["group"], prompt, refs, seed]),
            group_id=case["group"],
            domain="medchem",
            kind=self.name,
            prompt=prompt,
            verifier_spec=spec,
            gen=gen,
            seed=seed,
            proposer_ckpt=parent,
            image_refs=refs,
            est_difficulty=float(difficulty),
        )


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


def same_difference(value, expected):
    """Numeric tolerance cannot turn a measured decrease into a tie or an increase."""
    return (
        number(value)
        and (value > 0) == (expected > 0)
        and (value < 0) == (expected < 0)
        and math.isclose(value, expected, abs_tol=1e-8, rel_tol=1e-4)
    )


def canonical(value):
    if (
        not isinstance(value, str)
        or len(value) > 1024
        or any(c.isspace() for c in value)
        or "|" in value
    ):
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(value)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None


def rank_score(answer, spec):
    valid = set(spec["labels"])
    if "selected" in spec["expected"]:
        xs = answer["selected"]
        if type(xs) is not list or len(set(xs)) != len(xs) or set(xs) - valid:
            return 0.0
        ref = set(spec["expected"]["selected"])
        return len(ref & set(xs)) / len(ref | set(xs)) if ref or xs else 1.0
    order = answer["order"]
    if type(order) is not list:
        return 0.0
    flat = [
        (k, i)
        for i, group in enumerate(order)
        for k in (group if type(group) is list else [group])
    ]
    ranks = dict(flat)
    if len(flat) != len(valid) or set(ranks) != valid or [] in order:
        return 0.0
    v = spec["values"]
    scores = []
    for x, y in combinations(sorted(valid), 2):
        if v[x] == v[y]:
            scores.append(float(ranks[x] == ranks[y]))
        elif ranks[x] == ranks[y]:
            scores.append(0.5)
        else:
            scores.append(float((v[x] > v[y]) == (ranks[x] < ranks[y])))
    return mean(scores) if scores else 1.0


def cross_check_score(primary, answer, ref):
    """Reserve the conclusion's points for two independently substantiated comparisons."""
    supporting = (
        type(answer) is dict
        and answer.keys() == ref.keys()
        and type(answer["evidence"]) is list
        and all(type(x) is str for x in answer["evidence"])
        and sorted(answer["evidence"]) == sorted(ref["evidence"])
    )
    if not supporting:
        return primary / 2
    count = type(answer["change"]) is int and answer["change"] == ref["change"]
    measured = same_difference(answer["difference"], ref["difference"])
    conclusion = (
        primary == 1
        and count
        and measured
        and answer["consistent"] is ref["consistent"]
    )
    return (4 * primary + count + measured + 2 * conclusion) / 8


def component(skill, a, spec):
    ref = spec["expected"]
    if spec.get("family") in MODULES:
        return MODULES[spec["family"]].score(a, ref)
    if skill == "structure":
        return float(canonical(a["smiles"]) == canonical(ref["smiles"]))
    if skill == "ranking":
        return rank_score(a, spec)
    if skill == "rationale":
        if type(a["evidence"]) is not list or sorted(a["evidence"]) != sorted(
            ref["evidence"]
        ):
            return 0.0
        ok = a["direction"] == ref["direction"] and a["unit"] == ref["unit"]
        exact = same_difference(a["difference"], ref["difference"])
        if "structural_delta" in ref:
            delta = a["structural_delta"]
            grounded = (
                type(delta) is dict
                and delta == ref["structural_delta"]
                and all(type(x) is int for x in delta.values())
            )
            primary = float(ok) * (0.5 * grounded + 0.5 * exact)
            if "cross_check" in ref:
                return cross_check_score(primary, a["cross_check"], ref["cross_check"])
            return primary
        return float(ok) * (0.5 + 0.5 * exact)
    if "above" in ref:
        return float(a["above"] is ref["above"])
    p, t = a["value"], ref["value"]
    if not number(p) or a["unit"] != ref["unit"]:
        return 0.0
    if spec["log"]:
        return 10.0 ** (-abs(p - t))
    return min(p, t) / max(p, t) if p > 0 else 0.0


class MedChemScorer:
    id, version = "medchem", VERSION

    def score(self, verifier_spec, answer, *, attempt_id="", tool_calls=()):
        spec = verifier_spec
        flags = []
        scores = {s: 0.0 for s in spec["skills"]}
        try:
            a = json.loads(answer, object_pairs_hook=unique)
            if (
                tool_calls
                or type(a) is not dict
                or set(a) != set(spec["expected"])
                or not dumps(a)
            ):
                raise ValueError("invalid answer contract")
            scores = {s: component(s, a, spec) for s in scores}
        except (TypeError, KeyError, ValueError, OverflowError, RecursionError):
            flags.append("parse_error")
        flags.extend(s for s in scores if scores[s] < 1)
        return Verdict(
            attempt_id=attempt_id,
            passed=not flags,
            verifier_id=self.id,
            verifier_version=VERSION,
            evidence_hash=digest(spec),
            flags=tuple(flags),
            credit=mean(scores.values()),
            component_scores=scores,
        )
