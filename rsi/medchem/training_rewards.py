"""Training-only reward shaping and topic qualification helpers.

Evaluation scoring (MedChemScorer, native_io.score, trial['exact']) stays
strictly unchanged so every generation remains comparable against M0.
These helpers apply only to training pair selection, specialist KD
qualification, rollout early stopping, and foundation drill control.
"""

from __future__ import annotations

import json
from functools import lru_cache

from .tasks import unique

_PARSE_ERRORS = (ValueError, TypeError, KeyError, OverflowError)


@lru_cache(maxsize=4096)
def _mol_features(smiles: str):
    """Canonical forms, formula, and Morgan fingerprint for a valid SMILES."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    iso = Chem.MolToSmiles(mol, isomericSmiles=True)
    flat = Chem.MolToSmiles(mol, isomericSmiles=False)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    fp = GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)
    return iso, flat, formula, fp


def structure_credit(expected_smiles: str, raw_answer: str) -> float:
    """Continuous RDKit training credit in [0.0, 1.0] for structure answers.

    Hierarchy:
    - 1.00: exact canonical isomeric SMILES match
    - 0.85: exact connectivity match (stereo/isotope differs)
    - [0.35, 0.80]: valid SMILES with matching molecular formula + Morgan Tanimoto
    - [0.00, 0.50]: valid SMILES with different formula, scaled by Morgan Tanimoto
    - 0.00: unparseable JSON, missing SMILES, or invalid molecule
    """
    if not isinstance(expected_smiles, str) or not isinstance(raw_answer, str):
        return 0.0
    try:
        parsed = json.loads(raw_answer, object_pairs_hook=unique)
    except _PARSE_ERRORS:
        return 0.0
    if not isinstance(parsed, dict) or not isinstance(parsed.get("smiles"), str):
        return 0.0
    exp = _mol_features(expected_smiles)
    pred = _mol_features(parsed["smiles"])
    if exp is None or pred is None:
        return 0.0
    if pred[0] == exp[0]:
        return 1.0
    if pred[1] == exp[1]:
        return 0.85
    from rdkit import DataStructs

    similarity = float(DataStructs.TanimotoSimilarity(pred[3], exp[3]))
    if pred[2] == exp[2]:
        return round(min(0.80, 0.35 + 0.45 * similarity), 6)
    return round(min(0.50, 0.50 * similarity), 6)


def trial_training_credit(
    trial: dict,
    *,
    structure_shaping: bool = False,
    family: str | None = None,
) -> float:
    """Return the training-only credit used for pair ranking and quality gates."""
    if (
        structure_shaping
        and (family is None or family == "structure")
        and trial.get("valid")
        and type(trial.get("shaping_credit")) in (int, float)
    ):
        return float(trial["shaping_credit"])
    return float(trial.get("credit", 0.0))


def training_passed(
    topic: str | None,
    trial: dict,
    *,
    estimation_threshold: float = 1.0,
) -> bool:
    """Topic-aware qualification for training drills, KD teachers, and early stop.

    Continuous estimation tasks virtually never hit float equality (exact=True).
    With estimation_threshold=0.50 (within 2x error on log scale), valid
    near-accurate estimates qualify as training passes without altering
    evaluation scoring or the audit contract on trial['exact']/all_failed.
    """
    if topic == "estimation" and 0.0 < estimation_threshold < 1.0:
        return (
            bool(trial.get("valid"))
            and float(trial.get("credit", 0.0)) >= estimation_threshold
        )
    return bool(trial.get("exact"))
