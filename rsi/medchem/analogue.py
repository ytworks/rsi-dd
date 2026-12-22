"""Cross-representation identity and local structural comparisons on existing records."""

from __future__ import annotations

from functools import lru_cache

from rdkit import Chem, rdBase


@lru_cache(maxsize=8192)
def cores(smiles):
    """A strict single-cut subset of MMPs. Keep attachment position and stereo."""
    mol = Chem.MolFromSmiles(smiles)
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    size = mol.GetNumHeavyAtoms()
    result = set()
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        # Fragmenting an E/Z marker or a bond adjacent to it may lose stereo.
        # Accept a cut only if exact isomeric identity survives a round-trip.
        try:
            with rdBase.BlockLogs():
                cut = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(1, 1)])
                pieces = Chem.GetMolFrags(cut, asMols=True)
                if len(pieces) != 2:
                    continue
                side, core = sorted(pieces, key=lambda m: m.GetNumHeavyAtoms())
                if not 1 <= side.GetNumHeavyAtoms() <= min(6, size // 3):
                    continue
                encoded = Chem.MolToSmiles(cut, isomericSmiles=True)
                params = Chem.MolzipParams()
                params.label = Chem.MolzipLabel.Isotope
                rebuilt = Chem.MolFromSmiles(encoded)
                if rebuilt is None:
                    continue
                joined = Chem.molzip(rebuilt, params)
                if (
                    joined is not None
                    and Chem.MolToSmiles(joined, isomericSmiles=True) == canonical
                ):
                    result.add(Chem.MolToSmiles(core, isomericSmiles=True))
        except (ValueError, RuntimeError):
            continue
    return frozenset(result)


def partners(rows, target):
    basis = cores(rows[target]["smiles"])
    return sorted(
        k
        for k, row in rows.items()
        if k != target and basis and not basis.isdisjoint(cores(row["smiles"]))
    )


def _record(smiles, rng):
    mol = Chem.MolFromSmiles(smiles)
    order = list(range(mol.GetNumAtoms()))
    rng.shuffle(order)
    return Chem.MolToSmiles(
        Chem.RenumberAtoms(mol, order), canonical=False, isomericSmiles=True
    )


def build(rows, endpoint, unit, target, rng, difficulty, variant):
    mol = Chem.MolFromSmiles(rows[target]["smiles"])
    order = list(rows)
    rng.shuffle(order)
    records = {k: f"R{i}" for i, k in enumerate(order, 1)}
    prompt = [
        (
            "Reconcile the drawings with the following independently ordered structure records. "
            "SMILES traversal order may differ. Preserve charge, isotopes and specified stereochemistry."
        ),
        *(f"{records[k]}  {_record(rows[k]['smiles'], rng)}" for k in order),
        f'For drawing {target}, give its record ID as "record" and its non-hydrogen atom count as integer "size".',
    ]
    expected = {"record": records[target], "size": mol.GetNumHeavyAtoms()}
    if difficulty >= 1:
        prompt.append('Give its net formal charge as integer "charge".')
        expected["charge"] = Chem.GetFormalCharge(mol)
    if difficulty >= 2:
        prompt.append(
            'Give "tetrahedral", the integer count of explicitly specified tetrahedral atom '
            "configurations in that record. Exclude unspecified sites and double-bond geometry."
        )
        expected["tetrahedral"] = sum(
            atom.GetChiralTag()
            in (Chem.ChiralType.CHI_TETRAHEDRAL_CCW, Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            for atom in mol.GetAtoms()
        )
    topic = "identity"
    if variant % 2:
        prompt.append(
            f"Find all other drawings forming a local matched pair with {target} under this rule. "
            "Cut one non-ring single bond in each molecule. Remove a connected side with 1 to 6 "
            "non-hydrogen atoms and at most one third of that molecule's non-hydrogen atoms. "
            "Both remaining cores must be identical including a single starred attachment at the cut, "
            "charge, isotopes and retained stereochemistry. The original structures must be "
            "recoverable by rejoining, preserving stereochemistry. No implicit H substitution. "
            'Return the other drawing IDs as an unordered array "partners", [] if none.'
        )
        expected["partners"] = partners(rows, target)
        panel = ", ".join(f"{records[k]}={rows[k]['value']}" for k in order)
        prompt.append(
            f"Observed {endpoint} ({unit}), one assay: {panel}. "
            f"For each partner, compare its measurement with that of {target}. "
            'Give "directions" mapping exactly the partner drawing IDs to higher, lower, or equal. '
            "Use {} if there are no partners. Report observations only."
        )
        anchor = rows[target]["value"]
        expected["directions"] = {
            k: "higher"
            if rows[k]["value"] > anchor
            else "lower"
            if rows[k]["value"] < anchor
            else "equal"
            for k in expected["partners"]
        }
        topic = "local_pairs"
    else:
        # Require a second, independent match, so a correct count alone is not sufficient.
        other = rng.choice([k for k in rows if k != target])
        prompt.append(
            f'Give the drawing ID corresponding to {records[other]} as "second".'
        )
        expected["second"] = other
    return "\n".join(prompt), expected, topic


def score(answer, expected):
    # Credit facts about a specific structure only when its identity is correct.
    if answer["record"] != expected["record"]:
        return 0.0
    identity = ["size", "charge", "tetrahedral"]
    counts = [
        type(answer[k]) is int and answer[k] == expected[k]
        for k in identity
        if k in expected
    ]
    if "partners" in expected:
        ids = answer["partners"]
        if type(ids) is not list or not all(type(x) is str for x in ids):
            return 0.0
        match = sorted(ids) == expected["partners"]
        other = (match + (match and answer["directions"] == expected["directions"])) / 2
    else:
        other = answer["second"] == expected["second"]
    return (1 + sum(counts) / len(counts) + 2 * other) / 4
