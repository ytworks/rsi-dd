"""Independent visual exercises on training drawings, without a SMILES prefix."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from .common import digest, dumps
from .tasks import _TRAIN_STYLES, images


@dataclass(frozen=True)
class GraphExercise:
    prompt: str
    graph: dict


def _positions(mol, style):
    # Match tasks.draw exactly, including RDKit's fitting, rotation, and y axis.
    # Atom IDs on the target are sorted by image coordinates, never SMILES order.
    drawer = rdMolDraw2D.MolDraw2DCairo(400, 320)
    opts = drawer.drawOptions()
    opts.includeMetadata = False
    if style in _TRAIN_STYLES:
        opts.rotate, opts.bondLineWidth, mono = _TRAIN_STYLES[style]
        opts.padding = 0.10
    else:
        opts.rotate, mono = (0, 30, 90, -30)[style], style % 2
    if mono:
        opts.useBWAtomPalette()
    drawer.DrawMolecule(mol)
    return [
        tuple(round(v) for v in drawer.GetDrawCoords(i))
        for i in range(mol.GetNumAtoms())
    ]


def _assembled(drawings, style):
    if len(drawings) not in (1, 2):
        raise ValueError("expected one drawing or a pair of fragments")
    parts, coords = [], {}
    for panel, text in enumerate(drawings, 1):
        mol = Chem.MolFromSmiles(text)
        if (
            mol is None
            or sum(not a.GetAtomicNum() for a in mol.GetAtoms()) != len(drawings) - 1
        ):
            raise ValueError("invalid training drawing")
        for atom, (x, y) in zip(mol.GetAtoms(), _positions(mol, style), strict=True):
            if atom.GetAtomicNum():
                atom.SetIntProp("_site", len(coords))
                coords[len(coords)] = (panel, x, y)
        parts.append(mol)
    if len(set(coords.values())) != len(coords):
        raise ValueError("ambiguous pixel location")
    if len(parts) == 2:
        params = Chem.MolzipParams()
        params.label = Chem.MolzipLabel.Isotope
        mol = Chem.molzip(Chem.CombineMols(*parts), params)
        Chem.SanitizeMol(mol)
    else:
        mol = parts[0]
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    if mol.GetNumAtoms() != len(coords) or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("unresolved attachment marks")
    by_index = {a.GetIdx(): coords[a.GetIntProp("_site")] for a in mol.GetAtoms()}
    indices = sorted(by_index, key=by_index.get)
    sites = [by_index[i] for i in indices]
    return mol, [mol.GetAtomWithIdx(i) for i in indices], sites


def build_graph_tasks(drawings, style):
    """Build each answer from the rendered source, including the rejoined edges."""
    mol, atoms, sites = _assembled(drawings, style)
    ids = {a.GetIdx(): i for i, a in enumerate(atoms, 1)}
    edges, stereo, joins, rings = [], [], [], []
    for bond in mol.GetBonds():
        i, j = sorted((ids[bond.GetBeginAtomIdx()], ids[bond.GetEndAtomIdx()]))
        edges.append([i, j, str(bond.GetBondType())])
        if bond.IsInRing():
            rings.append([i, j])
        if sites[i - 1][0] != sites[j - 1][0]:
            joins.append([i, j])
        if bond.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
            stereo.append([i, j, str(bond.GetStereo())[-1]])
    # A local question grounded at high-degree sites and actual join locations.
    focus = {i for pair in joins for i in pair}
    focus.update(i for i, a in enumerate(atoms, 1) if a.GetDegree() >= 3)
    neighbors = [
        [i, sorted(ids[n.GetIdx()] for n in atoms[i - 1].GetNeighbors())]
        for i in sorted(focus)
    ]
    prefix = (
        (
            "Rejoin the two star marks with a single bond between their neighbours. Omit the stars. "
            if len(drawings) == 2
            else ""
        )
        + 'Use the drawn atoms including implicit carbons. Return only JSON with key "graph" containing '
    )
    # A data-independent indexing rule, never a list of coordinates, sites
    # or a drawing-specific count. The model must localize the sites itself.
    numbering = (
        " Number sites from 1 in order of panel, x, then y. "
        "Use nearest pixel centers in 400 by 320 pixels, origin top left, "
        "panels numbered from 1."
    )
    atom_types = [
        [
            i,
            a.GetFormalCharge(),
            a.GetIsotope(),
            a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else "",
        ]
        for i, a in enumerate(atoms, 1)
        if a.GetFormalCharge() or a.GetIsotope() or a.HasProp("_CIPCode")
    ]
    atom_positions = [[*p, a.GetSymbol()] for p, a in zip(sites, atoms, strict=True)]
    bonds = (
        '"edges", all bonds as sorted [lower site,higher site,type] with type SINGLE, DOUBLE, TRIPLE or AROMATIC, '
        'and "ring_bonds", the sorted site pairs belonging to any ring.'
    )
    types = (
        '"annotations", sorted [site,formal charge,isotope mass or 0,CIP label or empty string] '
        'only for charged, isotopic or stereo-assigned sites, and "stereo", sorted [lower site,higher site,E or Z] '
        "for specified double bonds."
    )
    connectivity = {"edges": sorted(edges), "ring_bonds": sorted(rings)}
    return (
        GraphExercise(
            prefix
            + '"elements" (counts by symbol), "bonds" (total bond count), "charge" (net formal charge).',
            {
                "elements": dict(Counter(a.GetSymbol() for a in atoms)),
                "bonds": len(edges),
                "charge": Chem.GetFormalCharge(mol),
            },
        ),
        GraphExercise(
            prefix
            + '"atoms", an array of [panel,x,y,element] sorted by panel then x then y. Panel numbers start at 1. Use nearest pixel centers in 400 by 320 pixels, origin top left.',
            {"atoms": atom_positions},
        ),
        GraphExercise(prefix + bonds + numbering, connectivity),
        GraphExercise(
            prefix
            + '"neighbors", sorted [site,sorted array of bonded sites] for all sites '
            "with at least three neighbors or any inter-panel bond, "
            'and "joins", the sorted pairs of sites connected between panels (empty if none).'
            + numbering,
            {"neighbors": neighbors, "joins": sorted(joins)},
        ),
        GraphExercise(
            prefix + types.replace('"annotations"', '"atoms"') + numbering,
            {"atoms": atom_types, "stereo": sorted(stereo)},
        ),
        # S5 rehearses the whole graph. Ordinary unprojected tasks supervise
        # SMILES separately, so no gold graph can become a SMILES prefix.
        GraphExercise(
            prefix
            + '"atoms", an array of [panel,x,y,element] in site order. Include '
            + bonds
            + " Include "
            + types
            + numbering,
            {
                "atoms": atom_positions,
                **connectivity,
                "annotations": atom_types,
                "stereo": sorted(stereo),
            },
        ),
    )


def exercise(task, stage):
    spec = task.verifier_spec
    if (
        spec["family"] != "structure"
        or spec.get("max_public_similarity") is not None
        or spec["skills"] != ["structure"]
        or spec["topic"]
        != ("reassembly" if len(spec["draw"]) == 2 else "transcription")
        or type(stage) is not int
        or not 0 <= stage < 6
        or not images(task)
    ):
        raise ValueError("invalid structure curriculum source")
    return build_graph_tasks(spec["draw"], spec["style"])[stage]


def project(task, stage, version):
    item = exercise(task, stage)
    spec = dict(
        task.verifier_spec,
        expected={"graph": item.graph},
        stage=stage,
        stage_aux=version,
    )
    return task.model_copy(
        update={
            "prompt": item.prompt,
            "task_id": digest([version, task.task_id, stage, item.prompt]),
            "verifier_spec": spec,
        }
    )


def verify_graph(task, answer):
    spec = task.verifier_spec
    item = exercise(task, spec["stage"])
    return task.prompt == item.prompt and dumps({"graph": item.graph}) == dumps(
        spec["expected"]
    ) == dumps(answer)
