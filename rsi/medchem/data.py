"""Build independent cases from recorded physicochemical and disposition data.

One document per case. A case never crosses an assay, endpoint or unit. Resolve
cross-document conflicts before rendering prompts, so even an unshown molecule
of an evaluation case cannot occur as a training compound.
"""

from __future__ import annotations

import itertools
import math
import sqlite3
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from .common import VERSION, digest, dumps, read, sha, write

ATTRIBUTION = (
    "ChEMBL 37, https://www.ebi.ac.uk/chembl/ (CC BY-SA 3.0). Filtered and transformed."
)
# Only these retrospective endpoints. Avoid keyword matching arbitrary assay descriptions.
ENDPOINTS = (
    "Solubility",
    "LogD",
    "LogP",
    "LogS",
    "CLint",
    "Papp",
    "PPB",
    "T1/2",
    "Vdss",
    "Fu",
)
QUERY = """
SELECT COALESCE(NULLIF(lower(trim(d.doi)),''), 'doc:'||d.doc_id) AS source,
       a.assay_id, x.standard_type, coalesce(x.standard_units, ''), s.canonical_smiles,
       x.standard_value
FROM activities x JOIN assays a ON x.assay_id=a.assay_id
 JOIN docs d ON a.doc_id=d.doc_id
 JOIN compound_structures s ON s.molregno=x.molregno
WHERE a.assay_type IN ('A','P') AND x.standard_type IN ({})
 AND x.standard_relation='=' AND x.standard_value IS NOT NULL
 AND x.data_validity_comment IS NULL AND coalesce(x.potential_duplicate,0)=0
 AND s.canonical_smiles IS NOT NULL AND d.journal IS NOT NULL
ORDER BY source, a.assay_id, x.standard_type, x.standard_units, s.molregno
""".format(",".join("?" for _ in ENDPOINTS))
LOGS = ("LogD", "LogP", "LogS")


def molecule(smi):
    if "." in smi or len(smi) > 200:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None or not 6 <= m.GetNumHeavyAtoms() <= 65:
        return None
    core = MurckoScaffoldSmiles(mol=m, includeChirality=False)
    if not core:
        return None
    identity = Chem.MolToInchiKey(m).split("-")[0]
    if not identity:
        return None
    return {
        "smiles": Chem.MolToSmiles(m, isomericSmiles=True),
        "identity": identity,
        "series": core,
    }


def cases(rows):
    for key, records in itertools.groupby(rows, key=lambda row: row[:4]):
        source, assay, endpoint, unit = key
        if (
            endpoint not in ENDPOINTS
            or (not unit and endpoint not in LOGS)
            or len(unit) > 48
            or not unit.isprintable()
            or any(c in unit for c in "<>|")
        ):
            continue
        by_id, conflicts = {}, set()
        for _, _, _, _, smiles, raw in records:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value) or (endpoint not in LOGS and value <= 0):
                continue
            try:
                info = molecule(smiles)
            except (RuntimeError, ValueError):
                # RDKit can reject stereochemistry or an unsupported valence.
                continue
            if not info:
                continue
            ident = info["identity"]
            if ident in by_id and by_id[ident]["value"] != value:
                conflicts.add(ident)
            by_id[ident] = dict(info, value=value)
        compounds = [v for k, v in by_id.items() if k not in conflicts]
        if len(compounds) >= 4 and len({v["value"] for v in compounds}) >= 3:
            yield {
                "group": digest(source),
                "assay": assay,
                "endpoint": endpoint,
                "unit": unit or "log10",
                "compounds": compounds,
            }


def keys(case):
    return {("doc", case["group"])} | {
        (field, x[field]) for field in ("identity", "series") for x in case["compounds"]
    }


class MedChemDatasetBuilder:
    def __init__(self, cfg):
        self.cfg = cfg

    def split(self, source):
        # Greedy independent set. Remove bridge compounds rather than joining all
        # records for very common scaffolds into one enormous component.
        ordered = sorted(
            source,
            key=lambda c: digest(
                [self.cfg["seed"], c["group"], c["assay"], c["endpoint"], c["unit"]]
            ),
        )
        seen = set()
        result = {role: [] for role in [*self.cfg["sizes"], "train"]}
        for c in ordered:
            if ("doc", c["group"]) in seen:
                continue
            rest = [
                v
                for v in c["compounds"]
                if ("series", v["series"]) not in seen
                and ("identity", v["identity"]) not in seen
            ]
            if len(rest) < 4 or len({v["value"] for v in rest}) < 3:
                continue
            # Ensure distinct evidence values also in a small subsample.
            unique = {v["value"]: v for v in rest}
            chosen = list(unique.values())[:8]
            chosen += [v for v in rest if v not in chosen][: 8 - len(chosen)]
            kept = dict(c, compounds=chosen)
            role = next(
                (r for r, n in sorted(self.cfg["sizes"].items()) if len(result[r]) < n),
                "train",
            )
            result[role].append(kept)
            seen.update(keys(kept))
        if len(result["train"]) < self.cfg["min_train"]:
            raise ValueError(
                f"insufficient disjoint cases: { {r: len(x) for r, x in result.items()} }"
            )
        return result

    def build(self, sqlite_path, out):
        out = Path(out)
        with sqlite3.connect(
            Path(sqlite_path).resolve().as_uri() + "?mode=ro", uri=True
        ) as con:
            splits = self.split(cases(con.execute(QUERY, ENDPOINTS)))
        manifest = {
            "benchmark": VERSION,
            "attribution": ATTRIBUTION,
            "files": {},
            "counts": {},
            "source": sha(sqlite_path),
            "config": digest(self.cfg),
        }
        for role, records in splits.items():
            directory = out / (
                "public" if role in {"train", "train_dev", "meta_dev"} else "private"
            )
            directory.mkdir(parents=True, exist_ok=True)
            p = directory / (role + ".jsonl")
            with p.with_suffix(".tmp").open("w") as f:
                for c in records:
                    f.write(dumps(c) + "\n")
            p.with_suffix(".tmp").replace(p)
            manifest["counts"][role] = len(records)
            manifest["files"][role] = sha(p)
        manifest["train_endpoints"] = dict(
            Counter(c["endpoint"] for c in splits["train"])
        )
        for d in ("public", "private"):
            write(out / d / "manifest.json", manifest)
        return manifest


def load(directory, role, cfg):
    import json

    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    p = directory / (role + ".jsonl")
    if (
        manifest["benchmark"] != VERSION
        or manifest["config"] != digest(cfg)
        or sha(p) != manifest["files"][role]
    ):
        raise ValueError("dataset/config hash mismatch")
    return [json.loads(line) for line in p.read_text().splitlines()]
