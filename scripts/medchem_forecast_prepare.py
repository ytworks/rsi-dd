"""Freeze a supplemental three-row forecast cohort from the existing ChEMBL 37 DB.

Run offline with `python -m scripts.medchem_forecast_prepare --assets /assets`.
The input database must match the source hash used for the original splits.
"""

from __future__ import annotations

import argparse
import itertools
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from rdkit import rdBase

from rsi.medchem.common import digest, dumps, read, sha
from rsi.medchem.data import ENDPOINTS, QUERY, cases
from rsi.medchem.forecast import SUITE, frozen_tasks
from scripts.medchem_forecast_cohort import build, occupied_keys


def panels(rows, occupied):
    """Use only unused publications. Never select compounds by score."""
    for source, group in itertools.groupby(rows, key=lambda row: row[0]):
        if ("doc", digest(source)) in occupied:
            continue
        for case in cases(group, minimum=3):
            # Preserve the original filtering of conflicting measurements.
            # Remove compounds already used in any split before sampling.
            compounds = [
                x
                for x in case["compounds"]
                if ("series", x["series"]) not in occupied
                and ("identity", x["identity"]) not in occupied
            ]
            if len(compounds) == 3 and len({x["value"] for x in compounds}) == 3:
                yield dict(case, compounds=compounds)


def prepare(assets, *, per_topic=32):
    assets = Path(assets).resolve()
    protected = assets / "private"
    if protected.is_symlink():
        raise ValueError("invalid private directory")
    if (protected / SUITE).exists():
        report, _ = frozen_tasks(protected)
        return {k: report[k] for k in ("suite", "counts", "complete")}
    database = assets / "chembl_37.db"
    if sha(database) != read(protected / "manifest.json")["source"]:
        raise ValueError("unexpected source database")
    occupied = occupied_keys(assets)
    with tempfile.TemporaryDirectory(dir=protected) as tmp:
        path = Path(tmp) / "candidates.jsonl"
        with (
            rdBase.BlockLogs(),
            closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db,
            path.open("x") as out,
        ):
            for case in panels(db.execute(QUERY, ENDPOINTS), occupied):
                out.write(dumps(case) + "\n")
        return build(assets, path, minimum=3, per_topic=per_topic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    args = parser.parse_args()
    print(dumps(prepare(args.assets)))
