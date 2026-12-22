"""Offline measurement QA. Only the frozen public/train split is eligible.

python -m scripts.medchem_train_qa --public /path/to/public [--chembl-sqlite ...]
No conversion, relabeling, or model selection. Raw unit checks are optional
because the compiled training file has already defaulted missing log units.
"""

import argparse
import math
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
from pathlib import Path

from rsi.medchem.common import config, dumps, read, sha
from rsi.medchem.data import ENDPOINTS, LOGS, keys, load
from rsi.medchem.dev_diagnostics import provenance
from rsi.medchem.syllabus import FAMILY


def audit(records, raw=None):
    seen = set()
    counts = Counter()
    aliases = defaultdict(set)
    checks = Counter()
    for item in records:
        if (
            item.get("split", "train") != "train"
            or item.get("role", "train") != "train"
            or "max_public_similarity" in item
            or seen & keys(item)
        ):
            raise ValueError("expected disjoint train records")
        seen.update(keys(item))
        panels = [("primary", item, [v["value"] for v in item["compounds"]])]
        if item.get("panel"):
            panel = item["panel"]
            if (
                panel["assay"] == item["assay"]
                or panel["endpoint"] == item["endpoint"]
                or set(panel["values"]) != {x["smiles"] for x in item["compounds"]}
            ):
                raise ValueError("incompatible paired panel")
            panels.append(("secondary", panel, list(panel["values"].values())))
        for which, p, values in panels:
            endpoint, unit = p["endpoint"], p["unit"]
            if (
                endpoint not in ENDPOINTS
                or not unit
                or any(
                    type(x) not in (int, float)
                    or not math.isfinite(x)
                    or (endpoint not in LOGS and x <= 0)
                    for x in values
                )
            ):
                raise ValueError("invalid measurement panel")
            counts[which, endpoint, unit] += 1
            # Case-sensitive. Treat micro sign and Greek mu as typographic
            # variants. Do not infer a conversion, dimension or equivalence.
            normalized = "".join(unicodedata.normalize("NFKC", unit).split())
            aliases[endpoint, normalized].add(unit)
            if raw is not None:
                units = {
                    value or ""
                    for (value,) in raw.execute(
                        "SELECT DISTINCT standard_units FROM activities WHERE assay_id=? AND standard_type=? "
                        "AND standard_relation='=' AND standard_value IS NOT NULL AND coalesce(potential_duplicate,0)=0",
                        (p["assay"], endpoint),
                    )
                }
                matched = unit in units
                fallback = endpoint in LOGS and unit == "log10" and "" in units
                checks["panels"] += 1
                checks["multiple_unit_spellings"] += int(len(units) > 1)
                checks["consistent"] += int(matched or fallback)
                checks["unmatched"] += int(not (matched or fallback))
                checks["possible_default"] += int(fallback)
    return {
        "split": "train",
        "sources": len(records),
        "panels": [
            {"panel": w, "endpoint": e, "unit": u, "sources": n}
            for (w, e, u), n in sorted(counts.items())
        ],
        "unit_variants": [
            {"endpoint": e, "units": sorted(v)}
            for (e, _), v in sorted(aliases.items())
            if len(v) > 1
        ],
        "raw_assay_unit_check": dict(checks) if raw is not None else None,
        "topic_provenance": {
            topic: provenance(family, topic) for topic, family in FAMILY.items()
        },
        "conditions_and_uncertainty": "not inferred",
    }


def report(public, raw_path=None):
    if public.name != "public" or any(
        p.is_symlink()
        for p in (public, public / "manifest.json", public / "train.jsonl")
    ):
        raise ValueError("expected public training directory")
    records = load(public, "train", config())
    manifest = read(public / "manifest.json")
    if len(records) != manifest["counts"]["train"]:
        raise ValueError("incomplete train split")
    if raw_path is not None and (
        raw_path.is_symlink() or sha(raw_path) != manifest["source"]
    ):
        raise ValueError("source database hash mismatch")
    with (
        closing(sqlite3.connect(raw_path.resolve().as_uri() + "?mode=ro", uri=True))
        if raw_path
        else nullcontext() as raw
    ):
        return audit(records, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--chembl-sqlite", type=Path)
    args = parser.parse_args()
    print(dumps(report(args.public, args.chembl_sqlite)))
