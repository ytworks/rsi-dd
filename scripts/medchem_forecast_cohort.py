"""Reserve a future evaluation cohort, without changing any existing split.

Run only in a separate offline preparation environment:
python -m scripts.medchem_forecast_cohort --assets DATA --candidates UNUSED.jsonl

Candidates are one ChEMBL 37 assay case per line, in rsi.medchem.data.cases
format. Source groups must use exactly the same DOI/doc_id hashing convention.
Only the private directory gets the frozen cases and their task definitions.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from rsi.medchem.common import config, digest, dumps, read, sha, write
from rsi.medchem.data import ATTRIBUTION, PUBLIC, cases, keys, load
from rsi.medchem.forecast import SUITE, TOPICS
from rsi.medchem.tasks import MedChemFamily, component, unique
from rsi.store.schemas import derive_seed


def normalized(case, *, minimum=4):
    # Recompute molecular identities and scaffolds from structures, not cached
    # candidate fields. Ignore extra fields, including untrusted task definitions.
    group = case["group"]
    if (
        not isinstance(group, str)
        or len(group) != 64
        or any(c not in "0123456789abcdef" for c in group)
    ):
        raise ValueError("expected ChEMBL source digest")
    rows = [
        (group, case["assay"], case["endpoint"], case["unit"], x["smiles"], x["value"])
        for x in case["compounds"]
    ]
    with rdBase.BlockLogs():
        records = list(cases(rows, minimum=minimum))
    if len(records) != 1 or len(records[0]["compounds"]) != len(rows):
        raise ValueError("invalid candidate assay")
    return {**records[0], "group": group}


def reserve(candidates, occupied, seed, per_topic=32):
    if type(per_topic) is not int or per_topic < 1:
        raise ValueError("invalid sample size")
    seen = set(occupied)
    accepted = []
    for case in sorted(
        candidates,
        key=lambda c: digest([seed, c["group"], c["assay"], c["endpoint"], c["unit"]]),
    ):
        markers = keys(case)
        if markers & seen:
            continue
        seen.update(markers)
        accepted.append(case)
        if len(accepted) == len(TOPICS) * per_topic:
            break
    # Assign topics independently of outcomes and of the conflict resolution order.
    accepted.sort(key=lambda c: digest([seed, "assign", c["group"]]))
    for i, case in enumerate(accepted):
        topic = tuple(TOPICS)[i % len(TOPICS)]
        skill, variant = TOPICS[topic]
        case_seed = derive_seed(SUITE, seed, case["group"])
        task = MedChemFamily().make(
            case, skill, case_seed, role=SUITE, difficulty=1, variant=variant
        )
        if task.verifier_spec["topic"] != topic:
            raise ValueError("unexpected task variant")
        yield case, task


def baselines(task, unit):
    """Use only the visible observations from this assay to predict one value."""
    spec = task.verifier_spec
    (target,) = spec["labels"]
    shown = {k: v for k, v in spec["values"].items() if k != target}
    morgan = GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = {
        k: morgan.GetFingerprint(Chem.MolFromSmiles(smi))
        for k, smi in zip(spec["values"], spec["draw"], strict=True)
    }
    nearest = max(
        shown,
        key=lambda k: DataStructs.TanimotoSimilarity(
            fingerprints[k], fingerprints[target]
        ),
    )

    def score(value):
        answer = (
            {"above": value >= spec["threshold"]}
            if spec["topic"] == "classification"
            else {"value": value, "unit": unit}
        )
        return component("prediction", answer, spec)

    return {"median": score(median(shown.values())), "nearest": score(shown[nearest])}


def occupied_keys(assets):
    cfg = config()
    return {
        marker
        for role in ("train", *cfg["sizes"])
        for case in load(
            assets / ("public" if role in PUBLIC else "private"), role, cfg
        )
        for marker in keys(case)
    }


def build(assets, candidates, *, seed=4261, per_topic=32, minimum=4):
    assets = Path(assets).resolve()
    protected = assets / "private"
    target = protected / SUITE
    if protected.is_symlink() or target.is_symlink() or target.exists():
        raise ValueError("need an unused, protected destination")
    public = assets / "public"
    manifest = read(public / "manifest.json")
    if read(protected / "manifest.json") != manifest:
        raise ValueError("split manifest mismatch")
    occupied = occupied_keys(assets)
    with Path(candidates).open() as f:
        rows = [
            normalized(json.loads(line, object_pairs_hook=unique), minimum=minimum)
            for line in f
            if line.strip()
        ]
    counts = Counter(dict.fromkeys(TOPICS, 0))
    estimates = defaultdict(list)
    with tempfile.TemporaryDirectory(dir=protected) as tmp:
        source = Path(tmp) / "cases.jsonl"
        with source.open("x") as stream:
            for case, task in reserve(rows, occupied, seed, per_topic):
                topic = task.verifier_spec["topic"]
                counts[topic] += 1
                if task.verifier_spec["family"] == "prediction":
                    for method, score in baselines(task, case["unit"]).items():
                        estimates[topic, method].append(score)
                stream.write(
                    dumps(
                        {
                            "case": case,
                            "task_id": task.task_id,
                            "topic": topic,
                            "seed": task.seed,
                        }
                    )
                    + "\n"
                )
        os.chmod(source, 0o600)
        report = {
            "suite": SUITE,
            "seed": seed,
            "per_topic": per_topic,
            "minimum_panel": minimum,
            "counts": dict(counts),
            "complete": all(n == per_topic for n in counts.values()),
        }
        write(
            Path(tmp) / "manifest.json",
            {
                **report,
                "attribution": ATTRIBUTION,
                "parent": digest(manifest),
                "cases_sha256": sha(source),
                "candidates_sha256": sha(candidates),
                "baseline_credit": {
                    f"{topic}/{name}": mean(values)
                    for (topic, name), values in estimates.items()
                },
            },
        )
        os.rename(tmp, target)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=4261)
    args = parser.parse_args()
    print(dumps(build(args.assets, args.candidates, seed=args.seed)))
