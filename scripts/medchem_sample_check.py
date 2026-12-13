"""Offline v3 smoke test on three optional public ChEMBL JSON extracts.

No model weights or protected evaluation files are accessed. See docs/MEDCHEM.md.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

from rsi.medchem import data, tasks
from rsi.medchem.common import SKILLS, VERSION, config, dumps, sha


def sample(paths):
    records = []
    count = 0
    for path, endpoint, assays in zip(
        paths, ["LogD", "LogD", "Solubility"], ["A", "P", "AP"], strict=True
    ):
        rows = json.loads(path.read_text())["activities"]
        count += len(rows)
        for r in rows:
            if r["standard_type"] != endpoint or r.get(
                "assay_type", assays
            ) not in tuple(assays):
                raise ValueError("wrong ChEMBL extract or file order")
            if (
                not r["canonical_smiles"]
                or r["standard_relation"] != "="
                or r["potential_duplicate"]
                or r["data_validity_comment"]
            ):
                continue
            records.append(
                (
                    r["document_chembl_id"],
                    r["assay_chembl_id"],
                    endpoint,
                    r["standard_units"] or "",
                    r["canonical_smiles"],
                    r["standard_value"],
                )
            )
    return count, list(data.cases(sorted(records, key=lambda x: x[:5])))


def check(paths, processor=None):
    n, series = sample(paths)
    cfg = config()
    if not series:
        raise ValueError("no usable series")
    if processor:
        import torch
        from transformers import AutoProcessor

        from rsi.medchem.train import Example, encode

        torch.set_num_threads(1)
        proc = AutoProcessor.from_pretrained(processor, local_files_only=True)
    family, scorer = tasks.MedChemFamily(), tasks.MedChemScorer()
    topics = Counter()
    longest = Counter()
    pair_hits = 0
    for c in series:
        panel = data.second_panel(c, series)
        designs = product(SKILLS, (False, True), (1, 2), (0, 1))
        for i, (skill, extended, level, variant) in enumerate(designs):
            task = family.make(
                c | {"panel": panel},
                skill,
                cfg["seed"] + i,
                role="sealed",
                extended=extended,
                difficulty=level,
                variant=variant,
            )
            s = task.verifier_spec
            answer = dumps(s["expected"])
            if (
                not tasks.images(task)
                or not scorer.score(s, answer).passed
                or scorer.score(s, "{}").credit != 0
            ):
                raise ValueError(f"failed validation for {s['family']}")
            topics[s["topic"]] += 1
            pair_hits += int(bool(s["expected"].get("partners")))
            if processor:
                batch = encode(proc, Example(task, answer), cfg)
                key = s["family"]
                longest[key] = max(longest[key], int(batch["ids"].shape[-1]))
    return {
        "suite": VERSION,
        "source": "ChEMBL (CC BY-SA 3.0), activity API sample, filtered and transformed",
        "sha256": [sha(p) for p in paths],
        "rows": n,
        "series": len(series),
        "document_ids": len({c["group"] for c in series}),
        "graded": sum(topics.values()),
        "topics": topics,
        "nonempty_local_pairs": pair_hits,
        "max_encoded_length": longest,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        type=Path,
        nargs=3,
        help="LogD A, LogD P, Solubility A+P activity JSON files, in that order",
    )
    parser.add_argument(
        "--processor", type=Path, help="Optional local Inkling snapshot"
    )
    args = parser.parse_args()
    print(dumps(check(args.files, args.processor)))
