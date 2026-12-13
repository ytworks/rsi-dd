"""Offline v3 smoke test on three optional public ChEMBL JSON extracts.

No model weights or protected evaluation files are accessed. See docs/MEDCHEM.md.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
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


def curriculum_audit(series, cfg):
    """Stress the scheduler with a constant proposer and no successful solutions."""
    from rsi.medchem.curriculum import MedChemCurriculum, Strategy
    from rsi.medchem.syllabus import FAMILIES

    class Constant:
        def ask(self, key, queries, check):
            return [
                {
                    "answer": dumps({"target": 0, "difficulty": 1, "variant": 0})
                    if t.kind == "medchem_plan"
                    else "{}",
                    "tokens": 1,
                }
                for t, _, _ in queries
            ]

    records = data.MedChemDatasetBuilder(dict(cfg, sizes={}, min_train=16)).split(
        series
    )["train"]
    n = min(len(records), cfg["train_limit"])
    weak = {**dict.fromkeys(SKILLS, 0.5), "families": dict.fromkeys(FAMILIES, 0.5)}
    results = {}
    for schedule in ("adaptive", "uniform"):
        curr = MedChemCurriculum(cfg, records, Constant())
        st = Strategy(schedule=schedule)
        history = []
        families = defaultdict(set)
        selected = Counter()
        proposed = Counter()
        for gen in range(1, cfg["generations"] + 1):
            questions = curr.propose(
                "M0",
                gen,
                st,
                weak,
                n,
                lambda: None,
                offset=(gen - 1) * n,
                history=history,
            )
            for task in questions:
                families[task.group_id].add(task.verifier_spec["family"])
                proposed[task.verifier_spec["topic"]] += 1
            pool, col = curr.collect("M0", questions, st, lambda: None)
            batch = curr.select(pool, st, max(16, int(0.8 * n)))
            if (
                len({t.group_id for t in questions}) != n
                or {ex.task.verifier_spec["family"] for ex in batch} != set(FAMILIES)
                or col["reference_labels"] != n
            ):
                raise ValueError("invalid coverage in mock curriculum")
            # No training here. Simulate acceptance of every selected example.
            col["trained_topics"] = curr.selection["selected_topics"]
            selected.update(col["trained_topics"])
            history.append({"weak": weak, "collection": col})
        results[schedule] = {
            "sources": len(families),
            "families_per_source": dict(Counter(map(len, families.values()))),
            "planner_requests": sum(
                r["collection"]["planning"]["requests"] for r in history
            ),
            "questions": proposed.total(),
            "selected": selected.total(),
            "proposed_topics": proposed,
            "selected_topics": selected,
        }
    return results


def check(paths, processor=None, *, curriculum=False):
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
    result = {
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
    if curriculum:
        result["mock_curriculum"] = curriculum_audit(series, cfg)
    return result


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
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Also simulate both schedules on at least 16 independent training sources",
    )
    args = parser.parse_args()
    print(dumps(check(args.files, args.processor, curriculum=args.curriculum)))
