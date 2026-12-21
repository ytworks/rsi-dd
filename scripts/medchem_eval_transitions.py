"""Post hoc comparison inside the isolated assessment environment only.

python -m scripts.medchem_eval_transitions --before 14 --after 15
No host/trainer integration. Read only completed gate score cells. Neither
identifiers, raw responses nor individual scores are emitted. V3 cannot
retroactively diagnose repeated phrases, since it retains no reasoning text.
"""

import argparse
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

REPORTS = Path("/reports/continuous")
DB = Path("/evalstate/continuous/cells.sqlite")


def _index(rows, sources, draws):
    by_task = {}
    by_source = {}
    seeds = set()
    for row in rows:
        key = row["t"], row["seed"]
        group = row["group"]
        n = row["tokens"]
        thinking = row.get("reasoning_tokens")
        if (
            key in by_task
            or by_source.setdefault(group, key[0]) != key[0]
            or type(row["passed"]) is not bool
            or type(n) is not int
            or n < 0
            or (thinking is not None and (type(thinking) is not int or thinking < 0))
        ):
            raise ValueError("invalid or repeated cell")
        by_task[key] = row
        seeds.add(key[1])
    if (
        len(by_source) != sources
        or len(set(by_source.values())) != sources
        or len(seeds) != draws
        or len(by_task) != sources * draws
    ):
        raise ValueError("incomplete gate")
    return by_task


def transitions(before, after, *, sources=192, draws=3):
    old, new = (_index(xs, sources, draws) for xs in (before, after))
    if old.keys() != new.keys():
        raise ValueError("different tasks or seeds")
    kinds = defaultdict(list)
    long = Counter()
    thinking = Counter()
    for key, a in old.items():
        b = new[key]
        if any(a[k] != b[k] for k in ("group", "family", "topic")):
            raise ValueError("incompatible gate")
        label = (
            ("right" if a["passed"] else "wrong")
            + "_to_"
            + ("right" if b["passed"] else "wrong")
        )
        kinds[label].append((a, b))
        for arm, r in (("before", a), ("after", b)):
            if r["tokens"] > 4096:
                long[arm] += 1
                long[arm + "_passed"] += r["passed"]
            if r.get("reasoning_tokens") is not None:
                thinking[arm + "_reported"] += 1
                if r["reasoning_tokens"] > 0:
                    thinking[arm] += 1
                    thinking[arm + "_passed"] += r["passed"]
    pairs = {}
    for kind, rows in kinds.items():
        rt = [
            b["reasoning_tokens"] - a["reasoning_tokens"]
            for a, b in rows
            if all(r.get("reasoning_tokens") is not None for r in (a, b))
        ]
        pairs[kind] = {
            "responses": len(rows),
            "sources": len({a["group"] for a, _ in rows}),
            "token_delta": mean(b["tokens"] - a["tokens"] for a, b in rows),
            "longer": sum(b["tokens"] > a["tokens"] for a, b in rows),
            "reasoning_delta": mean(rt) if rt else None,
            "paired_reasoning": len(rt),
        }
    return {
        "descriptive_only": True,
        "sources": sources,
        "draws": draws,
        "transitions": pairs,
        "over_4096": dict(long),
        "thinking": dict(thinking),
        "repetition": None,
    }


def compare(before, after):
    if before < 0 or after <= before:
        raise ValueError("expected ordered generations")
    reports = []
    for generation in (before, after):
        path = REPORTS / f"gate-{generation:09}.json"
        if path.is_symlink() or DB.is_symlink():
            raise ValueError("unexpected assessment path")
        r = json.loads(path.read_text())
        if (
            r["role"] != "gate"
            or r["generation"] != generation
            or not re.fullmatch("[0-9a-f]{64}", r["model_id"])
            or r["stats"]["responses"] != 576
            or r["stats"]["clusters"] != 192
        ):
            raise ValueError("not a complete gate report")
        reports.append(r)
    if (
        reports[0]["suite_id"] != reports[1]["suite_id"]
        or reports[0]["model_id"] == reports[1]["model_id"]
    ):
        raise ValueError("incompatible reports")
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        panels = []
        for r in reports:
            rows = [
                json.loads(x)
                for (x,) in db.execute(
                    "SELECT row FROM cell WHERE model=?", (r["model_id"],)
                )
            ]
            if (
                not rows
                or not math.isclose(
                    mean(x["score"] for x in rows), r["stats"]["credit"]
                )
                or not math.isclose(
                    mean(x["passed"] for x in rows), r["stats"]["exact"]
                )
            ):
                raise ValueError("aggregate mismatch")
            panels.append(rows)
    return {"before": before, "after": after, **transitions(*panels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=int, required=True)
    parser.add_argument("--after", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after), allow_nan=False))
