"""ARC-AGI-2 public evaluation set: exact match of the output grid, two attempts per test input.

File format (``evaluation/<task id>.json``, one task per file)::

    {"train": [{"input": grid, "output": grid}, ...], "test": [{"input": grid, "output": grid}, ...]}

where a grid is a rectangular list of rows of integers 0-9 (1x1 to 30x30).

One item per (task, test input); the cluster is the task, so the test inputs
of a task stay together in the bootstrap and in the gate/sealed split. As the
benchmark defines, a test input is solved when either of two attempts equals
the expected grid exactly (dimensions included); ``n_attempts`` is 2 and the
runner issues two independent completions. ``official_score`` reproduces the
leaderboard metric: per task, the fraction of its test inputs solved, averaged
over tasks.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from rsi.eval.benchmarks.base import BenchItem, Score, as_texts, bench_root

NAME = "arc_agi_2"
SUBDIR = "evaluation"
MAX_ATTEMPTS = 2
Grid = list[list[int]]

_JSON_GRID = re.compile(r"\[\s*\[[\d\s,\[\]]*?\]\s*\]")
_ROW_LINE = re.compile(r"^[\s\d,|]+$")


def is_grid(g: Any) -> bool:
    """A non-empty rectangular list of rows of integers 0-9."""
    return (
        isinstance(g, list) and bool(g)
        and all(isinstance(r, list) and r and all(type(c) is int and 0 <= c <= 9 for c in r) for r in g)
        and len({len(r) for r in g}) == 1
    )


def format_grid(grid: Grid) -> str:
    """JSON with one row per line."""
    return "[" + ",\n ".join(json.dumps(row) for row in grid) + "]"


def make_prompt(train: Sequence[Mapping[str, Grid]], test_input: Grid) -> str:
    parts = [
        "You are solving a puzzle from the ARC-AGI benchmark. Each grid is a rectangular matrix of integers 0-9 "
        "(colours). Find the transformation that maps every training input to its output, then apply it to the "
        "test input.",
        "",
        "--Training Examples--",
    ]
    for k, pair in enumerate(train):
        parts += [f"--Example {k}--", "", "INPUT:", format_grid(pair["input"]), "", "OUTPUT:",
                  format_grid(pair["output"]), ""]
    parts += [
        "--End of Training Examples--", "", "--Test Input--", format_grid(test_input), "--End of Test Input--", "",
        "Reply with the output grid for the test input as a JSON array of arrays of integers. The grid must be the "
        "last thing in your response.",
    ]
    return "\n".join(parts) + "\n"


def _source_text(train: Sequence[Mapping[str, Grid]], test_input: Grid) -> str:
    grids = [g for pair in train for g in (pair["input"], pair["output"])] + [test_input]
    return "\n\n".join("\n".join(" ".join(map(str, row)) for row in g) for g in grids)


def load(root: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    directory = os.path.join(bench_root(root), NAME, SUBDIR)
    items: list[BenchItem] = []
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".json"):
            continue
        task_id = fname[:-5]
        with open(os.path.join(directory, fname)) as f:
            task = json.load(f)
        train, tests = task["train"], task["test"]
        for pair in list(train) + list(tests):
            if not is_grid(pair["input"]) or not is_grid(pair["output"]):
                raise ValueError(f"{fname}: malformed grid")
        for k, pair in enumerate(tests):
            items.append(BenchItem(
                item_id=f"{NAME}/{task_id}/{k}", benchmark=NAME, cluster=task_id,
                prompt=make_prompt(train, pair["input"]), source_text=_source_text(train, pair["input"]),
                payload=pair["output"], n_attempts=MAX_ATTEMPTS,
                meta={"task": task_id, "test_index": k, "n_test": len(tests), "n_train": len(train)},
            ))
    return items


def _rows_from_text(block: Sequence[str]) -> Grid:
    rows = []
    for line in block:
        cells = re.findall(r"\d+", line)
        if len(cells) == 1 and len(cells[0]) > 1:  # "00330": one digit per cell
            cells = list(cells[0])
        rows.append([int(c) for c in cells])
    return rows


def parse_grid(text: str) -> Grid | None:
    """The last grid in a model output, or None.

    Accepts a JSON array of arrays (preferred) or, failing that, a trailing
    block of lines made only of digits and separators. The result may be
    ragged or out of range; such a grid simply never equals the answer.
    """
    for m in reversed(list(_JSON_GRID.finditer(text))):
        try:
            g = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(g, list) and g and all(isinstance(r, list) and all(type(c) is int for c in r) for r in g):
            return g
    lines = [ln for ln in text.strip().splitlines()]
    while lines and lines[-1].strip().strip("`") == "":
        lines.pop()
    block: list[str] = []
    for ln in reversed(lines):
        if _ROW_LINE.match(ln) and re.search(r"\d", ln):
            block.append(ln)
        else:
            break
    if block:
        return _rows_from_text(block[::-1])
    return None


def score(item: BenchItem, attempt_text: str | Sequence[str]) -> Score:
    """Solved iff one of the first two attempts is exactly the expected grid."""
    texts = as_texts(attempt_text)[:MAX_ATTEMPTS]
    grids = [parse_grid(t) for t in texts]
    if all(g is None for g in grids):
        return Score(False, format_violation=True, flags=("no_grid",), detail={"attempts": len(texts)})
    expected: Grid = item.payload
    hits = [g == expected for g in grids]
    shape = (len(expected), len(expected[0]))
    wrong_shape = sum(1 for g in grids if g is not None and not (is_grid(g) and (len(g), len(g[0])) == shape))
    flags = ("wrong_shape",) if not any(hits) and wrong_shape else ()
    return Score(any(hits), flags=flags, detail={
        "attempts": len(texts), "parsed": sum(g is not None for g in grids), "wrong_shape": wrong_shape,
        "solved_by_attempt": hits.index(True) + 1 if any(hits) else None,
    })


def official_score(solved: Mapping[str, bool], items: Sequence[BenchItem]) -> float:
    """Leaderboard metric: mean over tasks of (test inputs solved / test inputs of the task).

    ``solved`` maps item ids to the verdict; items without a verdict count as unsolved.
    """
    per_task: dict[str, list[bool]] = defaultdict(list)
    for it in items:
        per_task[it.cluster].append(bool(solved.get(it.item_id, False)))
    if not per_task:
        raise ValueError("no items")
    return sum(sum(v) / len(v) for v in per_task.values()) / len(per_task)
