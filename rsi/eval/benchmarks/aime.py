"""AIME 2024 and 2025: integer answers (0-999), exact match.

File formats (JSON lines):

- 2024, ``aime24_figures.jsonl`` (``simplescaling/aime24_figures``): ``id``,
  ``problem`` (figures as Asymptote source), ``solution``, ``answer``, ``url``
  (``.../2024_AIME_I_Problems/Problem_7``, which gives paper and number);
- 2025, ``aime2025-I.jsonl`` and ``aime2025-II.jsonl`` (``opencompass/AIME2025``):
  ``question``, ``answer``; the line number is the problem number.

Any other year can be added by dropping files of either shape into
``<root>/aime_<year>/`` and calling ``load(root, year)``.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence

from rsi.eval.benchmarks.base import BenchItem, Score, as_texts, bench_root
from rsi.eval.benchmarks.extract import extract_final_int

_URL = re.compile(r"(\d{4})_AIME_(I{1,2})_Problems/Problem_(\d+)")
_PAPER_FILE = re.compile(r"aime(\d{4})-(I{1,2})\.jsonl$", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")

INSTRUCTION = (
    "\n\nSolve the problem. The answer is an integer between 0 and 999. Finish your response with the final answer "
    "on its own line in the form \\boxed{N}."
)


def name_for(year: int) -> str:
    return f"aime_{year}"


def _answer(raw: object) -> int:
    """``"073"``, ``73`` and ``"336^\\circ"`` are all integers; anything else is a broken data file."""
    nums = _DIGITS.findall(str(raw))
    if len(nums) != 1:
        raise ValueError(f"AIME answer is not a single integer: {raw!r}")
    return int(nums[0])


def _rows(directory: str, year: int) -> list[tuple[str, int, str, int]]:
    """(paper, number, problem text, answer) for every problem found in the directory."""
    out: list[tuple[str, int, str, int]] = []
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".jsonl"):
            continue
        paper_match = _PAPER_FILE.search(fname)
        with open(os.path.join(directory, fname), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for k, row in enumerate(rows, start=1):
            text = row.get("problem") or row.get("question")
            if not text or "answer" not in row:
                raise ValueError(f"{fname}: row {k} has no problem text or answer")
            url_match = _URL.search(str(row.get("url", "")))
            if url_match:
                if int(url_match.group(1)) != year:
                    raise ValueError(f"{fname}: row {k} is from {url_match.group(1)}, expected {year}")
                paper, number = url_match.group(2), int(url_match.group(3))
            elif paper_match:
                paper, number = paper_match.group(2).upper(), k
            else:
                raise ValueError(f"{fname}: cannot tell the paper and problem number of row {k}")
            out.append((paper, number, str(text), _answer(row["answer"])))
    return sorted(out, key=lambda r: (r[0], r[1]))


def load(root: str | os.PathLike[str] | None = None, year: int = 2024) -> list[BenchItem]:
    name = name_for(year)
    rows = _rows(os.path.join(bench_root(root), name), year)
    items = [
        BenchItem(
            item_id=f"{name}/{paper}-{number}", benchmark=name, cluster=f"{year}-{paper}-{number}",
            prompt=text.strip() + INSTRUCTION, source_text=text, payload=answer,
            meta={"year": year, "paper": paper, "number": number},
        )
        for paper, number, text, answer in rows
    ]
    if len({it.item_id for it in items}) != len(items):
        raise ValueError(f"{name}: duplicate problems")
    return items


def load_2024(root: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    return load(root, 2024)


def load_2025(root: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    return load(root, 2025)


def score(item: BenchItem, attempt_text: str | Sequence[str]) -> Score:
    got = extract_final_int(as_texts(attempt_text)[0])
    if got is None:
        return Score(False, format_violation=True, flags=("no_answer",))
    return Score(got == item.payload)
