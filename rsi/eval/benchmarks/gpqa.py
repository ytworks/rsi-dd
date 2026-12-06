"""GPQA Diamond: four-option multiple choice with a deterministic per-item option order.

File format (``gpqa_diamond.csv`` of the gated dataset ``Idavidrein/gpqa``, one
question per row): the columns used here are ``Question``, ``Correct Answer``,
``Incorrect Answer 1`` .. ``Incorrect Answer 3``, ``Record ID`` and, when
present, ``High-level domain`` and ``Subdomain``. Every row also carries a
``Canary String`` column.

The dataset is gated and its authors ask that examples never be revealed in
plain text. Consequently:

- question and option text exist only in ``BenchItem.prompt`` / ``source_text``
  in memory; ids are the dataset's record ids (or a hash), never text;
- callers must not log prompts or model outputs of this benchmark
  (``runner.evaluate_bench`` does not, and ``scripts/run_public_bench.py``
  refuses to save outputs for it);
- anything containing the canary must stay out of training data: see
  ``dedup.contains_gpqa_canary``.

The options are shuffled per item by a hash of (seed, record id), so the order
is reproducible, independent of row order and different across seeds.
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
from collections.abc import Sequence

from rsi.eval.benchmarks.base import BenchItem, Score, as_texts, bench_root

NAME = "gpqa_diamond"
FILE = "gpqa_diamond.csv"
LETTERS = "ABCD"
_OPTION_COLUMNS = ("Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3")

# "Answer: C", "the answer is (C)", "Answer: $\\boxed{C}$". The letter must be upper case and stand alone.
_ANSWER = re.compile(
    r"(?i:answer)(?:\s+(?i:is)\s*:?|\s*[:=])\s*\$?\\?\(?\s*(?:\\boxed\{|\\text\{)*\s*([A-D])\b"
)
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-D])\)?\s*\}?\s*\}")
_BARE = re.compile(r"^\(?([A-D])\)?[.)]?$")


class NotFetched(FileNotFoundError):
    """The gated data file is not on disk (see ``scripts/fetch_benchmarks.py``)."""


def permutation(key: str, n: int) -> list[int]:
    """A permutation of ``range(n)`` derived from ``key`` alone (Fisher-Yates driven by SHA-256)."""
    idx = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int.from_bytes(hashlib.sha256(f"{key}:{i}".encode()).digest()[:8], "big") % (i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    return idx


def make_prompt(question: str, options: Sequence[str]) -> str:
    lines = "\n".join(f"{letter}) {text}" for letter, text in zip(LETTERS, options))
    return (
        "Answer the following multiple choice question. The last line of your response should be of the following "
        "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before "
        f"answering.\n\n{question}\n\n{lines}\n"
    )


def load(root: str | os.PathLike[str] | None = None, *, seed: int = 0) -> list[BenchItem]:
    """All questions; ``seed`` selects the option order (same seed, same order, on every machine)."""
    path = os.path.join(bench_root(root), NAME, FILE)
    if not os.path.exists(path):
        raise NotFetched(f"{path} is missing: GPQA is gated and was not fetched")
    items: list[BenchItem] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            question = (row.get("Question") or "").strip()
            options = [(row.get(col) or "").strip() for col in _OPTION_COLUMNS]
            if not question or not all(options):
                raise ValueError(f"{FILE}: a row lacks the question or one of the four answers")
            record = (row.get("Record ID") or "").strip() or hashlib.sha256(question.encode()).hexdigest()[:16]
            order = permutation(f"gpqa-shuffle:{seed}:{record}", 4)
            shuffled = [options[i] for i in order]
            items.append(BenchItem(
                item_id=f"{NAME}/{record}", benchmark=NAME, cluster=record,
                prompt=make_prompt(question, shuffled), source_text="\n".join([question, *options]),
                payload=LETTERS[order.index(0)],
                meta={"domain": (row.get("High-level domain") or "").strip(),
                      "subdomain": (row.get("Subdomain") or "").strip(), "shuffle_seed": seed},
            ))
    if len({it.item_id for it in items}) != len(items):
        raise ValueError(f"{FILE}: duplicate record ids")
    return items


def extract_choice(text: str) -> str | None:
    """The chosen letter: the last 'Answer: X', else a boxed letter, else a last line that is just a letter."""
    plain = text.replace("*", "").replace("`", "")
    found = _ANSWER.findall(plain)
    if found:
        return found[-1].upper()
    boxed = _BOXED.findall(plain)
    if boxed:
        return boxed[-1].upper()
    lines = [ln.strip() for ln in plain.splitlines() if ln.strip()]
    if lines:
        m = _BARE.match(lines[-1])
        if m:
            return m.group(1).upper()
    return None


def score(item: BenchItem, attempt_text: str | Sequence[str]) -> Score:
    got = extract_choice(as_texts(attempt_text)[0])
    if got is None:
        return Score(False, format_violation=True, flags=("no_answer",))
    return Score(got == item.payload)
