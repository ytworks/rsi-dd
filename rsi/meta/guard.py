"""Access guard for the meta_dev split (docs/PLAN.md §4.9, "評価への漏洩対策").

Per-item results of a strategy trial enter the guard and never leave it. What comes out is

* `run_trial` -> `AggregateScore`: accuracy macro-averaged over domains, rounded to 0.5 pp;
* `compare`   -> `AggregateComparison`: the paired difference of two trials and its
  one-sided bootstrap lower bound (`rsi.eval.stats.paired_bounds`), both rounded to 0.5 pp.

Each answer is one query. Queries are counted per generation in an append-only ledger file,
so the count survives restarts, and the query after the cap raises `QueryLimitExceeded`.
The cap is written to the ledger too: reopening with a larger one does not raise it.

Asking the same question again (the same trial id; the same pair and test settings) returns
the stored answer without a new query, even when the trial was run again and gave different
results. A restart can therefore neither reset the count nor draw a fresh noisy answer, and
an interrupted META stage can be rerun without using the cap up.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rsi.eval.harness import ItemResult, pair
from rsi.eval.stats import paired_bounds

STEP_PP = 0.5
DEFAULT_MAX_QUERIES = 16


class QueryLimitExceeded(Exception):
    def __init__(self, gen: int, cap: int, detail: str = ""):
        super().__init__(f"meta_dev query cap of generation {gen} reached ({cap} queries)"
                         + (f": {detail}" if detail else ""))
        self.gen, self.cap = gen, cap


def round_pp(fraction: float) -> float:
    """A proportion (0.1234) in percentage points on the 0.5 pp grid (12.5)."""
    return math.floor(fraction * 100 / STEP_PP + 0.5) * STEP_PP


@dataclass(frozen=True)
class AggregateScore:
    n_items: int
    score_pp: float


@dataclass(frozen=True)
class AggregateComparison:
    n_items: int
    estimate_pp: float  # candidate - baseline
    lower_pp: float  # one-sided lower bound at level `alpha`
    alpha: float


@dataclass
class _Ledger:
    cap: int | None
    answers: dict[str, dict[str, Any]]
    n_queries: int


def _macro_accuracy(results: Sequence[ItemResult]) -> tuple[float, int]:
    per_item: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    seen: set[tuple[str, int]] = set()
    for r in results:
        if not isinstance(r, ItemResult):
            raise ValueError(f"trial results must be ItemResult, got {type(r).__name__}")
        if (r.task_id, r.seed) in seen:
            raise ValueError("duplicate (task, seed) in trial results")
        seen.add((r.task_id, r.seed))
        per_item[r.domain][r.task_id].append(float(r.correct))
    if not per_item:
        raise ValueError("a trial returned no results")
    domains = [sum(sum(v) / len(v) for v in items.values()) / len(items) for items in per_item.values()]
    return sum(domains) / len(domains), sum(len(items) for items in per_item.values())


class MetaDevGuard:
    def __init__(self, directory: str | os.PathLike[str], gen: int, *, max_queries: int = DEFAULT_MAX_QUERIES,
                 read_only: bool = False):
        """`read_only`: stored answers are served, the ledger is never written and every new
        question raises `QueryLimitExceeded` (for replays)."""
        if max_queries < 1:
            raise ValueError("max_queries must be >= 1")
        self.gen, self.read_only = gen, read_only
        self.path = Path(directory) / f"gen_{gen:04d}.jsonl"
        self._max_queries = max_queries
        self._results: dict[str, tuple[ItemResult, ...]] = {}  # never returned, logged or stored
        if not read_only:
            with self._open() as f:
                cap = self._read(f).cap
                if cap is None or max_queries < cap:  # the stored cap only ever goes down
                    self._append(f, {"kind": "cap", "cap": max_queries})

    def __repr__(self) -> str:
        return f"MetaDevGuard(gen={self.gen}, queries={self.n_queries}/{self.cap})"

    # ---------------------------------------------------------------- queries

    def run_trial(self, trial_id: str, run: Callable[[], Sequence[ItemResult]]) -> AggregateScore:
        """Run one trial and return its aggregate score (one query per trial id).

        The cap is checked before `run` is called. The results stay inside the guard for
        `compare`. A trial id answered before is run again (its results are needed for
        `compare`) but gets the stored score."""
        key = f"score:{trial_id}"
        stored = self._lookup(key)
        results = tuple(run())
        score, n_items = _macro_accuracy(results)
        self._results[trial_id] = results
        answer = stored or self._record("score", key, asdict(AggregateScore(n_items, round_pp(score))))
        return AggregateScore(**answer)

    def compare(self, cand_trial: str, base_trial: str, *, alpha: float, n_boot: int = 2000,
                seed: int = 0) -> AggregateComparison:
        """Paired improvement of one trial over another on the same items and seeds (one query)."""
        key = f"compare:{cand_trial}:{base_trial}:{alpha!r}:{n_boot}:{seed}"
        stored = self._lookup(key)
        if stored is None:
            missing = [t for t in (cand_trial, base_trial) if t not in self._results]
            if missing:
                raise LookupError(f"trial {missing[0]} was not run through this guard")
            items = pair(list(self._results[cand_trial]), list(self._results[base_trial]))
            bound, _ = paired_bounds(items, alpha, n_boot, seed)
            stored = self._record("compare", key, asdict(AggregateComparison(
                len(items), round_pp(bound.estimate), round_pp(bound.lower), alpha)))
        return AggregateComparison(**stored)

    def has_score(self, trial_id: str) -> bool:
        return f"score:{trial_id}" in self._state().answers

    def forget(self) -> None:
        """Drop the per-item results held in memory."""
        self._results.clear()

    @property
    def cap(self) -> int:
        return self._cap(self._state())

    @property
    def n_queries(self) -> int:
        return self._state().n_queries

    @property
    def remaining(self) -> int:
        """New questions that can still be asked."""
        s = self._state()
        return 0 if self.read_only else max(0, self._cap(s) - s.n_queries)

    # ----------------------------------------------------------------- ledger

    def _lookup(self, key: str) -> dict[str, Any] | None:
        """The stored answer, or None if the question is new and may still be asked."""
        s = self._state()
        if key in s.answers:
            return s.answers[key]
        self._refuse_if_full(s)
        return None

    def _cap(self, s: _Ledger) -> int:
        return self._max_queries if s.cap is None else min(s.cap, self._max_queries)

    def _refuse_if_full(self, s: _Ledger) -> None:
        cap = self._cap(s)
        if self.read_only:
            raise QueryLimitExceeded(self.gen, cap, "the guard is read-only")
        if s.n_queries >= cap:
            raise QueryLimitExceeded(self.gen, cap)

    def _record(self, kind: str, key: str, answer: dict[str, Any]) -> dict[str, Any]:
        with self._open() as f:
            s = self._read(f)
            if key in s.answers:  # another process answered it meanwhile
                return s.answers[key]
            self._refuse_if_full(s)
            self._append(f, {"kind": kind, "key": key, "answer": answer})
        return answer

    def _state(self) -> _Ledger:
        if not self.path.exists():
            return _Ledger(None, {}, 0)
        with open(self.path, "rb") as f:
            return self._read(f)

    @contextmanager
    def _open(self):
        if self.read_only:
            raise QueryLimitExceeded(self.gen, self._max_queries, "the guard is read-only")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield f

    @staticmethod
    def _read(f) -> _Ledger:
        """Every line that is not a valid cap line counts as a query, readable or not, so a
        damaged ledger can only lower what is left."""
        f.seek(0)
        out = _Ledger(None, {}, 0)
        for line in f.read().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if isinstance(row, dict) and row.get("kind") == "cap" and type(row.get("cap")) is int and row["cap"] >= 1:
                out.cap = row["cap"] if out.cap is None else min(out.cap, row["cap"])
                continue
            out.n_queries += 1
            if isinstance(row, dict) and isinstance(row.get("key"), str) and isinstance(row.get("answer"), dict):
                out.answers.setdefault(row["key"], row["answer"])
        return out

    @staticmethod
    def _append(f, row: dict[str, Any]) -> None:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:  # a crashed writer may have left an unterminated line
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
