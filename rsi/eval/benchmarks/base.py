"""Types shared by the public-benchmark adapters (docs/PLAN.md §7, §4.9).

A benchmark module exposes ``load(root, ...) -> list[BenchItem]`` and
``score(item, attempt_text) -> Score``. ``BenchItem.benchmark`` becomes
``ItemResult.domain`` and ``BenchItem.cluster`` the bootstrap cluster, so
public results go through the same paired statistics as the procedural gate.

Answers and hidden tests live in ``BenchItem.payload``; nothing in this package
writes a payload, a prompt or a model output to a log.
"""
from __future__ import annotations

import hashlib
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rsi.store.schemas import Task

HALVES: tuple[str, str] = ("gate", "sealed")
SPLIT_SALT = "rsi-public-split-v1"  # changing this reshuffles every sealed half: never change it


def bench_root(root: str | os.PathLike[str] | None = None) -> str:
    """Directory that holds one sub-directory per benchmark (``/data/bench`` in containers)."""
    if root:
        return os.fspath(root)
    env = os.environ.get("RSI_BENCH_ROOT")
    if env:
        return env
    return os.path.join(os.environ.get("RSI_DATA_ROOT", "/data"), "bench")


def half_of(benchmark: str, cluster: str) -> str:
    """``gate`` or ``sealed`` for one cluster of one benchmark.

    The half is a pure function of (benchmark, cluster): it does not depend on
    which other items are loaded, so an item can never move from ``sealed`` to
    ``gate`` when a benchmark grows or a date window changes. The price is
    that the split is 50/50 in expectation, not exactly. Splitting by cluster
    keeps e.g. all test inputs of one ARC task in the same half.
    """
    digest = hashlib.sha256(f"{SPLIT_SALT}:{benchmark}:{cluster}".encode()).digest()
    return HALVES[digest[0] & 1]


ROLES: tuple[str, str, str] = ("steer", "gate", "sealed")  # of a user benchmark (rsi.eval.benchmarks.roles)

# Benchmark name -> role of one of its items. ``plugins.register`` installs an entry for every
# user benchmark and nothing else writes here; a benchmark without an entry (every bundled one)
# keeps the two-way split of ``half_of``.
_ROLE_RESOLVERS: dict[str, Callable[[BenchItem], str]] = {}


@dataclass(frozen=True)
class BenchItem:
    item_id: str  # unique over all benchmarks: "<benchmark>/<native id>"
    benchmark: str
    cluster: str
    prompt: str = field(repr=False)
    source_text: str = field(repr=False, compare=False)  # problem statement without our wrapper (near-duplicate index)
    payload: Any = field(repr=False, compare=False, default=None)  # answers / hidden tests: scorer only
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False)  # never contains answers
    n_attempts: int = 1  # independent completions scored together (ARC-AGI: 2)
    difficulty: int | None = None

    @property
    def half(self) -> str:
        """``gate`` or ``sealed`` for a bundled benchmark; the role for a user benchmark.

        A user benchmark (``plugins.register``) has three roles, so its items answer ``steer``,
        ``gate`` or ``sealed`` here. ``select_half(items, "gate")`` therefore never returns a
        steer or sealed item of a user benchmark, whichever caller asks.
        """
        resolver = _ROLE_RESOLVERS.get(self.benchmark)
        if resolver is not None:
            return resolver(self)
        return half_of(self.benchmark, self.cluster)

    @property
    def role(self) -> str:
        """``steer`` | ``gate`` | ``sealed`` (``rsi.eval.benchmarks.roles``); the half for a bundled benchmark."""
        return self.half

    def to_task(self, gen: int = 0) -> Task:
        """Prompt-only view as a `Task`; the verifier spec carries no answer."""
        return Task(
            task_id=self.item_id, gen=gen, domain=self.benchmark, kind="public_bench", prompt=self.prompt,
            verifier_spec={"type": "public_bench", "benchmark": self.benchmark, "template": self.cluster,
                           "difficulty": self.difficulty},
            proposer_ckpt="", seed=0,
        )


@dataclass(frozen=True)
class Score:
    correct: bool
    format_violation: bool = False  # no answer / no code could be extracted
    flags: tuple[str, ...] = ()
    detail: Mapping[str, Any] = field(default_factory=dict)  # counts and statuses only

    credit: float | None = None
    component_scores: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.credit is None:
            object.__setattr__(self, "credit", float(self.correct))
        if not 0 <= self.credit <= 1:
            raise ValueError("invalid score")

    def __bool__(self) -> bool:
        return self.correct


@dataclass(frozen=True)
class Benchmark:
    name: str
    dirname: str  # sub-directory of the bench root
    load: Callable[..., list[BenchItem]]
    score: Callable[[BenchItem, str | Sequence[str]], Score]
    uses_sandbox: bool = False
    stratum: str | None = None  # domains pooled into one stratum for the public veto (PLAN §4.9-5)
    index_by_cluster: bool = False  # near-duplicate index: one document per cluster instead of per item
    # An episode the benchmark runs itself instead of one completion of ``prompt`` (a tool loop):
    # ``async solve(solver, item, *, task_id, config, seed, ckpt) -> Attempt``.
    solve: Callable[..., Awaitable[Any]] | None = None
    # Scoring of whole attempts (text and tool-call trace) instead of ``score(item, texts)``.
    score_attempts: Callable[[BenchItem, Sequence[Any]], Score] | None = None


def as_texts(attempt_text: str | Sequence[str]) -> list[str]:
    return [attempt_text] if isinstance(attempt_text, str) else list(attempt_text)


def select_half(items: Sequence[BenchItem], half: str | None) -> list[BenchItem]:
    """Items of one half (``None`` or ``"all"`` keeps everything), in input order."""
    if half in (None, "all"):
        return list(items)
    if half not in HALVES:
        raise ValueError(f"half must be one of {HALVES} or 'all', got {half!r}")
    return [it for it in items if it.half == half]


def stable_sample(items: Sequence[BenchItem], n: int | None, salt: str = "") -> list[BenchItem]:
    """The same ``n`` items every time: those with the smallest hash of their id."""
    if n is None or n >= len(items):
        return list(items)
    if n < 0:
        raise ValueError("n must be >= 0")
    key = {it.item_id: hashlib.sha256(f"sample:{salt}:{it.item_id}".encode()).digest() for it in items}
    keep = {it.item_id for it in sorted(items, key=lambda it: key[it.item_id])[:n]}
    return [it for it in items if it.item_id in keep]


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
