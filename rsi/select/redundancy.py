"""Torch-free parts of the selection score (docs/PLAN.md §4.6): token n-gram
similarity, novelty against earlier training examples, brevity, greedy selection
with a redundancy penalty, and the choice of cluster representatives used when
the gradient budget does not cover every candidate.

Similarities are in [0, 1]. Tokens are any hashable items (token ids in practice).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass

NgramSet = frozenset


def ngram_set(tokens: Sequence[Hashable], n: int = 4) -> NgramSet:
    """Set of the n-grams of `tokens`. A sequence shorter than n gives its single
    shorter gram, so two identical short sequences still compare as equal."""
    if n < 1:
        raise ValueError("n must be >= 1")
    toks = tuple(tokens)
    if not toks:
        return frozenset()
    if len(toks) < n:
        return frozenset([toks])
    return frozenset(toks[i:i + n] for i in range(len(toks) - n + 1))


def jaccard(a: NgramSet, b: NgramSet) -> float:
    """|a & b| / |a | b|; 0 when either set is empty."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def novelty(candidate: NgramSet, previous: Sequence[NgramSet]) -> float:
    """1 - (highest n-gram similarity to an example already used for training);
    1.0 when nothing was used before."""
    return 1.0 - max((jaccard(candidate, p) for p in previous), default=0.0)


def novelty_scores(candidates: Sequence[NgramSet], previous: Sequence[NgramSet]) -> list[float]:
    return [novelty(c, previous) for c in candidates]


def brevity(length: float, shortest: float) -> float:
    """Shortest verified solution length / this solution's length, capped at 1."""
    if length <= 0 or shortest <= 0:
        return 0.0
    return min(1.0, shortest / length)


def brevity_scores(task_ids: Sequence[str], lengths: Sequence[float],
                   known_shortest: Mapping[str, float] | None = None) -> list[float]:
    """Brevity of each candidate against the shortest verified solution of its task:
    the shortest among the candidates of that task and, if given,
    `known_shortest[task_id]` (verified solutions that are not candidates)."""
    if len(task_ids) != len(lengths):
        raise ValueError("length mismatch")
    best: dict[str, float] = {}
    for t, n in zip(task_ids, lengths):
        if n > 0:
            best[t] = min(best.get(t, math.inf), n)
    for t, n in (known_shortest or {}).items():
        if n > 0 and t in best:
            best[t] = min(best[t], n)
    return [brevity(n, best.get(t, 0.0)) for t, n in zip(task_ids, lengths)]


def ngram_sim_row(sets: Sequence[NgramSet]) -> Callable[[int], list[float]]:
    """`row(j)[i]` = n-gram similarity of candidates i and j, computed on demand."""
    return lambda j: [jaccard(s, sets[j]) for s in sets]


def combined_sim_row(*rows: Callable[[int], Sequence[float]] | Sequence[Sequence[float]] | None,
                     ) -> Callable[[int], list[float]]:
    """Element-wise maximum of several similarity sources (callables or matrices),
    with negative values (cosines) clipped to 0. `None` sources are skipped."""
    fns = [(r if callable(r) else (lambda j, m=r: m[j])) for r in rows if r is not None]
    if not fns:
        raise ValueError("no similarity source")

    def row(j: int) -> list[float]:
        cols = [f(j) for f in fns]
        return [max(0.0, *vals) for vals in zip(*cols)]

    return row


@dataclass(frozen=True)
class GreedyResult:
    order: tuple[int, ...]          # selected indices, best first
    redundancy: tuple[float, ...]   # per candidate, see `greedy_select`
    score: tuple[float, ...]        # base - w_r * redundancy, per candidate


def greedy_select(base: Sequence[float], sim_row: Callable[[int], Sequence[float]] | None,
                  k: int, w_r: float, *, eligible: Sequence[bool] | None = None,
                  min_score: float | None = None) -> GreedyResult:
    """Pick up to `k` candidates one at a time, each time the one with the highest
    `base[i] - w_r * redundancy[i]`, where redundancy[i] is the highest similarity
    of i to anything already picked. Ties go to the lower index.

    Reported redundancy: for a picked candidate, its value when it was picked; for
    the others, their highest similarity to the final selection. Stops early when
    the best remaining score is below `min_score`. `sim_row(j)` returns the
    similarities of every candidate to j; None means no redundancy term.
    """
    n = len(base)
    ok = [True] * n if eligible is None else list(eligible)
    red = [0.0] * n
    picked: list[int] = []
    taken = [False] * n
    final_red = [0.0] * n
    while len(picked) < min(k, n):
        best, best_s = -1, -math.inf
        for i in range(n):
            if taken[i] or not ok[i]:
                continue
            s = base[i] - w_r * red[i]
            if s > best_s:
                best, best_s = i, s
        if best < 0 or (min_score is not None and best_s < min_score):
            break
        taken[best] = True
        picked.append(best)
        final_red[best] = red[best]
        if sim_row is not None and w_r != 0.0:
            row = sim_row(best)
            for i in range(n):
                if not taken[i] and row[i] > red[i]:
                    red[i] = row[i]
    for i in range(n):
        if not taken[i]:
            final_red[i] = red[i]
    return GreedyResult(tuple(picked), tuple(final_red),
                        tuple(b - w_r * r for b, r in zip(base, final_red)))


@dataclass(frozen=True)
class Clusters:
    representatives: tuple[int, ...]  # candidate indices that get a gradient
    assignment: tuple[int, ...]       # per candidate: index of its representative
    similarity: tuple[float, ...]     # per candidate: similarity to its representative


def pick_representatives(sets: Sequence[NgramSet], k: int, *,
                         priority: Sequence[float] | None = None) -> Clusters:
    """k-centre greedy on n-gram distance: start from the candidate with the highest
    `priority` (index 0 if none), then repeatedly add the candidate farthest from
    every representative so far (ties: higher priority, then lower index). Every
    candidate is assigned to its most similar representative. Deterministic."""
    n = len(sets)
    if n == 0 or k <= 0:
        return Clusters((), tuple([-1] * n), tuple([0.0] * n))
    k = min(k, n)
    pri = [0.0] * n if priority is None else list(priority)
    first = max(range(n), key=lambda i: (pri[i], -i))
    reps = [first]
    best_sim = [jaccard(s, sets[first]) for s in sets]
    assign = [first] * n
    best_sim[first] = 1.0
    is_rep = [False] * n
    is_rep[first] = True
    while len(reps) < k:
        nxt = min((i for i in range(n) if not is_rep[i]), key=lambda i: (best_sim[i], -pri[i], i))
        reps.append(nxt)
        is_rep[nxt] = True
        for i in range(n):
            s = 1.0 if i == nxt else jaccard(sets[i], sets[nxt])
            if s > best_sim[i] or i == nxt:
                best_sim[i], assign[i] = s, nxt
    return Clusters(tuple(reps), tuple(assign), tuple(best_sim))
