"""Capability-frontier scoring and difficulty control (docs/PLAN.md §4.3).

For a task with student pass rate ``p_S`` (n samples at the standard config)
and teacher verified success ``p_T`` (0/1, or a rate):

    frontier score   f = p_T * (1 - p_S)
    proposer reward  r = valid * (1 - p_S) * 1[p_T > 0] - lambda * redundancy

Decision:

    DROP   p_S == 1                    nothing to learn
    HOLD   p_S < 1 and p_T == 0        "unsolved pool": retried by the next generation's teacher
    KEEP   p_S < 1 and p_T > 0         training material, ranked by f

``DifficultyController`` holds one difficulty knob in [0, 1] per domain and
moves it so that the mean ``p_S`` of newly proposed tasks stays inside a target
band (default [0.2, 0.6]): tasks too easy -> knob up, too hard -> knob down.
The pipeline keeps one knob per task family (the "domain" key is any string) and
carries the controller from generation to generation.

``proposal_reward`` is the proposer reward of one model call that produced several
tasks (e.g. the three kinds derived from one program).
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

DEFAULT_BAND: tuple[float, float] = (0.2, 0.6)
DEFAULT_LAMBDA = 0.5


class Decision(str, Enum):
    keep = "keep"
    drop = "drop"
    hold = "hold"   # unsolved pool


def _unit(name: str, x: float) -> float:
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {x}")
    return float(x)


def pass_rate(passed: Iterable[bool]) -> float:
    """p_S from the verdicts of the student's samples."""
    vals = [bool(p) for p in passed]
    if not vals:
        raise ValueError("pass_rate needs at least one sample")
    return sum(vals) / len(vals)


def frontier_score(p_s: float, p_t: float) -> float:
    return _unit("p_t", p_t) * (1.0 - _unit("p_s", p_s))


def proposer_reward(valid: bool | float, p_s: float, p_t: float, redundancy: float = 0.0,
                    lam: float = DEFAULT_LAMBDA) -> float:
    """``valid`` is 0 for a proposal that failed validation (then only the redundancy penalty remains)."""
    solved = 1.0 if _unit("p_t", p_t) > 0 else 0.0
    return float(valid) * (1.0 - _unit("p_s", p_s)) * solved - lam * _unit("redundancy", redundancy)


def proposal_reward(valid: bool | float, tasks: Sequence[tuple[float, float]], redundancy: float = 0.0,
                    lam: float = DEFAULT_LAMBDA) -> float:
    """Reward of one proposal from its tasks' ``(p_S, p_T)``:

        r = valid * mean_over_tasks((1 - p_S) * 1[p_T > 0]) - lambda * redundancy

    A proposal with no tasks (rejected, or none of its tasks was attempted) keeps only the penalty.
    """
    frontier = [(1.0 - _unit("p_s", p_s)) * (1.0 if _unit("p_t", p_t) > 0 else 0.0) for p_s, p_t in tasks]
    mean = sum(frontier) / len(frontier) if frontier else 0.0
    return float(valid) * mean - lam * _unit("redundancy", redundancy)


def decide(p_s: float, p_t: float | None) -> Decision:
    """``p_t`` may be None when the teacher was not run (only meaningful for p_S == 1)."""
    if _unit("p_s", p_s) >= 1.0:
        return Decision.drop
    if p_t is None:
        raise ValueError("p_t is required when p_s < 1")
    return Decision.keep if _unit("p_t", p_t) > 0 else Decision.hold


@dataclass(frozen=True)
class TaskStats:
    task_id: str
    domain: str
    p_s: float
    p_t: float | None = None     # None: teacher not run
    valid: bool = True
    redundancy: float = 0.0      # e.g. 1 - Task.novelty


@dataclass(frozen=True)
class Assessment:
    stats: TaskStats
    decision: Decision
    score: float                 # f
    reward: float                # r_prop


def assess(stats: TaskStats, lam: float = DEFAULT_LAMBDA) -> Assessment:
    p_t = stats.p_t if stats.p_t is not None else 0.0
    return Assessment(
        stats=stats,
        decision=decide(stats.p_s, stats.p_t),
        score=frontier_score(stats.p_s, p_t),
        reward=proposer_reward(stats.valid, stats.p_s, p_t, stats.redundancy, lam),
    )


@dataclass(frozen=True)
class Partition:
    keep: tuple[Assessment, ...]     # sorted by frontier score, best first
    drop: tuple[Assessment, ...]
    hold: tuple[Assessment, ...]     # unsolved pool


def partition(stats: Sequence[TaskStats], lam: float = DEFAULT_LAMBDA) -> Partition:
    done = [assess(s, lam) for s in stats]
    keep = sorted((a for a in done if a.decision is Decision.keep), key=lambda a: (-a.score, a.stats.task_id))
    return Partition(
        keep=tuple(keep),
        drop=tuple(a for a in done if a.decision is Decision.drop),
        hold=tuple(a for a in done if a.decision is Decision.hold),
    )


class DifficultyController:
    """Per-domain difficulty knob for the proposal prompt.

    ``update(domain, mean_p_s)`` leaves the knob alone inside the band and
    otherwise moves it by ``gain * distance_to_band`` (at least ``min_step``),
    clamped to [0, 1].
    """

    def __init__(self, band: tuple[float, float] = DEFAULT_BAND, *, initial: float = 0.3, gain: float = 0.5,
                 min_step: float = 0.02, min_tasks: int = 4, knobs: dict[str, float] | None = None):
        lo, hi = band
        if not 0.0 <= lo < hi <= 1.0:
            raise ValueError("band must satisfy 0 <= lo < hi <= 1")
        self.band = (float(lo), float(hi))
        self.initial = _unit("initial", initial)
        self.gain = gain
        self.min_step = min_step
        self.min_tasks = min_tasks
        self.knobs: dict[str, float] = dict(knobs or {})

    def difficulty(self, domain: str) -> float:
        return self.knobs.get(domain, self.initial)

    def update(self, domain: str, mean_p_s: float) -> float:
        """Move the knob for ``domain`` given the mean student pass rate; returns the new value."""
        lo, hi = self.band
        p = _unit("mean_p_s", mean_p_s)
        d = self.difficulty(domain)
        if p > hi:      # too easy -> harder
            d += max(self.min_step, self.gain * (p - hi))
        elif p < lo:    # too hard -> easier
            d -= max(self.min_step, self.gain * (lo - p))
        self.knobs[domain] = min(1.0, max(0.0, d))
        return self.knobs[domain]

    def observe(self, domain: str, p_s: Sequence[float], at: float | None = None) -> float | None:
        """Update ``domain`` from the pass rates of newly proposed tasks; None (no change) for fewer
        than ``min_tasks`` of them. ``at`` is the difficulty those tasks were generated with when it
        was not the knob (e.g. a retry at a fallback difficulty): the knob then moves from there.
        """
        if len(p_s) < self.min_tasks:
            return None
        if at is not None:
            self.knobs[domain] = _unit("at", min(1.0, max(0.0, float(at))))
        return self.update(domain, sum(p_s) / len(p_s))

    def update_from(self, stats: Iterable[TaskStats]) -> dict[str, float]:
        """Update every domain with at least ``min_tasks`` valid tasks; returns the knobs that were updated."""
        by_domain: dict[str, list[float]] = defaultdict(list)
        for s in stats:
            if s.valid:
                by_domain[s.domain].append(s.p_s)
        return {dom: self.update(dom, sum(ps) / len(ps))
                for dom, ps in sorted(by_domain.items()) if len(ps) >= self.min_tasks}

    def to_json(self) -> str:
        return json.dumps({"band": list(self.band), "initial": self.initial, "gain": self.gain,
                           "min_step": self.min_step, "min_tasks": self.min_tasks,
                           "knobs": dict(sorted(self.knobs.items()))})

    @classmethod
    def from_json(cls, text: str) -> DifficultyController:
        d = json.loads(text)
        return cls(tuple(d["band"]), initial=d["initial"], gain=d["gain"], min_step=d["min_step"],
                   min_tasks=d["min_tasks"], knobs=d["knobs"])
