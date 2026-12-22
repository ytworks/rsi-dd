"""Capability profile of a checkpoint from one generation's records (docs/PLAN.md §4.2).

Inputs are plain rows (`Row`: one verified attempt with its task's family / kind / difficulty)
and the teacher's ladder runs (`LadderRun`). `build_profile` returns a JSON-serialisable dict:

    overall, by_domain, by_kind, by_difficulty, by_family     student samples at the standard config:
                                                               pass rate, tokens, wall time, p_S spread
    cells            the same per (family, kind, difficulty band)
    teacher, ladder  what the escalation ladder solved and at what cost, per level
    self_correction  revision rounds that turned a failed answer into a verified one
    budget           accuracy against output budget: lower caps (counterfactual), per configuration,
                     and tasks solved within a cumulative token budget
    failures         rule-based classes (`rsi.analyze.failure_taxonomy`) per role, family and kind
    hint, hints      the text given to the proposer (overall, and per family)

Everything is counted from verdicts and attempt metadata. The hint is assembled from those
numbers by a fixed template; no model output is quoted or interpreted.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from rsi.analyze import failure_taxonomy as ft
from rsi.analyze.failure_taxonomy import Failure, RepetitionConfig

PROFILE_VERSION = 2
N_BANDS = 5  # est_difficulty bands of width 0.2
CAP_FRACTIONS: tuple[float, ...] = (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)
MAX_DETAILS = 8  # distinct details kept per failure class

_CLASS_TEXT = {
    ft.REPETITION_LOOP: "repeated itself in a loop", ft.TRUNCATED: "were cut off at the length limit",
    ft.TOOL_CALL_FAILURE: "failed in a tool call", ft.TIMEOUT: "ran out of time when executed",
    ft.POLICY_VIOLATION: "broke the rules of the task", ft.RUNTIME_ERROR: "raised an error when executed",
    ft.FORMAT_VIOLATION: "were not in the required answer format", ft.WRONG_ANSWER: "were plainly wrong",
    ft.OTHER: "failed for other reasons",
}


def difficulty_band(d: float | None) -> str:
    if d is None:
        return "na"
    i = min(N_BANDS - 1, int(min(1.0, max(0.0, float(d))) * N_BANDS))
    return f"{i / N_BANDS:.1f}-{(i + 1) / N_BANDS:.1f}"


@dataclass(frozen=True)
class Row:
    """One verified attempt."""
    task_id: str
    family: str
    domain: str
    kind: str
    est_difficulty: float | None
    role: str                    # "student" or "teacher"
    level: int                   # 0 = student sample, 1.. = ladder level
    attempt_id: str
    passed: bool
    out_tokens: int
    max_tokens: int
    reasoning_effort: float
    wall_s: float
    failure: Failure | None      # None exactly when the attempt passed


def make_row(task: Any, attempt: Any, verdict: Any, family: str, *, finish_reason: str | None = None,
             reasoning: str = "", reasoning_loop: bool = False,
             repetition: RepetitionConfig = RepetitionConfig()) -> Row:
    """Row of a `Task` / `Attempt` / `Verdict` triple (rsi.store.schemas)."""
    failure = ft.classify(
        passed=verdict.passed, flags=verdict.flags, out_tokens=attempt.out_tokens,
        max_tokens=attempt.config.max_tokens, text=attempt.text, reasoning=reasoning,
        reasoning_loop=reasoning_loop, finish_reason=finish_reason, tool_calls=attempt.tool_calls,
        max_tool_calls=attempt.config.max_tool_calls, config=repetition)
    return Row(task_id=task.task_id, family=family, domain=task.domain, kind=task.kind,
               est_difficulty=task.est_difficulty, role=getattr(attempt.role, "value", attempt.role),
               level=attempt.level, attempt_id=attempt.attempt_id, passed=verdict.passed,
               out_tokens=attempt.out_tokens, max_tokens=attempt.config.max_tokens,
               reasoning_effort=attempt.config.reasoning_effort, wall_s=attempt.wall_s, failure=failure)


@dataclass(frozen=True)
class LadderRun:
    """One run of the teacher ladder on one task."""
    task_id: str
    family: str
    est_difficulty: float | None
    start_level: int
    final_level: int
    solved: bool
    total_tokens: int
    attempts: tuple[str, ...]                 # attempt ids in the order issued
    revision_of: tuple[str | None, ...] = ()  # aligned with `attempts`: the failed attempt that was fed back


# --- groups --------------------------------------------------------------------

def _mean(values: Sequence[float], digits: int = 2) -> float | None:
    return round(sum(values) / len(values), digits) if values else None


def group_summary(rows: Iterable[Row]) -> dict[str, Any]:
    """Metrics of a set of student samples. An empty set gives zeros and None, never an error."""
    rows = list(rows)
    by_task: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_task[r.task_id].append(r.passed)
    ps = [sum(v) / len(v) for v in by_task.values()]
    n = max(len(rows), 1)
    return {
        "n_tasks": len(ps), "n_attempts": len(rows),
        "pass_rate": round(sum(r.passed for r in rows) / n, 6),
        "truncation_rate": round(sum(r.out_tokens >= r.max_tokens for r in rows) / n, 6),
        "loop_rate": round(sum(r.failure is not None and ft.REPETITION_LOOP in r.failure.classes
                               for r in rows) / n, 6),
        "mean_tokens": round(sum(r.out_tokens for r in rows) / n, 2),
        "mean_tokens_passed": _mean([r.out_tokens for r in rows if r.passed]),
        "mean_tokens_failed": _mean([r.out_tokens for r in rows if not r.passed]),
        "mean_wall_s": round(sum(r.wall_s for r in rows) / n, 3),
        "mean_p_s": round(sum(ps) / len(ps), 6) if ps else None,
        "frac_always_solved": round(sum(p == 1.0 for p in ps) / len(ps), 6) if ps else None,
        "frac_never_solved": round(sum(p == 0.0 for p in ps) / len(ps), 6) if ps else None,
    }


def _grouped(rows: Sequence[Row], key) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return {k: group_summary(v) for k, v in sorted(groups.items())}


def _cells(rows: Sequence[Row]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for r in rows:
        groups[(r.family, r.kind, difficulty_band(r.est_difficulty))].append(r)
    out = []
    for (family, kind, band), v in sorted(groups.items()):
        s = group_summary(v)
        out.append({"family": family, "kind": kind, "difficulty": band,
                    **{k: s[k] for k in ("n_tasks", "n_attempts", "pass_rate", "truncation_rate", "mean_tokens",
                                         "mean_wall_s", "mean_p_s")}})
    return out


# --- teacher -------------------------------------------------------------------

def _rate(k: int, n: int) -> float | None:
    return round(k / n, 6) if n else None


def ladder_summary(teacher_rows: Sequence[Row], ladders: Sequence[LadderRun]) -> dict[str, Any]:
    by_level: dict[int, list[Row]] = defaultdict(list)
    for r in teacher_rows:
        by_level[r.level].append(r)
    start: dict[int, list[LadderRun]] = defaultdict(list)
    final: dict[int, list[LadderRun]] = defaultdict(list)
    for run in ladders:
        start[run.start_level].append(run)
        final[run.final_level].append(run)
    tokens = sum(run.total_tokens for run in ladders)
    solved = sum(run.solved for run in ladders)
    return {
        "n_runs": len(ladders), "n_solved": solved, "solve_rate": _rate(solved, len(ladders)),
        "tokens": tokens, "tokens_per_solve": round(tokens / solved, 1) if solved else None,
        "by_level": {str(lv): {"n_attempts": len(v), "n_passed": sum(r.passed for r in v),
                               "pass_rate": _rate(sum(r.passed for r in v), len(v)),
                               "mean_tokens": _mean([r.out_tokens for r in v])}
                     for lv, v in sorted(by_level.items())},
        "by_start_level": {str(lv): {"n_runs": len(v), "n_solved": sum(r.solved for r in v),
                                     "solve_rate": _rate(sum(r.solved for r in v), len(v)),
                                     "mean_tokens": _mean([r.total_tokens for r in v], 1)}
                           for lv, v in sorted(start.items())},
        "by_final_level": {str(lv): {"n_runs": len(v), "n_solved": sum(r.solved for r in v)}
                           for lv, v in sorted(final.items())},
    }


def self_correction(rows: Sequence[Row], ladders: Sequence[LadderRun]) -> dict[str, Any]:
    """Revision rounds (an answer written after the verifier's feedback on a failed one) and how many passed."""
    by_id = {r.attempt_id: r for r in rows}
    total = fixed = 0
    by_family: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_class: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for run in ladders:
        for aid, parent in zip(run.attempts, run.revision_of):
            child, base = by_id.get(aid), by_id.get(parent) if parent else None
            if child is None or base is None or base.passed:
                continue
            total += 1
            fixed += child.passed
            for bucket in (by_family[run.family], by_class[base.failure.primary if base.failure else ft.OTHER]):
                bucket[0] += 1
                bucket[1] += child.passed

    def table(d: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
        return {k: {"n_rounds": n, "n_fixed": f, "rate": _rate(f, n)} for k, (n, f) in sorted(d.items())}

    return {"n_rounds": total, "n_fixed": fixed, "rate": _rate(fixed, total),
            "by_family": table(by_family), "by_failed_class": table(by_class)}


# --- budget against accuracy -----------------------------------------------------

def budget_points(rows: Sequence[Row]) -> dict[str, Any]:
    """Three views of accuracy against output budget.

    `student_cap_curve`: the pass rate the student's samples would have had under a lower token
    cap (a sample that passed with n tokens passes under every cap >= n; the others fail).
    `by_config`: one point per (role, ladder level, effort, cap) that was actually run.
    `cumulative`: share of attempted tasks with a verified answer after at most B output tokens,
    counting every sample in the order it was produced (student first, then the ladder).
    """
    student = [r for r in rows if r.role == "student" and r.level == 0]
    curve = []
    if student:
        cap = max(r.max_tokens for r in student)
        for frac in CAP_FRACTIONS:
            b = int(cap * frac)
            curve.append({"max_tokens": b, "pass_rate": round(
                sum(r.passed and r.out_tokens <= b for r in student) / len(student), 6)})
    configs: dict[tuple[str, int, float, int], list[Row]] = defaultdict(list)
    for r in rows:
        configs[(r.role, r.level, r.reasoning_effort, r.max_tokens)].append(r)
    by_config = [{"role": role, "level": level, "reasoning_effort": effort, "max_tokens": cap,
                  "n_attempts": len(v), "pass_rate": round(sum(r.passed for r in v) / len(v), 6),
                  "mean_tokens": _mean([r.out_tokens for r in v]), "mean_wall_s": _mean([r.wall_s for r in v], 3)}
                 for (role, level, effort, cap), v in sorted(configs.items())]
    spent: dict[str, int] = defaultdict(int)
    solved_at: dict[str, int] = {}
    for r in rows:
        if r.task_id in solved_at:
            continue
        spent[r.task_id] += r.out_tokens
        if r.passed:
            solved_at[r.task_id] = spent[r.task_id]
    cumulative = []
    if spent:
        top, b = max(spent.values()), 1000
        while True:
            cumulative.append({"tokens": b, "solved_fraction": round(
                sum(v <= b for v in solved_at.values()) / len(spent), 6)})
            if b >= top:
                break
            b *= 2
    return {"student_cap_curve": curve, "by_config": by_config, "cumulative": cumulative}


# --- failures --------------------------------------------------------------------

def failure_summary(rows: Sequence[Row]) -> dict[str, Any]:
    failed = [r for r in rows if r.failure is not None]

    def classes(sub: Iterable[Row]) -> dict[str, int]:
        return {k: v for k, v in ft.tally(r.failure for r in sub).items() if v}

    def split(key) -> dict[str, dict[str, int]]:
        groups: dict[str, list[Row]] = defaultdict(list)
        for r in failed:
            groups[key(r)].append(r)
        return {k: classes(v) for k, v in sorted(groups.items())}

    details: dict[str, Counter] = defaultdict(Counter)
    for r in failed:
        if r.failure.detail:
            details[r.failure.primary][r.failure.detail] += 1
    return {"n_attempts": len(rows), "n_failed": len(failed), "classes": classes(failed),
            "by_family": split(lambda r: r.family), "by_kind": split(lambda r: r.kind),
            "details": {c: dict(cnt.most_common(MAX_DETAILS)) for c, cnt in sorted(details.items())}}


# --- hint ------------------------------------------------------------------------

def _hint(group: dict[str, Any], kinds: dict[str, dict[str, Any]], failures: dict[str, int],
          bands: dict[str, dict[str, Any]], correction: dict[str, Any], teacher: dict[str, int]) -> str:
    kind_text = ", ".join(f"{k} {v['pass_rate']:.2f}" for k, v in sorted(kinds.items()))
    parts = [f"On the previous round of tasks the solver's pass rate per attempt was {group['pass_rate']:.2f} "
             f"({kind_text}); {group['frac_always_solved']:.0%} of tasks were solved on every attempt and "
             f"{group['frac_never_solved']:.0%} on none. {group['truncation_rate']:.0%} of answers were cut off "
             "at the length limit."]
    if len(bands) > 1:
        parts.append("By difficulty setting: " + ", ".join(
            f"{b} {v['pass_rate']:.2f}" for b, v in sorted(bands.items())) + ".")
    n_failed = sum(failures.values())
    top = [(c, n) for c, n in sorted(failures.items(), key=lambda kv: (-kv[1], ft.CLASSES.index(kv[0])))
           if n_failed and n / n_failed >= 0.05][:3]
    if top:
        parts.append("Of the failed answers, " + ", ".join(
            f"{n / n_failed:.0%} {_CLASS_TEXT[c]}" for c, n in top) + ".")
    if teacher.get("n_tasks"):
        parts.append(f"With more samples and verifier feedback {teacher['n_solved']} of {teacher['n_tasks']} "
                     "tasks the solver had missed were solved.")
    if correction.get("n_rounds"):
        parts.append(f"A revision after verifier feedback fixed {correction['rate']:.0%} of the failed answers "
                     "it was tried on.")
    parts.append("Tasks solved every time teach nothing; tasks never solved by anyone are wasted.")
    return " ".join(parts)


# --- profile ---------------------------------------------------------------------

def default_profile(gen: int, source_gen: int | None = None) -> dict[str, Any]:
    """Profile when there is no history: no measurements and no hint."""
    return {"v": PROFILE_VERSION, "gen": gen, "source_gen": source_gen, "default": True,
            "overall": group_summary(()), "by_domain": {}, "by_kind": {}, "by_difficulty": {}, "by_family": {},
            "cells": [], "teacher": {"n_tasks": 0, "n_solved": 0}, "ladder": ladder_summary((), ()),
            "self_correction": self_correction((), ()), "budget": budget_points(()),
            "failures": {"student": failure_summary(()), "teacher": failure_summary(())},
            "hint": "", "hints": {}}


def build_profile(rows: Sequence[Row], ladders: Sequence[LadderRun] = (), *, gen: int,
                  source_gen: int | None) -> dict[str, Any]:
    """Profile from the verified attempts of one generation, in the order they were produced."""
    rows = list(rows)
    student = [r for r in rows if r.role == "student" and r.level == 0]
    if not student:
        return default_profile(gen, source_gen)
    teacher = [r for r in rows if r.role == "teacher"]
    solved_by_teacher: dict[str, bool] = {}
    for r in teacher:
        solved_by_teacher[r.task_id] = solved_by_teacher.get(r.task_id, False) or r.passed
    teacher_counts = {"n_tasks": len(solved_by_teacher), "n_solved": sum(solved_by_teacher.values())}
    correction = self_correction(rows, ladders)
    failures = {"student": failure_summary(student), "teacher": failure_summary(teacher)}
    profile = {
        "v": PROFILE_VERSION, "gen": gen, "source_gen": source_gen, "default": False,
        "overall": group_summary(student),
        "by_domain": _grouped(student, lambda r: r.domain), "by_kind": _grouped(student, lambda r: r.kind),
        "by_difficulty": _grouped(student, lambda r: difficulty_band(r.est_difficulty)),
        "by_family": _grouped(student, lambda r: r.family), "cells": _cells(student),
        "teacher": teacher_counts, "ladder": ladder_summary(teacher, ladders),
        "self_correction": correction, "budget": budget_points(rows), "failures": failures,
    }
    profile["hint"] = _hint(profile["overall"], profile["by_kind"], failures["student"]["classes"],
                            profile["by_difficulty"], correction, teacher_counts)
    hints = {}
    for family in profile["by_family"]:
        sub = [r for r in student if r.family == family]
        tasks = {r.task_id for r in sub}
        t_solved = {t: ok for t, ok in solved_by_teacher.items() if t in tasks}
        hints[family] = _hint(
            profile["by_family"][family], _grouped(sub, lambda r: r.kind),
            failures["student"]["by_family"].get(family, {}),
            _grouped(sub, lambda r: difficulty_band(r.est_difficulty)),
            correction["by_family"].get(family, {}), {"n_tasks": len(t_solved), "n_solved": sum(t_solved.values())})
    profile["hints"] = hints
    return profile
