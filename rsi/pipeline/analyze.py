"""ANALYZE: capability profile from the previous generation's student attempts and verdicts."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from rsi.orchestrator.stages import AnalyzeInput, AnalyzeOutput, StageContext
from rsi.pipeline.runtime import Runtime
from rsi.store.schemas import Attempt, Role, Task

PROFILE_VERSION = 1
N_BANDS = 5  # est_difficulty bands of width 0.2


def difficulty_band(d: float | None) -> str:
    if d is None:
        return "na"
    i = min(N_BANDS - 1, int(min(1.0, max(0.0, float(d))) * N_BANDS))
    return f"{i / N_BANDS:.1f}-{(i + 1) / N_BANDS:.1f}"


class _Group:
    def __init__(self) -> None:
        self.n = self.passed = self.truncated = self.tokens = 0
        self.by_task: dict[str, list[bool]] = defaultdict(list)

    def add(self, att: Attempt, passed: bool) -> None:
        self.n += 1
        self.passed += passed
        self.truncated += att.out_tokens >= att.config.max_tokens
        self.tokens += att.out_tokens
        self.by_task[att.task_id].append(passed)

    def summary(self) -> dict[str, Any]:
        ps = [sum(v) / len(v) for v in self.by_task.values()]
        n = max(self.n, 1)
        return {
            "n_tasks": len(ps), "n_attempts": self.n,
            "pass_rate": round(self.passed / n, 6), "truncation_rate": round(self.truncated / n, 6),
            "mean_tokens": round(self.tokens / n, 2),
            "mean_p_s": round(sum(ps) / len(ps), 6) if ps else None,
            "frac_always_solved": round(sum(p == 1.0 for p in ps) / len(ps), 6) if ps else None,
            "frac_never_solved": round(sum(p == 0.0 for p in ps) / len(ps), 6) if ps else None,
        }


def default_profile(gen: int) -> dict[str, Any]:
    """Profile when there is no history: no measurements and no hint."""
    return {"v": PROFILE_VERSION, "gen": gen, "source_gen": None, "default": True,
            "overall": _Group().summary(), "by_domain": {}, "by_kind": {}, "by_difficulty": {},
            "teacher": {"n_tasks": 0, "n_solved": 0}, "hint": ""}


def _hint(profile: dict[str, Any]) -> str:
    o = profile["overall"]
    kinds = ", ".join(f"{k} {v['pass_rate']:.2f}" for k, v in sorted(profile["by_kind"].items()))
    return (f"On the previous round of tasks the solver's pass rate per attempt was {o['pass_rate']:.2f} "
            f"({kinds}); {o['frac_always_solved']:.0%} of tasks were solved on every attempt and "
            f"{o['frac_never_solved']:.0%} on none. {o['truncation_rate']:.0%} of answers were cut off at the "
            "length limit. Tasks solved every time teach nothing; tasks never solved by anyone are wasted.")


def build_profile(rt: Runtime, gen: int, prev_gen: int | None) -> dict[str, Any]:
    if prev_gen is None:
        return default_profile(gen)
    tasks = {t.task_id: t for t in rt.registry.iter_records(Task, prev_gen)}
    verdicts = rt.verdict_index(prev_gen)
    overall = _Group()
    groups: dict[str, dict[str, _Group]] = {"by_domain": defaultdict(_Group), "by_kind": defaultdict(_Group),
                                            "by_difficulty": defaultdict(_Group)}
    teacher_tasks: dict[str, bool] = {}
    for att in rt.registry.iter_records(Attempt, prev_gen):
        task, v = tasks.get(att.task_id), verdicts.get(att.attempt_id)
        if task is None or v is None:  # proposal calls, or an attempt that was never verified
            continue
        if att.role == Role.teacher:
            teacher_tasks[att.task_id] = teacher_tasks.get(att.task_id, False) or v.passed
            continue
        if att.level != 0:
            continue
        overall.add(att, v.passed)
        groups["by_domain"][task.domain].add(att, v.passed)
        groups["by_kind"][task.kind].add(att, v.passed)
        groups["by_difficulty"][difficulty_band(task.est_difficulty)].add(att, v.passed)
    if overall.n == 0:
        return default_profile(gen) | {"source_gen": prev_gen}
    profile = {"v": PROFILE_VERSION, "gen": gen, "source_gen": prev_gen, "default": False,
               "overall": overall.summary(),
               **{name: {k: g.summary() for k, g in sorted(by.items())} for name, by in groups.items()},
               "teacher": {"n_tasks": len(teacher_tasks), "n_solved": sum(teacher_tasks.values())}}
    profile["hint"] = _hint(profile)
    return profile


class Analyze:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: AnalyzeInput) -> AnalyzeOutput:
        profile = build_profile(self.rt, ctx.gen, inp.prev_gen)
        return AnalyzeOutput(profile_ref=self.rt.put_json(ctx, "profile.json", profile))
