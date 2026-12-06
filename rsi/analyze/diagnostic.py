"""Capability on the diagnostic set (docs/PLAN.md §4.2; split `diag` of §4.9).

The diagnostic set is a sample of the frozen procedural generator's `diag` split
(`rsi.eval.holdout_gen`), drawn anew every generation with a seed of its own. The splits are
disjoint in content, so no diagnostic problem is ever a gate or sealed problem. ANALYZE
evaluates the current checkpoint on it at the standard config (`rsi.pipeline.analyze`), and
this module turns the per-item results into the `diagnostic` part of the capability profile:

    overall, by_domain, by_difficulty    pass rate, truncation and format-violation rates, tokens
    failures                             rule-based classes from the result fields
    weak                                 domains / difficulty levels below the overall pass rate
    hint                                 a fixed template over those numbers, for the proposer

`merge` appends the hint to the profile's `hint` and to every per-family entry of `hints`,
which is what PROPOSE reads. The hint names generator domains and difficulty levels with
pass rates; it never quotes a problem, an answer or an item id. Nothing here calls a model.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

PROFILE_VERSION = 1
MIN_GROUP_TASKS = 5  # a domain / difficulty level is named in the hint only with this many problems
MAX_NAMED = 3
FAILURE_CLASSES: tuple[str, ...] = ("truncated", "format_violation", "wrong_answer")
_CLASS_TEXT = {"truncated": "were cut off at the length limit",
               "format_violation": "gave no final answer in the required form", "wrong_answer": "were plainly wrong"}


def _difficulty(task: Any) -> str:
    spec = getattr(task, "verifier_spec", None) or {}
    d = spec.get("difficulty")
    return "na" if d is None else str(d)


def _summary(results: Sequence[Any]) -> dict[str, Any]:
    n = max(len(results), 1)
    by_task: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_task[r.task_id].append(r.correct)
    return {
        "n_tasks": len(by_task), "n_attempts": len(results),
        "pass_rate": round(sum(r.correct for r in results) / n, 6),
        "truncation_rate": round(sum(r.truncated for r in results) / n, 6),
        "format_violation_rate": round(sum(r.format_violation and not r.truncated for r in results) / n, 6),
        "mean_tokens": round(sum(r.out_tokens for r in results) / n, 2),
        "mean_wall_s": round(sum(r.wall_s for r in results) / n, 3),
    }


def failure_class(result: Any) -> str | None:
    """The class of a failed answer (None if it passed): cut off, no extractable answer, or wrong."""
    if result.correct:
        return None
    if result.truncated:
        return "truncated"
    if result.format_violation:
        return "format_violation"
    return "wrong_answer"


def _weak(groups: Mapping[str, Mapping[str, Any]], overall: float) -> list[str]:
    sized = [(v["pass_rate"], k) for k, v in groups.items() if v["n_tasks"] >= MIN_GROUP_TASKS]
    if len(sized) < 2:
        return []
    return [k for rate, k in sorted(sized) if rate < overall][:MAX_NAMED]


def hint(profile: Mapping[str, Any]) -> str:
    """The text for the proposer: where the solver is weak on the diagnostic problems, in domain
    labels, difficulty levels and rates only. "" when nothing was measured."""
    overall = profile.get("overall", {})
    if not overall.get("n_attempts"):
        return ""
    rate = overall["pass_rate"]
    parts = [(f"On fresh procedurally generated diagnostic problems (exact integer answers) the solver's pass rate "
              f"per attempt is {rate:.2f}.")]
    domains, levels, weak = profile.get("by_domain", {}), profile.get("by_difficulty", {}), profile.get("weak", {})
    if weak.get("domains"):
        parts.append("Weakest areas: " + ", ".join(f"{d} ({domains[d]['pass_rate']:.2f})"
                                                    for d in weak["domains"]) + ".")
    sized = {k: v for k, v in levels.items() if v["n_tasks"] >= MIN_GROUP_TASKS and k != "na"}
    if len(sized) > 1:
        parts.append("By difficulty level: " + ", ".join(f"{k} {v['pass_rate']:.2f}"
                                                          for k, v in sorted(sized.items())) + ".")
    classes = profile.get("failures", {}).get("classes", {})
    n_failed = sum(classes.values())
    top = [(c, n) for c, n in sorted(classes.items(), key=lambda kv: (-kv[1], FAILURE_CLASSES.index(kv[0])))
           if n_failed and n / n_failed >= 0.05]
    if top:
        parts.append("Of the failed answers, " + ", ".join(f"{n / n_failed:.0%} {_CLASS_TEXT[c]}" for c, n in top)
                     + ".")
    return " ".join(parts)


def diagnostic_profile(results: Sequence[Any], tasks: Sequence[Any], *, gen: int,
                       generator: str = "") -> dict[str, Any]:
    """The diagnostic part of the profile from `ItemResult`s of the current checkpoint on `tasks`.

    Results of failed requests say nothing about the model: they are counted and left out.
    A result for a task that is not among `tasks` is an error.
    """
    by_id = {t.task_id: t for t in tasks}
    unknown = [r.task_id for r in results if r.task_id not in by_id]
    if unknown:
        raise ValueError(f"{len(unknown)} diagnostic result(s) are for tasks that were not drawn, e.g. {unknown[0]!r}")
    used = [r for r in results if not r.failed]
    rate = _summary(used)["pass_rate"] if used else 0.0

    def grouped(key) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[Any]] = defaultdict(list)
        for r in used:
            groups[key(by_id[r.task_id])].append(r)
        return {k: _summary(v) for k, v in sorted(groups.items())}

    classes = Counter(c for c in (failure_class(r) for r in used) if c is not None)
    profile: dict[str, Any] = {
        "v": PROFILE_VERSION, "kind": "diagnostic", "split": "diag", "gen": gen, "generator": generator,
        "default": not used, "n_tasks": len(by_id), "n_request_failed": len(results) - len(used),
        "overall": _summary(used), "by_domain": grouped(lambda t: t.domain), "by_difficulty": grouped(_difficulty),
        "failures": {"n_attempts": len(used), "n_failed": sum(classes.values()),
                     "classes": {c: classes[c] for c in FAILURE_CLASSES if classes[c]}},
    }
    profile["weak"] = {"domains": _weak(profile["by_domain"], rate),
                       "difficulties": _weak(profile["by_difficulty"], rate)}
    profile["hint"] = hint(profile)
    return profile


def merge(profile: Mapping[str, Any], diagnostic: Mapping[str, Any]) -> dict[str, Any]:
    """The pipeline's profile with the diagnostic part under `"diagnostic"` and its hint appended to
    `hint` and to every per-family hint in `hints` (what the proposer reads)."""
    extra = diagnostic.get("hint", "")
    out = dict(profile)
    out["diagnostic"] = dict(diagnostic)
    out["hint"] = " ".join(p for p in (profile.get("hint", ""), extra) if p)
    if isinstance(profile.get("hints"), Mapping):
        out["hints"] = {k: " ".join(p for p in (v, extra) if p) for k, v in profile["hints"].items()}
    return out
