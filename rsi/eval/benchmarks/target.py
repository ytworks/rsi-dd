"""How the owner's benchmark improves the model without its items becoming training data.

A target benchmark reaches the training loop through four narrow channels, each tied to a role
(``roles``: steer / gate / sealed):

``capability_profile``   steer items only. Pass rates, token use and rule-based failure classes
                         per category / difficulty / answer format, in the shape of the
                         pipeline's capability profile, plus a hint for the task proposer that
                         names weak areas by their labels and never quotes an item.
``style_references``     steer items only, and only for a benchmark that opted in
                         (``allow_style_references``): a few problem statements as examples of
                         format and style. With the default nothing of a benchmark is ever
                         shown to the model while it writes training tasks.
``promotion_inputs``     gate items only: the benchmark as main promotion evidence (paired
                         bootstrap clustered by the item's cluster, ``rsi.eval.stats``), as a
                         veto (``PublicBenchBound``) or reported only, per benchmark (``use``).
``training_filter``      all items of all roles: self-generated tasks that are near-duplicates
                         of any registered benchmark item are dropped, silently.

``sealed_items`` is the fifth door and leads nowhere automatic: sealed results are reported at
milestones and no decision reads them.

The functions that take results check the role of every item they are given and raise
``RoleViolation`` rather than let a sealed or gate item steer, or a steer item gate.
Nothing here calls a model: results come from ``runner.run_bench`` / ``evaluate_bench``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import rsi.eval.benchmarks as _pkg
from rsi.eval.benchmarks import dedup, plugins
from rsi.eval.benchmarks.base import BenchItem, Benchmark, bench_root
from rsi.eval.benchmarks.runner import public_bench_bound
from rsi.eval.harness import ItemResult, pair
from rsi.eval.promote import PublicBenchBound
from rsi.eval.stats import Bound, paired_bounds

PROFILE_VERSION = 1
MIN_GROUP_TASKS = 5  # a category / difficulty / format is named in the hint only with this many items
MAX_NAMED = 3  # weak areas named in the hint
MAX_SEALED_USES = 4  # PLAN §4.9: the sealed split is for milestones, four at most
SEALED_LEDGER = "sealed_uses.jsonl"
MAIN_DOMAIN_PREFIX = "target:"  # domain of main-evidence results: never collides with a procedural gate domain
UNCATEGORISED = "uncategorised"
MAX_DETAILS = 8  # distinct scorer flags kept per failure class
# The classes of rsi.analyze.failure_taxonomy that a benchmark result can show, in its priority order.
FAILURE_CLASSES: tuple[str, ...] = ("truncated", "timeout", "policy_violation", "runtime_error", "format_violation",
                                    "wrong_answer", "other")
_CLASS_TEXT = {
    "truncated": "were cut off at the length limit", "timeout": "ran out of time when executed",
    "policy_violation": "broke the rules of the task", "runtime_error": "raised an error when executed",
    "format_violation": "were not in the required answer format", "wrong_answer": "were plainly wrong",
    "other": "failed for other reasons",
}
_TIMEOUT_FLAGS = frozenset({"timeout", "wall_timeout", "cpu_limit", "killed:wall_timeout", "killed:cpu_limit"})
_POLICY_FLAGS = frozenset({"protocol_violation", "forbidden_import", "forbidden_name", "forbidden_attr"})
_RUNTIME_FLAGS = frozenset({"runtime_error", "load_error", "sandbox_crash", "worker_crash", "killed"})
_FORMAT_FLAGS = frozenset({"no_answer", "no_code", "parse_error", "syntax_error", "code_too_long"})
# Parts of the pipeline's profile (rsi.analyze.capability) that describe the teacher ladder: a benchmark run has none.
NOT_IN_TARGET_PROFILE: frozenset[str] = frozenset({"ladder", "self_correction", "budget"})


class RoleViolation(ValueError):
    """An item was offered to a channel its role does not allow (e.g. a sealed item to the steering profile)."""


class SealedExhausted(RuntimeError):
    """The sealed role of a benchmark was already used at the allowed number of milestones."""


class FilterUnavailable(RuntimeError):
    """The near-duplicate filter cannot cover a registered benchmark, so nothing may be passed as clean."""


def _name(benchmark: str | Benchmark) -> str:
    name = benchmark.name if isinstance(benchmark, Benchmark) else benchmark
    plugins.get(name)  # unknown names fail here, with the list of registered ones
    return name


# --- role views ----------------------------------------------------------------------

def steer_items(benchmark: str | Benchmark, root: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    """Items that may guide the curriculum and the capability analysis. Empty for a bundled benchmark."""
    return plugins.load_items(_name(benchmark), root, role="steer")


def gate_items(benchmark: str | Benchmark, root: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    """Items that may decide promotion (as main evidence or as a veto, by the benchmark's ``use``)."""
    return plugins.load_items(_name(benchmark), root, role="gate")


def sealed_milestones(benchmark: str | Benchmark, root: str | os.PathLike[str] | None = None) -> list[str]:
    """The milestones at which the sealed role of a benchmark was used, oldest first."""
    name = _name(benchmark)
    path = os.path.join(bench_root(root), SEALED_LEDGER)
    out: list[str] = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if name in rec.get("benchmarks", ()) and rec.get("half") in ("sealed", "all"):
                    label = rec.get("milestone") or f"{rec.get('ckpt', '')}@{rec.get('at', '')}"
                    if label not in out:
                        out.append(label)
    return out


def sealed_items(benchmark: str | Benchmark, root: str | os.PathLike[str] | None = None, *,
                 milestone: str | None = None, max_uses: int | None = MAX_SEALED_USES) -> list[BenchItem]:
    """The report-only items, for the milestone ``milestone`` (a label such as ``"G3"``).

    Every use is written to ``<bench root>/sealed_uses.jsonl`` (the ledger that
    ``scripts/run_public_bench.py --allow-sealed`` also writes). Asking again for the same
    milestone is the same use, so a resumed run does not spend another one; a call without a
    milestone is a use of its own every time. A new use beyond ``max_uses`` raises
    ``SealedExhausted``. The results may be reported; no automated decision may read them.
    """
    name = _name(benchmark)
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if milestone is None:
        milestone = f"unlabelled@{at}.{time.time_ns() % 1_000_000_000:09d}"
    if not isinstance(milestone, str) or not milestone.strip() or "\n" in milestone:
        raise ValueError("milestone must be a non-empty single-line label, e.g. 'G3'")
    items = plugins.load_items(name, root, role="sealed")
    used = sealed_milestones(name, root)
    if milestone not in used:
        if max_uses is not None and len(used) >= max_uses:
            raise SealedExhausted(f"the sealed items of {name!r} were already used at {len(used)} milestone(s) "
                                  f"({', '.join(used)}); the limit is {max_uses}")
        rec = {"at": at, "milestone": milestone, "half": "sealed",
               "benchmarks": [name], "by": "rsi.eval.benchmarks.target.sealed_items"}
        os.makedirs(bench_root(root), exist_ok=True)
        with open(os.path.join(bench_root(root), SEALED_LEDGER), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    return items


# --- capability profile on the steer role ------------------------------------------------

@dataclass(frozen=True)
class _Row:
    result: ItemResult
    item: BenchItem
    flags: tuple[str, ...]


def failure_class(result: ItemResult, flags: Sequence[str] = ()) -> str | None:
    """Rule-based class of a failed answer (None if it passed), from result fields and scorer flags only.

    The first rule that fires, in the order of ``FAILURE_CLASSES``: an answer cut off at the
    length limit was never checked, so it is ``truncated`` and not ``wrong_answer``.
    """
    if result.correct:
        return None
    if result.truncated or "truncated" in flags:
        return "truncated"
    heads = {f.partition(":")[0] for f in flags}
    if _TIMEOUT_FLAGS & set(flags) or "timeout" in heads:
        return "timeout"
    if _POLICY_FLAGS & heads:
        return "policy_violation"
    if _RUNTIME_FLAGS & heads:
        return "runtime_error"
    if result.format_violation or _FORMAT_FLAGS & heads:
        return "format_violation"
    if not flags or "wrong_answer" in heads or "undecided" in heads:
        return "wrong_answer"
    return "other"


def _rows(results: Sequence[Any], items: Sequence[BenchItem]) -> tuple[list[_Row], int]:
    """Results joined with their steer items; (rows without failed requests, number of failed requests)."""
    by_id = {it.item_id: it for it in items}
    if len(by_id) != len(items):
        raise ValueError("duplicate item ids")
    wrong: Counter[str] = Counter(f"{it.benchmark} ({it.role})" for it in items if it.role != "steer")
    if wrong:
        raise RoleViolation("capability_profile takes steer items only; got "
                            + ", ".join(f"{n} item(s) of {k}" for k, n in sorted(wrong.items()))
                            + ". Gate and sealed items must never guide the curriculum")
    rows: list[_Row] = []
    n_failed = n_unknown = 0
    for r in results:
        result = r.result if hasattr(r, "result") else r
        item = by_id.get(result.task_id)
        if item is None:
            n_unknown += 1
            continue
        if result.failed:
            n_failed += 1  # the request raised: it says nothing about the model
            continue
        rows.append(_Row(result, item, tuple(getattr(r, "flags", ()))))
    if n_unknown:
        raise RoleViolation(f"{n_unknown} result(s) are for items that are not among the given steer items")
    return rows, n_failed


def _mean(values: Sequence[float], digits: int = 2) -> float | None:
    return round(sum(values) / len(values), digits) if values else None


def _summary(rows: Sequence[_Row]) -> dict[str, Any]:
    """The keys of the pipeline's group summary (rsi.analyze.capability.group_summary), from results instead
    of attempts. ``loop_rate`` is None: the evaluation side keeps no output text to measure repetition on."""
    by_task: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        by_task[row.result.task_id].append(row.result.correct)
    ps = [sum(v) / len(v) for v in by_task.values()]
    n = max(len(rows), 1)
    return {
        "n_tasks": len(ps), "n_attempts": len(rows),
        "pass_rate": round(sum(r.result.correct for r in rows) / n, 6),
        "truncation_rate": round(sum(r.result.truncated for r in rows) / n, 6),
        "loop_rate": None,
        "mean_tokens": round(sum(r.result.out_tokens for r in rows) / n, 2),
        "mean_tokens_passed": _mean([r.result.out_tokens for r in rows if r.result.correct]),
        "mean_tokens_failed": _mean([r.result.out_tokens for r in rows if not r.result.correct]),
        "mean_wall_s": round(sum(r.result.wall_s for r in rows) / n, 3),
        "mean_p_s": round(sum(ps) / len(ps), 6) if ps else None,
        "frac_always_solved": round(sum(p == 1.0 for p in ps) / len(ps), 6) if ps else None,
        "frac_never_solved": round(sum(p == 0.0 for p in ps) / len(ps), 6) if ps else None,
    }


def _label(value: Any, default: str) -> str:
    """A group label that is safe to print: one short line, or the default."""
    s = "" if value is None else str(value).strip()
    return s if s and len(s) <= 64 and s.isprintable() else default


def _category(item: BenchItem) -> str:
    return _label(item.meta.get("category") or item.meta.get("domain"), item.benchmark)


def _difficulty(item: BenchItem) -> str:
    return _label(item.meta.get("difficulty", item.difficulty), "na")


def _kind(item: BenchItem) -> str:
    return _label(item.meta.get("format"), item.benchmark)


def _band_key(label: str) -> tuple[int, float, str]:
    """Difficulty labels in a natural order: easy < medium < hard, numbers by value, anything else last."""
    if label in ("easy", "medium", "hard"):
        return 0, float(("easy", "medium", "hard").index(label) + 1), label
    try:
        return 0, float(label), label
    except ValueError:
        return 1, 0.0, label


def _grouped(rows: Sequence[_Row], key: Callable[[BenchItem], str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[_Row]] = defaultdict(list)
    for row in rows:
        groups[key(row.item)].append(row)
    return {k: _summary(v) for k, v in sorted(groups.items())}


def _failures(rows: Sequence[_Row], n_request_failed: int) -> dict[str, Any]:
    """The failure summary of the pipeline's profile (classes, per family = benchmark, per kind), plus per
    category. ``details`` counts the scorer flags behind each class: status words, never model output."""
    failed = [(r, failure_class(r.result, r.flags)) for r in rows if not r.result.correct]

    def classes(sub: Sequence[tuple[_Row, str | None]]) -> dict[str, int]:
        count = Counter(c for _, c in sub)
        return {c: count[c] for c in FAILURE_CLASSES if count[c]}

    def split(key: Callable[[BenchItem], str]) -> dict[str, dict[str, int]]:
        groups: dict[str, list[tuple[_Row, str | None]]] = defaultdict(list)
        for row, c in failed:
            groups[key(row.item)].append((row, c))
        return {k: classes(v) for k, v in sorted(groups.items())}

    details: dict[str, Counter[str]] = defaultdict(Counter)
    for row, c in failed:
        for flag in row.flags:
            details[c][_label(flag, "flag")] += 1
    return {"n_attempts": len(rows), "n_failed": len(failed), "classes": classes(failed),
            "by_family": split(lambda it: it.benchmark), "by_kind": split(_kind), "by_domain": split(_category),
            "details": {c: dict(cnt.most_common(MAX_DETAILS)) for c, cnt in sorted(details.items())},
            "n_request_failed": n_request_failed}


def _weak(groups: Mapping[str, Mapping[str, Any]], overall_rate: float) -> list[str]:
    """Labels of the groups below the overall pass rate, weakest first; only groups with enough items."""
    sized = [(v["pass_rate"], k) for k, v in groups.items() if v["n_tasks"] >= MIN_GROUP_TASKS]
    if len(sized) < 2:
        return []
    return [k for rate, k in sorted(sized) if rate < overall_rate][:MAX_NAMED]


def capability_hint(profile: Mapping[str, Any]) -> str:
    """The text for the task proposer: where the solver is weak, in labels and numbers only.

    Assembled by a fixed template from the profile's tables. It contains category, difficulty
    and format labels, pass rates and failure classes; no prompt, answer or id of any item.
    Labels shared by fewer than ``MIN_GROUP_TASKS`` items are not named.
    """
    overall = profile.get("overall", {})
    if profile.get("default") or not overall.get("n_attempts"):
        return ""
    rate = overall["pass_rate"]
    parts = [("On held-out tasks of the kind the solver is meant to get better at, its pass rate per attempt is "
              f"{rate:.2f}.")]

    def rates(groups: Mapping[str, Mapping[str, Any]], names: Sequence[str]) -> str:
        return ", ".join(f"{k} ({groups[k]['pass_rate']:.2f})" for k in names)

    domains, kinds, bands = profile.get("by_domain", {}), profile.get("by_kind", {}), profile.get("by_difficulty", {})
    weak = profile.get("weak", {})
    if weak.get("domains"):
        parts.append(f"Weakest areas: {rates(domains, weak['domains'])}.")
        strong = [k for r, k in sorted(((v["pass_rate"], k) for k, v in domains.items()
                                        if v["n_tasks"] >= MIN_GROUP_TASKS), reverse=True) if r > rate][:2]
        if strong:
            parts.append(f"Strongest: {rates(domains, strong)}.")
    sized_bands = {k: v for k, v in bands.items() if v["n_tasks"] >= MIN_GROUP_TASKS and k != "na"}
    if len(sized_bands) > 1:
        ordered = sorted(sized_bands.items(), key=lambda kv: _band_key(kv[0]))
        parts.append("By difficulty: " + ", ".join(f"{k} {v['pass_rate']:.2f}" for k, v in ordered) + ".")
    if weak.get("kinds"):
        parts.append(f"Weakest answer formats: {rates(kinds, weak['kinds'])}.")
    failures = profile.get("failures", {}).get("student", {}).get("classes", {})
    n_failed = sum(failures.values())
    top = [(c, n) for c, n in sorted(failures.items(), key=lambda kv: (-kv[1], FAILURE_CLASSES.index(kv[0])))
           if n_failed and n / n_failed >= 0.05][:3]
    if top:
        parts.append("Of the failed answers, " + ", ".join(f"{n / n_failed:.0%} {_CLASS_TEXT[c]}" for c, n in top)
                     + ".")
    parts.append("Prefer new practice tasks that exercise the weak areas at a level the solver sometimes gets "
                 "right. Write your own tasks: do not try to reproduce or guess the held-out ones.")
    return " ".join(parts)


def default_profile(gen: int = 0) -> dict[str, Any]:
    """The profile when no steer result exists: no measurements and no hint."""
    return {"v": PROFILE_VERSION, "kind": "target_benchmark", "role": "steer", "gen": gen, "source_gen": None,
            "default": True, "benchmarks": {}, "overall": _summary(()), "by_domain": {}, "by_kind": {},
            "by_difficulty": {}, "by_family": {}, "cells": [], "teacher": {"n_tasks": 0, "n_solved": 0},
            "failures": {"student": _failures((), 0), "teacher": _failures((), 0)},
            "weak": {"domains": [], "kinds": [], "difficulties": []}, "hint": "", "hints": {},
            "capability_hint": ""}


def _measured(rows: Sequence[_Row], n_request_failed: int) -> dict[str, Any]:
    """The tables, weak areas and hint of some rows (all of them, or one benchmark's)."""
    cells: dict[tuple[str, str, str, str], list[_Row]] = defaultdict(list)
    for row in rows:
        cells[(row.item.benchmark, _kind(row.item), _category(row.item), _difficulty(row.item))].append(row)
    part: dict[str, Any] = {
        "default": False, "overall": _summary(rows), "by_domain": _grouped(rows, _category),
        "by_kind": _grouped(rows, _kind), "by_difficulty": _grouped(rows, _difficulty),
        "by_family": _grouped(rows, lambda it: it.benchmark),
        "cells": [{"family": family, "kind": kind, "domain": domain, "difficulty": band,
                   **{k: v for k, v in _summary(group).items()
                      if k in ("n_tasks", "n_attempts", "pass_rate", "truncation_rate", "mean_tokens",
                               "mean_wall_s", "mean_p_s")}}
                  for (family, kind, domain, band), group in sorted(cells.items())],
        "failures": {"student": _failures(rows, n_request_failed), "teacher": _failures((), 0)},
    }
    rate = part["overall"]["pass_rate"]
    part["weak"] = {"domains": _weak(part["by_domain"], rate), "kinds": _weak(part["by_kind"], rate),
                    "difficulties": _weak(part["by_difficulty"], rate)}
    part["hint"] = capability_hint(part)
    return part


def capability_profile(results: Sequence[Any], items: Sequence[BenchItem], *, gen: int = 0) -> dict[str, Any]:
    """Capability profile of a model on the steer items of the target benchmark(s).

    ``results`` are ``ItemResult``s (``runner.evaluate_bench``) or ``Scored`` (``runner.run_bench``;
    its flags give finer failure classes) of the model on ``items``, any number of inference
    seeds per item. ``items`` must all have the steer role: a gate or sealed item, or a result
    for an item that is not listed, raises ``RoleViolation``.

    The dict has the shape of the pipeline's profile (``rsi.analyze.capability``): ``overall``,
    ``by_domain`` (the item's category), ``by_kind`` (its answer format), ``by_difficulty``,
    ``by_family`` (the benchmark), ``cells``, ``teacher``, ``failures`` and ``hint`` / ``hints``
    (overall, and per benchmark), with the same group summary and failure class names. It has
    no ``ladder``, ``self_correction`` or ``budget`` (``NOT_IN_TARGET_PROFILE``), and adds
    ``benchmarks``, ``weak`` and ``capability_hint`` (the same text as ``hint``). Requests that
    failed are counted in ``failures.student.n_request_failed`` and otherwise ignored.
    """
    rows, n_request_failed = _rows(results, items)
    if not rows:
        empty = default_profile(gen)
        empty["failures"]["student"]["n_request_failed"] = n_request_failed
        return empty
    names = sorted({row.item.benchmark for row in rows})
    profile: dict[str, Any] = {
        "v": PROFILE_VERSION, "kind": "target_benchmark", "role": "steer", "gen": gen, "source_gen": None,
        "benchmarks": {n: {"use": plugins.policy(n).use, "steer_items": sum(it.benchmark == n for it in items)}
                       for n in names},
        "teacher": {"n_tasks": 0, "n_solved": 0},
        **_measured(rows, n_request_failed),
    }
    profile["hints"] = {n: _measured([r for r in rows if r.item.benchmark == n], 0)["hint"] for n in names}
    profile["capability_hint"] = profile["hint"]
    return profile


def merge_profile(profile: Mapping[str, Any], target_profile: Mapping[str, Any]) -> dict[str, Any]:
    """The pipeline's profile with the target profile under ``"target"`` and its hint appended to ``hint``
    (and to every per-family hint in ``hints``), which is what the proposer reads."""
    extra = target_profile.get("hint", "")
    out = dict(profile)
    out["target"] = dict(target_profile)
    out["hint"] = " ".join(p for p in (profile.get("hint", ""), extra) if p)
    if isinstance(profile.get("hints"), Mapping):
        out["hints"] = {k: " ".join(p for p in (v, extra) if p) for k, v in profile["hints"].items()}
    return out


# --- style references (opt-in) -----------------------------------------------------------

def style_references(benchmark: str | Benchmark, n: int, seed: int = 0, *,
                     root: str | os.PathLike[str] | None = None, max_chars: int = 1500) -> list[str]:
    """Up to ``n`` steer items as examples of format and style for the task proposer.

    Empty unless the benchmark's policy has ``allow_style_references`` (default false): the
    owner must have said that its licence and purpose allow showing items to the model. Only
    the problem statement is rendered, never an answer or a test; gate and sealed items are
    never used. The choice is a pure function of (seed, item ids). Tasks the proposer then
    writes still pass ``training_filter``, so a copy of an example is dropped like any other
    near-duplicate.
    """
    name = _name(benchmark)
    if n <= 0 or not plugins.policy(name).allow_style_references:
        return []
    items = steer_items(name, root)

    def order(it: BenchItem) -> bytes:
        return hashlib.sha256(f"style:{seed}:{it.item_id}".encode()).digest()

    out = []
    for it in sorted(items, key=order)[:n]:
        text = it.source_text.strip()
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + " ..."
        labels = [f"format: {_kind(it)}"]
        if it.meta.get("category"):
            labels.append(f"area: {_category(it)}")
        out.append(f"[{'; '.join(labels)}]\n{text}")
    return out


def style_block(references: Sequence[str]) -> str:
    """The references as one block for a proposer prompt ("" when there are none)."""
    if not references:
        return ""
    body = "\n\n".join(f"Style example {i}:\n{ref}" for i, ref in enumerate(references, 1))
    return ("Examples of the format and style of the tasks the solver is meant to get better at. They show "
            "what such a task looks like; do not copy, paraphrase or solve them, and write tasks of your own.\n\n"
            + body)


# --- promotion evidence on the gate role ---------------------------------------------------

def names_for(use: str, names: Sequence[str] | None = None) -> list[str]:
    """The benchmarks whose policy has this ``use``, among ``names`` (default: every registered one)."""
    if use not in plugins.USES:
        raise ValueError(f"use must be one of {plugins.USES}, got {use!r}")
    return [n for n in (names if names is not None else list(_pkg.BENCHMARKS)) if plugins.policy(n).use == use]


def split_by_use(results: Sequence[ItemResult]) -> dict[str, list[ItemResult]]:
    """Results grouped by the ``use`` of their benchmark (``ItemResult.domain``)."""
    out: dict[str, list[ItemResult]] = {u: [] for u in plugins.USES}
    for r in results:
        out[plugins.policy(r.domain).use].append(r)
    return out


def _check_gate(results: Sequence[ItemResult], items: Sequence[BenchItem], use: str | None, what: str) -> None:
    by_id = {it.item_id: it for it in items}
    for r in results:
        item = by_id.get(r.task_id)
        if item is None:
            raise ValueError(f"{what}: result for {r.task_id!r}, which is not among the given items")
        if item.role != "gate":
            raise RoleViolation(f"{what}: {r.task_id!r} has the role {item.role!r}; only gate items may enter a "
                                "promotion decision")
        if use is not None and plugins.policy(item.benchmark).use != use:
            raise ValueError(f"{what}: benchmark {item.benchmark!r} is configured as use: "
                             f"{plugins.policy(item.benchmark).use}, not {use}")


def as_main_results(results: Sequence[ItemResult], items: Sequence[BenchItem], *, by: str = "benchmark"
                    ) -> list[ItemResult]:
    """Gate results of ``use: main`` benchmarks, relabelled for ``promote.decide``.

    The domain becomes ``target:<stratum or benchmark>`` (``by="benchmark"``) or
    ``target:<benchmark>:<category>`` (``by="category"``: every category then has to pass the
    per-domain guard on its own), and the cluster ``<benchmark>:<cluster>``, so the lists can
    be concatenated with the procedural gate's results, or stand alone, as the main evidence.
    Candidate, parent and best ancestor must be relabelled the same way.
    """
    if by not in ("benchmark", "category"):
        raise ValueError("by must be 'benchmark' or 'category'")
    _check_gate(results, items, "main", "as_main_results")
    by_id = {it.item_id: it for it in items}
    out = []
    for r in results:
        item = by_id[r.task_id]
        if by == "category":
            domain = f"{MAIN_DOMAIN_PREFIX}{item.benchmark}:{_label(item.meta.get('category'), UNCATEGORISED)}"
        else:
            domain = f"{MAIN_DOMAIN_PREFIX}{plugins.get(item.benchmark).stratum or item.benchmark}"
        out.append(dataclasses.replace(r, domain=domain, cluster=f"{item.benchmark}:{item.cluster}"))
    return out


@dataclass(frozen=True)
class MainEvidence:
    """Paired accuracy difference (candidate - reference) on the gate items of the main benchmarks."""

    estimate: float  # macro average over domains
    lower: float  # one-sided lower bound at level alpha
    alpha: float
    per_domain: dict[str, Bound]
    n_items: int
    n_clusters: int

    def passed(self, margin: float = 0.0) -> bool:
        return self.lower > margin


def main_evidence(cand: Sequence[ItemResult], parent: Sequence[ItemResult], items: Sequence[BenchItem], *,
                  alpha: float, n_boot: int = 2000, seed: int = 0, by: str = "benchmark") -> MainEvidence:
    """The main-evidence bound on its own: hierarchical bootstrap of ``stats.paired_bounds`` (the item's
    cluster within its domain, then seeds). Both result sets must cover the same items and seeds."""
    pairs = pair(as_main_results(cand, items, by=by), as_main_results(parent, items, by=by))
    macro, per = paired_bounds(pairs, alpha, n_boot, seed)
    return MainEvidence(macro.estimate, macro.lower, alpha, per, len(pairs),
                        len({(p.domain, p.cluster) for p in pairs}))


def as_public_bound(cand: Sequence[ItemResult], best_ancestor: Sequence[ItemResult], items: Sequence[BenchItem], *,
                    alpha: float, n_boot: int = 2000, seed: int = 0) -> PublicBenchBound:
    """Gate results of ``use: veto`` benchmarks as the veto input of ``promote.decide``.

    ``runner.public_bench_bound``: macro average over strata of (candidate - best ancestor)
    with a one-sided upper bound; the veto fires when the bound is below zero.
    """
    _check_gate(cand, items, "veto", "as_public_bound")
    _check_gate(best_ancestor, items, "veto", "as_public_bound")
    return public_bench_bound(list(cand), list(best_ancestor), alpha=alpha, n_boot=n_boot, seed=seed)


def strictest(*bounds: PublicBenchBound | None) -> PublicBenchBound | None:
    """Of several veto bounds, the one that fires first (lowest upper bound); None when there is none.

    For a veto computed here next to the one of ``rsi.eval.public_veto``: ``decide`` takes one.
    """
    given = [b for b in bounds if b is not None]
    return min(given, key=lambda b: b.upper) if given else None


def report(results: Sequence[ItemResult]) -> dict[str, Any]:
    """Per-benchmark aggregates for a report. Nothing per item."""
    by: dict[str, list[ItemResult]] = defaultdict(list)
    for r in results:
        by[r.domain].append(r)
    return {name: {"use": plugins.policy(name).use, "results": len(v), "items": len({r.task_id for r in v}),
                   "accuracy": round(sum(r.correct for r in v) / len(v), 6),
                   "truncated": sum(r.truncated for r in v), "format_violation": sum(r.format_violation for r in v),
                   "failed": sum(r.failed for r in v),
                   "mean_out_tokens": round(sum(r.out_tokens for r in v) / len(v), 2)}
            for name, v in sorted(by.items())}


@dataclass(frozen=True)
class PromotionInputs:
    """What the target benchmarks contribute to one promotion decision."""

    main_cand: list[ItemResult] = field(repr=False)  # append to the candidate's gate results (or use alone)
    main_parent: list[ItemResult] = field(repr=False)
    main_ancestor: list[ItemResult] | None = field(repr=False)  # None when no best-ancestor results were given
    main: MainEvidence | None  # the main bound on its own (candidate vs parent), for the report
    public_bench: PublicBenchBound | None  # veto: candidate vs best ancestor (vs parent when there is none)
    report: dict[str, Any]  # aggregates of every benchmark, `use: report` included


def promotion_inputs(cand: Sequence[ItemResult], parent: Sequence[ItemResult], items: Sequence[BenchItem], *,
                     best_ancestor: Sequence[ItemResult] | None = None, alpha: float, n_boot: int = 2000,
                     seed: int = 0, by: str = "benchmark") -> PromotionInputs:
    """Split gate results by each benchmark's ``use`` and shape them for ``promote.decide``.

    ``cand`` / ``parent`` / ``best_ancestor`` are the models' results on ``items`` (gate items of
    any registered benchmarks, same inference seeds). ``use: main`` results come back
    relabelled (``as_main_results``), ``use: veto`` results as a ``PublicBenchBound``, and
    ``use: report`` results only in the report.
    """
    parts = {label: split_by_use(res) for label, res in
             (("cand", cand), ("parent", parent), ("ancestor", best_ancestor or ())) }
    for label, res in (("candidate", cand), ("parent", parent), ("best ancestor", best_ancestor or ())):
        _check_gate(res, items, None, f"promotion_inputs ({label})")
    main_cand = as_main_results(parts["cand"]["main"], items, by=by)
    main_parent = as_main_results(parts["parent"]["main"], items, by=by)
    main_ancestor = None if best_ancestor is None else as_main_results(parts["ancestor"]["main"], items, by=by)
    main = None
    if main_cand:
        main = main_evidence(parts["cand"]["main"], parts["parent"]["main"], items, alpha=alpha, n_boot=n_boot,
                             seed=seed, by=by)
    reference = parts["ancestor"]["veto"] if best_ancestor is not None else parts["parent"]["veto"]
    bound = None
    if parts["cand"]["veto"]:
        bound = as_public_bound(parts["cand"]["veto"], reference, items, alpha=alpha, n_boot=n_boot, seed=seed)
    rep = {"candidate": report(cand), "parent": report(parent)}
    if best_ancestor is not None:
        rep["best_ancestor"] = report(best_ancestor)
    return PromotionInputs(main_cand, main_parent, main_ancestor, main, bound, rep)


def expected_power(n_items: int, *, discordance: float = 0.15, alpha: float = 0.05 / 6, power: float = 0.8
                   ) -> dict[str, float]:
    """Planning figures for a gate of ``n_items`` independent items (PLAN §7's approximation).

    ``se``: standard error of the paired accuracy difference when candidate and parent disagree
    on a share ``discordance`` of the items; ``min_detectable_diff``: the true improvement found
    with probability ``power`` by a one-sided test at ``alpha``; ``noninferiority_margin``: the
    margin a candidate that is exactly as good as its parent clears half of the time, i.e. how
    far below zero its lower bound typically lies. Clusters of correlated items and the seeds
    per item change these numbers; measure on real results with ``stats.min_detectable_diff``.
    """
    if n_items < 1 or not 0 < discordance <= 1 or not 0 < alpha < 0.5 or not 0.5 <= power < 1:
        raise ValueError("need n_items >= 1, discordance in (0, 1], alpha in (0, 0.5), power in [0.5, 1)")
    z = NormalDist().inv_cdf
    se = (discordance / n_items) ** 0.5
    return {"se": se, "min_detectable_diff": (z(1 - alpha) + z(power)) * se,
            "noninferiority_margin": z(1 - alpha) * se}


# --- keeping benchmark content out of training data ------------------------------------------

def _squeeze(text: str) -> str:
    return dedup._SPACE.sub("", unicodedata.normalize("NFKC", text)).lower()


@dataclass(frozen=True)
class TrainingIndex:
    """Near-duplicate index over every benchmark item this process can account for: hashes, never text.

    ``is_near`` has the signature of ``dedup.PublicIndex.is_near``, so the index can be passed
    wherever one is taken (``rsi.eval.isolation.filter_training_tasks(tasks, index=...)``).
    """

    parts: tuple[dedup.PublicIndex, ...]
    canaries: tuple[str, ...] = ()  # squeezed marker strings of user benchmarks
    coverage: Mapping[str, int] = field(default_factory=dict)  # benchmark -> documents indexed (counts only)

    def is_near(self, text: str, *, threshold: float = dedup.THRESHOLD,
                min_item_hits: int = dedup.MIN_ITEM_HITS) -> bool:
        if self.canaries:
            squeezed = _squeeze(text)
            if any(c in squeezed for c in self.canaries):
                return True
        return any(p.is_near(text, threshold=threshold, min_item_hits=min_item_hits) for p in self.parts)

    def blocks(self, text: str) -> bool:
        """True if ``text`` must stay out of training data: near a benchmark item, or carrying a canary."""
        return dedup.contains_gpqa_canary(text) or self.is_near(text)


_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: dict[tuple[str, int], TrainingIndex] = {}


def training_index(root: str | os.PathLike[str] | None = None, *, refresh: bool = False) -> TrainingIndex:
    """The index ``training_filter`` uses, covering all items of all roles of

    - the bundled benchmarks that are on disk (``near_public.idx`` when it was built, else the
      adapters' data; a bundled benchmark that was never fetched has nothing to leak);
    - every registered user benchmark: its items when this process can read them, else the
      hashed index written by ``scripts/add_benchmark.py`` (``<bench root>/user_index/``);
    - every other benchmark installed under the bench root, through its hashed index.

    A registered user benchmark that can be covered neither way raises ``FilterUnavailable``.
    Cached per bench root until the registry changes; ``refresh`` rebuilds.
    """
    top = bench_root(root)
    key = (os.path.abspath(top), plugins.registry_version())
    with _INDEX_LOCK:
        if not refresh and key in _INDEX_CACHE:
            return _INDEX_CACHE[key]
    parts: list[dedup.PublicIndex] = []
    coverage: dict[str, int] = {}
    canaries: list[str] = []
    prebuilt = os.path.join(top, dedup.INDEX_FILE)
    if os.path.exists(prebuilt):
        parts.append(dedup.PublicIndex.load(prebuilt))
        coverage["(near_public.idx)"] = len(parts[-1])
    else:
        bundled, counts = dedup.build_public_index(top, sorted(_pkg.BUNDLED))
        parts.append(bundled)
        coverage.update(counts)
    docs: list[tuple[str, str]] = []
    for name in plugins.user_benchmarks():
        bench = plugins.get(name)
        canary = plugins.policy(name).canary
        if canary:
            canaries.append(_squeeze(canary))
        try:
            items = bench.load(root)
        except (FileNotFoundError, PermissionError):
            saved = plugins.index_path(name, top)
            if not os.path.isfile(saved):
                raise FilterUnavailable(
                    f"benchmark {name!r} is registered but neither its data nor its hashed index ({saved}) can be "
                    "read here: training tasks cannot be checked against it. Install it with "
                    "scripts/add_benchmark.py, or make the index readable") from None
            parts.append(dedup.PublicIndex.load(saved))
            coverage[name] = len(parts[-1])
            continue
        mine = plugins.near_docs(items, bench.index_by_cluster)
        docs += mine
        coverage[name] = len(mine)
    if docs:
        parts.append(dedup.PublicIndex.build(docs))
    index_dir = os.path.join(top, plugins.INDEX_DIR)
    for fname in sorted(os.listdir(index_dir)) if os.path.isdir(index_dir) else ():
        name, ext = os.path.splitext(fname)
        if ext != ".idx" or name in coverage:
            continue
        parts.append(dedup.PublicIndex.load(os.path.join(index_dir, fname)))
        coverage[name] = len(parts[-1])
        meta = os.path.join(index_dir, f"{name}.json")
        if os.path.isfile(meta):
            with open(meta, encoding="utf-8") as f:
                canary = json.load(f).get("canary")
            if canary:
                canaries.append(_squeeze(canary))
    index = TrainingIndex(tuple(parts), tuple(dict.fromkeys(canaries)), coverage)
    with _INDEX_LOCK:
        _INDEX_CACHE.clear()  # one bench root per process in practice: keep the latest only
        _INDEX_CACHE[key] = index
    return index


@dataclass(frozen=True)
class Filtered:
    kept: list[Any]  # in input order
    n_in: int
    n_dropped: int  # for the operator's eyes (or the protected store) only: never into a prompt or a task record


def _text_of(task: Any) -> str:
    if isinstance(task, str):
        return task
    if isinstance(task, Mapping):
        return str(task.get("prompt", ""))
    return str(getattr(task, "prompt", ""))


def training_filter(texts: Sequence[Any], *, root: str | os.PathLike[str] | None = None,
                    text_of: Callable[[Any], str] | None = None, index: TrainingIndex | None = None) -> Filtered:
    """The self-generated tasks that may be trained on, and how many were dropped.

    A task is dropped when its text is a near-duplicate of an item of ANY registered benchmark
    in ANY role (steer, gate and sealed alike; see ``training_index``) or carries a benchmark
    canary. SILENT by contract (PLAN §4.9): the result holds the kept tasks and a count, never
    which ones were dropped or why, and nothing is logged, because a visible rejection would
    tell the model which of its own tasks are benchmark items. Callers must treat a dropped
    task exactly like one that was not selected for an ordinary reason, and must keep the
    count away from anything the model reads.

    A task is a string, a mapping with ``"prompt"`` or an object with ``.prompt``; ``text_of``
    overrides that (e.g. to include the answer that would be trained on).
    """
    idx = index if index is not None else training_index(root)
    get = text_of or _text_of
    kept = [t for t in texts if not idx.blocks(get(t))]
    return Filtered(kept, len(texts), len(texts) - len(kept))
