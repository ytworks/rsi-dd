"""Run a solver over evaluation tasks and score it (docs/PLAN.md §4.9).

Scoring is exact match on the final answer extracted from the last line of the
model's text. A failed or truncated request scores 0 and never aborts the run.
One `ItemResult` is produced per (task, inference seed).

Cost of an item. `out_tokens`, `wall_s` and `n_api_calls` are totals over every model
call the item took: one call here (the single-turn gate), every turn of an episode in the
multi-turn suites of `rsi.eval.multiturn` (tool use, self-revision). `cost_pairs` puts any
of them side by side on the cells both models solved; `rsi.eval.compare` reports the four
measures (accuracy, API calls, generated tokens, time) on the same items.
"""
from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Protocol

from rsi.eval.stats import PairedItem, TokenPair
from rsi.store.schemas import Attempt, InferenceConfig, Role, Task


class Solver(Protocol):
    async def complete(
        self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
        role: Role = Role.student, level: int = 0, ckpt: str = "",
        messages: list[dict] | None = None, tools: list[dict] | None = None,
    ) -> Attempt: ...


@dataclass(frozen=True)
class ItemResult:
    task_id: str
    domain: str
    cluster: str  # generator template id
    difficulty: int | None
    ckpt: str
    seed: int
    correct: bool
    out_tokens: int
    wall_s: float
    truncated: bool = False  # hit the output-token cap
    failed: bool = False  # the request raised; nothing was generated
    format_violation: bool = False  # completed, but no answer could be extracted
    error: str = ""
    # Totals over every model call of the item (fields added later: a result file written before
    # them reads as one call without tools, which is what the single-turn gate made).
    n_api_calls: int = 1  # model requests, including a request that failed
    n_tool_calls: int = 0  # tool calls the episode executed (rsi.eval.multiturn tool-use suite)
    # The scorer's flags of a benchmark answer (statuses only: e.g. wrong_source, missing_citation,
    # procedure:order_violated), so grounding and tool correctness are reported beside the solve rate.
    flags: tuple[str, ...] = ()

    credit: float | None = None
    component_scores: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.credit is None:
            object.__setattr__(self, "credit", float(self.correct))
        if not 0 <= self.credit <= 1:
            raise ValueError("invalid item credit")
        if not isinstance(self.flags, tuple):
            object.__setattr__(self, "flags", tuple(self.flags))


_BOXED = re.compile(r"\\boxed\s*\{")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_ANSWER_PREFIX = re.compile(r"^(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:=]?\s*", re.IGNORECASE)


def _last_boxed(text: str) -> str | None:
    matches = list(_BOXED.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth, i = 1, start
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[start : i - 1] if depth == 0 else None


def _clean(s: str) -> str:
    s = s.replace("\u2212", "-").replace("\u2009", "").replace("\u202f", "").replace("\u00a0", " ")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[,;!: ]", "", s)  # LaTeX spacing
    s = s.replace("{,}", ",")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # thousands separators
    return re.sub(r"[*_`$]", "", s).strip()


def _answer_region(text: str) -> str | None:
    """The part of the output that states the answer: last \\boxed{} of the last line, else the last line."""
    lines = [ln for ln in text.splitlines() if any(ch.isalnum() for ch in ln)]  # skips ``` and $$ fences
    if not lines:
        return None
    boxed = _last_boxed(lines[-1])
    return _clean(boxed if boxed is not None else lines[-1])


def extract_int(text: str) -> int | None:
    """Final integer answer of a model output, or None if there is none.

    Takes the last number on the last non-empty line; commas, markdown emphasis,
    `$...$` and `\\boxed{...}` are tolerated. A non-integral decimal is not an answer.
    """
    region = _answer_region(text)
    if region is None:
        return None
    nums = _NUMBER.findall(region)
    if not nums:
        return None
    last = nums[-1]
    if "." in last:
        whole, frac = last.split(".")
        if set(frac) != {"0"}:
            return None
        last = whole
    return int(last)


def extract_str(text: str) -> str | None:
    """Final short-string answer: the cleaned last line, case-folded, without an 'Answer:' lead-in."""
    region = _answer_region(text)
    if region is None:
        return None
    out = " ".join(_ANSWER_PREFIX.sub("", region).rstrip(".").split()).casefold()
    return out or None


def score(text: str, verifier_spec: dict[str, Any]) -> tuple[bool, bool]:
    """Return (correct, format_violation) for an `exact` verifier spec."""
    if verifier_spec.get("type") != "exact":
        raise ValueError(f"harness only scores 'exact' specs, got {verifier_spec.get('type')!r}")
    expected = verifier_spec["answer"]
    if isinstance(expected, bool) or not isinstance(expected, (int, str)):
        raise ValueError("exact answer must be an int or a short string")
    if isinstance(expected, int):
        got = extract_int(text)
        return got is not None and got == expected, got is None
    got_s = extract_str(text)
    return got_s is not None and got_s == " ".join(expected.split()).casefold(), got_s is None


async def evaluate(
    solver: Solver,
    tasks: list[Task],
    config: InferenceConfig,
    seeds: list[int],
    ckpt: str,
    *,
    concurrency: int = 256,
) -> list[ItemResult]:
    """Score `solver` on every (task, seed). Results are ordered by task, then seed.

    The same `seeds` must be used for the candidate and the parent so that the
    comparison is paired. Tasks with a non-`exact` verifier spec are rejected
    up front; failures of individual requests are recorded, not raised.
    """
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and distinct")
    if len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("duplicate task_id")
    for t in tasks:
        if t.verifier_spec.get("type") != "exact":
            raise ValueError(f"task {t.task_id}: harness only scores 'exact' specs")
    sem = asyncio.Semaphore(concurrency)

    async def one(task: Task, seed: int) -> ItemResult:
        spec = task.verifier_spec
        base = dict(
            task_id=task.task_id, domain=task.domain, cluster=str(spec.get("template", task.kind)),
            difficulty=spec.get("difficulty"), ckpt=ckpt, seed=seed,
        )
        try:
            async with sem:
                att = await solver.complete(task_id=task.task_id, prompt=task.prompt, config=config, seed=seed,
                                            role=Role.student, level=0, ckpt=ckpt)
            truncated = att.out_tokens >= config.max_tokens
            correct, violation = score(att.text, spec)
            return ItemResult(**base, correct=correct and not truncated, out_tokens=att.out_tokens,
                              wall_s=att.wall_s, truncated=truncated, format_violation=violation and not truncated,
                              n_api_calls=max(att.n_api_calls, 1))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - one bad request must not sink the run
            return ItemResult(**base, correct=False, out_tokens=0, wall_s=0.0, failed=True,
                              error=f"{type(e).__name__}: {e}"[:300])

    return list(await asyncio.gather(*[one(t, s) for t in tasks for s in seeds]))


def _index(results: list[ItemResult], who: str) -> dict[str, dict[int, ItemResult]]:
    out: dict[str, dict[int, ItemResult]] = defaultdict(dict)
    for r in results:
        if r.seed in out[r.task_id]:
            raise ValueError(f"{who}: duplicate result for task {r.task_id} seed {r.seed}")
        out[r.task_id][r.seed] = r
    return out


def _aligned(cand: list[ItemResult], parent: list[ItemResult]):
    """Yield (cand results, parent results) per task, seeds in the same order."""
    ci, pi = _index(cand, "candidate"), _index(parent, "parent")
    if ci.keys() != pi.keys():
        raise ValueError("candidate and parent were not evaluated on the same tasks")
    for task_id in ci:
        if ci[task_id].keys() != pi[task_id].keys():
            raise ValueError(f"task {task_id}: candidate and parent used different seeds")
        seeds = sorted(ci[task_id])
        yield [ci[task_id][s] for s in seeds], [pi[task_id][s] for s in seeds]


def pair(cand_results: list[ItemResult], parent_results: list[ItemResult], metric: str = "correct") -> list[PairedItem]:
    """Pair results by (task, seed) for `paired_bounds`.

    `metric` is a boolean field of `ItemResult`; the default compares accuracy.
    Raises ValueError unless both models cover exactly the same tasks and seeds.
    """
    return [
        PairedItem(
            domain=c[0].domain, cluster=c[0].cluster,
            cand=tuple(float(getattr(r, metric)) for r in c),
            parent=tuple(float(getattr(r, metric)) for r in p),
        )
        for c, p in _aligned(cand_results, parent_results)
    ]


COST_METRICS = ("out_tokens", "n_api_calls", "wall_s")  # what an item cost, over all of its model calls


def cost_pairs(cand_results: list[ItemResult], parent_results: list[ItemResult],
               metric: str = "out_tokens") -> list[TokenPair]:
    """`metric` (one of `COST_METRICS`) on the (task, seed) cells that both models solved, summed
    per task: the cost "until solved" of both, on the same solved cells. For
    `rsi.eval.stats.token_reduction_bound`, which reads any non-negative cost."""
    if metric not in COST_METRICS:
        raise ValueError(f"unknown cost metric {metric!r}; one of {COST_METRICS}")
    out = []
    for c, p in _aligned(cand_results, parent_results):
        both = [(rc, rp) for rc, rp in zip(c, p) if rc.correct and rp.correct]
        if both:
            out.append(TokenPair(c[0].domain, c[0].cluster,
                                 float(sum(getattr(rc, metric) for rc, _ in both)),
                                 float(sum(getattr(rp, metric) for _, rp in both))))
    return out


def token_pairs(cand_results: list[ItemResult], parent_results: list[ItemResult]) -> list[TokenPair]:
    """Output tokens on the (task, seed) cells that both models solved, summed per task."""
    return cost_pairs(cand_results, parent_results, "out_tokens")
