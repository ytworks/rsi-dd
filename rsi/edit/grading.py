"""REVIEW and GRADE: the two steps that talk to the served model. Pure Python.

REVIEW  The current model answers a review set once per item and seed; each answer is
        scored with the evaluation harness's exact-match scorer and kept WITH its text,
        because extraction teacher-forces the model on its own answers. The review set
        is the `diag` split (or self-generated tasks); `check_review_tasks` refuses
        gate / sealed items.

GRADE   A candidate adapter and its parent are run on the same hidden items with the
        same seeds through `rsi.eval.harness.evaluate`; the grade is the macro-averaged
        paired difference (`rsi.eval.stats.paired_bounds`) with its one-sided lower
        bound. A candidate is graded once; the caller persists the grade.

`ReplicaAdapters` loads / unloads adapters on running vLLM replicas under the name
prefix `swe-`, which the main pipeline (prefix `rsi-`) never touches. Both share a
replica's `--max-loras` slots, so do not grade on replicas a pipeline run is using.
"""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rsi.eval.harness import ItemResult, Solver, evaluate, pair, score
from rsi.eval.stats import paired_bounds
from rsi.store.schemas import InferenceConfig, Role, Task

ADAPTER_PREFIX = "swe-"
FORBIDDEN_REVIEW_PREFIXES = ("gate-", "sealed-")


@dataclass(frozen=True)
class ReviewItem:
    task_id: str
    domain: str
    kind: str
    difficulty: int | None
    seed: int
    prompt: str
    answer: str           # the model's final text
    reasoning: str        # its reasoning text, when the server returned one
    correct: bool
    truncated: bool
    failed: bool
    out_tokens: int
    reasoning_effort: float
    expected: str = ""    # the known answer (diag items only; shown to the model in the review)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReviewItem:
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown review fields: {sorted(unknown)}")
        return cls(**d)


def check_review_tasks(tasks: Sequence[Task]) -> None:
    """Refuse evaluation items as review material (the program would see statistics of them)."""
    for t in tasks:
        if t.task_id.startswith(FORBIDDEN_REVIEW_PREFIXES):
            raise ValueError(f"task {t.task_id} belongs to a gate / sealed split and must not be reviewed")
    if len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("duplicate task_id in the review set")


async def run_review(solver: Any, tasks: Sequence[Task], config: InferenceConfig, seeds: Sequence[int],
                     ckpt: str, *, concurrency: int = 256) -> list[ReviewItem]:
    """One `ReviewItem` per (task, seed), ordered by task then seed. A failed request is
    recorded as an incorrect item without text; it never aborts the review."""
    check_review_tasks(tasks)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and distinct")
    for t in tasks:
        if t.verifier_spec.get("type") != "exact":
            raise ValueError(f"task {t.task_id}: the review only scores 'exact' specs")
    sem = asyncio.Semaphore(concurrency)
    full = getattr(solver, "complete_full", None)

    async def one(task: Task, seed: int) -> ReviewItem:
        spec = task.verifier_spec
        base = {"task_id": task.task_id, "domain": task.domain, "kind": task.kind,
                "difficulty": spec.get("difficulty"), "seed": seed, "prompt": task.prompt,
                "reasoning_effort": config.reasoning_effort, "expected": str(spec.get("answer", ""))}
        try:
            kw = {"task_id": task.task_id, "prompt": task.prompt, "config": config, "seed": seed,
                  "role": Role.student, "level": 0, "ckpt": ckpt}
            async with sem:
                if full is not None:
                    comp = await full(**kw)
                    att, reasoning = comp.attempt, comp.reasoning or ""
                else:
                    att, reasoning = await solver.complete(**kw), ""
            truncated = att.out_tokens >= config.max_tokens
            correct, _ = score(att.text, spec)
            return ReviewItem(**base, answer=att.text, reasoning=reasoning, correct=correct and not truncated,
                              truncated=truncated, failed=False, out_tokens=att.out_tokens)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - one bad request must not sink the review
            return ReviewItem(**base, answer="", reasoning="", correct=False, truncated=False, failed=True,
                              out_tokens=0)

    return list(await asyncio.gather(*[one(t, s) for t in tasks for s in seeds]))


def save_review(path: str | Path, items: Iterable[ReviewItem]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.writelines(json.dumps(asdict(it), ensure_ascii=False) + "\n" for it in items)
    tmp.replace(path)


def load_review(path: str | Path) -> list[ReviewItem]:
    with open(path) as f:
        return [ReviewItem.from_dict(json.loads(line)) for line in f if line.strip()]


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n // 2] + "\n[...]\n" + text[-(n - n // 2):]


def review_summary(items: Sequence[ReviewItem], *, n_examples: int = 2, example_chars: int = 600) -> dict[str, Any]:
    """What the prompt shows about the review: counts, accuracy by domain and difficulty,
    how the wrong answers failed, and a few clipped examples of each outcome."""
    by_dom: dict[str, list[bool]] = defaultdict(list)
    by_diff: dict[str, list[bool]] = defaultdict(list)
    for it in items:
        by_dom[it.domain].append(it.correct)
        by_diff[str(it.difficulty)].append(it.correct)
    wrong = [it for it in items if not it.correct]
    right = [it for it in items if it.correct]

    def table(groups: dict[str, list[bool]]) -> dict[str, dict[str, Any]]:
        return {k: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)} for k, v in sorted(groups.items())}

    def example(it: ReviewItem) -> dict[str, Any]:
        return {"domain": it.domain, "difficulty": it.difficulty, "problem": _clip(it.prompt, example_chars),
                "your_answer": _clip(it.answer, example_chars) if it.answer else "(no answer)",
                "expected": it.expected, "outcome": "correct" if it.correct else
                ("cut off at the output limit" if it.truncated else "request failed" if it.failed else "wrong")}

    n = len(items)
    return {
        "n": n, "n_correct": len(right), "n_incorrect": len(wrong),
        "accuracy": round(len(right) / n, 4) if n else None,
        "by_domain": table(by_dom), "by_difficulty": table(by_diff),
        "incorrect_breakdown": {"truncated": sum(it.truncated for it in wrong),
                                "failed": sum(it.failed for it in wrong),
                                "wrong_answer": sum(not it.truncated and not it.failed for it in wrong)},
        "mean_out_tokens": {"correct": round(sum(it.out_tokens for it in right) / len(right)) if right else None,
                            "incorrect": round(sum(it.out_tokens for it in wrong) / len(wrong)) if wrong else None},
        "examples": [example(it) for it in wrong[:n_examples]] + [example(it) for it in right[:n_examples]],
    }


# ------------------------------------------------------------------ grading

@dataclass(frozen=True)
class Grade:
    """Candidate minus parent on the same items and seeds. `delta` is the macro average
    over domains of the paired accuracy difference; `lower` its one-sided bound."""

    delta: float
    lower: float | None
    n_items: int
    n_seeds: int
    acc_candidate: float
    acc_parent: float
    per_domain: dict[str, float]
    detail: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Grade:
        return cls(**d)


def grade_pair(cand: list[ItemResult], parent: list[ItemResult], *, alpha: float = 0.05, n_boot: int = 2000,
               boot_seed: int = 0) -> Grade:
    """Paired grade of a candidate against its parent (same tasks, same seeds; anything
    else raises ValueError from `rsi.eval.harness.pair`)."""
    items = pair(cand, parent)
    macro, per = paired_bounds(items, alpha, n_boot, boot_seed)
    n = len(cand)
    return Grade(
        delta=macro.estimate, lower=macro.lower, n_items=len(items), n_seeds=len(items[0].cand),
        acc_candidate=sum(r.correct for r in cand) / n, acc_parent=sum(r.correct for r in parent) / n,
        per_domain={d: b.estimate for d, b in per.items()},
        detail={"alpha": alpha, "n_boot": n_boot,
                "candidate_failed": sum(r.failed for r in cand), "parent_failed": sum(r.failed for r in parent),
                "candidate_truncated": sum(r.truncated for r in cand),
                "parent_truncated": sum(r.truncated for r in parent)},
    )


async def evaluate_model(make_solver: Callable[[str], Solver], model: str, tasks: list[Task],
                         config: InferenceConfig, seeds: list[int], *, concurrency: int = 256) -> list[ItemResult]:
    """`rsi.eval.harness.evaluate` with a solver bound to one served model name."""
    solver = make_solver(model)
    try:
        return await evaluate(solver, tasks, config, seeds, model, concurrency=concurrency)
    finally:
        close = getattr(solver, "aclose", None)
        if close is not None:
            await close()


def save_results(path: str | Path, results: Iterable[ItemResult]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.writelines(json.dumps(asdict(r)) + "\n" for r in results)
    tmp.replace(path)


def load_results(path: str | Path) -> list[ItemResult]:
    with open(path) as f:
        return [ItemResult(**json.loads(line)) for line in f if line.strip()]


# ------------------------------------------------------------------ serving

def adapter_name(adapter_sha256: str) -> str:
    """Name an edit adapter is served under."""
    return f"{ADAPTER_PREFIX}{adapter_sha256[:16]}"


def _http_models(url: str) -> list[str]:
    import httpx

    r = httpx.get(f"{url.rstrip('/')}/models", timeout=30)
    r.raise_for_status()
    return [m["id"] for m in r.json()["data"]]


def _http_post(url: str, endpoint: str, body: dict) -> None:
    import httpx

    r = httpx.post(f"{url.rstrip('/')}/{endpoint}", json=body, timeout=300)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code} from {url}/{endpoint}: {r.text[:300]}")


class ReplicaAdapters:
    """Load and unload `swe-*` adapters on every replica (POST /v1/load_lora_adapter,
    /v1/unload_lora_adapter; docs/compat.md). Adapters with other names are never
    unloaded. The three HTTP functions are injectable for tests."""

    def __init__(self, urls: Sequence[str], *, models: Callable[[str], list[str]] = _http_models,
                 post: Callable[[str, str, dict], None] = _http_post):
        if not urls:
            raise ValueError("no replica URLs")
        self.urls = [u.rstrip("/") for u in urls]
        self._models, self._post = models, post

    def load(self, name: str, serve_path: str) -> None:
        if not name.startswith(ADAPTER_PREFIX):
            raise ValueError(f"edit adapters are served as {ADAPTER_PREFIX}*, got {name!r}")
        for url in self.urls:
            if name not in self._models(url):
                self._post(url, "load_lora_adapter", {"lora_name": name, "lora_path": serve_path})
                if name not in self._models(url):
                    raise RuntimeError(f"{url} does not list {name} after loading it")

    def unload(self, name: str) -> None:
        if not name.startswith(ADAPTER_PREFIX):
            raise ValueError(f"refusing to unload {name!r}: not an edit adapter")
        for url in self.urls:
            if name in self._models(url):
                self._post(url, "unload_lora_adapter", {"lora_name": name})

    def unload_all(self) -> list[str]:
        """Unload every `swe-*` adapter (left over from an interrupted grading run)."""
        gone = set()
        for url in self.urls:
            for name in self._models(url):
                if name.startswith(ADAPTER_PREFIX):
                    self._post(url, "unload_lora_adapter", {"lora_name": name})
                    gone.add(name)
        return sorted(gone)
