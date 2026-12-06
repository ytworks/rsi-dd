"""REVIEW and GRADE helpers with fake solvers and fake replicas (pure Python)."""
import asyncio
from types import SimpleNamespace

import pytest

from rsi.edit import grading
from rsi.edit.grading import (
    ReplicaAdapters,
    ReviewItem,
    adapter_name,
    check_review_tasks,
    grade_pair,
    load_results,
    load_review,
    review_summary,
    run_review,
    save_results,
    save_review,
)
from rsi.eval.harness import ItemResult
from rsi.eval.holdout_gen import generate
from rsi.store.schemas import Attempt, InferenceConfig, Role, Task

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=100)


def task(i, answer, domain="d", prefix="diag"):
    return Task(task_id=f"{prefix}-{i}", gen=0, domain=domain, kind="tpl", prompt=f"question {i}",
                verifier_spec={"type": "exact", "answer": answer, "template": "tpl", "difficulty": i % 3},
                proposer_ckpt="x", seed=0)


class Solver:
    """Answers `answers[task_id]`; raises for task ids in `broken`."""

    def __init__(self, answers, broken=(), out_tokens=10, full=True):
        self.answers, self.broken, self.out_tokens, self.seen = answers, set(broken), out_tokens, []
        if not full:
            self.complete_full = None

    def _attempt(self, task_id, config, seed, ckpt):
        if task_id in self.broken:
            raise RuntimeError("server error")
        self.seen.append((task_id, seed, ckpt))
        return Attempt(attempt_id=f"{task_id}-{seed}", task_id=task_id, ckpt=ckpt, role=Role.student, config=config,
                       level=0, text=self.answers[task_id], n_api_calls=1, out_tokens=self.out_tokens, wall_s=0.1,
                       gpu_s=0.1, seed=seed)

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="", **_):
        return self._attempt(task_id, config, seed, ckpt)

    async def complete_full(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="", **_):
        return SimpleNamespace(attempt=self._attempt(task_id, config, seed, ckpt), reasoning=f"thinking about {task_id}")


def test_review_keeps_answers_reasoning_and_scores(tmp_path):
    tasks = [task(0, 4), task(1, 7), task(2, 9)]
    solver = Solver({"diag-0": "The answer is\n4", "diag-1": "8", "diag-2": "9"}, broken={"diag-2"})
    items = asyncio.run(run_review(solver, tasks, CFG, [0, 1], "rsi-abc"))
    assert [(it.task_id, it.seed) for it in items] == [(f"diag-{i}", s) for i in range(3) for s in (0, 1)]
    a, b, c = items[0], items[2], items[4]
    assert a.correct and a.answer == "The answer is\n4" and a.reasoning == "thinking about diag-0" and a.expected == "4"
    assert not b.correct and not b.failed and b.answer == "8" and b.difficulty == 1
    assert c.failed and not c.correct and c.answer == "" and c.out_tokens == 0
    assert a.reasoning_effort == 0.7 and a.prompt == "question 0"
    assert {s[2] for s in solver.seen} == {"rsi-abc"}

    save_review(tmp_path / "r" / "review.jsonl", items)
    assert load_review(tmp_path / "r" / "review.jsonl") == items


def test_review_marks_truncated_answers_incorrect_and_works_without_complete_full():
    solver = Solver({"diag-0": "4"}, out_tokens=100, full=False)  # hit max_tokens
    (it,) = asyncio.run(run_review(solver, [task(0, 4)], CFG, [5], "base"))
    assert it.truncated and not it.correct and it.reasoning == ""


def test_review_refuses_evaluation_items_and_bad_input():
    with pytest.raises(ValueError, match="gate / sealed"):
        check_review_tasks([task(0, 1), task(1, 1, prefix="gate")])
    with pytest.raises(ValueError, match="gate / sealed"):
        asyncio.run(run_review(Solver({}), [task(0, 1, prefix="sealed")], CFG, [0], "base"))
    with pytest.raises(ValueError, match="duplicate"):
        check_review_tasks([task(0, 1), task(0, 1)])
    with pytest.raises(ValueError, match="seeds"):
        asyncio.run(run_review(Solver({}), [task(0, 1)], CFG, [0, 0], "base"))
    t = task(0, 1)
    bad = t.model_copy(update={"verifier_spec": {"type": "exec"}})
    with pytest.raises(ValueError, match="exact"):
        asyncio.run(run_review(Solver({}), [bad], CFG, [0], "base"))
    # the real generator's diag split passes, its gate split does not
    check_review_tasks(generate("diag", 1, 1))
    with pytest.raises(ValueError):
        check_review_tasks(generate("gate", 1, 1)[:3])


def item(i, correct, **kw):
    base = {"task_id": f"diag-{i}", "domain": "alg" if i % 2 else "nt", "kind": "tpl", "difficulty": i % 3, "seed": 0,
            "prompt": "p" * 50, "answer": "a" * 30, "reasoning": "", "correct": correct, "truncated": False,
            "failed": False, "out_tokens": 100 if correct else 300, "reasoning_effort": 0.7, "expected": "42"}
    return ReviewItem(**{**base, **kw})


def test_review_summary_counts_and_examples():
    items = [item(0, True), item(1, True), item(2, False, truncated=True), item(3, False), item(4, False, failed=True, answer=""),
             item(5, True)]
    s = review_summary(items, n_examples=1, example_chars=20)
    assert (s["n"], s["n_correct"], s["n_incorrect"], s["accuracy"]) == (6, 3, 3, 0.5)
    assert s["by_domain"] == {"alg": {"n": 3, "accuracy": 0.6667}, "nt": {"n": 3, "accuracy": 0.3333}}
    assert s["by_difficulty"]["2"] == {"n": 2, "accuracy": 0.5}
    assert s["incorrect_breakdown"] == {"truncated": 1, "failed": 1, "wrong_answer": 1}
    assert s["mean_out_tokens"] == {"correct": 100, "incorrect": 300}
    assert [e["outcome"] for e in s["examples"]] == ["cut off at the output limit", "correct"]
    assert "[...]" in s["examples"][0]["problem"] and len(s["examples"][0]["problem"]) < 40
    empty = review_summary([])
    assert empty["n"] == 0 and empty["accuracy"] is None and empty["examples"] == []
    assert ReviewItem.from_dict({**items[0].__dict__}) == items[0]
    with pytest.raises(ValueError):
        ReviewItem.from_dict({**items[0].__dict__, "gate_answer": 1})


def res(i, correct, seed=0, domain="d", ckpt="c", **kw):
    return ItemResult(task_id=f"t{i}", domain=domain, cluster=f"tpl{i % 4}", difficulty=None, ckpt=ckpt, seed=seed,
                      correct=correct, out_tokens=5, wall_s=0.0, **kw)


def test_grade_is_the_paired_macro_difference(tmp_path):
    parent = [res(i, i % 2 == 0, s, "a" if i < 10 else "b") for i in range(20) for s in (0, 1)]
    cand = [res(i, i % 2 == 0 or i < 4, s, "a" if i < 10 else "b") for i in range(20) for s in (0, 1)]
    g = grade_pair(cand, parent, alpha=0.05, n_boot=200)
    assert g.per_domain == {"a": pytest.approx(0.2), "b": pytest.approx(0.0)} and g.delta == pytest.approx(0.1)
    assert g.lower <= g.delta and (g.n_items, g.n_seeds) == (20, 2)
    assert g.acc_parent == 0.5 and g.acc_candidate == pytest.approx(0.6)
    assert grading.Grade.from_dict(g.to_dict()) == g

    same = grade_pair(parent, parent, n_boot=50)
    assert same.delta == 0.0 and same.lower == 0.0  # identical results: an exact tie, never "positive"
    worse = grade_pair(parent, cand, n_boot=50)
    assert worse.delta == pytest.approx(-0.1) and worse.lower < 0

    with pytest.raises(ValueError):  # different items
        grade_pair(cand[:-2], parent)
    with pytest.raises(ValueError):  # different seeds
        grade_pair([res(0, True, 0)], [res(0, True, 1)])

    save_results(tmp_path / "x" / "r.jsonl", cand)
    assert load_results(tmp_path / "x" / "r.jsonl") == cand


def test_failed_requests_count_against_the_candidate():
    parent = [res(i, True) for i in range(8)]
    cand = [res(i, False, failed=True, error="HTTP 500") for i in range(8)]
    g = grade_pair(cand, parent, n_boot=50)
    assert g.delta == -1.0 and g.detail["candidate_failed"] == 8 and g.detail["parent_failed"] == 0


class Replicas:
    def __init__(self, urls, loaded=()):
        self.models = {u: ["base", *loaded] for u in urls}
        self.posts = []

    def list(self, url):
        return list(self.models[url])

    def post(self, url, endpoint, body):
        self.posts.append((url, endpoint, body["lora_name"]))
        if endpoint == "load_lora_adapter":
            self.models[url].append(body["lora_name"])
        else:
            self.models[url].remove(body["lora_name"])


def test_adapters_are_loaded_on_every_replica_under_their_own_prefix():
    urls = ["http://a/v1", "http://b/v1/"]
    fake = Replicas([u.rstrip("/") for u in urls], loaded=("rsi-0123456789abcdef", "swe-old"))
    ra = ReplicaAdapters(urls, models=fake.list, post=fake.post)
    name = adapter_name("f" * 64)
    assert name == "swe-" + "f" * 16
    ra.load(name, "/ckpt/x")
    ra.load(name, "/ckpt/x")  # already there: nothing is posted again
    assert fake.posts == [("http://a/v1", "load_lora_adapter", name), ("http://b/v1", "load_lora_adapter", name)]
    ra.unload(name)
    assert all(name not in m for m in fake.models.values())
    with pytest.raises(ValueError):
        ra.unload("rsi-0123456789abcdef")  # the pipeline's adapters are not ours to remove
    with pytest.raises(ValueError):
        ra.load("candidate", "/ckpt/x")
    assert ra.unload_all() == ["swe-old"]
    assert all(m == ["base", "rsi-0123456789abcdef"] for m in fake.models.values())
    with pytest.raises(ValueError):
        ReplicaAdapters([])


def test_load_fails_loudly_when_the_replica_does_not_list_the_adapter():
    ra = ReplicaAdapters(["http://a/v1"], models=lambda url: ["base"], post=lambda *a: None)
    with pytest.raises(RuntimeError, match="does not list"):
        ra.load("swe-x", "/ckpt/x")


def test_evaluate_model_uses_the_harness_and_closes_the_solver():
    closed = []

    class S(Solver):
        async def aclose(self):
            closed.append(True)

    tasks = [task(0, 4), task(1, 7)]
    made = []

    def make(model):
        made.append(model)
        return S({"diag-0": "4", "diag-1": "0"})

    out = asyncio.run(grading.evaluate_model(make, "swe-abc", tasks, CFG, [0, 1]))
    assert made == ["swe-abc"] and closed == [True]
    assert [(r.task_id, r.seed, r.correct, r.ckpt) for r in out] == [
        ("diag-0", 0, True, "swe-abc"), ("diag-0", 1, True, "swe-abc"),
        ("diag-1", 0, False, "swe-abc"), ("diag-1", 1, False, "swe-abc")]
