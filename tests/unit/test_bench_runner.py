"""Public-benchmark runner: results as ItemResult, paired statistics and the public veto bound."""
import gzip
import json

import pytest

from rsi.eval.benchmarks import aime, arc_agi2, evalplus
from rsi.eval.benchmarks.runner import attempt_seed, evaluate_bench, public_bench_bound, run_bench, summarize
from rsi.eval.harness import ItemResult, pair
from rsi.eval.promote import PromotionConfig, decide
from rsi.store.schemas import Attempt, InferenceConfig, Role

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
GRID = [[1, 2], [3, 4]]
HE_TASK = {
    "task_id": "HumanEval/0", "prompt": 'def add(a, b):\n    """ Add two numbers.\n    """\n', "entry_point": "add",
    "canonical_solution": "    return a + b\n", "base_input": [[1, 2]], "plus_input": [[-1, 1], [10, 5]], "atol": 0,
}


@pytest.fixture
def root(tmp_path):
    (tmp_path / "aime_2025").mkdir()
    (tmp_path / "aime_2025" / "aime2025-I.jsonl").write_text(
        "".join(json.dumps({"question": f"Toy question {k}: what is {k} + 100?", "answer": str(100 + k)}) + "\n"
                for k in range(1, 5)))
    d = tmp_path / "arc_agi_2" / "evaluation"
    d.mkdir(parents=True)
    (d / "aaaa0000.json").write_text(json.dumps({
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[5]], "output": GRID}, {"input": [[6]], "output": [[7]]}]}))
    (tmp_path / "humaneval_plus").mkdir()
    with gzip.open(tmp_path / "humaneval_plus" / "HumanEvalPlus.jsonl.gz", "wt") as f:
        f.write(json.dumps(HE_TASK) + "\n")
    return tmp_path


class FakeSolver:
    """Answers from a table keyed by task id; records every call."""

    def __init__(self, answers, out_tokens=10, fail=()):
        self.answers, self.out_tokens, self.fail, self.calls = answers, out_tokens, set(fail), []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="", messages=None,
                       tools=None):
        self.calls.append((task_id, seed))
        if task_id in self.fail:
            raise RuntimeError("server down")
        text = self.answers.get(task_id, "no idea")
        text = text(seed) if callable(text) else text
        tokens = self.out_tokens(task_id) if callable(self.out_tokens) else self.out_tokens
        return Attempt(attempt_id=f"{task_id}:{seed}", task_id=task_id, ckpt=ckpt, role=role, config=config,
                       level=level, text=text, n_api_calls=1, out_tokens=tokens, wall_s=0.5, gpu_s=0.5, seed=seed)


async def test_results_are_item_results(root):
    items = aime.load_2025(root)
    solver = FakeSolver({"aime_2025/I-1": "\\boxed{101}", "aime_2025/I-2": "\\boxed{999}", "aime_2025/I-3": "hmm"},
                        fail=["aime_2025/I-4"])
    results = await evaluate_bench(solver, items, CFG, [0, 1], "ckptA")
    assert len(results) == 8 and all(isinstance(r, ItemResult) for r in results)
    assert [(r.task_id, r.seed) for r in results] == [(it.item_id, s) for it in items for s in (0, 1)]
    by = {(r.task_id, r.seed): r for r in results}
    r = by[("aime_2025/I-1", 0)]
    assert (r.domain, r.cluster, r.ckpt, r.correct, r.out_tokens, r.wall_s) == \
        ("aime_2025", "2025-I-1", "ckptA", True, 10, 0.5)
    assert not by[("aime_2025/I-2", 1)].correct and not by[("aime_2025/I-2", 1)].format_violation
    assert by[("aime_2025/I-3", 0)].format_violation and not by[("aime_2025/I-3", 0)].correct
    failed = by[("aime_2025/I-4", 0)]
    assert failed.failed and not failed.correct and "server down" in failed.error and failed.out_tokens == 0
    assert sorted(solver.calls) == sorted((it.item_id, s) for it in items for s in (0, 1))


async def test_truncated_output_is_not_scored(root):
    items = aime.load_2025(root)[:1]
    solver = FakeSolver({"aime_2025/I-1": "\\boxed{101}"}, out_tokens=CFG.max_tokens)
    (r,) = await evaluate_bench(solver, items, CFG, [0], "c")
    assert r.truncated and not r.correct and not r.format_violation


async def test_arc_gets_two_attempts_with_distinct_seeds(root):
    items = arc_agi2.load(root)
    first, second = items[0].item_id, items[1].item_id
    solver = FakeSolver({
        first: "[[0, 0], [0, 0]]", f"{first}#attempt1": json.dumps(GRID),  # solved by the second attempt
        second: "[[0]]", f"{second}#attempt1": "[[1]]",  # both wrong
    })
    scored = await run_bench(solver, items, CFG, [3], "c")
    assert [s.result.correct for s in scored] == [True, False]
    assert scored[0].detail["solved_by_attempt"] == 2 and scored[0].result.out_tokens == 20
    assert scored[0].result.wall_s == 1.0 and scored[0].half == items[0].half
    seeds = dict(solver.calls)
    assert seeds[first] == 3 and seeds[f"{first}#attempt1"] == attempt_seed(3, first, 1) != 3
    assert attempt_seed(3, first, 1) == attempt_seed(3, first, 1) != attempt_seed(4, first, 1)
    summary = summarize(scored, items)["arc_agi_2"]
    assert summary["acc"] == 0.5 and summary["official_score"] == 0.5 and summary["items"] == 2

    # one attempt cut off at the token cap: only the other one is scored, and the cap hit is recorded
    cut = FakeSolver({first: json.dumps(GRID), f"{first}#attempt1": json.dumps(GRID)},
                     out_tokens=lambda tid: CFG.max_tokens if tid == first else 5)
    (s,) = await run_bench(cut, items[:1], CFG, [0], "c")
    assert s.result.correct and s.result.truncated and s.detail["attempts"] == 1


async def test_sandbox_benchmark_through_the_runner(root):
    items = evalplus.load_humaneval_plus(root)
    good = FakeSolver({items[0].item_id: "```python\ndef add(a, b):\n    return a + b\n```"})
    bad = FakeSolver({items[0].item_id: "```python\ndef add(a, b):\n    return abs(a) + b\n```"})
    seen = []
    (g,) = await run_bench(good, items, CFG, [0], "good", on_output=lambda it, seed, texts, sc: seen.append(
        (it.item_id, seed, len(texts), sc.correct)))
    (b,) = await run_bench(bad, items, CFG, [0], "bad")
    assert g.result.correct and g.result.domain == "humaneval_plus" and g.detail["base_pass"] is True
    assert not b.result.correct and b.detail["base_pass"] is True and b.flags == ("wrong_answer",)
    assert seen == [(items[0].item_id, 0, 1, True)]
    assert summarize([g, b])["humaneval_plus"]["base_pass"] == 2


async def test_input_validation(root):
    items = aime.load_2025(root)
    with pytest.raises(ValueError, match="seeds"):
        await evaluate_bench(FakeSolver({}), items, CFG, [0, 0], "c")
    with pytest.raises(ValueError, match="duplicate"):
        await evaluate_bench(FakeSolver({}), items + items[:1], CFG, [0], "c")


def results(domain, n, correct, ckpt, seeds=(0, 1, 2)):
    """n items of one benchmark; ``correct(i, seed)`` gives the verdict."""
    return [ItemResult(task_id=f"{domain}/{i}", domain=domain, cluster=f"c{i}", difficulty=None, ckpt=ckpt, seed=s,
                       correct=bool(correct(i, s)), out_tokens=100, wall_s=1.0) for i in range(n) for s in seeds]


def test_public_bench_bound_pools_the_small_benchmarks():
    anc = (results("livecodebench", 40, lambda i, s: i % 2 == 0, "anc")
           + results("aime_2024", 10, lambda i, s: i < 5, "anc")
           + results("arc_agi_2", 30, lambda i, s: i < 15, "anc"))
    cand = (results("livecodebench", 40, lambda i, s: i % 2 == 0, "cand")
            + results("aime_2024", 10, lambda i, s: i < 9, "cand")  # +0.4 on 10 items
            + results("arc_agi_2", 30, lambda i, s: i < 15, "cand"))
    b = public_bench_bound(cand, anc, alpha=0.05, n_boot=500)
    # strata: livecodebench (diff 0) and the pooled small stratum (4 extra items of 40) -> macro = 0.05
    assert b.estimate == pytest.approx((0.0 + 4 / 40) / 2)
    assert b.upper >= b.estimate > 0
    assert len(pair(cand, anc)) == 80  # the same results feed the generic paired statistics


def test_public_bench_bound_veto():
    anc = results("livecodebench", 200, lambda i, s: i % 4 != 0, "anc") + \
        results("arc_agi_2", 60, lambda i, s: i % 2 == 0, "anc")
    same = public_bench_bound(anc, anc, alpha=0.05, n_boot=300)
    assert same.estimate == 0.0 and same.upper == 0.0
    worse = results("livecodebench", 200, lambda i, s: i % 4 != 0 and i % 5 != 0, "cand") + \
        results("arc_agi_2", 60, lambda i, s: i % 2 == 0 and i % 3 != 0, "cand")
    b = public_bench_bound(worse, anc, alpha=0.05, n_boot=300)
    assert b.estimate < 0 and b.upper < 0  # significantly worse: the veto fires
    cfg = PromotionConfig(n_boot=200)
    gate = results("procedural", 300, lambda i, s: True, "cand")
    parent = results("procedural", 300, lambda i, s: i % 3 != 0, "anc")
    assert decide(gate, parent, config=cfg).promote
    vetoed = decide(gate, parent, public_bench=b, config=cfg)
    assert not vetoed.promote and not vetoed.check("public_veto").passed
    assert decide(gate, parent, public_bench=same, config=cfg).promote
    with pytest.raises(ValueError):
        public_bench_bound(worse, anc, alpha=0.7)
    with pytest.raises(ValueError):
        public_bench_bound(worse[:-1], anc, alpha=0.05)  # not the same items and seeds
