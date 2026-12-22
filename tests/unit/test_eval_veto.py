"""Public-benchmark veto: plan within a request budget, clean skips, the bound for `decide`."""
import asyncio
import json

import pytest

from rsi.eval import public_veto
from rsi.eval.benchmarks import BENCHMARKS, SMALL_STRATUM, runner
from rsi.eval.harness import ItemResult
from rsi.eval.promote import PromotionConfig, decide
from rsi.store.schemas import Attempt, InferenceConfig, Role

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
N_AIME = 40


@pytest.fixture
def root(tmp_path):
    (tmp_path / "aime_2025").mkdir()
    (tmp_path / "aime_2025" / "aime2025-I.jsonl").write_text(
        "".join(json.dumps({"question": f"Toy question {k}: what is {k} + 100?", "answer": str(100 + k)}) + "\n"
                for k in range(1, N_AIME + 1)))
    d = tmp_path / "arc_agi_2" / "evaluation"
    d.mkdir(parents=True)
    for name in ("aaaa0000", "bbbb1111", "cccc2222", "dddd3333", "eeee4444", "ffff5555"):
        (d / f"{name}.json").write_text(json.dumps({"train": [{"input": [[0]], "output": [[1]]}],
                                                    "test": [{"input": [[5]], "output": [[1, 2], [3, 4]]}]}))
    return tmp_path


class Solver:
    """Answers AIME items right unless `wrong(task_id)`; ARC always right; counts calls."""

    def __init__(self, wrong=lambda task_id: False, fail=lambda task_id: False):
        self.wrong, self.fail, self.calls = wrong, fail, []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="", messages=None,
                       tools=None):
        self.calls.append((task_id, seed))
        if self.fail(task_id):
            raise ConnectionError("server gone")
        if task_id.startswith("aime"):
            k = int(task_id.split("-")[-1])
            text = f"\\boxed{{{100 + k + (1 if self.wrong(task_id) else 0)}}}"
        else:
            text = "[[9]]" if self.wrong(task_id) else "[[1, 2], [3, 4]]"
        return Attempt(attempt_id=f"{task_id}:{seed}:{ckpt}", task_id=task_id, ckpt=ckpt, role=role, config=config,
                       level=level, text=text, n_api_calls=1, out_tokens=10, wall_s=0.5, gpu_s=0.5, seed=seed)


def run(cand, anc, plan, **kw):
    kw.setdefault("alpha", 0.05)
    kw.setdefault("n_boot", 300)
    return asyncio.run(public_veto.run(cand, anc, plan, config=CFG, seeds=list(range(plan.seeds_per_item)),
                                       cand_ckpt="cand", ancestor_ckpt="anc", **kw))


def test_plan_takes_the_gate_halves_of_what_is_fetched(root):
    plan = public_veto.plan(str(root), seeds_per_item=1, max_requests=10_000, sandbox_ok=True)
    assert set(plan.items) == {"aime_2025", "arc_agi_2"}
    assert all(it.half == "gate" for it in plan.all_items) and 0 < len(plan.items["aime_2025"]) < N_AIME
    # not on disk: skipped by name, never an error (GPQA is gated; the code benchmarks were not fetched here)
    assert plan.skipped["gpqa_diamond"] == "not fetched"
    assert plan.skipped["livecodebench"] in ("not fetched", "no items in the gate half")
    arc = plan.items["arc_agi_2"]
    assert plan.n_requests == plan.available_requests == 2 * (len(plan.items["aime_2025"])
                                                              + sum(it.n_attempts for it in arc))
    again = public_veto.plan(str(root), seeds_per_item=1, max_requests=10_000, sandbox_ok=True)
    assert [it.item_id for it in again.all_items] == [it.item_id for it in plan.all_items]


def test_plan_thins_every_benchmark_to_the_request_budget_with_a_stable_subset(root):
    full = public_veto.plan(str(root), names=["aime_2025"], max_requests=10_000)
    n = len(full.items["aime_2025"])
    half = public_veto.plan(str(root), names=["aime_2025"], seeds_per_item=2, max_requests=2 * n)
    assert half.n_requests <= 2 * n and half.available_requests == 4 * n and len(half.items["aime_2025"]) == n // 2
    assert {it.item_id for it in half.items["aime_2025"]} <= {it.item_id for it in full.items["aime_2025"]}
    assert [it.item_id for it in public_veto.plan(str(root), names=["aime_2025"], seeds_per_item=2,
                                                  max_requests=2 * n).all_items] == [it.item_id for it in half.all_items]
    tiny = public_veto.plan(str(root), names=["aime_2025"], max_requests=1)
    assert tiny.items == {} and tiny.n_requests == 0 and "budget" in tiny.skipped["aime_2025"]
    with pytest.raises(ValueError, match="unknown benchmark"):
        public_veto.plan(str(root), names=["nope"], max_requests=10)
    with pytest.raises(ValueError, match="positive"):
        public_veto.plan(str(root), max_requests=0)


def test_sandbox_benchmarks_are_skipped_where_there_is_no_sandbox(root):
    plan = public_veto.plan(str(root), max_requests=10_000, sandbox_ok=False)
    for name, bench in BENCHMARKS.items():
        if bench.uses_sandbox:
            assert plan.skipped[name] == "the sandbox is not available here"
    assert set(plan.items) == {"aime_2025", "arc_agi_2"}


def test_nothing_fetched_means_no_bound_and_no_request(tmp_path):
    plan = public_veto.plan(str(tmp_path), max_requests=100, sandbox_ok=True)
    cand, anc = Solver(), Solver()
    out = run(cand, anc, plan)
    assert out.bound is None and out.bound_json() is None and "no public benchmark" in out.reason
    assert not cand.calls and not anc.calls and set(out.public()["skipped"]) == set(BENCHMARKS)
    d = decide(*gate_results(), public_bench=out.bound)
    assert d.check("public_veto").note == "not provided" and d.check("public_veto").passed


def gate_results():
    def rs(ckpt, acc):
        return [ItemResult(task_id=f"t{i}", domain="d", cluster=f"c{i % 6}", difficulty=0, ckpt=ckpt, seed=s,
                           correct=(i % 10) < acc * 10, out_tokens=10, wall_s=1.0) for i in range(120) for s in (0, 1)]
    return rs("cand", 0.9), rs("parent", 0.5)


def test_a_candidate_that_got_worse_on_public_benchmarks_is_vetoed(root):
    plan = public_veto.plan(str(root), max_requests=10_000, sandbox_ok=True)
    cand, anc = Solver(wrong=lambda tid: True), Solver()
    out = run(cand, anc, plan)
    assert out.bound.estimate == -1.0 and out.bound.upper < 0
    assert sorted(cand.calls) == sorted(anc.calls) and len(cand.calls) == plan.n_requests // 2
    d = decide(*gate_results(), public_bench=out.bound, config=PromotionConfig(n_boot=200))
    assert d.check("main").passed and not d.check("public_veto").passed and not d.promote
    pub = out.public()
    assert pub["bound"] == {"estimate": -1.0, "upper": out.bound.upper} and pub["candidate"]["aime_2025"]["accuracy"] == 0
    assert pub["ancestor"]["arc_agi_2"]["accuracy"] == 1 and "task" not in json.dumps(pub)  # aggregates only
    assert set(json.loads(json.dumps(out.bound_json()))) == {"estimate", "upper"}


def test_equal_or_better_candidates_pass_and_small_benchmarks_form_one_stratum(root):
    plan = public_veto.plan(str(root), max_requests=10_000, sandbox_ok=True)
    assert run(Solver(), Solver(), plan).bound.upper >= 0
    better = run(Solver(), Solver(wrong=lambda tid: tid.endswith("-3")), plan)
    assert better.bound.estimate >= 0 and better.bound.upper >= 0
    # AIME, ARC-AGI-2 and GPQA are one stratum (PLAN §4.9-5): failing every ARC item moves the estimate by
    # ARC's share of the pooled items, not by half as two separate strata would
    assert {runner.stratum_of(n) for n in ("aime_2024", "aime_2025", "arc_agi_2", "gpqa_diamond")} == {SMALL_STRATUM}
    arc_bad = run(Solver(wrong=lambda tid: tid.startswith("arc")), Solver(), plan)
    n_arc, n_all = len(plan.items["arc_agi_2"]), len(plan.all_items)
    assert arc_bad.bound.estimate == pytest.approx(-n_arc / n_all)


def test_finished_result_sets_are_reused_and_failures_give_no_verdict(root):
    plan = public_veto.plan(str(root), names=["aime_2025"], max_requests=10_000)
    kept = {}
    cand, anc = Solver(), Solver()
    first = run(cand, anc, plan, load=kept.get, save=kept.__setitem__)
    assert set(kept) == {"cand", "ancestor"} and len(kept["cand"]) == len(plan.all_items)
    cand2, anc2 = Solver(), Solver()
    second = run(cand2, anc2, plan, load=kept.get, save=kept.__setitem__)
    assert not cand2.calls and not anc2.calls and second.bound == first.bound
    kept["cand"] = kept["cand"][:-1]  # an incomplete set is not trusted
    cand3 = Solver()
    run(cand3, Solver(), plan, load=kept.get, save=kept.__setitem__)
    assert len(cand3.calls) == len(plan.all_items)
    kept.clear()
    with pytest.raises(public_veto.VetoIncomplete, match="cand model failed"):
        run(Solver(fail=lambda tid: True), Solver(), plan, load=kept.get, save=kept.__setitem__)
    assert "cand" not in kept
    with pytest.raises(ValueError, match="differs from the plan"):
        asyncio.run(public_veto.run(Solver(), Solver(), plan, config=CFG, seeds=[0, 1], cand_ckpt="c",
                                    ancestor_ckpt="a", alpha=0.05))
