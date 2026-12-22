"""Results of identical conditions are produced once (dev instruction 2/2 item 2; rsi/orchestrator/fork.py):
a run whose generation was started under the same pre-training conditions takes ANALYZE..SELECT over from a
sibling run, computes TRAIN onwards itself, and counts the shared GPU time once in the experiment's ledger."""
import importlib.util
import json
from pathlib import Path

import pytest

from rsi.orchestrator import ledger
from rsi.orchestrator.fork import ForkRefused, fork_pretrain
from rsi.orchestrator.state_machine import PRETRAIN_STATES, GenStatus, gen_dir, pretrain_key

REPO = Path(__file__).resolve().parents[2]


def orch():
    spec = importlib.util.spec_from_file_location("_orch_fork", REPO / "tests" / "unit" / "test_orchestrator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def with_train(strategy, **params):
    t = strategy.train
    return strategy.model_copy(update={"train": t.model_copy(update={"params": {**t.params, **params}})})


def test_a_sibling_with_the_same_pretraining_conditions_takes_over_analyze_to_select(tmp_path):
    mod = orch()
    a, fa = mod.make(tmp_path / "pipeline" / "X-sft-s0")
    res_a = a.run(0)
    assert res_a.status in (GenStatus.promoted, GenStatus.rejected)
    other = with_train(mod.STRATEGY, loss="opsd")  # differs only after SELECT
    assert pretrain_key(other) == pretrain_key(mod.STRATEGY) and other.strategy_id != mod.STRATEGY.strategy_id
    b, fb = mod.make(tmp_path / "pipeline" / "X-opsd-s0", strategy=other)
    m = b.start(0)
    counts = fork_pretrain(a.root, b.root, 0, m, src_run="X-sft-s0")
    assert counts["executions"] >= len(PRETRAIN_STATES) and {"task", "attempt", "verdict", "experience"} <= set(counts)
    res_b = b.run(0)
    ran = {e.state.value for e in res_b.executions if e.ran}
    assert not ran & set(PRETRAIN_STATES) and "TRAIN" in ran  # nothing before TRAIN computed again
    assert all(fb.calls[s] == 0 for s in PRETRAIN_STATES) and fb.calls["TRAIN"] >= 1 and fa.calls["SELECT"] >= 1
    # the same envelopes (outputs) as the source's, and the copy is idempotent
    src = {(s, h): r for s, h, r in a.registry.done_states(0) if s in PRETRAIN_STATES}
    dst = {(s, h): r for s, h, r in b.registry.done_states(0) if s in PRETRAIN_STATES}
    assert src == dst
    assert fork_pretrain(a.root, b.root, 0, m, src_run="X-sft-s0")["task"] == 0
    # ledgers: the destination keeps the shared lines (logical cost), the experiment counts them once
    lines = [json.loads(x) for x in (gen_dir(b.root, 0) / "budget.jsonl").read_text().splitlines() if x.strip()] \
        if (gen_dir(b.root, 0) / "budget.jsonl").is_file() else []
    shared = [x for x in lines if x.get("shared_from") == "X-sft-s0"]
    assert all(x["state"] in PRETRAIN_STATES for x in shared)
    spent = ledger.run_spent(tmp_path, "X-opsd-s0")
    assert spent.shared_gpu_s == pytest.approx(sum(float(x["gpu_s"]) for x in shared))
    assert all(not x.get("shared_from") for x in ledger.collect_lines(tmp_path))
    assert len(ledger.collect_lines(tmp_path, include_shared=True)) == len(ledger.collect_lines(tmp_path)) + len(shared)


def test_other_conditions_are_refused_and_computed(tmp_path):
    mod = orch()
    a, _ = mod.make(tmp_path / "A")
    a.run(0)
    other = mod.STRATEGY.model_copy(update={"curriculum": mod.STRATEGY.curriculum.model_copy(update={"n_tasks": 7})})
    b, _ = mod.make(tmp_path / "B", strategy=other)
    with pytest.raises(ForkRefused, match="pretrain_key"):
        fork_pretrain(a.root, b.root, 0, b.start(0))
    c, _ = mod.make(tmp_path / "C", version="v2")  # another code version
    with pytest.raises(ForkRefused, match="code_version"):
        fork_pretrain(a.root, c.root, 0, c.start(0))
    d, _ = mod.make(tmp_path / "D")
    with pytest.raises(ForkRefused, match="has no generation 1"):
        fork_pretrain(a.root, d.root, 1, d.start(1))


def test_only_pretraining_artifacts_and_records_of_one_generation_are_imported(tmp_path):
    from rsi.store.schemas import Task

    mod = orch()
    a, _ = mod.make(tmp_path / "A")
    a.run(0)
    a.run(1)
    extra = a.artifacts.put_bytes(b"never referenced")
    a.registry.put(Task(task_id="not-shared", gen=0, domain="arith", kind="k", prompt="irrelevant",
                        verifier_spec={"type": "exact", "answer": 4}, proposer_ckpt="x", seed=0), 0)
    b, _ = mod.make(tmp_path / "B")
    fork_pretrain(a.root, b.root, 0, b.start(0))
    assert not b.artifacts.exists(extra)
    assert "not-shared" not in {t.task_id for t in b.registry.iter_records(Task, 0)}
    for gen in (0, 1):
        for state, _, ref in a.registry.done_states(gen):
            assert b.artifacts.exists(ref) == (gen == 0 and state in PRETRAIN_STATES)


def test_shared_cost_is_logical_only_even_before_first_train_and_on_resume(tmp_path):
    from rsi.orchestrator.budget import Allotment, BudgetLedger, GenerationBudget, Usage

    path = tmp_path / "pipeline" / "dst" / "orchestrator/gen_0000/budget.jsonl"
    book = BudgetLedger(path)
    book.append("STUDENT", "a", Usage(15, 100), key="shared")
    path.write_text(json.dumps({**book.entries()[0], "shared_from": "src"}) + "\n")
    entry = ledger.PlanEntry("dst/s0", "generation", seed=0, run="dst")
    budget = GenerationBudget(Allotment(gpu_s=10), {}, book)
    assert ledger.cap_overrides(None, tmp_path, entry, 10)[1].endswith("=10.000")
    first = budget.open("TRAIN", "b")
    assert first.remaining().gpu_s == 10 and first.settled("shared")
    first.settle("own", gpu_s=3)
    assert budget.open("TRAIN", "b").remaining().gpu_s == 7
    assert ledger.cap_overrides(None, tmp_path, entry, 7)[1].endswith("=10.000")
    assert book.total() == Usage(18, 100) and book.total(physical=True) == Usage(3, 0)
