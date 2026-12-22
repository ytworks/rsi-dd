"""Generation state machine with fake stages: full run, resume, retry / loop / stop rules."""
import fcntl
import json
import os

import pytest

from rsi.eval.harness import ItemResult
from rsi.orchestrator import state_machine as sm
from rsi.orchestrator.budget import Allotment, GenerationBudget
from rsi.orchestrator.config import RunConfig, StrategySpec, StrategyStore
from rsi.orchestrator.fakes import FakeScript, FakeStages, SimulatedCrash
from rsi.orchestrator.promoter import DecidePromoter, dump_results, load_results
from rsi.orchestrator.stages import STATE_ORDER, PromoteInput, StageContext, State
from rsi.orchestrator.state_machine import (
    BusyError, DriftError, GenerationRunner, GenStatus, compute_input_hash, gen_dir, read_envelope,
    read_manifest,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import CkptStatus, Track, derive_seed

STRATEGY = StrategySpec.model_validate({
    "curriculum": {"n_tasks": 100, "difficulty": 0.6, "fallback_difficulty": 0.3},
    "teacher": {"b_max_tokens": 1000},
    "select": {"min_experiences": 10},
    "train": {"learning_rate": 1e-4},
})
ALL = [s.value for s in STATE_ORDER]


def make(root, script=None, budgets=None, version="v1", strategy=STRATEGY):
    cfg = RunConfig.model_validate({
        "data_root": str(root), "base_model": "tiny", "stage_set": "fake",
        "replicas": {"urls": ["http://127.0.0.1:1/v1"]},
        "inference": {"standard": {"reasoning_effort": "medium", "max_tokens": 64}},
        "gate": {"items_per_domain": 5, "seeds_per_item": 3},
        "budgets": budgets or {}, "strategy": "unused.yaml",
    })
    reg, art = Registry(root), ArtifactStore(root)
    fake = FakeStages(art, StrategyStore(root), script)
    runner = GenerationRunner(config=cfg, strategy=strategy, stages=fake.bundle(), registry=reg, artifacts=art,
                              version=version)
    runner.bootstrap_base()
    return runner, fake


def log(runner, gen=0):
    return [json.loads(x) for x in (gen_dir(runner.root, gen) / "run_log.jsonl").read_text().splitlines()]


def env(runner, res, label):
    return read_envelope(runner.artifacts, res.outputs[label])


# ------------------------------------------------------------------ full run

def test_full_generation_promotes(tmp_path):
    runner, fake = make(tmp_path)
    base = runner.lineage.current(Track.a)
    res = runner.run(0)
    assert res.status == GenStatus.promoted
    assert [e.label for e in res.executions] == ["ANALYZE", "PROPOSE[round=0]", "STUDENT[round=0]",
                                                 "TEACH[round=0]", "VERIFY[round=0]", "SELECT[round=0]",
                                                 "TRAIN[lr_scale=1]", "BUILD", "EVAL", "PROMOTE", "META"]
    assert all(e.ran for e in res.executions) and dict(fake.calls) == {s: 1 for s in ALL}
    assert res.parent_ckpt == base and res.current_ckpt == res.candidate_ckpt != base
    lin = runner.lineage
    assert lin.status(res.candidate_ckpt) == CkptStatus.promoted
    ck = lin.checkpoint(res.candidate_ckpt)
    assert ck.parent_id == base and ck.status == CkptStatus.candidate  # the record itself is never mutated
    assert ck.train_budget_gpu_s == 1.0 and ck.strategy_id == STRATEGY.strategy_id
    # C_std reaches the stages: "medium" is 0.7
    assert env(runner, res, "STUDENT[round=0]")["input"]["inference"]["reasoning_effort"] == 0.7
    ev = env(runner, res, "EVAL")["input"]
    assert len(set(ev["inference_seeds"])) == 3 and ev["best_ancestor_ckpt"] is None


def test_run_log_and_seeds(tmp_path):
    runner, _ = make(tmp_path)
    runner.run(0)
    lines = log(runner)
    assert lines[0]["event"] == "generation_start" and lines[-1]["event"] == "generation_end"
    assert lines[-1]["status"] == "promoted" and "duration_s" in lines[-1]
    assert all("ts" in x for x in lines)
    done = [x for x in lines if x["event"] == "done"]
    assert [x["state"] for x in done] == ALL
    assert all({"duration_s", "output_ref", "input_hash", "gpu_s", "tokens"} <= set(x) for x in done)
    starts = {x["label"]: x["seed"] for x in lines if x["event"] == "start"}
    assert starts["ANALYZE"] == derive_seed(0, "ANALYZE", "")
    assert starts["PROPOSE[round=0]"] == derive_seed(0, "PROPOSE", "round=0")
    assert {x["event"] for x in lines} >= {"candidate_registered", "promoted"}


def test_completed_generation_is_not_rerun(tmp_path):
    runner, _ = make(tmp_path)
    first = runner.run(0)
    runner.registry.close()
    runner2, fake2 = make(tmp_path)
    again = runner2.run(0)
    assert not fake2.calls and not any(e.ran for e in again.executions)
    assert again.outputs == first.outputs and again.status == first.status
    assert again.current_ckpt == first.current_ckpt
    assert len(runner2.lineage.events()) == 5  # base registered+promoted, candidate registered+inherited+promoted


def test_input_hash_covers_every_component(tmp_path):
    runner, _ = make(tmp_path)
    runner.run(0)
    m = read_manifest(tmp_path, 0)
    inp = PromoteInput(ckpt_id="c", parent_ckpt="p", cand_results_ref="a", parent_results_ref="b",
                       ancestor_results_ref=None, public_bench_ref=None, promotion_config="x")
    h = compute_input_hash(m, State.PROMOTE, {"EVAL": "r"}, inp)
    variants = [
        compute_input_hash(m.model_copy(update={"gen": 1}), State.PROMOTE, {"EVAL": "r"}, inp),
        compute_input_hash(m, State.META, {"EVAL": "r"}, inp),
        compute_input_hash(m, State.PROMOTE, {"EVAL": "other"}, inp),
        compute_input_hash(m, State.PROMOTE, {"EVAL": "r"}, inp.model_copy(update={"ckpt_id": "d"})),
        compute_input_hash(m.model_copy(update={"strategy_id": "s"}), State.PROMOTE, {"EVAL": "r"}, inp),
        compute_input_hash(m.model_copy(update={"parent_ckpt": "q"}), State.PROMOTE, {"EVAL": "r"}, inp),
        compute_input_hash(m.model_copy(update={"code_version": "v2"}), State.PROMOTE, {"EVAL": "r"}, inp),
    ]
    assert len({h, *variants}) == 8
    assert h == compute_input_hash(m, State.PROMOTE, {"EVAL": "r"}, inp)


# -------------------------------------------------------------------- resume

@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    runner, _ = make(tmp_path_factory.mktemp("baseline"))
    return runner.run(0)


@pytest.mark.parametrize("crash_at", ALL)
def test_resume_after_crash_in_every_state(tmp_path, baseline, crash_at):
    runner, fake = make(tmp_path, FakeScript(crash_at=crash_at))
    with pytest.raises(SimulatedCrash):
        runner.run(0)
    i = ALL.index(crash_at)
    assert dict(fake.calls) == {s: 1 for s in ALL[: i + 1]}
    assert [s for s, _, _ in runner.registry.done_states(0)] == ALL[:i]
    runner.registry.close()

    runner2, fake2 = make(tmp_path)  # "the same command again"
    res = runner2.run(0)
    assert dict(fake2.calls) == {s: 1 for s in ALL[i:]}  # completed stages not re-invoked, the crashed one rerun
    assert [e.ran for e in res.executions] == [False] * i + [True] * (len(ALL) - i)
    assert res.outputs == baseline.outputs  # identical to an uninterrupted run
    assert (res.status, res.candidate_ckpt, res.current_ckpt) == (
        baseline.status, baseline.candidate_ckpt, baseline.current_ckpt)
    assert [s for s, _, _ in runner2.registry.done_states(0)] == ALL


def test_crash_between_done_marker_and_lineage_event(tmp_path, baseline, monkeypatch):
    runner, _ = make(tmp_path)

    def boom(*a, **k):
        raise SimulatedCrash("after mark_done(PROMOTE)")

    monkeypatch.setattr(runner.lineage, "promote", boom)
    with pytest.raises(SimulatedCrash):
        runner.run(0)
    assert "PROMOTE" in [s for s, _, _ in runner.registry.done_states(0)]
    runner.registry.close()
    runner2, fake2 = make(tmp_path)
    res = runner2.run(0)
    assert dict(fake2.calls) == {"META": 1}
    assert res.status == GenStatus.promoted and res.current_ckpt == baseline.current_ckpt


def test_until_pauses_and_resume_continues(tmp_path, baseline):
    runner, fake = make(tmp_path)
    res = runner.run(0, until=State.SELECT)
    assert res.status == GenStatus.paused and res.candidate_ckpt is None
    assert dict(fake.calls) == {s: 1 for s in ALL[:6]}
    res = runner.run(0)
    assert dict(fake.calls) == {s: 1 for s in ALL}
    assert res.outputs == baseline.outputs


def test_drift_is_refused_unless_allowed(tmp_path):
    runner, _ = make(tmp_path)
    runner.run(0, until=State.TEACH)
    runner.registry.close()
    runner2, fake2 = make(tmp_path, version="v2")
    with pytest.raises(DriftError, match="code version v1 -> v2"):
        runner2.run(0)
    res = runner2.run(0, allow_drift=True, until=State.TEACH)
    assert not fake2.calls and res.status == GenStatus.paused  # hashes stay pinned to the manifest
    runner2.registry.close()
    other = STRATEGY.model_copy(update={"parent_id": "edited"})
    runner3, _ = make(tmp_path, strategy=other)
    with pytest.raises(DriftError, match="strategy file changed"):
        runner3.run(0)


def test_second_process_on_same_generation_is_refused(tmp_path):
    runner, _ = make(tmp_path)
    d = gen_dir(tmp_path, 0)
    d.mkdir(parents=True)
    fd = os.open(d / ".lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(BusyError):
            runner.run(0)
    finally:
        os.close(fd)


# --------------------------------------------------------------------- rules

def test_propose_retried_once_with_fallback_difficulty(tmp_path):
    runner, fake = make(tmp_path, FakeScript(valid_rate=0.19))
    res = runner.run(0)
    assert res.status == GenStatus.promoted and fake.calls["PROPOSE"] == 2
    first, retry = env(runner, res, "PROPOSE[round=0]"), env(runner, res, "PROPOSE[round=0,relaxed]")
    assert (first["input"]["difficulty"], first["input"]["relaxed"]) == (0.6, False)
    assert (retry["input"]["difficulty"], retry["input"]["relaxed"]) == (0.3, True)
    assert first["seed"] != retry["seed"]
    # downstream uses the retry's tasks
    assert env(runner, res, "STUDENT[round=0]")["input"]["task_set_ref"] == retry["output"]["task_set_ref"]
    assert any(x["event"] == "retry" and x["state"] == "PROPOSE" for x in log(runner))


def test_propose_not_retried_at_threshold_and_only_once_below(tmp_path):
    runner, fake = make(tmp_path / "a", FakeScript(valid_rate=0.20))
    runner.run(0)
    assert fake.calls["PROPOSE"] == 1
    runner, fake = make(tmp_path / "b", FakeScript(valid_rate=0.0, relaxed_valid_rate=0.1))
    res = runner.run(0)
    assert fake.calls["PROPOSE"] == 2 and res.status == GenStatus.promoted
    assert any(x["event"] == "warning" for x in log(runner))


def test_select_loops_back_to_propose(tmp_path):
    runner, fake = make(tmp_path, FakeScript(selected_per_round=(3, 9, 10)))
    res = runner.run(0)
    assert res.status == GenStatus.promoted
    assert fake.calls["PROPOSE"] == fake.calls["SELECT"] == fake.calls["VERIFY"] == 3 and fake.calls["TRAIN"] == 1
    last = env(runner, res, "SELECT[round=2]")
    assert len(last["input"]["candidate_refs"]) == 3  # candidates accumulate over rounds
    assert len(env(runner, res, "PROPOSE[round=2]")["input"]["prior_task_set_refs"]) == 2
    assert env(runner, res, "TRAIN[lr_scale=1]")["input"]["selected_set_ref"] == last["output"]["selected_set_ref"]
    assert [x["round"] for x in log(runner) if x["event"] == "loop"] == [1, 2]


def test_until_select_repeated_goes_through_the_loops_back_to_propose(tmp_path):
    # run_generation.sh step 1: `rsi run --until SELECT` again after every short SELECT
    runner, fake = make(tmp_path, FakeScript(selected_per_round=(3, 9, 10)))
    statuses = [runner.run(0, until=State.SELECT).status for _ in range(3)]
    assert statuses == [GenStatus.paused] * 3 and fake.calls["SELECT"] == fake.calls["PROPOSE"] == 3
    res = runner.run(0, until=State.SELECT)  # the sufficient SELECT is where it stops, done or not
    assert res.status == GenStatus.paused and fake.calls["SELECT"] == 3 and fake.calls["TRAIN"] == 0
    assert runner.run(0).status == GenStatus.promoted and fake.calls["TRAIN"] == 1
    # the last round short: the generation ends as insufficient_experiences under --until SELECT too (a META
    # trial whose strategy selects too few is then a failed trial, not a sub-run left paused)
    runner, fake = make(tmp_path / "short", FakeScript(selected_per_round=(3,)))
    statuses = [runner.run(0, until=State.SELECT).status for _ in range(3)]
    assert statuses == [GenStatus.paused, GenStatus.paused, GenStatus.insufficient_experiences]
    assert fake.calls["SELECT"] == 3 and fake.calls["TRAIN"] == 0
    assert runner.run(0, until=State.SELECT).status == GenStatus.insufficient_experiences  # and stays so


def test_select_gives_up_after_two_loops(tmp_path):
    runner, fake = make(tmp_path, FakeScript(selected_per_round=(9,)))
    base = runner.lineage.current(Track.a)
    res = runner.run(0)
    assert res.status == GenStatus.insufficient_experiences
    assert fake.calls["PROPOSE"] == 3 and fake.calls["TRAIN"] == 0
    assert res.candidate_ckpt is None and res.current_ckpt == base
    assert log(runner)[-1]["status"] == "insufficient_experiences"


def test_train_retried_once_with_halved_learning_rate(tmp_path):
    runner, fake = make(tmp_path, FakeScript(diverge_at_lr_scale=1.0))
    res = runner.run(0)
    assert res.status == GenStatus.promoted and fake.calls["TRAIN"] == 2
    first, retry = env(runner, res, "TRAIN[lr_scale=1]"), env(runner, res, "TRAIN[lr_scale=0.5]")
    assert first["status"] == "diverged" and first["output"] is None and "NaN" in first["error"]
    assert retry["input"]["learning_rate"] == pytest.approx(5e-5) and retry["status"] == "ok"
    assert runner.lineage.checkpoint(res.candidate_ckpt).train_budget_gpu_s == 2.0  # both attempts count
    assert any(x["event"] == "diverged" for x in log(runner))


def test_train_diverging_twice_ends_the_generation(tmp_path):
    runner, fake = make(tmp_path, FakeScript(diverge_at_lr_scale=0.5))
    base = runner.lineage.current(Track.a)
    res = runner.run(0)
    assert res.status == GenStatus.train_diverged and fake.calls["TRAIN"] == 2 and fake.calls["BUILD"] == 0
    assert res.current_ckpt == base
    res = runner.run(0)  # the recorded divergence is not recomputed
    assert res.status == GenStatus.train_diverged and fake.calls["TRAIN"] == 2


def test_a_rejected_candidate_is_still_the_training_tip(tmp_path):
    """The gate's verdict is a record; training goes on from the built candidate (review of 2026-12-07)."""
    runner, fake = make(tmp_path, FakeScript(promote=False))
    base = runner.lineage.current(Track.a)
    res = runner.run(0)
    assert res.status == GenStatus.rejected and res.current_ckpt == res.candidate_ckpt != base
    assert runner.lineage.status(res.candidate_ckpt) == CkptStatus.rejected  # the verdict
    assert runner.lineage.confirmed(Track.a) == base  # the last confirmed improvement stays the base
    assert fake.calls["META"] == 1
    assert env(runner, res, "META")["input"]["forced"] is False
    nxt = runner.run(1)
    assert nxt.parent_ckpt == res.candidate_ckpt
    assert read_manifest(tmp_path, 1).best_ancestor_ckpt == base  # an unconfirmed tip is never the anchor


def test_rejections_neither_force_meta_nor_stop_the_lineage(tmp_path):
    runner, fake = make(tmp_path, FakeScript(promote=False))
    base = runner.lineage.current(Track.a)
    results = [runner.run(g) for g in range(6)]
    assert [r.status for r in results] == [GenStatus.rejected] * 6
    assert all("META" in r.outputs and "META[forced]" not in r.outputs for r in results)
    assert fake.calls["META"] == 6 and not any(x["event"] == "meta_forced" for g in range(6) for x in log(runner, g))
    # every generation trained from the one before: base -> c0 -> c1 -> ... -> c5
    chain = [read_manifest(tmp_path, g).parent_ckpt for g in range(6)]
    assert chain == [base] + [r.candidate_ckpt for r in results[:-1]]
    assert runner.lineage.current(Track.a) == results[-1].candidate_ckpt
    assert runner.lineage.consecutive_rejections(Track.a) == 6  # reported, it stops nothing
    assert all(read_manifest(tmp_path, g).best_ancestor_ckpt == base for g in range(6))


def test_a_confirmed_improvement_becomes_the_anchor_and_resets_the_count(tmp_path):
    runner, _ = make(tmp_path, FakeScript(promote={"2": True, "default": False}))
    rs = [runner.run(g) for g in range(3)]
    assert runner.lineage.consecutive_rejections(Track.a) == 0 and runner.lineage.confirmed(Track.a) == rs[2].candidate_ckpt
    r3 = runner.run(3)
    assert r3.status == GenStatus.rejected and "META" in r3.outputs
    m3 = read_manifest(tmp_path, 3)
    assert m3.parent_ckpt == rs[2].candidate_ckpt == m3.best_ancestor_ckpt
    assert read_manifest(tmp_path, 4 - 1).parent_ckpt == rs[2].candidate_ckpt
    assert runner.lineage.current(Track.a) == r3.candidate_ckpt


def test_build_failure_fails_the_generation(tmp_path):
    runner, fake = make(tmp_path, FakeScript(build_fails=True))
    base = runner.lineage.current(Track.a)
    res = runner.run(0)
    assert res.status == GenStatus.failed and "BUILD failed" in res.detail
    assert res.current_ckpt == base and fake.calls["EVAL"] == 0
    assert "BUILD" not in [s for s, _, _ in runner.registry.done_states(0)]


def test_strategy_inherited_when_meta_keeps_it(tmp_path):
    runner, _ = make(tmp_path)
    runner.run(0)
    runner.run(1)
    m = read_manifest(tmp_path, 1)
    assert m.strategy_id == STRATEGY.strategy_id and m.strategy_source == "meta:gen0"
    assert m.parent_ckpt == runner.lineage.promoted_history(Track.a)[1]


# -------------------------------------------------------------------- budget

def test_stage_budget_hard_stop_and_resume_after_raise(tmp_path):
    script = FakeScript(usage={"TEACH": [5.0, 1000]})
    runner, fake = make(tmp_path, script, budgets={"stages": {"TEACH": {"tokens": 999}}})
    res = runner.run(0)
    assert res.status == GenStatus.budget_exceeded and "stage TEACH" in res.detail and "tokens" in res.detail
    assert [s for s, _, _ in runner.registry.done_states(0)] == ALL[:3]
    assert fake.calls["VERIFY"] == 0
    assert any(x["event"] == "budget_exceeded" for x in log(runner))
    runner.registry.close()
    runner2, fake2 = make(tmp_path, script, budgets={"stages": {"TEACH": {"tokens": 1000}}})
    res = runner2.run(0)  # budgets are not part of the input hash
    assert res.status == GenStatus.promoted and dict(fake2.calls) == {s: 1 for s in ALL[3:]}


def test_generation_budget_hard_stop(tmp_path):
    runner, fake = make(tmp_path, budgets={"generation": {"gpu_s": 3.5}})
    res = runner.run(0)
    assert res.status == GenStatus.budget_exceeded and "generation budget" in res.detail
    assert [s for s, _, _ in runner.registry.done_states(0)] == ALL[:3]  # 3 x 1.0 fit, the 4th would exceed
    assert fake.calls["TEACH"] == 1 and fake.calls["VERIFY"] == 0
    assert sm.BudgetLedger(gen_dir(tmp_path, 0) / "budget.jsonl").total().gpu_s == 3.0


# -------------------------------------------------------------------- replay

def test_replay_matches_and_writes_nothing(tmp_path):
    runner, fake = make(tmp_path / "data")
    runner.run(0)
    done, n_log = runner.registry.done_states(0), len(log(runner))
    spent = sm.BudgetLedger(gen_dir(runner.root, 0) / "budget.jsonl").total()
    for state in STATE_ORDER:
        (rep,) = runner.replay(0, state, tmp_path / "scratch")
        assert rep["match"] and rep["differences"] == []
        assert str(tmp_path / "scratch") in rep["scratch"]
    assert runner.registry.done_states(0) == done and len(log(runner)) == n_log
    assert sm.BudgetLedger(gen_dir(runner.root, 0) / "budget.jsonl").total() == spent
    assert (tmp_path / "scratch" / "gen_0000").is_dir()


def test_replay_reports_a_mismatch(tmp_path):
    runner, _ = make(tmp_path / "data")
    runner.run(0)
    runner.registry.close()
    runner2, _ = make(tmp_path / "data", FakeScript(valid_rate=0.5))
    (rep,) = runner2.replay(0, State.PROPOSE, tmp_path / "scratch")
    assert not rep["match"] and rep["differences"] == ["n_valid: stored 80, replayed 50"]
    with pytest.raises(LookupError):
        runner2.replay(1, State.PROPOSE, tmp_path / "scratch")


# ------------------------------------------------------------ real PROMOTE stage

def _results(ckpt, correct, tokens=100):
    return [ItemResult(task_id=f"t{d}{i}", domain=d, cluster=f"{d}{i % 8}", difficulty=1, ckpt=ckpt, seed=s,
                       correct=correct(i), out_tokens=tokens, wall_s=1.0)
            for d in ("math", "code") for i in range(40) for s in (1, 2, 3)]


def test_decide_promoter_uses_rsi_eval(tmp_path):
    art = ArtifactStore(tmp_path)
    parent = _results("p", lambda i: i % 2 == 0)
    assert load_results(dump_results(parent)) == parent
    refs = {k: art.put_bytes(dump_results(v)) for k, v in
            {"parent": parent, "better": _results("c", lambda i: True), "same": _results("c", lambda i: i % 2 == 0)}.items()}
    budget = GenerationBudget(Allotment(), {}, None).open("PROMOTE", "h")
    ctx = StageContext(gen=0, state=State.PROMOTE, track=Track.a, parent_ckpt="p", best_ancestor_ckpt="p",
                       strategy_id="s", seed=0, code_version="v", input_hash="h", work_dir=tmp_path, budget=budget)

    def inp(cand):
        return PromoteInput(ckpt_id="c", parent_ckpt="p", cand_results_ref=refs[cand],
                            parent_results_ref=refs["parent"], ancestor_results_ref=None, public_bench_ref=None,
                            promotion_config="rsi.eval.promote:DEFAULT_CONFIG")

    stage = DecidePromoter(art)
    good, same = stage(ctx, inp("better")), stage(ctx, inp("same"))
    assert good.promote and good.branch == "main" and good.reasons[-1] == "PROMOTE"
    assert not same.promote and same.reasons[-1] == "REJECT"
    assert json.loads(art.get_bytes(good.decision_ref))["promote"] is True
