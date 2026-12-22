"""TRAIN's GPU time is settled however a training call ends (rsi/pipeline/metered.py, MeteredRun).

Review 4810811471: with the real `_Execution._call` and a `StageBudget` of 1 s, a trainer stub that
takes 2 s, called twice with the same input, raised `BudgetExceeded` both times, trained twice and
left 0 s in the ledger. Track B's `_call` had the same charge after the fact. Now: the pre-start
check is separate from the settlement, the 2 s are entered under the call's execution id before
`BudgetExceeded` is raised, and with the limit unchanged the second call trains nothing."""
import json
from types import SimpleNamespace

import pytest

import rsi.orchestrator.budget as B
import rsi.pipeline.trackb as tb
import rsi.pipeline.train as tr
from rsi.orchestrator.budget import Allotment, BudgetExceeded, BudgetLedger, GenerationBudget, Usage
from rsi.orchestrator.stages import State, TrainDiverged
from rsi.pipeline.testing import make_ctx


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(B, "_clock", c)
    return c


class Trainer:
    """Takes `seconds` on the job clock; raises `error` instead of returning when given."""

    def __init__(self, clock, seconds=2.0, error=None):
        self.clock, self.seconds, self.error, self.calls = clock, seconds, error, 0

    def __call__(self, data, out_dir, **kw):
        self.calls += 1
        self.clock.t += self.seconds
        if self.error is not None:
            raise self.error
        return {"adapter_sha256": "a" * 64, "servable": True, "steps": 3, "loss_last": 0.5,
                "peak_vram_gb": 12.5, "label_tokens": 1000}


def ctx_for(tmp_path, gpu_s, input_hash="tr"):
    return make_ctx(tmp_path, State.TRAIN, parent="base", strategy_id="s", input_hash=input_hash,
                    stage=Allotment(gpu_s=gpu_s))


def track_a(ctx, trainer):
    ex = tr._Execution.__new__(tr._Execution)  # the real _call, without a run around it
    ex.stage, ex.rt, ex.ctx = SimpleNamespace(trainers={"sft": trainer}), SimpleNamespace(train_fn=None), ctx
    return lambda data, out: ex._call("sft", data, out, lr=1e-4, seed=1)


def track_b(ctx, trainer):
    t = tb._Train.__new__(tb._Train)
    t.trainers, t.rt, t.ctx, t.plan = {"loop_sd": trainer}, SimpleNamespace(train_fn=None), ctx, \
        SimpleNamespace(est_gpu_s=0.0)
    return lambda data, out: t._call("loop_sd", data, out, lr=1e-4, seed=1)


def ledger(tmp_path):
    return BudgetLedger(tmp_path / "orchestrator" / "gen_0000" / "budget.jsonl")


@pytest.fixture(params=[track_a, track_b], ids=["track_a", "track_b"])
def call_of(request):
    return request.param


def test_an_overrun_is_kept_and_the_same_limit_does_not_train_again(tmp_path, clock, call_of):
    data = tmp_path / "examples.jsonl"
    data.write_text('{"x": 1}\n')
    out = tmp_path / "work" / "sft"
    trainer = Trainer(clock, 2.0)
    ctx = ctx_for(tmp_path, 1.0)
    call = call_of(ctx, trainer)
    with pytest.raises(BudgetExceeded, match="stage TRAIN budget exceeded: gpu_s limit 1"):
        call(data, out)
    (line,) = ledger(tmp_path).entries()
    assert line["gpu_s"] == pytest.approx(2.0) and line["d"]["outcome"] == "overrun"
    assert line["key"] == line["d"]["exec_id"] and line["d"]["peak_vram_gb"] == 12.5
    # the same call again, the limit unchanged: refused before the trainer, the 2 s stay recorded
    with pytest.raises(BudgetExceeded):
        call(data, out)
    assert trainer.calls == 1 and ledger(tmp_path).total() == Usage(2.0, 0)
    # a new process with the same limit is not even started
    with pytest.raises(BudgetExceeded, match="already spent 2"):
        ctx_for(tmp_path, 1.0)
    # with a larger limit the completed training is reused, not repeated
    m = call_of(ctx_for(tmp_path, 10.0), trainer)(data, out)
    assert m["adapter_sha256"] == "a" * 64 and trainer.calls == 1
    assert ledger(tmp_path).total() == Usage(2.0, 0)
    assert [e.get("d", {}).get("outcome") for e in ledger(tmp_path).entries()] == ["overrun", "reused"]


def test_other_data_trains_again(tmp_path, clock, call_of):
    data = tmp_path / "examples.jsonl"
    data.write_text('{"x": 1}\n')
    out = tmp_path / "work" / "sft"
    trainer = Trainer(clock, 2.0)
    call_of(ctx_for(tmp_path, 100.0), trainer)(data, out)
    data.write_text('{"x": 2}\n')
    call_of(ctx_for(tmp_path, 100.0), trainer)(data, out)
    assert trainer.calls == 2 and ledger(tmp_path).total() == Usage(4.0, 0)


def test_a_diverged_call_is_settled(tmp_path, clock, call_of):
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    trainer = Trainer(clock, 0.5, error=FloatingPointError("non-finite loss at step 3"))
    with pytest.raises(TrainDiverged):
        call_of(ctx_for(tmp_path, 100.0), trainer)(data, tmp_path / "out")
    (line,) = ledger(tmp_path).entries()
    assert line["gpu_s"] == pytest.approx(0.5) and line["d"]["outcome"] == "error"
    assert "non-finite" in line["d"]["error"]


def test_a_killed_call_is_settled_by_the_next_one(tmp_path, clock, call_of):
    """A process killed while training leaves its journal (elapsed time of its last heartbeat); the next
    call of the same execution enters it first and, past the limit, does not start."""
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    ctx = ctx_for(tmp_path, 3.0)
    jdir = ctx.work_dir / B.JOURNAL_DIR
    jdir.mkdir(parents=True)
    (jdir / "sft_dead.json").write_text(json.dumps({"exec_id": "sft:dead", "kind": "sft", "gpus": 1, "wall_s": 5.0,
                                                    "pid": 1, "started": 0}))
    trainer = Trainer(clock, 1.0)
    with pytest.raises(BudgetExceeded):
        call_of(ctx, trainer)(data, tmp_path / "out")
    assert trainer.calls == 0 and not list(jdir.glob("*.json"))
    (line,) = ledger(tmp_path).entries()
    assert (line["key"], line["gpu_s"], line["d"]["outcome"]) == ("sft:dead", 5.0, "interrupted")
    # entered once: an execution id in the ledger is not entered again
    (jdir / "sft_dead.json").write_text(json.dumps({"exec_id": "sft:dead", "kind": "sft", "gpus": 1, "wall_s": 5.0}))
    B.recover_jobs(GenerationBudget(Allotment(), {}, ledger(tmp_path)).open("TRAIN", "tr"), ctx.work_dir)
    assert ledger(tmp_path).total() == Usage(5.0, 0)


def test_an_interrupt_is_settled_and_goes_on(tmp_path, clock):
    ctx = ctx_for(tmp_path, 100.0)
    with pytest.raises(KeyboardInterrupt):
        with B.MeteredRun(ctx.budget, ctx.work_dir, "sft"):
            clock.t += 7.0
            raise KeyboardInterrupt
    (line,) = ledger(tmp_path).entries()
    assert line["gpu_s"] == pytest.approx(7.0) and line["d"]["outcome"] == "interrupted"


def test_the_pre_start_check_refuses_an_exhausted_budget(tmp_path, clock):
    ctx = ctx_for(tmp_path, 2.0)
    ctx.budget.settle("x", gpu_s=2.0)  # exactly used up: a job started now could only pass it
    with pytest.raises(BudgetExceeded):
        ctx.budget.check_start()
    ctx2 = ctx_for(tmp_path, 3.0)
    with pytest.raises(BudgetExceeded):
        ctx2.budget.check_start(gpu_s=1.5)  # the estimate would pass it
    ctx2.budget.check_start(gpu_s=0.5)


def test_completed_call_restores_unsettled_cost_before_reuse(tmp_path, clock, call_of):
    data, out = tmp_path / "d.jsonl", tmp_path / "out"
    data.write_text("{}\n")
    trainer = Trainer(clock)
    call_of(ctx_for(tmp_path, 10.0), trainer)(data, out)
    rec = json.loads((out / ".call.json").read_text())
    # Crash between writing the successful result and settlement. Keep a final heartbeat.
    ledger(tmp_path).path.write_text("")
    recovered = ctx_for(tmp_path, 1.0)
    j = recovered.work_dir / B.JOURNAL_DIR / (rec["exec_id"].replace(":", "_") + ".json")
    j.write_text(json.dumps({"exec_id": rec["exec_id"], "kind": rec["kind"], "gpus": 1, "wall_s": 5.0}))
    with pytest.raises(BudgetExceeded):
        call_of(recovered, trainer)(data, out)
    (line,) = ledger(tmp_path).entries()
    assert (line["key"], line["gpu_s"], line["d"]["train_tokens"]) == (rec["exec_id"], 5.0, 1000)
    assert not j.exists()
    call_of(ctx_for(tmp_path, 10.0), trainer)(data, out)
    assert trainer.calls == 1 and ledger(tmp_path).total().gpu_s == 5.0


@pytest.mark.parametrize("change", ["data", "seed", "init_adapter", "teacher_adapter"])
def test_optimizer_resume_slots_follow_call_fingerprint(tmp_path, change):
    from rsi.pipeline.metered import train_call
    from rsi.train import _runtime as runtime

    data, out = tmp_path / "d", tmp_path / "out"
    data.write_text("a")
    kw = {"seed": 7, "init_adapter": tmp_path / "student", "teacher_adapter": tmp_path / "teacher"}
    for path in (kw["init_adapter"], kw["teacher_adapter"]):
        path.mkdir()
        (path / "adapter_model.safetensors").write_bytes(b"first")
    slots = []

    def interrupt(*args, **kwargs):
        slots.append(runtime._resume_slot()[0])
        raise KeyboardInterrupt

    def start():
        with pytest.raises(KeyboardInterrupt):
            train_call(ctx_for(tmp_path, 100), "opsd", interrupt, data, out, kw,
                       slim=lambda m, _: m, cleanup=lambda: None)

    start()
    start()
    if change == "data":
        data.write_text("b")  # identical length
    elif change == "seed":
        kw["seed"] += 1
    else:
        (kw[change] / "adapter_model.safetensors").write_bytes(b"other")
    start()
    assert slots[0] == slots[1] != slots[2]


def test_loss_tokens_do_not_include_teacher_context():
    from rsi.pipeline.metered import _train_detail

    for n in (256, 4096):
        assert _train_detail({"tokens": n, "label_tokens": 10}) == {"train_tokens": 10, "processed_tokens": n}
    assert "train_tokens" not in _train_detail({"tokens": 4000})
