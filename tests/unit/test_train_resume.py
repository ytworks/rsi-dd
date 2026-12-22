"""An interrupted optimisation resumes where it stopped (rsi/train/_runtime.py `resumable`, `run_loop`).

Instruction 2/2 item 1: on an interruption restore the trained steps, the adapter weights, optimiser
and schedule state, the RNG states and the data position, and tell reused work from recomputed.
CPU only (the training image with TRAIN_GPUS=0)."""
import random

import pytest

torch = pytest.importorskip("torch")

from rsi.train import _runtime as rt  # noqa: E402


@pytest.fixture
def no_gpu(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a CPU test tried to initialise CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *a, **k: None)
    for name in ("synchronize", "reset_peak_memory_stats", "manual_seed_all"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


class Stop(Exception):
    pass


def setup(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Linear(4, 1)
    data = [torch.randn(3, 4) for _ in range(12)]
    return model, data


def loss_fn_of(model, stop_at=None, seen=None):
    def loss_fn(batch):
        i = int(batch[0, 0].item() * 1e6)  # an id for the batch, to see the data position
        if seen is not None:
            seen.append(i)
        if stop_at is not None and len(seen) == stop_at:
            raise Stop()
        noise = torch.rand(()) * 0.01  # the RNG state matters for the result
        return (model(batch).pow(2).mean() + noise), batch.shape[0], {}
    return loss_fn


def train(model, data, loss_fn, **kw):
    random.seed(1)
    return rt.run_loop(model, data, loss_fn, lr=0.05, grad_accum=2, warmup_steps=1, log=lambda s: None, **kw)


def test_an_interrupted_loop_resumes_to_the_same_weights(no_gpu, tmp_path):
    model, data = setup()
    torch.manual_seed(7)
    ref = train(model, data, loss_fn_of(model))
    want = [p.detach().clone() for p in model.parameters()]

    model, data = setup()
    torch.manual_seed(7)
    seen: list[int] = []
    with rt.resumable(tmp_path / "resume", every_s=0.0):  # a checkpoint after every step
        with pytest.raises(Stop):
            train(model, data, loss_fn_of(model, stop_at=9, seen=seen))  # in step 5 (micro-batch 9 of 12)
    model, data = setup()  # a new process: fresh weights, other RNG state
    torch.manual_seed(12345)
    seen2: list[int] = []
    with rt.resumable(tmp_path / "resume", every_s=0.0):
        got = train(model, data, loss_fn_of(model, seen=seen2))
    assert got["resumed_from_step"] == 4 and got["steps_reused"] == 4 and got["steps_recomputed"] == 2
    assert seen2 == seen[8:8] + [int(b[0, 0].item() * 1e6) for b in data[8:]]  # the data position
    for p, w in zip(model.parameters(), want, strict=True):
        assert torch.allclose(p, w, atol=1e-6)
    assert [r["loss"] for r in got["curve"]] == pytest.approx([r["loss"] for r in ref["curve"]], abs=1e-6)
    assert got["tokens"] == ref["tokens"]


def test_a_finished_loop_is_not_computed_again_and_another_one_starts_fresh(no_gpu, tmp_path):
    model, data = setup()
    with rt.resumable(tmp_path / "r", every_s=1e9):  # only the final checkpoint
        train(model, data, loss_fn_of(model))
    after = [p.detach().clone() for p in model.parameters()]
    model, data = setup()
    seen: list[int] = []
    with rt.resumable(tmp_path / "r", every_s=1e9):
        got = train(model, data, loss_fn_of(model, seen=seen))
    assert got["steps_recomputed"] == 0 and seen == []
    assert all(torch.equal(p, w) for p, w in zip(model.parameters(), after, strict=True))
    # another optimisation (other step count) does not take the checkpoint over
    model, data = setup()
    with rt.resumable(tmp_path / "r", every_s=1e9):
        got = rt.run_loop(model, data[:8], loss_fn_of(model), lr=0.05, grad_accum=2, log=lambda s: None)
    assert got["resumed_from_step"] == 0 and got["steps_recomputed"] == 4
    # without `resumable` nothing is written or read
    model, data = setup()
    got = train(model, data, loss_fn_of(model))
    assert "resumed_from_step" not in got


@pytest.mark.parametrize("changed", [True, False])
def test_metered_loop_only_resumes_the_same_input(no_gpu, tmp_path, monkeypatch, changed):
    from rsi.orchestrator.stages import State
    from rsi.pipeline.metered import train_call
    from rsi.pipeline.testing import make_ctx

    monkeypatch.setenv("RSI_TRAIN_CHECKPOINT_S", "0")
    path = tmp_path / "train.jsonl"
    path.write_text("1\n")

    def call(stop_at):
        def trainer(path, out):
            model, data = setup(seed=int(path.read_text()))
            return train(model, data, loss_fn_of(model, stop_at=stop_at, seen=[]))

        ctx = make_ctx(tmp_path, State.TRAIN, parent="base", strategy_id="s")
        return train_call(ctx, "sft", trainer, path, tmp_path / "out", {},
                          slim=lambda m, _: m, cleanup=lambda: None)

    with pytest.raises(Stop):
        call(9)  # four complete updates, 8 of 12 micro-batches
    if changed:
        path.write_text("2\n")  # same path, file size and tensor shapes
    result = call(None)
    assert result["steps_reused"] == (0 if changed else 4)
    assert result["steps_recomputed"] == (6 if changed else 2)
