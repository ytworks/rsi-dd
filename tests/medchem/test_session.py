"""Actual CPU AdamW, RNG and checkpoint I/O with tiny attention projections."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("rdkit")
safetensors = pytest.importorskip("safetensors.torch")

from rsi.eval.adapter_check import AdapterSpec
from rsi.medchem import session, train
from rsi.medchem.common import digest, dumps, read, write
from rsi.medchem.tasks import MedChemFamily

CFG = {
    "rank": 2,
    "lr": 0.001,
    "max_seq_len": 16,
    "effort": "low",
    "top_k": 16,
    "grad_accum": 2,
}
STEM = "base_model.model.model.language_model.layers.0.self_attn.v_proj.linear"


class Pair(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.rand(2, 4))
        self.b = torch.nn.Parameter(torch.rand(4, 2))

    def save_pretrained(self, path, *, selected_adapters):
        assert selected_adapters == ["default"]
        folder = Path(path)
        folder.mkdir()
        safetensors.save_file(
            {STEM + ".lora_A.weight": self.a, STEM + ".lora_B.weight": self.b},
            folder / "adapter_model.safetensors",
        )
        write(folder / "adapter_config.json", {"r": 2, "lora_alpha": 2})


@pytest.fixture
def batch(monkeypatch):
    def load(self, key, seed):
        train.rt.seed_everything(seed)
        model = Pair()
        if key != "M0":
            state = safetensors.load_file(
                self.adapter(key) / "adapter_model.safetensors"
            )
            model.load_state_dict(
                {
                    "a": state[STEM + ".lora_A.weight"],
                    "b": state[STEM + ".lora_B.weight"],
                }
            )
        return model, {}

    def encode(proc, ex, cfg, teacher=False, *, allow_windows=False):
        assert allow_windows
        if ex.supervision == "sft":
            assert ex.reasoning is ex.sampled_ids is None
        labels = (
            torch.arange(20) if not ex.sampled_ids else torch.tensor(ex.sampled_ids)
        )
        return {"ids": torch.cat([torch.ones(2), labels])[None], "labels": labels}

    def loss(model, student, teacher, *, top_k):
        n = len(student["labels"])
        scale = random.random() + float(np.random.rand()) + torch.rand(1).item()
        return ((model.b @ model.a).square().sum() * scale * n, n, {})

    monkeypatch.setattr(session.TrainerSession, "_load", load)
    monkeypatch.setattr(train, "encode", encode)
    monkeypatch.setattr(train, "loss", loss)
    monkeypatch.setattr(
        train,
        "AdapterSpec",
        lambda rank: AdapterSpec(rank, layers=1, modules=(("wv_dv", 4, 4),)),
    )
    case = {
        "group": "fixture",
        "unit": "x",
        "endpoint": "synthetic",
        "compounds": [{"smiles": "O", "value": 1}, {"smiles": "C", "value": 2}],
    }
    task = MedChemFamily().make(case, "rationale", 12)
    ex = train.Example(task, dumps(task.verifier_spec["expected"]))
    rng = train.rt._rng_state()
    try:
        yield [ex, replace(ex, reasoning="not validated", sampled_ids=[99, 5])]
    finally:
        train.rt._set_rng_state(rng)


def advance(trainer, batch, i):
    return trainer.train_step(
        batch,
        CFG["lr"] if i < 20 else CFG["lr"] / 2,
        parent=digest(i - 1) if i > 1 else "M0",
        key=digest(i),
        metadata={"cursor": i * 2},
    )


def test_uninterrupted_and_resumed_32_steps_are_identical(tmp_path, batch):
    continuous = session.TrainerSession(tmp_path / "a", CFG, 42).start()
    for i in range(1, 33):
        metrics = advance(continuous, batch, i)
        assert metrics["tokens"] == 40
        assert metrics["step"] == continuous.step == i
    resumed = session.TrainerSession(tmp_path / "b", CFG, 42).start()
    for i in range(1, 17):
        advance(resumed, batch, i)
    restarted = session.TrainerSession(
        tmp_path / "b", dict(CFG, generations=100), 42
    ).start(digest(16))
    assert restarted.binding["metadata"]["cursor"] == 32
    for i in range(17, 33):
        metrics2 = advance(restarted, batch, i)
    assert metrics["loss"] == metrics2["loss"]
    assert metrics["peft"] == metrics2["peft"]
    for name, p in continuous.params.items():
        q = restarted.params[name]
        assert torch.equal(p, q)
        for key in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(
                continuous.optimizer.state[p][key], restarted.optimizer.state[q][key]
            )
        assert restarted.optimizer.state[q]["step"].item() == 32


def test_reconcile_orphan_snapshot_and_reject_changed_batch(tmp_path, batch):
    original = session.TrainerSession(tmp_path, CFG, 42).start()
    metrics = advance(original, batch, 1)
    # Simulate a crash between atomic snapshot rename and the ledger commit.
    after = session.TrainerSession(tmp_path, CFG, 42).start()
    assert advance(after, batch, 1) == metrics
    assert after.key == digest(1) and after.step == 1
    with pytest.raises(ValueError, match="different update"):
        advance(after, batch[::-1], 1)
    optfile = tmp_path / digest(1) / "optimizer.pt"
    optfile.write_bytes(b"broken")
    with pytest.raises(ValueError, match="invalid training checkpoint"):
        after.start(digest(1))


def test_bad_serving_files_do_not_affect_training(tmp_path, batch):
    trainer = session.TrainerSession(tmp_path, CFG, 42).start()
    advance(trainer, batch, 1)
    key = digest(1)
    folder = tmp_path / key
    assert not (folder / "vllm").exists()
    exported = session.export_adapter(tmp_path, key, CFG)
    (folder / "vllm/adapter_model.safetensors").write_bytes(b"corrupt")
    trainer.start(key)
    advance(trainer, batch, 2)
    assert session.export_adapter(tmp_path, key, CFG) == exported
    assert train.Trainer(tmp_path, CFG, None).adapter(key) == folder / "adapter"
    binding = read(folder / "train_binding.json")
    binding["metadata"]["cursor"] = 1
    write(folder / "train_binding.json", binding)
    with pytest.raises(ValueError):
        session.verify_checkpoint(tmp_path, key, CFG)


def test_reject_invalid_label_and_uncommitted_loss(tmp_path, batch, monkeypatch):
    trainer = session.TrainerSession(tmp_path, CFG, 42).start()
    with pytest.raises(session.InvalidExample) as exc:
        advance(trainer, [batch[0], replace(batch[1], answer="{}")], 1)
    assert exc.value.index == 1 and not (tmp_path / digest(1)).exists()
    trainer.start()
    monkeypatch.setattr(
        train, "loss", lambda *a, **kw: (torch.tensor(float("nan")), 1, {})
    )
    with pytest.raises(FloatingPointError, match="non-finite training loss"):
        advance(trainer, batch, 1)
    assert not (tmp_path / digest(1)).exists()


def test_opsd_uses_parent_and_original_sampled_ids(tmp_path, batch, monkeypatch):
    trainer = session.TrainerSession(tmp_path, CFG, 42).start()
    advance(trainer, batch, 1)
    frozen = []
    monkeypatch.setattr(
        train.rt, "add_frozen_teacher", lambda model, path: frozen.append(path)
    )
    rollout = replace(batch[1], answer="incorrect", privileged=batch[0].answer)
    metrics = advance(trainer, [rollout], 2)
    assert frozen == [tmp_path / digest(1) / "adapter"]
    assert metrics["tokens"] == 2 and trainer.binding["loss"] == "opsd"


def test_oom_replays_entire_batch_once_and_retains_the_tail(
    tmp_path, batch, monkeypatch
):
    trainer = session.TrainerSession(tmp_path, CFG, 42).start()
    sizes = []
    initial_rng = []
    original_loss = train.loss

    def loss(model, student, teacher, *, top_k):
        sizes.append(len(student["labels"]))
        initial_rng.append(torch.get_rng_state())
        if len(sizes) == 3:  # The second example failed after a full first backward.
            raise torch.cuda.OutOfMemoryError("simulated")
        return original_loss(model, student, teacher, top_k=top_k)

    monkeypatch.setattr(train, "loss", loss)
    metrics = advance(trainer, batch, 1)
    assert sizes[:3] == [14, 6, 14]
    assert sizes[3:5] == [14, 6] and max(sizes[5:]) <= 6
    assert torch.equal(initial_rng[0], initial_rng[3])
    assert metrics["oom_retry_index"] == 1
    assert sum(sizes[3:]) == metrics["tokens"] == 40
    assert trainer.step == 1


def test_new_loss_updates_across_windows_and_resumes_old_moments(
    tmp_path, batch, monkeypatch
):
    trainer = session.TrainerSession(tmp_path, CFG, 42).start()
    advance(trainer, batch, 1)
    trainer = session.TrainerSession(tmp_path, CFG, 42).start(digest(1))
    # The fixture uses no real tokenizer. Simulate a rejected sampled turn.
    monkeypatch.setattr(session.reasoning, "verified_turn", lambda proc, ex: None)
    first = []

    def opening(*args):
        first.append(True)
        return torch.eye(20)[[0, 3]]

    def positions(model, student, fn, extra):
        logits = (model.b @ model.a).flatten().sum() * torch.arange(20).float()
        return fn(logits.expand(len(student["labels"]), -1), *extra)

    monkeypatch.setattr(session.reasoning, "opening_policy", opening)
    monkeypatch.setattr(train, "positions", positions)
    stats = trainer.train_step(
        batch,
        3e-5,
        key=digest(2),
        parent=digest(1),
        metadata={"loss_profile": session.reasoning.PROFILE},
    )
    assert stats["step"] == 2 and stats["branch_examples"] == len(first) == 2
    assert stats["thinking_examples"] == 0 and stats["discarded_turns"] == 1
    assert stats["answer_tokens"] == 32
    assert all(s["step"].item() == 2 for s in trainer.optimizer.state.values())
