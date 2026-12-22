"""CPU integration of verified targets, native gradients, retries and checkpoints."""

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
safetensors = pytest.importorskip("safetensors.torch")

from test_outcome_learning import native_example
from test_reasoning_kl import CausalModel
from test_turns import Tokenizer

from rsi.medchem import (
    native_distillation,
    outcome_learning,
    reasoning,
    session,
    trace_objective,
)
from rsi.medchem.common import digest, write
from rsi.train.data import CONTENT_TEXT, END_MESSAGE, END_SAMPLING, MESSAGE_MODEL


@pytest.mark.parametrize("mass", [0.25, 0.4, 0.6])
@pytest.mark.parametrize(
    "pair,kd", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("share", [0.25, 0.5, 0.75])
def test_result_driven_masses_without_span_rewriting(mass, pair, kd, share):
    p, k = trace_objective.coefficients(
        {"trace_mass": mass, "pair_share": share}, pair=pair, kd=kd
    )
    assert p + k == pytest.approx(mass if pair or kd else 0.0)
    assert (p > 0) == pair and (k > 0) == kd
    if pair and kd:
        assert p == pytest.approx(mass * share)
    labels = trace_objective.answer_weights(125, p, k)
    assert labels[:2].sum().item() == pytest.approx(0.1)
    assert labels.sum().item() + p + k == pytest.approx(1)


class Processor(Tokenizer):
    image_token_id = 262

    @property
    def tokenizer(self):
        return self

    def apply_chat_template(self, messages, **kwargs):
        self.prompt = messages[0]["content"][0]["text"]
        return self.prompt

    def encode(self, text, **kwargs):
        assert text.startswith(MESSAGE_MODEL + CONTENT_TEXT) and text.endswith(
            END_MESSAGE + END_SAMPLING
        )
        answer = text.removeprefix(MESSAGE_MODEL + CONTENT_TEXT).removesuffix(
            END_MESSAGE + END_SAMPLING
        )
        return [256, 258, *answer.encode(), 259, 260]

    def __call__(self, text, images=None, **kwargs):
        if images is None:
            return {
                "input_ids": list(text.encode()),
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }
        return SimpleNamespace(
            input_ids=torch.tensor([[9] + [self.image_token_id] * len(images)]),
            pixel_values=torch.zeros(len(images), 1),
            image_grid_thw=torch.ones(len(images), 3, dtype=torch.long),
        )


class Model(CausalModel):
    def save_pretrained(self, path, **kwargs):
        folder = Path(path)
        folder.mkdir()
        safetensors.save_file(
            {"student": self.student}, folder / "adapter_model.safetensors"
        )
        write(folder / "adapter_config.json", {"r": 1})


CFG = {"rank": 1, "effort": "low", "max_seq_len": 22, "top_k": 16}
META = {
    "loss_profile": reasoning.PROFILE,
    "recipe": {"learning_v3": True, "field_loss": True, "gradient_audit": True},
}


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    def load(self, key, seed):
        self.proc = Processor()
        model = Model(263)
        if key != "M0":
            model.student.data.copy_(
                safetensors.load_file(self.adapter(key) / "adapter_model.safetensors")[
                    "student"
                ]
            )
        return model, {}

    monkeypatch.setattr(session.TrainerSession, "_load", load)
    return session.TrainerSession(tmp_path, CFG, 417).start()


@pytest.fixture
def native_trainer(trainer, monkeypatch):
    monkeypatch.setattr(
        native_distillation.FrozenAdapters, "distinct", lambda *args: True
    )
    monkeypatch.setattr(
        native_distillation.FrozenAdapters, "select", lambda self, key: key != "M0"
    )
    return trainer


@pytest.mark.parametrize(
    "failure,permanent",
    [
        (None, False),
        ("answer", False),
        ("pair", False),
        ("kd", False),
        ("pair", True),
        ("kd", True),
    ],
)
def test_independent_oom_recovery_preserves_other_gradients_and_accounting(
    native_trainer, monkeypatch, failure, permanent
):
    trainer = native_trainer
    ex = native_example()
    dropped = failure if permanent else None
    if failure:
        module, name = {
            "answer": (reasoning, "window_loss"),
            "kd": (native_distillation, "backward"),
            "pair": (outcome_learning, "backward"),
        }[failure]
        orig = getattr(module, name)
        failed = []

        def fail(*args, **kwargs):
            if not failed or dropped:
                failed.append(True)
                (trainer.model.student * torch.rand(3)).sum().backward()
                raise torch.cuda.OutOfMemoryError("synthetic")
            return orig(*args, **kwargs)

        monkeypatch.setattr(module, name, fail)
    stats = trainer.train_step([ex], 3e-5, key=digest(1), parent="M0", metadata=META)
    assert trainer.proc.prompt == ex.task.prompt
    assert stats["native_learned"] == [ex.task.group_id]
    assert stats["thinking_examples"] == 1
    assert stats["trace_weight"] == pytest.approx(0.4)
    assert stats["gradient_audit"]["loss_norms"]["reasoning"] > 0
    for name in ("pair", "kd"):
        assert stats.get(name + "_examples", 0) == int(name != dropped)
        assert stats[name + "_oom_fallback"] == int(name == dropped)
        assert stats.get(name + "_weight", 0) == pytest.approx(
            0 if name == dropped else 0.4 if dropped else 0.2
        )
    detail = stats["per_example"][0]
    assert sum(x["weight"] for x in detail["fields"].values()) == pytest.approx(1)
    assert detail["loss"] == pytest.approx(stats["loss"])
    assert detail["thinking_tokens"] == sum(
        x["tokens"] for x in detail["reasoning_components"].values()
    )
    assert stats["tokens"] == sum(x["tokens"] for x in detail["fields"].values())
    assert stats["oom_retry_index"] == (None if not failure else 0)


def test_native_oom_replays_both_losses_at_shorter_context_only(
    native_trainer, monkeypatch, tmp_path
):
    trainer = native_trainer
    ex = native_example()
    original = session.train.training_windows
    kwargs = {"key": digest(1), "parent": "M0", "metadata": META}

    def short_thoughts(encoded, teacher, limit):
        if encoded["labels"][1].item() == 257:
            limit = 11
        return original(encoded, teacher, limit)

    control = session.TrainerSession(tmp_path / "control", CFG, 417).start()
    with monkeypatch.context() as patch:
        patch.setattr(session.train, "training_windows", short_thoughts)
        expected = control.train_step([ex], 3e-5, **kwargs)
    rng = torch.get_rng_state()
    failures = []
    positions = session.train.positions

    def bounded(model, window, *args, **kw):
        ids = window["ids"]
        if torch.is_grad_enabled() and 257 in ids and ids.shape[1] > 12:
            failures.append(ids.shape[1])
            (model.student * torch.rand_like(model.student)).sum().backward()
            raise torch.cuda.OutOfMemoryError("reasoning window too long")
        return positions(model, window, *args, **kw)

    monkeypatch.setattr(session.train, "positions", bounded)
    stats = trainer.train_step([ex], 3e-5, **kwargs)
    assert len(failures) == 2
    assert torch.equal(torch.get_rng_state(), rng)
    assert stats["max_window_tokens"] == 22  # Answer retained its full budget.
    assert stats["pair_examples"] == stats["kd_examples"] == 1
    assert stats["pair_oom_fallback"] == stats["kd_oom_fallback"] == 0
    for field in (
        "tokens",
        "loss",
        "peft",
        "grad_norm",
        "gradient_audit",
        "native_learned",
        "training_windows",
    ):
        assert stats[field] == expected[field]
    actual = stats["per_example"][0]
    reference = expected["per_example"][0]
    assert actual["reasoning_components"] == reference["reasoning_components"]
    assert actual["fields"] == reference["fields"]


def test_fresh_pair_update_and_replay_keep_unchanged_source_and_aux_state(trainer):
    ex = native_example(4, 8, confirmed=False)
    before = ex.key()
    stats = trainer.train_step([ex], 3e-5, key=digest(1), parent="M0", metadata=META)
    assert stats["pair_examples"] == 1 and stats["pair_weight"] == pytest.approx(0.4)
    assert "kd_examples" not in stats and ex.key() == before
    previous = trainer.model.student.detach().clone()
    head = trainer.numeric_head.weight.detach().clone()
    trainer.start(digest(1))
    assert torch.equal(trainer.model.student, previous) and torch.equal(
        trainer.numeric_head.weight, head
    )
    assert (
        trainer.train_step([ex], 3e-5, key=digest(1), parent="M0", metadata=META)
        == stats
    )
    with pytest.raises(ValueError, match="unsupported training objective"):
        trainer.train_step(
            [ex],
            3e-5,
            key=digest(2),
            parent=digest(1),
            metadata=dict(META, loss_profile="m0-opening-and-verified-turns-v1"),
        )
