"""Both KL passes must receive exactly the same multimodal rollout and history."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
from test_reasoning_kl import CausalModel, batch
from test_reasoning_preference import trace

from rsi.medchem import native_distillation, outcome_learning
from rsi.train import _runtime as rt
from rsi.train import opsd


@pytest.mark.parametrize("top_k", [3, 256])
@pytest.mark.parametrize("limit", [14, 85, 220])
def test_identical_input_distillation_matches_reverse_kl_and_gradients(top_k, limit):
    model = CausalModel()
    a = batch()
    turn = trace(179, 4, 0.5)
    value, windows = native_distillation.backward(
        model, a, turn, limit, 0.4, top_k=top_k
    )
    assert len(model.calls) == windows * 2
    expected = 0.0
    for i, b in enumerate(outcome_learning.reasoning_windows(a, turn, limit)):
        ref, live = model.calls[i * 2 : i * 2 + 2]
        assert not ref[0] and ref[1] == rt.TEACHER_ADAPTER
        assert live[0] and live[1] == rt.STUDENT_ADAPTER
        assert torch.equal(ref[2], live[2]) and torch.equal(ref[3], live[3])
        assert 10 not in ref[2]
        with torch.no_grad(), rt.teacher_mode(model, True):
            target = model.logits(b)
        expected += (
            opsd.kl_topk_tail(model.logits(b), target, top_k).sum()
            * 0.4
            / turn["thinking"]
        )
    assert expected.item() > 0
    assert value == pytest.approx(expected.item(), abs=1e-6)
    (expected_grad,) = torch.autograd.grad(expected, model.student)
    torch.testing.assert_close(expected_grad, model.student.grad)
    assert model.student.grad.abs().sum() > 0


def test_checkpoint_alias_is_never_distilled():
    from types import SimpleNamespace

    from rsi.medchem.common import digest

    parent, other = digest(1), digest(2)
    trainer = SimpleNamespace(binding={"peft": digest(3)})
    pool = native_distillation.FrozenAdapters(trainer, parent)
    pool.verified[other] = (None, digest(3))
    assert not pool.distinct(parent)
    assert not pool.distinct(other)
    assert not native_distillation.FrozenAdapters(None, "M0").distinct("M0")


@pytest.fixture
def tiny():
    """Random local Inkling with true PEFT attention LoRAs. No pretrained artifacts."""
    from test_trace_objective import Processor
    from test_train import LocalProcessor, _tiny_model

    peft = pytest.importorskip("peft")
    LoraConfig, get_peft_model = peft.LoraConfig, peft.get_peft_model
    from rsi.medchem import reasoning, session

    class ImageProcessor(Processor):
        def __call__(self, text, images=None, **kwargs):
            if images is None:
                return super().__call__(text, images, **kwargs)
            return LocalProcessor.__call__(self, text=text, images=images, **kwargs)

    class TinySession(session.TrainerSession):
        def _load(self, key, seed):
            self.proc = ImageProcessor()
            torch.random.default_generator.manual_seed(seed)
            model, _ = _tiny_model(263, 262)
            proj = model.model.language_model.layers[1].self_attn.v_proj
            proj.linear = proj.linear.base
            del model.set_adapter
            model = get_peft_model(
                model,
                LoraConfig(
                    r=2,
                    lora_alpha=2,
                    target_modules=["q_proj.linear", "k_proj.linear"],
                    init_lora_weights=False,
                ),
            )
            if key != "M0":
                rt.load_adapter_weights(model, self.adapter(key), rt.STUDENT_ADAPTER)
            return model, {}

    cfg = {"rank": 2, "effort": "low", "max_seq_len": 1024, "top_k": 128}
    recipe = {"learning_v3": True, "gradient_audit": True, "field_loss": True}
    meta = {
        "loss_profile": reasoning.PROFILE,
        "recipe": recipe,
        "identity": "native-system",
    }
    return TinySession, cfg, meta


def test_four_updates_tiny_multimodal_peft_restore_and_frozen_adapter_switch(
    tmp_path, tiny, monkeypatch
):
    from dataclasses import replace

    from test_outcome_learning import native_example

    from rsi.medchem import session
    from rsi.medchem.common import digest

    TinySession, cfg, meta = tiny
    recipe = meta["recipe"]
    original = native_distillation.FrozenAdapters.release
    checked = []

    def check_frozen(pool):
        if pool.resident:
            frozen = [
                p
                for n, p in pool.trainer.model.named_parameters()
                if f".{rt.TEACHER_ADAPTER}." in n
            ]
            assert frozen and all(
                not p.requires_grad and p.grad is None for p in frozen
            )
            checked.append(pool.loaded)
        original(pool)

    monkeypatch.setattr(native_distillation.FrozenAdapters, "release", check_frozen)
    with torch.random.fork_rng(devices=[]):
        trainer = TinySession(tmp_path, cfg, 14).start()
        ex = native_example()
        kw = {"lr": 0.03, "metadata": meta}
        for i, k in enumerate(["best", "step2", "step3", "step4"]):
            if i == 0:
                item = replace(ex, native=None)
            else:
                item = ex
            parent = trainer.key
            if i == 3:
                kw["metadata"] = dict(
                    meta,
                    recipe={**recipe, "comparison_reference": "generation"},
                    reference_key=digest("step2"),
                )
            stats = trainer.train_step([item], key=digest(k), parent=parent, **kw)
            if i == 1:
                assert not stats.get("kd_examples") and stats["kd_same_weights"] == 1
            if i >= 2:
                assert stats["pair_examples"] == 1 and stats["kd_examples"] == 1
                assert stats["kd_loss"] > 0 and stats["pair_loss"] > 0
                assert checked == [digest("best")] * (i - 1)
                assert rt.TEACHER_ADAPTER not in trainer.model.peft_config
        replay = TinySession(tmp_path, cfg, 14).start(digest("step2"))
        after = replay.train_step(
            [ex], key=digest("replay"), parent=digest("step2"), lr=0.03, metadata=meta
        )
        assert (
            after["peft"]
            == session.read(tmp_path / digest("step3") / "train_binding.json")["peft"]
        )


@pytest.mark.parametrize("failure", ["answer", "kd", "injection"])
def test_teacher_is_evicted_on_retry_without_losing_other_losses(
    tmp_path, tiny, monkeypatch, failure
):
    from dataclasses import replace

    from test_outcome_learning import native_example

    from rsi.medchem import reasoning
    from rsi.medchem.common import digest

    TinySession, cfg, meta = tiny
    first = native_example()
    second = native_example(left="second rollout")
    kwargs = {"parent": "M0", "metadata": meta, "lr": 0.03}
    teacher = rt.TEACHER_ADAPTER
    with torch.random.fork_rng(devices=[]):
        trainer = TinySession(tmp_path, cfg, 14).start()
        trainer.train_step([replace(first, native=None)], key=digest("best"), **kwargs)
        control = [first, second]
        if failure == "kd":
            control[1] = replace(second, native=dict(second.native, teacher=None))
        trainer.start()
        expected = trainer.train_step(control, key=digest("control"), **kwargs)
        rng = torch.get_rng_state()
        trainer.start()
        original = native_distillation.backward
        ce = reasoning.window_loss
        attach = rt.add_frozen_teacher
        failures = []

        def inject(model, *args):
            attach(model, *args)
            if failure == "injection" and not failures:
                # PEFT rolls back the config but may leave registered LoRAs.
                del model.peft_config[teacher]
                failures.append(1)
                raise torch.cuda.OutOfMemoryError("injection")

        def kd(model, encoded, rollout, limit, *args, **kw):
            assert teacher in model.peft_config
            if failure == "kd" and rollout["reasoning"] == "second rollout":
                failures.append(limit)
                raise torch.cuda.OutOfMemoryError("second KD never fits")
            return original(model, encoded, rollout, limit, *args, **kw)

        def answer(model, *args, **kw):
            if teacher in model.peft_config and (failure == "answer" or failures):
                failures.append(1)
                raise torch.cuda.OutOfMemoryError("retained teacher prevents CE")
            return ce(model, *args, **kw)

        monkeypatch.setattr(rt, "add_frozen_teacher", inject)
        monkeypatch.setattr(native_distillation, "backward", kd)
        monkeypatch.setattr(reasoning, "window_loss", answer)
        result = trainer.train_step([first, second], key=digest("retry"), **kwargs)
        assert failures and (len(failures) > 1) == (failure == "kd")
        assert result["kd_oom_fallback"] == int(failure == "kd")
        assert result["pair_examples"] == 2 and result["kd_examples"] >= 1
        assert teacher not in trainer.model.peft_config
        assert not any(
            f".{teacher}." in name for name, _ in trainer.model.named_parameters()
        )
        for field in ("loss", "tokens", "peft", "grad_norm", "per_example"):
            assert result[field] == expected[field]
        assert torch.equal(rng, torch.get_rng_state())
