"""CPU only. No model download, runner, live queue, CUDA or HF service."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from torch import nn

from rsi.medchem import vision_adapter as adapter
from rsi.medchem import vision_trial as trial
from rsi.medchem.common import digest, dumps, read, write


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.layers = nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)])
        self.vision_tower.merger = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
        self.requires_grad_(False)
        self.language_model = nn.Module()
        attn = self.language_model.self_attn = nn.Module()
        attn.lora_A = nn.ModuleDict({"default": nn.Linear(3, 3, bias=False)})
        attn.disable_adapters = False

    @contextmanager
    def disable_adapter(self):
        attn = self.language_model.self_attn
        attn.disable_adapters = True
        try:
            yield
        finally:
            attn.disable_adapters = False

    def forward(self, x):
        for layer in self.vision_tower.layers:
            x = layer(x)
        x = self.vision_tower.merger(x)
        attn = self.language_model.self_attn
        return x if attn.disable_adapters else x + attn.lora_A["default"](x)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with torch.random.fork_rng(devices=[]):
        yield


def trainer():
    torch.random.default_generator.manual_seed(877)
    model = TinyModel()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=1e-3, weight_decay=0)

    def backward(examples, mode, **kwargs):
        assert mode == "sft" and kwargs["profile"]
        value = model(torch.ones((1, 3))).square().sum()
        value.backward()
        return value.item(), 3, 0, {}

    return SimpleNamespace(
        model=model,
        params=params,
        optimizer=opt,
        _backward=backward,
        step=259,
        cfg={"rank": 2},
    )


@pytest.mark.parametrize("arm", adapter.ARMS)
def test_forward_backward_reload_and_m0_isolation(arm, tmp_path):
    t = trainer()
    x = torch.ones((1, 3))
    original = t.model(x)
    with t.model.disable_adapter():
        m0 = t.model(x)
    rng = torch.get_rng_state()
    layout = adapter.attach(t, arm, 19)
    assert torch.equal(rng, torch.get_rng_state())
    assert {info["group"] for info in layout.values()} == set(adapter.ARMS[arm])
    assert not any("layers.0" in key for key in layout)
    before = trial.calls(t.model, layout)
    assert torch.equal(t.model(x), original)
    trial.check_calls(t.model, before)
    result = adapter.train_batch(t, [x], trial.Recipe())
    adapter.require_updates(layout, [result])
    trained = t.model(x)
    assert not torch.equal(original, trained)
    with t.model.disable_adapter():
        assert torch.equal(m0, t.model(x))
    spec = {"arm": arm, "layout": layout, "protocol": {"parent_step": 259, "steps": 2}}
    folder = adapter.save_state(tmp_path, t, spec, [result])
    assert not (tmp_path / "adapter").exists()
    restored = trainer()
    assert layout == adapter.attach(restored, arm, 19)
    assert adapter.restore_state(folder, restored, spec) == [result]
    assert restored.step == t.step == 260
    assert torch.equal(trained, restored.model(x))
    for obj in (t, restored):
        adapter.train_batch(obj, [x], trial.Recipe())
    assert torch.equal(t.model(x), restored.model(x))
    with pytest.raises(adapter.Incompatible, match="unexpected"):
        adapter.restore_state(folder, restored, dict(spec, arm="changed"))
    (folder / "trial.pt").write_bytes(b"damaged")
    with pytest.raises(adapter.Incompatible, match="checksum"):
        adapter.restore_state(folder, restored, spec)


def test_no_silent_fallback():
    t = trainer()
    del t.model.vision_tower.merger
    with pytest.raises(adapter.Incompatible, match="missing connector"):
        adapter.attach(t, "V1", 4)
    t = trainer()
    layout = adapter.attach(t, "V2", 4)
    with pytest.raises(adapter.Incompatible, match="bypassed"):
        trial.check_calls(t.model, trial.calls(t.model, layout))
    with pytest.raises(adapter.Incompatible, match="never updated"):
        adapter.require_updates(layout, [{"changed": ["language"]}])


def test_prompt_excludes_labels_and_requires_drawings(monkeypatch):
    t = SimpleNamespace(proc=object(), cfg={"effort": "low"})
    item = SimpleNamespace(prompt="user", image_refs=("abc",))
    monkeypatch.setattr(
        trial.train,
        "encode_prompt",
        lambda *a, **k: SimpleNamespace(
            input_ids=torch.tensor([[1, 2, 3]]), pixel_values=1, image_grid_thw=2
        ),
    )
    prompt = trial.prompt(t, item)
    assert prompt["input_ids"].tolist() == [[1, 2, 3]]
    assert prompt["pixel_values"] == 1 and prompt["image_grid_thw"] == 2
    item.image_refs = ()
    with pytest.raises(adapter.Incompatible, match="drawings"):
        trial.prompt(t, item)


def test_metrics_only_measure_the_original_public_dev_tasks_once():
    records = [
        {
            "group": f"source-{i}",
            "split": "train_dev",
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [
                {"smiles": "C" * j + "C1CCCCC1", "value": j} for j in range(4)
            ],
        }
        for i in range(64)
    ]
    tasks = trial.task_set(records, "train_dev", 4261)

    seen = []

    def infer(task, seed):
        seen.append((task, seed))
        return {
            "answer": dumps(task.verifier_spec["expected"]),
            "reasoning": "",
            "reasoning_tokens": 0,
            "tokens": 21,
            "truncated": False,
        }

    result = trial.measure(tasks, 12, infer)
    assert result["n"] == result["exact"] == 64
    assert result["tokens"] == 21 and result["credit"] == 1
    assert result["diagnostics"]["measured"] == 64
    assert "controls" not in result and "direct_controls" not in result
    assert seen == [
        (t, trial.derive_seed("medchem-inference", t.task_id, 12)) for t in tasks
    ]
    altered = tasks[0].model_copy(update={"image_refs": ()})
    with pytest.raises(ValueError):
        trial.measure([altered], 12, infer)
    assert len(seen) == len(tasks)
    for flags in (
        {"finish_reason": "malformed"},
        {"tool_calls": [1]},
        {"truncated": True},
    ):
        failed = trial.measure(
            tasks[:1], 12, lambda *a, flags=flags: dict(infer(*a), **flags)
        )
        assert failed["exact"] == failed["credit"] == 0
        assert failed["invalid_rate"] == 1


def test_token_framing_excludes_unfinished_and_thought_only():
    tok = SimpleNamespace(
        eos_token_id=5,
        all_special_ids=[1, 2, 3, 4, 5],
        get_added_vocab=lambda: {"image": 6},
        convert_tokens_to_ids=lambda names: [1, 2, 3, 4, 5],
        decode=lambda ids, **kw: "".join(str(x) for x in ids),
    )
    assert trial.decode_turn(tok, [1, 2, 9, 4, 1, 3, 8, 4, 5]) == {
        "answer": "8",
        "ids": [1, 2, 9, 4, 1, 3, 8, 4, 5],
        "finish_reason": "stop",
        "reasoning": "9",
        "reasoning_tokens": 1,
        "truncated": False,
    }
    assert trial.decode_turn(tok, [1, 3, 8, 4, 5])["answer"] == "8"
    assert trial.decode_turn(tok, [1, 2, 9, 4, 5])["finish_reason"] == "malformed"
    assert trial.decode_turn(tok, [1, 3, 8, 4])["truncated"]
    double = [1, 3, 8, 4, 1, 3, 9, 4, 5]
    invalid = trial.decode_turn(tok, double)
    assert invalid["finish_reason"] == "malformed"
    assert invalid["ids"] == double
    assert invalid["answer"] == "138413945"


def test_compare_requires_same_training_data_and_supported_arms(tmp_path):
    def save(arm, seed=19, batches="same", status="complete"):
        folder = tmp_path / arm
        layout = {k: {"group": k} for k in adapter.ARMS[arm]}
        spec = {
            "arm": arm,
            "layout": layout,
            "protocol": {"seed": seed, "dev_size": 64},
        }
        write(folder / "trial.json", spec)
        write(
            folder / "report.json",
            {
                "arm": arm,
                "trial": digest(spec),
                "status": status,
                "examples": 16,
                "tokens": 234,
                "batches": batches,
                "updated": sorted({"language", *layout}),
                "peak_allocated_bytes": 400,
                "seconds": 12,
                "metrics": {
                    "n": 64,
                    "credit": 0.6 if arm == "V1" else 0.5,
                    "exact": 13,
                },
            },
        )
        return folder

    base = save("V0")
    score = trial.compare([base, save("V1")])
    assert score["V1"]["credit_delta"] == pytest.approx(0.1)
    assert score["V0"]["serving"]["status"] == "unverified"
    assert score["V1"]["serving"] == {
        "status": "unsupported",
        "projection": "connector",
        "restored": False,
    }
    for pair in (
        [base],
        [base, base],
        [base, save("V1", seed=18)],
        [base, save("V2", batches="changed")],
        [base, save("V3", status="incompatible")],
    ):
        with pytest.raises(ValueError):
            trial.compare(pair)


def test_interrupted_incompatible_and_production_output(tmp_path, monkeypatch):
    for name in ("assets/ckpt", "assets/public", "assets/hf"):
        (tmp_path / name).mkdir(parents=True)
    args = SimpleNamespace(
        arm="V1",
        gpu_seconds=30,
        steps=3,
        out=tmp_path / "assets/oops",
        ckpt=tmp_path / "assets/ckpt",
        public=tmp_path / "assets/public",
        hf=tmp_path / "assets/hf",
    )
    with pytest.raises(ValueError, match="production"):
        trial.run(args)
    assert not args.out.exists()
    args.out = tmp_path / "trials/V1"
    # Prevent environment changes from escaping this CPU-only unit test.
    monkeypatch.setattr(trial.os, "environ", dict(trial.os.environ))

    def experiment(args, check):
        raise trial.Incompatible("unknown vision layout")

    monkeypatch.setattr(trial, "experiment", experiment)
    assert trial.run(args)["status"] == "incompatible"
    (args.out / "stop").touch()
    assert trial.run(args)["status"] == "interrupted"
    assert "metrics" not in read(args.out / "report.json")


def test_generate_native_context_and_detect_silent_vision_bypass(monkeypatch):
    import sys

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(StoppingCriteriaList=list)
    )
    monkeypatch.setattr(trial.rt, "seed_everything", lambda seed: None)
    t = trainer()
    t.proc = SimpleNamespace(
        tokenizer=SimpleNamespace(
            eos_token_id=5,
            pad_token_id=0,
            all_special_ids=[1, 2, 3, 4, 5],
            get_added_vocab=dict,
            convert_tokens_to_ids=lambda names: [1, 2, 3, 4, 5],
            decode=lambda ids, **kw: "".join(str(x) for x in ids),
        )
    )
    t.model.config = SimpleNamespace(
        text_config=SimpleNamespace(max_position_embeddings=8192)
    )
    layout = adapter.attach(t, "V3", 18)
    monkeypatch.setattr(
        trial,
        "prompt",
        lambda *args: {
            "input_ids": torch.tensor([[48, 49, 50]]),
            "pixel_values": torch.ones((1, 3)),
        },
    )

    def fake_generate(**kwargs):
        assert kwargs["max_new_tokens"] == 8192 - 3
        assert kwargs["stopping_criteria"][0]() is False
        t.model(kwargs["pixel_values"])
        return torch.tensor([[48, 49, 50, 1, 3, 8, 4, 5]])

    t.model.generate = fake_generate
    result = trial.generate(t, object(), 98, layout, lambda: None)
    assert result["answer"] == "8" and result["tokens"] == 5
    t.model.generate = lambda **kwargs: torch.tensor([[48, 49, 50, 1, 3, 8, 4, 5]])
    with pytest.raises(adapter.Incompatible, match="bypassed"):
        trial.generate(t, object(), 98, layout, lambda: None)


def test_reconstruct_batches_after_interrupt(tmp_path):
    from test_stream import records

    t = trainer()
    layout = adapter.attach(t, "V2", 18)
    spec = {
        "layout": layout,
        "arm": "V2",
        "protocol": {"seed": 18, "parent_step": 259, "steps": 2},
    }
    recipe = trial.Recipe().upgraded()

    def stop_after_first():
        if t.step > 259:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        trial.train_arm(t, tmp_path, spec, records(), recipe, stop_after_first)
    restored = trainer()
    adapter.attach(restored, "V2", 18)
    history = trial.train_arm(restored, tmp_path, spec, records(), recipe, lambda: None)
    assert restored.step == 261
    assert [row["examples"] for row in history] == [16, 16]
    changed = records()
    for row in changed:
        row["group"] = "different-" + row["group"]
    with pytest.raises(adapter.Incompatible, match="training examples changed"):
        trial.train_arm(restored, tmp_path, spec, changed, recipe, lambda: None)


def test_transformers_inkling_tower_uses_all_eight_projections_on_cpu():
    """Random tiny architecture, no pretrained weights, processor, cache or CUDA."""
    inkling = pytest.importorskip("transformers.models.inkling2.modeling_inkling2")
    with torch.device("cpu"):
        t = trainer()
        cfg = inkling.Inkling2VisionConfig(
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            patch_size=2,
            posemb_grid_size=4,
            projection_hidden_dim=8,
            text_hidden_size=3,
        )
        tower = t.model.vision_tower = inkling.Inkling2VisionModel(cfg).requires_grad_(
            False
        )
        pixels, grid = torch.rand((4, 4, 4, 3)), torch.tensor([[1, 2, 2]])
        original = tower(pixels, grid).pooler_output
        layout = adapter.attach(t, "V3", 417)
        assert len(layout) == 8
        initial = tower(pixels, grid).pooler_output
        assert torch.equal(initial, original)
        initial.square().sum().backward()
        for name in layout:
            projection = t.model.get_submodule(name)
            assert projection.vision_delta[1].weight.grad.count_nonzero() > 0
        t.optimizer.step()
        assert not torch.equal(tower(pixels, grid).pooler_output, original)
        with t.model.disable_adapter():
            assert torch.equal(tower(pixels, grid).pooler_output, original)
