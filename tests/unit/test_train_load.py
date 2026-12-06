"""`rsi.train._runtime.load_model`: the LoRA / checkpointing options reach `get_peft_model`, and a
kept base (`reuse=True`) gives the trainers exactly what a fresh load gives (training image only:
real PEFT on a tiny CPU model behind a stand-in for Unsloth's FastModel; never the real weights)."""
import json
import sys
import types
from types import SimpleNamespace

import pytest

from rsi.train import _runtime as rt
from rsi.train import data as D

V = 64
MSGS = [{"role": "user", "content": "What is 6 * 7?"}]


@pytest.fixture
def env(monkeypatch):
    """CPU only (no CUDA context), a fake `unsloth` module, and no base kept after the test."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")

    def refuse(*a, **k):
        raise AssertionError("a CPU test tried to initialise CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *a, **k: None)
    for name in ("synchronize", "reset_peak_memory_stats", "manual_seed_all", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: None)
    for name in ("max_memory_allocated", "max_memory_reserved", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: 0)
    monkeypatch.setattr(rt, "versions", lambda: {})
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "unset-by-test")  # restored afterwards
    calls = []
    monkeypatch.setitem(sys.modules, "unsloth", _fake_unsloth(torch, calls))
    rt.release_model()
    yield SimpleNamespace(torch=torch, calls=calls)
    rt.release_model()


def _fake_unsloth(torch, calls):
    from peft import LoraConfig, get_peft_model

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class TinyBase(torch.nn.Module):
        """Causal: each block adds a running mean of tanh(q * k)."""

        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.emb = torch.nn.Embedding(V, 8)
            self.layers = torch.nn.ModuleList([Block(), Block()])
            self.lm_head = torch.nn.Linear(8, V, bias=False)
            with torch.no_grad():
                for p in self.parameters():
                    p.copy_(0.5 * torch.randn(p.shape, generator=g))

        @property
        def device(self):
            return self.emb.weight.device

        def forward(self, input_ids, attention_mask=None, **kw):
            x = self.emb(input_ids % V)
            n = torch.arange(1, x.shape[1] + 1).view(1, -1, 1)
            for b in self.layers:
                x = x + torch.tanh(b.self_attn.q_proj(x) * b.self_attn.k_proj(x)).cumsum(1) / n
            return SimpleNamespace(logits=self.lm_head(x))

    def tok(text, add_special_tokens=False):
        return {"input_ids": [8 + ord(c) % (V - 8) for c in text]}

    class FastModel:
        @staticmethod
        def from_pretrained(model_name, max_seq_length, load_in_4bit, full_finetuning):
            calls.append(("load", model_name))
            return TinyBase(), tok

        @staticmethod
        def get_peft_model(model, *, finetune_vision_layers, finetune_language_layers, finetune_attention_modules,
                           finetune_mlp_modules, r, lora_alpha, lora_dropout, bias, use_gradient_checkpointing,
                           random_state, target_modules=None, layers_to_transform=None):
            calls.append(("peft", {"r": r, "lora_alpha": lora_alpha, "target_modules": target_modules,
                                   "layers_to_transform": layers_to_transform,
                                   "use_gradient_checkpointing": use_gradient_checkpointing}))
            torch.manual_seed(random_state)  # Unsloth: transformers.set_seed(random_state)
            cfg = LoraConfig(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=list(target_modules or ["q_proj", "k_proj"]),
                             layers_to_transform=layers_to_transform,
                             layers_pattern="layers" if layers_to_transform is not None else None)
            return get_peft_model(model, cfg)

    return types.SimpleNamespace(FastModel=FastModel, __version__="fake")


def _loads(calls):
    return sum(c[0] == "load" for c in calls)


def _state(model):
    return rt._student_state(model)


def _equal(torch, a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_lora_and_checkpointing_options_reach_get_peft_model(env):
    torch = env.torch
    model, _, info = rt.load_model("base", max_seq_len=64, rank=4)
    peft = env.calls[-1][1]
    assert (peft["target_modules"], peft["layers_to_transform"], peft["use_gradient_checkpointing"]) == (
        None, None, "unsloth")
    assert not {"lora_modules", "lora_layers", "gradient_checkpointing", "base_reused"} & set(info)
    assert info["load_s"] >= 0 and info["adapter_load_s"] >= 0

    model, _, info = rt.load_model("base", max_seq_len=64, rank=4, lora_modules=("q_proj",), lora_layers=[1],
                                   gradient_checkpointing=True)
    peft = env.calls[-1][1]
    assert (peft["target_modules"], peft["layers_to_transform"], peft["use_gradient_checkpointing"]) == (
        ["q_proj"], [1], True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".layers.1.self_attn.q_proj." in n for n in trainable)
    assert (info["lora_modules"], info["lora_layers"], info["gradient_checkpointing"]) == (["q_proj"], [1], True)
    assert rt.lora_options() == {} and rt.lora_options(["k_proj"], (0,), False, True) == {
        "lora_modules": ["k_proj"], "lora_layers": [0], "gradient_checkpointing": False, "reuse": True}
    assert torch.is_tensor(next(model.parameters()))


def test_a_kept_base_is_reset_to_what_a_fresh_load_gives(env, tmp_path):
    torch = env.torch
    fresh_model, _, _ = rt.load_model("base", max_seq_len=64, rank=4, seed=3)  # reuse=False: the reference
    fresh = _state(fresh_model)
    del fresh_model

    model, tok, info = rt.load_model("base", max_seq_len=64, rank=4, seed=3, reuse=True)
    assert info["base_reused"] is False and _loads(env.calls) == 2 and _equal(torch, _state(model), fresh)
    # what a round leaves behind: trained student weights, a frozen teacher adapter, gradients
    model.save_pretrained(str(tmp_path / "teacher"), selected_adapters=[rt.STUDENT_ADAPTER])
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(1.0)
    model.save_pretrained(str(tmp_path / "trained"), selected_adapters=[rt.STUDENT_ADAPTER])
    rt.add_frozen_teacher(model, tmp_path / "teacher")
    model(input_ids=torch.tensor([[1, 2, 3]])).logits.sum().backward()
    assert rt.TEACHER_ADAPTER in model.peft_config

    again, tok2, info2 = rt.load_model("base", max_seq_len=64, rank=4, seed=3, reuse=True)
    assert again is model and tok2 is tok and _loads(env.calls) == 2  # not loaded again
    assert info2["base_reused"] is True and info2["load_s"] == 0.0 and info2["base_load_s"] == info["load_s"]
    assert rt.TEACHER_ADAPTER not in again.peft_config and again.training
    assert _equal(torch, _state(again), fresh)  # the fresh adapter of seed 3
    assert all(p.grad is None for p in again.parameters())
    assert all(p.requires_grad == ("lora_" in n) for n, p in again.named_parameters())

    # with an init adapter: its weights, whatever the seed
    cont, _, info3 = rt.load_model("base", max_seq_len=64, rank=4, seed=9, reuse=True, init_adapter=tmp_path / "trained")
    assert cont is model and info3["base_reused"] and info3["init_adapter_sha256"] == rt.tensors_sha256(
        tmp_path / "trained")
    from safetensors.torch import load_file

    saved = load_file(str(tmp_path / "trained" / "adapter_model.safetensors"))
    assert all(torch.equal(_state(cont)[k], v) for k, v in saved.items())

    # a fresh adapter of another seed, other settings, or a load without reuse: a new load
    _, _, info4 = rt.load_model("base", max_seq_len=64, rank=4, seed=4, reuse=True)
    assert info4["base_reused"] is False and _loads(env.calls) == 3
    _, _, info5 = rt.load_model("base", max_seq_len=128, rank=4, seed=4, reuse=True)
    assert info5["base_reused"] is False and _loads(env.calls) == 4
    rt.load_model("base", max_seq_len=128, rank=4, seed=4)
    assert _loads(env.calls) == 5 and not rt._KEPT


def test_consecutive_opsd_rounds_on_a_kept_base_give_the_same_adapters(env, tmp_path, monkeypatch):
    """Two rounds (the second continuing the first's adapter against it as frozen teacher), once with
    a load per round and once on one kept base: the same adapters, bit for bit."""
    from rsi.train import opsd

    monkeypatch.setattr(opsd, "check_against_template", lambda tok, exs: D.TemplateCheck(n_checked=len(exs)))
    rows = [{"id": f"r{i}", "messages": MSGS, "answer": ans, "reasoning_effort": "medium",
             "teacher_messages": [{"role": "user", "content": "The answer is 42.\n\n" + MSGS[0]["content"]}]}
            for i, ans in enumerate(["42", "41", "forty-two"])]
    f = tmp_path / "rollouts.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kw = {"base": "base", "rank": 4, "steps": 3, "lr": 0.05, "top_k": 8, "warmup_steps": 0, "log": lambda s: None}
    out = {}
    for reuse in (False, True):
        r1 = opsd.train_opsd(f, tmp_path / f"{reuse}1", seed=1, reuse_base=reuse, **kw)
        a1 = tmp_path / f"{reuse}1" / "adapter"
        r2 = opsd.train_opsd(f, tmp_path / f"{reuse}2", seed=2, init_adapter=a1, teacher_adapter=a1,
                             reuse_base=reuse, **kw)
        out[reuse] = (r1, r2)
    assert _loads(env.calls) == 3  # two loads without reuse, one with
    (n1, n2), (k1, k2) = out[False], out[True]
    assert k2["base_reused"] is True and k1["base_reused"] is False and "base_reused" not in n2
    assert (k1["adapter_sha256"], k2["adapter_sha256"]) == (n1["adapter_sha256"], n2["adapter_sha256"])
    assert [c["loss"] for c in k2["loss_curve"]] == [c["loss"] for c in n2["loss_curve"]]
    assert k2["eval_kl_before"] == n2["eval_kl_before"] and k2["load_s"] == 0.0
