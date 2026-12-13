"""The trainer memory options against the reference path, on the CPU (training image only):

- `head="positions"` / `head_chunk` (rsi.train.heads): the LM head at the loss positions only, in
  chunks, for every trainer: the same losses and gradients;
- gradient checkpointing: the same loss and gradient;
- packing (rsi.train.sft): the same loss and gradient where the model keeps packed sequences
  apart, refused where it does not (Inkling 2 without the causal_conv1d kernel, a model that
  ignores positions).

Most of it runs on a tiny RANDOM configuration of the real Inkling 2 modeling code of the
installed Transformers (6 layers, hidden 32; never the released weights), wrapped in PEFT LoRA
like the trained model.
"""
import hashlib
import json
import platform
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi.train import _runtime as rt
from rsi.train import data as D

V_OUT = 128  # the tiny head's vocabulary; targets stay below it
MSGS = [{"role": "user", "content": "What is 6 * 7?"}]


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def no_gpu(monkeypatch):
    """CPU only, and no CUDA context ever (as in tests/unit/test_train_grpo.py)."""
    torch = pytest.importorskip("torch")

    def refuse(*a, **k):
        raise AssertionError("a CPU test tried to initialise CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *a, **k: None)
    for name in ("synchronize", "reset_peak_memory_stats", "manual_seed_all"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: 0)
    return torch


def tiny_inkling(torch, *, seed=0, lora=True, passes=2):
    """Inkling2LoopForCausalLM of a tiny random config (sliding window 5, relative bias 6, short
    convolutions, sinks, 4 experts, a loop of layers 2-3), float32, with a LoRA adapter on the
    query / key projections whose B is not zero (so the adapter matters). The embedding has the
    real vocabulary size so that the padding id 199,999 is a valid input."""
    pytest.importorskip("transformers.models.inkling2_loop")
    from transformers.models.inkling2_loop import modeling_inkling2_loop as M
    from transformers.models.inkling2_loop.configuration_inkling2_loop import (
        Inkling2LoopTextConfig,
    )

    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(
        vocab_size=200064, unpadded_vocab_size=V_OUT, hidden_size=32, num_hidden_layers=6,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, swa_num_attention_heads=2,
        swa_num_key_value_heads=1, swa_head_dim=16, sliding_window_size=5, d_rel=4, rel_extent=6,
        log_scaling_n_floor=4, layer_types=["hybrid_sliding", "hybrid"] * 3, moe_intermediate_size=16,
        n_routed_experts=4, num_experts_per_tok=2, n_layers_per_attn_res_block=2, loop_layer_index_start=2,
        loop_layer_index_end=4, loop_num_passes=passes, loop_gate_rank=4, pad_token_id=0, eos_token_id=1,
        final_logit_softcapping=2.0)  # a small cap, so that a head without it is visibly wrong
    cfg._attn_implementation = "eager"
    model = M.Inkling2LoopForCausalLM(cfg).float()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    if not lora:
        return model
    from peft import LoraConfig, get_peft_model

    pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj.linear", "k_proj.linear"],
                                          lora_dropout=0.0, init_lora_weights=False))
    return pm


def _lora(model):
    return [p for n, p in model.named_parameters() if p.requires_grad]


def _grads(torch, loss, params):
    return [g.detach().clone() for g in torch.autograd.grad(loss, params)]


def _close(torch, a, b, atol=1e-6):
    return all(torch.allclose(x, y, atol=atol, rtol=1e-5) for x, y in zip(a, b, strict=True))


HEADS = [("positions", None), ("full", 1), ("full", 3), ("positions", 1000)]


def _sft_batch():
    def ex(prompt, target, w=1.0, rid=""):
        ids = tuple(prompt + target)
        return D.EncodedExample(ids, tuple([D.IGNORE_INDEX] * len(prompt) + target), len(prompt), w, rid)

    return [ex([5, 6, 7, 8], [9, 10, 11, 12, 13]), ex([20, 21], [22, 23, 24], 2.0),
            ex([30, 31, 32, 33, 34, 35], [36, 37], 0.5)]


# ---------------------------------------------------------------- rsi.train.heads on Inkling 2

def test_logits_at_the_kept_positions_equal_the_reference_on_inkling(torch):
    from rsi.train import heads as hd

    model = tiny_inkling(torch)
    ids = torch.randint(2, V_OUT, (2, 11))
    ids[1, 8:] = D.PAD_TOKEN_ID
    mask = torch.ones_like(ids)
    mask[1, 8:] = 0
    rows, cols = torch.tensor([0, 0, 0, 1, 1]), torch.tensor([2, 5, 10, 3, 7])
    with torch.no_grad():
        want = model(input_ids=ids, attention_mask=mask).logits[rows, cols]
        assert want.shape == (5, V_OUT)
        kept = hd.logits_at(model, ids, mask, rows, cols, head="positions")
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            # Different row counts can change the last float32 bits on Apple
            # Silicon. Still require exact agreement between both 5-row paths.
            torch.testing.assert_close(kept, want, rtol=0, atol=4 * torch.finfo(want.dtype).eps)
        else:
            assert torch.equal(kept, want)
        h = hd.hidden_at(model, ids, mask, rows, cols)
        assert h.shape == (5, 32) and torch.equal(hd.head_fn(model)(h), kept)
        for chunk in (1, 2, 5, 64):
            got = hd.apply_at(model, ids, mask, rows, cols, lambda z: z, head_chunk=chunk)
            assert torch.allclose(got, want, atol=1e-6)
    assert hd.verify_head(model, ids, mask, rows, cols, head="positions", head_chunk=2)["positions"] == 5
    with pytest.raises(ValueError, match="ascend"):
        hd.keep_mask(ids.shape, torch.tensor([0, 0]), torch.tensor([5, 2]))
    with pytest.raises(ValueError, match="ascend"):
        hd.keep_mask(ids.shape, torch.tensor([1, 0]), torch.tensor([2, 5]))
    for bad in (("rows", None), ("full", 0), ("full", True), ("full", 1.5)):
        with pytest.raises(ValueError):
            hd.check_head(*bad)


def test_verify_head_refuses_a_head_that_is_not_the_models(torch, monkeypatch):
    from rsi.train import heads as hd

    model = tiny_inkling(torch)
    ids = torch.randint(2, V_OUT, (1, 9))
    rows, cols = torch.zeros(6, dtype=torch.long), torch.arange(3, 9)
    with torch.no_grad():  # logits well beyond the cap of 2, so that the softcap matters
        hd.find_head(model).lm_head.weight.mul_(50.0)
        assert float(model(input_ids=ids).logits.abs().max()) > 1.5
    hd.verify_head(model, ids, None, rows, cols, head="full", head_chunk=2)
    # the head without the softcap: the chunked path would compute other logits
    monkeypatch.setattr(hd, "head_fn", lambda m: lambda h: hd.find_head(m).lm_head(h).float())
    with pytest.raises(RuntimeError, match="differ from the reference"):
        hd.verify_head(model, ids, None, rows, cols, head="full", head_chunk=2)


def test_sft_loss_and_gradient_are_the_same_for_every_head_option(torch):
    from rsi.train.sft import sft_batch_loss

    model, batch = tiny_inkling(torch), _sft_batch()
    params = _lora(model)
    ref, n_in, _ = sft_batch_loss(model, batch)
    want = _grads(torch, ref, params)
    for head, chunk in HEADS:
        loss, n_in2, _ = sft_batch_loss(model, batch, head=head, head_chunk=chunk)
        assert n_in2 == n_in and torch.allclose(loss, ref, atol=1e-6), (head, chunk)
        assert _close(torch, _grads(torch, loss, params), want), (head, chunk)
    summed, _, _ = sft_batch_loss(model, batch, denominator=1.0, head_chunk=2)
    assert torch.allclose(summed, sft_batch_loss(model, batch, denominator=1.0)[0], atol=1e-5)


def test_grpo_log_probs_and_loss_are_the_same_for_every_head_option(torch):
    from rsi.train import grpo as G

    model = tiny_inkling(torch)
    batch = [G.EncodedGRPO((3, 4, 5, 6, 7, 8), 3, (6, 7, 8, 9), 1.2, "a"),
             G.EncodedGRPO((10, 11, 12), 2, (12, 13), -0.7, "b")]
    with torch.no_grad():
        old = G.round_start_logps(model, batch)
        for head, chunk in HEADS:
            again = G.round_start_logps(model, batch, head=head, head_chunk=chunk)
            assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(again, old))
    old = [o - 0.1 for o in old]  # a policy that has moved a little: ratios away from 1
    params = _lora(model)
    ref, _, ref_ex = G.grpo_batch_loss(model, batch, old)
    want = _grads(torch, ref, params)
    for head, chunk in HEADS:
        loss, _, ex = G.grpo_batch_loss(model, batch, old, head=head, head_chunk=chunk)
        assert torch.allclose(loss, ref, atol=1e-6) and ex == pytest.approx(ref_ex, abs=1e-6)
        assert _close(torch, _grads(torch, loss, params), want)


def _opsd_batch():
    return [D.EncodedRollout((5, 6, 7, 8, 9, 10), (5, 6, 40, 41, 7, 8, 9, 10), 3, 5, (8, 9, 10, 11), 1.0, "a"),
            D.EncodedRollout((20, 21, 22), (20, 50, 21, 22), 2, 3, (22, 23), 2.0, "b")]


def test_opsd_loss_targets_and_diagnostic_are_the_same_for_every_head_option(torch):
    from rsi.train import opsd

    model, batch = tiny_inkling(torch), _opsd_batch()
    params = _lora(model)
    for top_k, div in ((5, "reverse_kl"), (None, "reverse_kl"), (5, "jsd")):
        with torch.no_grad():
            t_ref = opsd.teacher_targets(model, batch, top_k=top_k, frozen_teacher=False)
        ref, _, _ = opsd.opsd_batch_loss(model, batch, top_k=top_k, divergence=div)
        want = _grads(torch, ref, params)
        for head, chunk in HEADS:
            with torch.no_grad():
                t = opsd.teacher_targets(model, batch, top_k=top_k, frozen_teacher=False, head=head, head_chunk=chunk)
            for a, b in zip(t, t_ref):
                assert (a is None and b is None) or torch.allclose(a.float(), b.float(), atol=1e-6)
            loss, _, _ = opsd.opsd_batch_loss(model, batch, top_k=top_k, divergence=div, head=head, head_chunk=chunk)
            assert torch.allclose(loss, ref, atol=1e-6), (top_k, div, head, chunk)
            assert _close(torch, _grads(torch, loss, params), want), (top_k, div, head, chunk)
    both = opsd.evaluate_divergences(model, batch, top_k=5, divergences=("reverse_kl", "jsd"))
    for head, chunk in HEADS:
        got = opsd.evaluate_divergences(model, batch, top_k=5, divergences=("reverse_kl", "jsd"), head=head,
                                        head_chunk=chunk)
        assert got == pytest.approx(both, abs=1e-6)


def test_loop_sd_loss_and_diagnostic_are_the_same_for_every_head_option(torch):
    from rsi.train import loop_sd as ls
    from rsi.train import loop_utils as lu

    model = tiny_inkling(torch, passes=2)
    assert lu.get_passes(model) == 2
    batch = [D.EncodedRollout((5, 6, 7, 8, 9), (5, 6, 7, 8, 9), 3, 3, (8, 9, 10)),
             D.EncodedRollout((20, 21, 22, 23), (20, 21, 22, 23), 2, 2, (22, 23, 24), 0.5)]
    params = _lora(model)
    kw = {"student_passes": 1, "teacher_passes": 2, "top_k": 6}
    ref, _, _ = ls.loop_sd_batch_loss(model, batch, **kw)
    want = _grads(torch, ref, params)
    ev = ls.evaluate_loop_kl(model, batch, **kw)
    assert ev["kl"] > 0
    for head, chunk in HEADS:
        loss, _, _ = ls.loop_sd_batch_loss(model, batch, head=head, head_chunk=chunk, **kw)
        assert torch.allclose(loss, ref, atol=1e-6) and _close(torch, _grads(torch, loss, params), want)
        got = ls.evaluate_loop_kl(model, batch, head=head, head_chunk=chunk, **kw)
        assert got["kl"] == pytest.approx(ev["kl"], abs=1e-6) and got["top1_agreement"] == ev["top1_agreement"]
    assert lu.get_passes(model) == 2  # the pass count is restored


def test_gradient_checkpointing_gives_the_same_loss_and_gradient(torch):
    from rsi.train.sft import sft_batch_loss

    model, batch = tiny_inkling(torch), _sft_batch()
    params = _lora(model)
    model.train()
    ref, _, _ = sft_batch_loss(model, batch)
    want = _grads(torch, ref, params)
    with warnings.catch_warnings():  # (renamed activation_checkpointing_enable in later releases)
        warnings.simplefilter("ignore", FutureWarning)
        model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert model.base_model.model.model.gradient_checkpointing
    for head, chunk in (("full", None), ("positions", 2)):
        loss, _, _ = sft_batch_loss(model, batch, head=head, head_chunk=chunk)
        assert torch.allclose(loss, ref, atol=1e-6) and _close(torch, _grads(torch, loss, params), want)


# ---------------------------------------------------------------- packing

def _segment_lm(torch, leak=False, vocab=V_OUT):
    """A causal model with an LM head and a softcap whose state at t is the running mean of the
    embeddings since the start of its sequence (where `position_ids` is 0): it keeps packed
    sequences apart. `leak=True` ignores the positions (one running mean over the whole row)."""

    class Cap(torch.nn.Module):
        def forward(self, z):
            return 3.0 * torch.tanh(z / 3.0)

    class SegmentLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.emb = torch.nn.Parameter(torch.randn(vocab, 12, generator=g))
            self.lm_head = torch.nn.Linear(12, vocab, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.randn(vocab, 12, generator=g))
            self.logit_softcap = Cap()
            self.calls = []

        @property
        def device(self):
            return self.emb.device

        def forward(self, input_ids, attention_mask=None, position_ids=None, seq_idx=None, logits_to_keep=0):
            self.calls.append(tuple(input_ids.shape))
            x = self.emb[input_ids % vocab]
            n = x.shape[1]
            ar = torch.arange(n).expand(x.shape[0], n)
            pos = ar if position_ids is None or leak else position_ids.expand(x.shape[0], n)
            cs = x.cumsum(1)
            start = ar - pos
            prev = torch.where((start > 0)[..., None], cs.gather(1, (start - 1).clamp(min=0)[..., None].expand_as(cs)),
                               torch.zeros_like(cs))
            h = torch.tanh((cs - prev) / (pos + 1)[..., None])
            if isinstance(logits_to_keep, torch.Tensor):
                h = h[logits_to_keep]
            return SimpleNamespace(logits=self.logit_softcap(self.lm_head(h).float()))

    return SegmentLM()


def test_packed_sft_loss_equals_the_padded_one_where_the_model_separates_sequences(torch):
    from rsi.train.sft import check_packing, sft_batch_loss, sft_packed_loss

    batch = _sft_batch()
    row = D.pack_examples(batch)
    assert row.position_ids == tuple(p for e in batch for p in range(len(e)))
    assert row.seq_idx == tuple(k for k, e in enumerate(batch) for _ in range(len(e)))
    assert [row.labels[s] for s in (0, 9, 14)] == [D.IGNORE_INDEX] * 3  # no prediction across a boundary
    model = _segment_lm(torch)
    params = [model.emb, model.lm_head.weight]
    ref, _, _ = sft_batch_loss(model, batch)
    want = _grads(torch, ref, params)
    for head, chunk in (("full", None), *HEADS):
        loss, n_in, _ = sft_packed_loss(model, batch, head=head, head_chunk=chunk)
        assert n_in == len(row) and torch.allclose(loss, ref, atol=1e-6), (head, chunk)
        assert _close(torch, _grads(torch, loss, params), want), (head, chunk)
    docs = [list(e.input_ids) for e in batch]
    verdict = check_packing(model, docs)
    assert verdict["ok"] and verdict["max_abs_diff_packed"] < 1e-5 and verdict["reason"] is None

    leaky = check_packing(_segment_lm(torch, leak=True), docs)
    assert not leaky["ok"] and leaky["max_abs_diff_packed"] > 0.01 and "differ" in leaky["reason"]
    with pytest.raises(ValueError):
        check_packing(model, docs[:1])


def test_packing_is_refused_on_inkling_without_the_convolution_kernel(torch):
    """The short convolutions of Inkling 2's key / value projections would mix the end of one packed
    sequence into the start of the next; given `seq_idx` the reference (CPU) convolution refuses."""
    from rsi.train.sft import check_packing

    model = tiny_inkling(torch, lora=False)
    docs = [[5, 6, 7, 8, 9, 10, 11, 12], [20, 21, 22, 23, 24, 25]]
    verdict = check_packing(model, docs)
    assert not verdict["ok"] and verdict["max_abs_diff_padded"] < 1e-5
    assert "raised" in verdict["reason"] and "causal_conv1d" in verdict["reason"]
    # without seq_idx the packed forward runs, and is visibly wrong for the second sequence
    with torch.no_grad():
        packed = model(input_ids=torch.tensor([docs[0] + docs[1]]),
                       position_ids=torch.tensor([list(range(8)) + list(range(6))])).logits[0]
        alone = model(input_ids=torch.tensor([docs[1]])).logits[0]
    assert float((packed[8:] - alone).abs().max()) > 0.01


def _fake_runtime(monkeypatch, torch, factory, models):
    def tok(text, add_special_tokens=False):
        return {"input_ids": [8 + ord(c) % (V_OUT - 8) for c in text]}

    def load_model(base, **kw):
        models.append(factory())
        return models[-1], tok, {"base": base, "attention_only": kw["attention_only"], "servable": True,
                                 "rank": kw["rank"], "load_kw": sorted(kw)}

    def save_adapter(model, out_dir):
        blob = b"".join(p.detach().numpy().tobytes() for p in model.parameters() if p.requires_grad)
        return {"adapter_dir": str(Path(out_dir) / "adapter"), "adapter_bytes": len(blob),
                "adapter_sha256": hashlib.sha256(blob).hexdigest(), "servable": True}

    monkeypatch.setattr(rt, "load_model", load_model)
    monkeypatch.setattr(rt, "save_adapter", save_adapter)


def _sft_file(tmp_path):
    rows = [{"id": f"e{i}", "messages": [{"role": "user", "content": q}], "answer": a}
            for i, (q, a) in enumerate([("6*7?", "42"), ("2+2?", "4"), ("name?", "Inkling"), ("1+1?", "2"),
                                         ("3*3?", "9")])]
    f = tmp_path / "sft.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return f


def test_train_sft_head_options_and_packing_end_to_end(no_gpu, monkeypatch, tmp_path):
    torch = no_gpu
    from rsi.train import sft

    models = []
    monkeypatch.setattr(sft, "check_against_template", lambda tok, exs: D.TemplateCheck(n_checked=len(exs)))
    _fake_runtime(monkeypatch, torch, lambda: _segment_lm(torch), models)
    f = _sft_file(tmp_path)
    kw = {"max_steps": 3, "batch_size": 2, "lr": 0.05, "seed": 2, "warmup_steps": 0, "log": lambda s: None}

    def params():
        return [p.detach().clone() for p in models[-1].parameters()]

    ref = sft.train_sft(f, tmp_path / "ref", **kw)
    p_ref = params()
    assert "head_check" not in ref and "packing_check" not in ref and ref["config"]["head"] == "full"
    assert max(rows for rows, _ in models[-1].calls) == 2  # padded batches of up to two
    for head, chunk in (("positions", None), ("full", 2)):
        m = sft.train_sft(f, tmp_path / f"{head}{chunk}", head=head, head_chunk=chunk, **kw)
        assert m["head_check"]["max_abs_diff"] < 1e-5
        assert [c["loss"] for c in m["loss_curve"]] == pytest.approx([c["loss"] for c in ref["loss_curve"]], abs=1e-6)
        assert _close(torch, params(), p_ref, atol=1e-5)

    packed = sft.train_sft(f, tmp_path / "packed", packing=True, max_batch_tokens=1000, **kw)
    assert packed["packing_check"]["ok"] and packed["steps"] == 3
    assert all(rows == 1 for rows, _ in models[-1].calls[-3:])  # one packed row per micro-batch
    assert packed["label_tokens"] > ref["label_tokens"]  # a row holds more than two examples

    # the default trainer call passes no new keyword to load_model
    assert ref["load_kw"] == ["alpha", "attention_only", "gc_keep_layers", "init_adapter", "max_seq_len",
                              "rank", "seed"]
    opt = sft.train_sft(f, tmp_path / "opt", lora_modules=["q_proj"], lora_layers=[0, 1],
                        gradient_checkpointing=True, reuse_base=True, **kw)
    assert {"lora_modules", "lora_layers", "gradient_checkpointing", "reuse"} <= set(opt["load_kw"])

    _fake_runtime(monkeypatch, torch, lambda: _segment_lm(torch, leak=True), models)
    with pytest.raises(sft.PackingRefused, match="packing refused"):
        sft.train_sft(f, tmp_path / "leak", packing=True, **kw)
    assert not (tmp_path / "leak" / "metrics.json").exists()


def test_pack_batches_fill_rows_and_cover_every_example_once():
    lengths = [5, 3, 9, 2, 7, 1, 4, 4]
    packs = D.pack_batches(lengths, 10, seed=0)
    assert sorted(i for p in packs for i in p) == list(range(8))
    assert all(sum(lengths[i] for i in p) <= 10 for p in packs)
    assert len(packs) == 4  # 35 tokens in rows of 10
    assert D.pack_batches(lengths, 10, seed=0) == packs and D.pack_batches(lengths, 10, seed=1) != packs
    assert len(D.epoch_packs(lengths, 10, seed=0, n_batches=9)) == 9
    with pytest.raises(ValueError, match="longer"):
        D.pack_batches(lengths, 8, seed=0)
