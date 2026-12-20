"""Gradient accumulation: the gradient of one optimiser step is the gradient of the weighted token
mean over ALL its examples, however they are split into micro-batches (`batch_size` x `grad_accum`).
An example's weight and its number of loss tokens count in every split, also with `batch_size=1`
(review comment 4810501696). SFT, OPSD and GRPO end to end through their trainers, loop
self-distillation through `run_loop` with the loss its trainer passes.

Training image only (torch), on CPU with tiny modules in place of the model: no GPU, no weights.
The optimiser is replaced by one that records the gradients it is asked to apply."""
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi.train import _runtime as rt
from rsi.train import data as D

SPECIAL = re.compile(r"(<\|[a-z_0-9]+\|>)")
VOCAB = 64
MSGS = [{"role": "user", "content": "What is 6 * 7?"}]


def fake_encode(text):
    """Special tokens -> one id in 0..7, every other character -> an id in 8..63."""
    ids = []
    for piece in SPECIAL.split(text):
        if SPECIAL.fullmatch(piece):
            ids.append(sum(piece.encode()) % 8)
        else:
            ids.extend(8 + ord(c) % (VOCAB - 8) for c in piece)
    return ids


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


@pytest.fixture
def applied(no_gpu, monkeypatch):
    """`run_loop`'s optimiser replaced: every `step()` appends the gradients it would apply (and
    applies nothing). Returns that list."""
    torch = no_gpu
    seen = []

    class Recorder:
        def __init__(self, params, **kw):
            self.params = list(params)
            self.param_groups = [dict(kw)]

        def step(self):
            seen.append([p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                         for p in self.params])

        def zero_grad(self, set_to_none=True):
            for p in self.params:
                p.grad = None

    monkeypatch.setattr(torch.optim, "AdamW", Recorder)
    return seen


def _same(torch, a, b, atol=1e-6):
    return len(a) == len(b) and all(torch.allclose(x, y, atol=atol, rtol=1e-5) for x, y in zip(a, b))


def _grads(torch, loss, model):
    params = [p for p in model.parameters() if p.requires_grad]
    return list(torch.autograd.grad(loss, params))


def test_loss_windows_preserve_problem_weight_and_step_count(no_gpu, applied):
    torch = no_gpu
    model = torch.nn.Linear(1, 1, bias=False)
    data = [torch.tensor([1., 2., 3., 4., 7.]), torch.tensor([9.])]

    def pieces(row):
        for chunk in row.split(2):
            yield model.weight.sum() * chunk.sum() / len(row), len(chunk), {}

    metrics = rt.run_loop(model, data, pieces, lr=1e-4, grad_accum=2, max_grad_norm=None)
    assert metrics["tokens"] == 6 and metrics["steps"] == len(applied) == 1
    assert applied[0][0].item() == pytest.approx((3.4 + 9) / 2)
    with pytest.raises(ValueError, match="empty micro-batch"):
        rt.run_loop(model, data, lambda row: iter(()), lr=1e-4)


# ---------------------------------------------------------------- tiny modules

def _tiny_lm(torch, seed=0):
    """A causal next-token model (running mean of embeddings), every parameter trainable."""

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.emb = torch.nn.Parameter(torch.randn(VOCAB, 12, generator=g))
            self.out = torch.nn.Parameter(0.7 * torch.randn(12, VOCAB, generator=g))

        @property
        def device(self):
            return self.emb.device

        def forward(self, input_ids, attention_mask=None):
            h = self.emb[input_ids % VOCAB]
            h = torch.tanh(h.cumsum(1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1))
            return SimpleNamespace(logits=h @ self.out)

    return Tiny()


def _adapter_lm(torch):
    """Frozen base plus a trainable 'adapter' delta that `disable_adapter` switches off (the OPSD teacher)."""

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.table = torch.nn.Parameter(torch.randn(VOCAB, 12, generator=g), requires_grad=False)
            self.head = torch.nn.Parameter(torch.randn(12, VOCAB, generator=g), requires_grad=False)
            self.lora_delta = torch.nn.ParameterDict(
                {"default": torch.nn.Parameter(0.3 * torch.randn(VOCAB, 12, generator=g))})
            self.enabled = True

        @property
        def device(self):
            return self.table.device

        @contextmanager
        def disable_adapter(self):
            self.enabled = False
            try:
                yield
            finally:
                self.enabled = True

        def forward(self, input_ids, attention_mask=None):
            ids = input_ids % VOCAB
            h = self.table[ids] + (self.lora_delta["default"][ids] if self.enabled else 0.0)
            h = torch.tanh(h.cumsum(1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1))
            return SimpleNamespace(logits=h @ self.head)

    return Fake()


def _loop_model(torch, vocab=12):
    """Logits that depend on the pass count and on an 'adapter' (as in tests/unit/test_train_loop_sd.py)."""

    class Inkling2LoopTextModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(loop_num_passes=3)

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.text = Inkling2LoopTextModel()
            self.table = torch.nn.Parameter(torch.randn(vocab, vocab, generator=g), requires_grad=False)
            self.lora_delta = torch.nn.ParameterDict(
                {"default": torch.nn.Parameter(0.5 * torch.randn(vocab, vocab, generator=g))})
            self.enabled = True

        @property
        def device(self):
            return self.table.device

        @contextmanager
        def disable_adapter(self):
            self.enabled = False
            try:
                yield
            finally:
                self.enabled = True

        def forward(self, input_ids, attention_mask=None):
            ids = input_ids.clamp(max=vocab - 1)
            logits = self.text.config.loop_num_passes * self.table[ids]
            return SimpleNamespace(logits=logits + self.lora_delta["default"][ids] if self.enabled else logits)

    return Fake()


def _fake_runtime(monkeypatch, torch, module, models):
    """Model loading / saving replaced by a tiny CPU model and a character tokenizer."""

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": fake_encode(text)}

    def load_model(base, **kw):
        models.append(module(torch))
        return models[-1], Tok(), {"base": base, "attention_only": True, "servable": True, "rank": kw["rank"]}

    def save_adapter(model, out_dir):
        blob = b"".join(p.detach().numpy().tobytes() for p in model.parameters())
        return {"adapter_dir": str(Path(out_dir) / "adapter"), "adapter_bytes": len(blob),
                "adapter_sha256": hashlib.sha256(blob).hexdigest(), "servable": True}

    monkeypatch.setattr(rt, "load_model", load_model)
    monkeypatch.setattr(rt, "save_adapter", save_adapter)


SPLITS = ((4, 1), (1, 4), (2, 2))  # (batch_size, grad_accum): one optimiser step over the same 4 examples


# ---------------------------------------------------------------- SFT

def _sft_rows():
    """Four examples with different weights and loss-token counts (5, 13, 12 and 9 tokens)."""
    return [{"id": "a", "messages": MSGS, "answer": "7", "weight": 1.0},
            {"id": "b", "messages": MSGS, "answer": "123456789", "weight": 3.0},
            {"id": "c", "messages": MSGS, "answer": "42", "reasoning": "6*7", "weight": 0.5},
            {"id": "d", "messages": MSGS, "answer": "forty", "weight": 2.0}]


def test_sft_step_gradient_does_not_depend_on_the_micro_batch_split(applied, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from rsi.train import sft

    models = []
    _fake_runtime(monkeypatch, torch, _tiny_lm, models)
    monkeypatch.setattr(sft, "check_against_template", lambda tok, exs: D.TemplateCheck(n_checked=len(exs)))
    f = tmp_path / "examples.jsonl"

    def step_grad(rows, batch_size, grad_accum):
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        applied.clear()
        m = sft.train_sft(f, tmp_path / f"o{batch_size}x{grad_accum}", max_steps=1, batch_size=batch_size,
                          grad_accum=grad_accum, max_grad_norm=None, warmup_steps=0, lr=0.1, log=lambda s: None)
        assert m["steps"] == 1 and m["micro_batches"] == grad_accum and len(applied) == 1
        return applied[0], m["loss_curve"][0]["loss"]

    rows = _sft_rows()
    encoded = [D.encode_example(D.SFTExample.from_dict(r), fake_encode) for r in rows]
    assert sorted(e.n_target for e in encoded) == [5, 9, 12, 13]
    # what one batch of all four gives: Σ_i w_i Σ_t nll_it / Σ_i w_i T_i
    model = _tiny_lm(torch)
    loss, _, _ = sft.sft_batch_loss(model, encoded)
    want = _grads(torch, loss, model)
    for batch_size, grad_accum in SPLITS:
        got, curve_loss = step_grad(rows, batch_size, grad_accum)
        assert _same(torch, got, want), (batch_size, grad_accum)
        assert curve_loss == pytest.approx(loss.item(), rel=1e-5, abs=1e-6)
    # with batch_size 1 an example's weight still counts ...
    flat, _ = step_grad([{**r, "weight": 1.0} for r in rows], 1, 4)
    assert not _same(torch, flat, want, atol=1e-4)
    # ... and so does its length: the mean of the per-example means is another gradient
    model = _tiny_lm(torch)
    per_example = sum(sft.sft_batch_loss(model, [e])[0] * e.weight for e in encoded) / sum(e.weight for e in encoded)
    assert not _same(torch, _grads(torch, per_example, model), want, atol=1e-4)
    assert sft.sft_batch_weight(encoded) == pytest.approx(sum(e.weight * e.n_target for e in encoded))


# ---------------------------------------------------------------- OPSD

def test_opsd_step_gradient_does_not_depend_on_the_micro_batch_split(applied, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from rsi.train import opsd

    models = []
    _fake_runtime(monkeypatch, torch, _adapter_lm, models)
    monkeypatch.setattr(opsd, "check_against_template", lambda tok, exs: D.TemplateCheck(n_checked=len(exs)))
    teacher = [{"role": "user", "content": "The answer is 42.\n\n" + MSGS[0]["content"]}]
    rows = [{"id": f"r{i}", "messages": MSGS, "teacher_messages": teacher, "answer": ans, "reasoning": why,
             "reasoning_effort": "medium", "weight": w}
            for i, (ans, why, w) in enumerate([("42", None, 1.0), ("41", "6*7 is 42, minus one", 3.0),
                                               ("forty-two", "hm", 0.5), ("7", None, 2.0)])]
    f = tmp_path / "rollouts.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    encoded = [D.encode_rollout(D.Rollout.from_dict(r), fake_encode) for r in rows]
    assert len({e.n_output for e in encoded}) == 4
    for div in ("reverse_kl", "jsd"):
        model = _adapter_lm(torch)
        loss, _, _ = opsd.opsd_batch_loss(model, encoded, top_k=8, divergence=div)
        want = _grads(torch, loss, model)
        for batch_size, grad_accum in SPLITS:
            applied.clear()
            m = opsd.train_opsd(f, tmp_path / f"{div}{batch_size}x{grad_accum}", steps=1, batch_size=batch_size,
                                grad_accum=grad_accum, top_k=8, divergence=div, max_grad_norm=None, warmup_steps=0,
                                eval_kl=False, log=lambda s: None)
            assert m["micro_batches"] == grad_accum and len(applied) == 1
            assert _same(torch, applied[0], want), (div, batch_size, grad_accum)
            assert m["loss_curve"][0]["loss"] == pytest.approx(loss.item(), rel=1e-5, abs=1e-6)
    # one rollout per micro-batch, each micro-batch its own mean: another gradient
    model = _adapter_lm(torch)
    means = sum(opsd.opsd_batch_loss(model, [e], top_k=8)[0] for e in encoded) / 4
    model2 = _adapter_lm(torch)
    whole = opsd.opsd_batch_loss(model2, encoded, top_k=8)[0]
    assert not _same(torch, _grads(torch, means, model), _grads(torch, whole, model2), atol=1e-4)


# ---------------------------------------------------------------- loop self-distillation

def test_loop_sd_step_gradient_does_not_depend_on_the_micro_batch_split(applied):
    torch = pytest.importorskip("torch")
    from rsi.train import loop_sd as ls
    from rsi.train.opsd import rollout_batch_weight

    def rollout(prompt, out, weight):
        ids = tuple(prompt + out[:-1])
        return D.EncodedRollout(ids, ids, len(prompt), len(prompt), tuple(out), weight)

    batch = [rollout([1, 2, 3], [4], 1.0), rollout([8, 9], [3, 2, 1, 5, 6, 7, 8, 9, 10], 3.0),
             rollout([5], [6, 7], 0.5), rollout([2, 2], [9, 8, 7], 2.0)]
    model = _loop_model(torch)
    loss, _, _ = ls.loop_sd_batch_loss(model, batch, top_k=4)
    want = _grads(torch, loss, model)
    # as train_loop_sd runs it: the batch's sum, normalised by the step's weighted token count
    for micro in ([batch], [[r] for r in batch], [batch[:1], batch[1:]]):
        applied.clear()
        loop = rt.run_loop(model, micro, lambda b: ls.loop_sd_batch_loss(model, b, top_k=4, denominator=1.0),
                           lr=0.1, grad_accum=len(micro), max_grad_norm=None, norm_fn=rollout_batch_weight,
                           log=lambda s: None)
        assert len(applied) == 1 and _same(torch, applied[0], want), [len(b) for b in micro]
        assert loop["curve"][0]["loss"] == pytest.approx(loss.item(), rel=1e-5, abs=1e-6)
    # the 1-token and the 9-token rollout are not worth the same
    applied.clear()
    rt.run_loop(model, [[r] for r in batch], lambda b: ls.loop_sd_batch_loss(model, b, top_k=4), lr=0.1,
                grad_accum=4, max_grad_norm=None, log=lambda s: None)
    assert not _same(torch, applied[0], want, atol=1e-4)


# ---------------------------------------------------------------- GRPO

def test_grpo_step_gradient_does_not_depend_on_the_micro_batch_split(applied):
    torch = pytest.importorskip("torch")
    from rsi.train import grpo as G

    def enc(prompt, out, adv):
        return G.EncodedGRPO(tuple(prompt + out[:-1]), len(prompt), tuple(out), adv)

    batch = [enc([1, 2, 3], [4, 5, 6, 7], 1.2), enc([8, 9], [3], -0.7), enc([10, 11, 12, 13], [20, 21, 22], 0.4),
             enc([5, 5], [1, 2, 3, 4, 5, 6, 7, 8, 9], -0.9)]
    # one batch: −Σ_i Σ_t objective_it / Σ_i T_i, π_old the round's start (ratio 1)
    model = _tiny_lm(torch)
    loss, _, _ = G.grpo_batch_loss(model, batch, G.round_start_logps(model, batch))
    want = _grads(torch, loss, model)
    for batch_size, grad_accum in SPLITS:
        applied.clear()
        loop, stats = G.grpo_round(_tiny_lm(torch), batch, steps=1, lr=0.1, seed=0, batch_size=batch_size,
                                   grad_accum=grad_accum, max_grad_norm=None, log=lambda s: None)
        assert stats["micro_batches"] == grad_accum and len(applied) == 1
        assert _same(torch, applied[0], want), (batch_size, grad_accum)
        assert loop["curve"][0]["loss"] == pytest.approx(loss.item(), rel=1e-5, abs=1e-6)


def test_run_loop_without_a_normaliser_averages_its_micro_batches(applied):
    """Callers that pass no `norm_fn` keep the previous behaviour: each micro-batch loss is a mean and
    the step averages them equally."""
    torch = pytest.importorskip("torch")
    model = _tiny_lm(torch)
    x = torch.tensor([[1, 2, 3]])

    def loss_fn(scale):
        return model(input_ids=x).logits.sum() * scale, 3, {"k": scale}

    loop = rt.run_loop(model, [1.0, 3.0], loss_fn, lr=0.1, grad_accum=2, max_grad_norm=None, log=lambda s: None)
    m2 = _tiny_lm(torch)
    want = _grads(torch, m2(input_ids=x).logits.sum() * 2.0, m2)
    assert _same(torch, applied[0], want) and loop["curve"][0]["k"] == pytest.approx(2.0)
    assert rt.step_groups(5, 2) == [range(2), range(2, 4), range(4, 5)]
