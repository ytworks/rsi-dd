import hashlib
import json
import math
import random
import struct
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi.train import _runtime as rt
from rsi.train import data as D
from rsi.train.opsd import (
    check_divergence,
    jsd_topk_tail_reference,
    kl_topk_tail_reference,
    topk_tail_buckets_reference,
)


def rand_logits(rng, v, scale=3.0):
    return [rng.gauss(0, scale) for _ in range(v)]


def kl_probs(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)


def binary_entropy(b):
    return -sum(x * math.log(x) for x in (b, 1 - b) if x > 0)


def test_reference_exact_kl_properties():
    rng = random.Random(0)
    s, t = rand_logits(rng, 50), rand_logits(rng, 50)
    assert kl_topk_tail_reference(s, s, None) == pytest.approx(0.0, abs=1e-12)
    exact = kl_topk_tail_reference(s, t, None)
    assert exact > 0
    # hand-computed two-token case: KL([.5,.5] || [.9,.1])
    want = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    assert kl_topk_tail_reference([0.0, 0.0], [math.log(0.9), math.log(0.1)], None) == pytest.approx(want)
    # shifting logits by a constant changes nothing
    assert kl_topk_tail_reference([x + 5 for x in s], t, None) == pytest.approx(exact)


def test_reference_topk_is_a_lower_bound_that_tightens_to_exact():
    rng = random.Random(1)
    for _ in range(20):
        s, t = rand_logits(rng, 40), rand_logits(rng, 40)
        exact = kl_topk_tail_reference(s, t, None)
        vals = [kl_topk_tail_reference(s, t, k) for k in (1, 4, 16, 39)]
        assert all(-1e-12 <= v <= exact + 1e-9 for v in vals)
        assert vals == sorted(vals)  # refining the partition never lowers the KL
        assert kl_topk_tail_reference(s, t, 40) == pytest.approx(exact)
        assert kl_topk_tail_reference(s, t, 1000) == pytest.approx(exact)


def test_reference_tail_bucket_by_hand():
    # teacher top-1 is token 0; the tail bucket merges tokens 1 and 2
    s, t = [math.log(p) for p in (0.2, 0.3, 0.5)], [math.log(p) for p in (0.7, 0.2, 0.1)]
    want = 0.2 * math.log(0.2 / 0.7) + 0.8 * math.log(0.8 / 0.3)
    assert kl_topk_tail_reference(s, t, 1) == pytest.approx(want)


# ---- the JSD loss: pure-Python reference ----

def test_buckets_are_those_of_the_reverse_kl():
    rng = random.Random(3)
    for k in (None, 1, 4, 16, 40):
        s, t = rand_logits(rng, 40), rand_logits(rng, 40)
        ps, pt = topk_tail_buckets_reference(s, t, k)
        assert len(ps) == len(pt) == (40 if k is None or k >= 40 else k + 1)
        assert sum(ps) == pytest.approx(1.0) and sum(pt) == pytest.approx(1.0)
        assert kl_probs(ps, pt) == pytest.approx(kl_topk_tail_reference(s, t, k), abs=1e-12)


def test_reference_jsd_by_hand():
    # full vocabulary, two tokens: p_T = [.9, .1], p_S = [.5, .5], beta = 0.5 -> M = [.7, .3]
    s, t = [0.0, 0.0], [math.log(0.9), math.log(0.1)]
    want = 0.5 * (0.9 * math.log(0.9 / 0.7) + 0.1 * math.log(0.1 / 0.3)) \
        + 0.5 * (0.5 * math.log(0.5 / 0.7) + 0.5 * math.log(0.5 / 0.3))
    assert jsd_topk_tail_reference(s, t, None) == pytest.approx(want)
    assert jsd_topk_tail_reference(s, t, None, 0.5) == pytest.approx(want)  # 0.5 is the default
    # tail bucket, beta = 0.25: teacher top-1 is token 0, tokens 1 and 2 form the tail
    s, t = [math.log(p) for p in (0.2, 0.3, 0.5)], [math.log(p) for p in (0.7, 0.2, 0.1)]
    pt, ps, b = (0.7, 0.3), (0.2, 0.8), 0.25
    m = [b * x + (1 - b) * y for x, y in zip(pt, ps)]
    want = b * kl_probs(pt, m) + (1 - b) * kl_probs(ps, m)
    assert m == pytest.approx([0.325, 0.675])
    assert jsd_topk_tail_reference(s, t, 1, b) == pytest.approx(want)


def test_reference_jsd_properties():
    rng = random.Random(4)
    for _ in range(10):
        s, t = rand_logits(rng, 30), rand_logits(rng, 30)
        for k in (None, 1, 4):
            for b in (0.0, 0.1, 0.5, 0.9, 1.0):  # zero when the distributions match
                assert jsd_topk_tail_reference(s, s, k, b) == pytest.approx(0.0, abs=1e-12)
            assert jsd_topk_tail_reference(s, t, k, 0.0) == 0.0 == jsd_topk_tail_reference(s, t, k, 1.0)
            for b in (0.1, 0.5, 0.9):  # positive, and bounded by the binary entropy of beta
                assert 0 < jsd_topk_tail_reference(s, t, k, b) <= binary_entropy(b) + 1e-12
        exact = jsd_topk_tail_reference(s, t, None)
        # beta = 0.5 is symmetric; in general JSD_b(T, S) = JSD_{1-b}(S, T)
        assert jsd_topk_tail_reference(t, s, None) == pytest.approx(exact)
        assert jsd_topk_tail_reference(t, s, None, 0.3) == pytest.approx(jsd_topk_tail_reference(s, t, None, 0.7))
        # shifting logits by a constant changes nothing
        assert jsd_topk_tail_reference([x + 5 for x in s], [x - 2 for x in t], None) == pytest.approx(exact)
    # finite even for (numerically) disjoint distributions, where both KLs are huge: log 2 at beta = 0.5
    s, t = [50.0, -50.0, -50.0], [-50.0, 50.0, -50.0]
    assert kl_topk_tail_reference(s, t, None) > 90
    assert jsd_topk_tail_reference(s, t, None) == pytest.approx(math.log(2))
    assert jsd_topk_tail_reference(s, t, 1) == pytest.approx(math.log(2))


def test_reference_jsd_limits_are_the_two_kls():
    """JSD_b / b -> KL(p_T || p_S) as b -> 0, and JSD_b / (1 - b) -> KL(p_S || p_T) (the reverse
    KL of `kl_topk_tail_reference`) as b -> 1, on the same buckets."""
    rng = random.Random(5)
    for _ in range(10):
        s, t = rand_logits(rng, 30, scale=1.0), rand_logits(rng, 30, scale=1.0)
        for k in (None, 1, 4, 16):
            ps, pt = topk_tail_buckets_reference(s, t, k)
            forward, reverse = kl_probs(pt, ps), kl_topk_tail_reference(s, t, k)
            eps = 1e-6
            assert jsd_topk_tail_reference(s, t, k, eps) / eps == pytest.approx(forward, rel=1e-3, abs=1e-9)
            assert jsd_topk_tail_reference(s, t, k, 1 - eps) / eps == pytest.approx(reverse, rel=1e-3, abs=1e-9)
            # and it goes to zero continuously at both ends
            vals = [jsd_topk_tail_reference(s, t, k, b) for b in (1e-2, 1e-4, 1e-6)]
            assert vals == sorted(vals, reverse=True) and vals[-1] < 1e-4


def test_reference_jsd_topk_is_a_lower_bound_that_tightens_to_exact():
    rng = random.Random(6)
    for _ in range(20):
        s, t = rand_logits(rng, 40), rand_logits(rng, 40)
        for b in (0.2, 0.5, 0.8):
            exact = jsd_topk_tail_reference(s, t, None, b)
            vals = [jsd_topk_tail_reference(s, t, k, b) for k in (1, 4, 16, 38)]
            assert all(-1e-12 <= v <= exact + 1e-9 for v in vals)
            assert vals == sorted(vals)  # refining the partition never lowers a divergence
            # a one-token tail is the exact value; K >= V is the full vocabulary
            for k in (39, 40, 1000):
                assert jsd_topk_tail_reference(s, t, k, b) == pytest.approx(exact)


def test_check_divergence():
    check_divergence("reverse_kl", 0.5)
    check_divergence("reverse_kl", 7.0)  # beta is not used by the reverse KL
    for b in (0, 0.0, 0.3, 1, 1.0):
        check_divergence("jsd", b)
    check_divergence("jsd", 0.3, training=True)
    for div, b, training in (("forward_kl", 0.5, False), ("JSD", 0.5, False), ("jsd", -0.1, False),
                             ("jsd", 1.5, False), ("jsd", "0.5", False), ("jsd", True, False),
                             ("jsd", float("nan"), False), ("jsd", 0.0, True), ("jsd", 1.0, True)):
        with pytest.raises(ValueError):
            check_divergence(div, b, training=training)
    with pytest.raises(ValueError):
        jsd_topk_tail_reference([0.0], [0.0], None, 2.0)


def test_lr_schedule():
    assert [round(rt.lr_at(i, 10, 1.0, 4), 6) for i in range(4)] == [0.25, 0.5, 0.75, 1.0]
    assert rt.lr_at(4, 10, 1.0, 4) == pytest.approx(1.0)
    cos = [rt.lr_at(i, 10, 1.0, 0) for i in range(10)]
    assert cos[0] == 1.0 and cos == sorted(cos, reverse=True) and cos[-1] > 0
    assert rt.lr_at(9, 10, 2.0, 0, "linear") == pytest.approx(0.2)
    assert rt.lr_at(7, 10, 2.0, 2, "constant") == 2.0
    assert rt.lr_at(9, 10, 1.0, 0, "cosine", min_ratio=0.5) > 0.5
    with pytest.raises(ValueError):
        rt.lr_at(10, 10, 1.0)
    with pytest.raises(ValueError):
        rt.lr_at(0, 10, 1.0, 0, "exp")


def _write_adapter(d, names, meta=None):
    header, data = {}, b""
    for n in names:
        header[n] = {"dtype": "U8", "shape": [4], "data_offsets": [len(data), len(data) + 4]}
        data += n.encode()[-4:]
    if meta:
        header["__metadata__"] = meta
    blob = json.dumps(header).encode()
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + data)


def test_servable_only_when_every_tensor_is_an_attention_projection(tmp_path):
    p = "base_model.model.model.language_model.layers"
    attn = [f"{p}.0.self_attn.q_proj.linear.lora_A.weight", f"{p}.0.self_attn.o_proj.gate_proj.lora_B.weight"]
    _write_adapter(tmp_path / "a", attn, meta={"format": "pt"})
    _write_adapter(tmp_path / "b", attn + [f"{p}.0.mlp.experts.lora_A.weight"])
    assert rt.is_servable(tmp_path / "a") and not rt.is_servable(tmp_path / "b")
    assert rt.adapter_tensor_names(tmp_path / "a") == sorted(attn)
    # the tensor hash ignores metadata but not content
    _write_adapter(tmp_path / "c", attn, meta={"format": "other"})
    assert rt.tensors_sha256(tmp_path / "a") == rt.tensors_sha256(tmp_path / "c")
    assert rt.tensors_sha256(tmp_path / "a") != rt.tensors_sha256(tmp_path / "b")


def test_train_modules_import_without_torch():
    import rsi.train.opsd
    import rsi.train.sft  # noqa: F401


# ---- torch implementation against the reference (skipped in the dev image) ----

def test_torch_kl_matches_reference_on_tiny_inputs():
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import kl_from_teacher, kl_topk_tail, teacher_topk

    rng = random.Random(2)
    s = [rand_logits(rng, 30) for _ in range(6)]
    t = [rand_logits(rng, 30) for _ in range(6)]
    S, T = torch.tensor(s), torch.tensor(t)
    for k in (None, 1, 5, 29, 30, 256):
        got = kl_topk_tail(S, T, k)
        want = [kl_topk_tail_reference(a, b, k) for a, b in zip(s, t)]
        assert got.shape == (6,)
        assert got.tolist() == pytest.approx(want, rel=1e-4, abs=1e-5)
    # exact variant equals torch's own KL
    ref = torch.nn.functional.kl_div(torch.log_softmax(T, -1), torch.log_softmax(S, -1),
                                     reduction="none", log_target=True).sum(-1)
    assert torch.allclose(kl_topk_tail(S, T, None), ref, atol=1e-5)
    # cached teacher triple gives the same loss; bf16 inputs are handled in float32
    idx, top, tail = teacher_topk(T, 5)
    assert torch.allclose(kl_from_teacher(S, idx, top, tail), kl_topk_tail(S, T, 5))
    assert torch.isfinite(kl_topk_tail(S.bfloat16(), T.bfloat16(), 5)).all()


def test_torch_kl_gradient_reaches_only_the_student_and_lowers_the_kl():
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import kl_topk_tail

    torch.manual_seed(0)
    S = torch.randn(4, 50, requires_grad=True)
    T = torch.randn(4, 50, requires_grad=True)
    first = None
    for _ in range(500):
        loss = kl_topk_tail(S, T, 8).sum()
        first = first if first is not None else loss.item()
        (g,) = torch.autograd.grad(loss, S)
        S = (S - 2.0 * g).detach().requires_grad_(True)
    assert T.grad is None
    assert loss.item() < 0.1 * first
    # a student with zero tail mass gives a finite loss
    S0 = torch.full((1, 50), float("-inf"))
    S0[0, T[0].argmax()] = 0.0
    assert torch.isfinite(kl_topk_tail(S0, T.detach()[:1], 8)).all()


# ---- the JSD loss: torch implementation (CPU tensors only; skipped in the dev image) ----

BETAS = (0.0, 0.1, 0.5, 0.9, 1.0)


def _jsd_direct(torch, S, T, beta):
    """Full-vocabulary JSD_beta(teacher, student) written out in probabilities (a second,
    independent torch implementation), the teacher detached."""
    ps, pt = torch.softmax(S.double(), -1), torch.softmax(T.detach().double(), -1)
    m = beta * pt + (1 - beta) * ps
    return beta * (pt * (pt.log() - m.log())).sum(-1) + (1 - beta) * (ps * (ps.log() - m.log())).sum(-1)


def test_torch_jsd_matches_reference_on_tiny_inputs():
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import (
        divergence_from_teacher,
        jsd_from_teacher,
        jsd_topk_tail,
        kl_from_teacher,
        teacher_topk,
    )

    rng = random.Random(7)
    s = [rand_logits(rng, 30) for _ in range(6)]
    t = [rand_logits(rng, 30) for _ in range(6)]
    S, T = torch.tensor(s), torch.tensor(t)
    for k in (None, 1, 5, 29, 30, 256):
        for b in BETAS:
            got = jsd_topk_tail(S, T, k, b)
            want = [jsd_topk_tail_reference(x, y, k, b) for x, y in zip(s, t)]
            assert got.shape == (6,) and got.dtype == torch.float32
            assert got.tolist() == pytest.approx(want, rel=1e-4, abs=1e-5), (k, b)
    assert torch.equal(jsd_topk_tail(S, T, 5), jsd_topk_tail(S, T, 5, 0.5))  # beta 0.5 is the default
    assert torch.allclose(jsd_topk_tail(S, T, None, 0.3).double(), _jsd_direct(torch, S, T, 0.3), atol=1e-5)

    # top_k=None is the bucketed form with K = V: every token its own bucket and an empty tail
    order = T.argsort(-1, descending=True)
    logp = torch.log_softmax(T, -1)
    empty_tail = torch.full((6,), float("-inf"))
    for b in BETAS:
        full = jsd_topk_tail(S, T, None, b)
        bucketed = jsd_from_teacher(S, order, logp.gather(-1, order), empty_tail, b)
        assert torch.isfinite(bucketed).all() and torch.allclose(bucketed, full, atol=1e-6)
        assert torch.allclose(jsd_topk_tail(S, T, 29, b), full, atol=1e-5)  # a one-token tail
    # (the same holds for the reverse KL)
    assert torch.allclose(kl_from_teacher(S, order, logp.gather(-1, order), empty_tail),
                          kl_from_teacher(S, None, logp, None), atol=1e-6)

    # cached teacher triple gives the same loss; bf16 inputs are handled in float32
    idx, top, tail = teacher_topk(T, 5)
    assert torch.equal(jsd_from_teacher(S, idx, top, tail, 0.3), jsd_topk_tail(S, T, 5, 0.3))
    assert torch.isfinite(jsd_topk_tail(S.bfloat16(), T.bfloat16(), 5)).all()
    # the dispatcher: the reverse KL is `kl_from_teacher` itself, the JSD `jsd_from_teacher`
    assert torch.equal(divergence_from_teacher(S, idx, top, tail), kl_from_teacher(S, idx, top, tail))
    assert torch.equal(divergence_from_teacher(S, idx, top, tail, divergence="reverse_kl", jsd_beta=0.1),
                       kl_from_teacher(S, idx, top, tail))
    assert torch.equal(divergence_from_teacher(S, idx, top, tail, divergence="jsd", jsd_beta=0.1),
                       jsd_from_teacher(S, idx, top, tail, 0.1))
    with pytest.raises(ValueError):
        divergence_from_teacher(S, idx, top, tail, divergence="forward_kl")
    with pytest.raises(ValueError):
        jsd_from_teacher(S, idx, top, tail, 1.5)
    # symmetric at beta = 0.5 (full vocabulary), and zero when the distributions match
    assert torch.allclose(jsd_topk_tail(S, T, None), jsd_topk_tail(T, S, None), atol=1e-6)
    for k in (None, 5):
        assert jsd_topk_tail(S, S, k).abs().max() < 1e-6


def test_torch_jsd_gradient_reaches_only_the_student_and_lowers_it():
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import jsd_topk_tail

    torch.manual_seed(0)
    # the gradient goes through M as well: equal to the one of the direct formula
    S = torch.randn(4, 50, requires_grad=True)
    T = torch.randn(4, 50, requires_grad=True)
    for b in (0.1, 0.5, 0.9):
        (g,) = torch.autograd.grad(jsd_topk_tail(S, T, None, b).sum(), S)
        (want,) = torch.autograd.grad(_jsd_direct(torch, S, T, b).sum(), S)
        assert torch.allclose(g, want, atol=1e-6)  # (the gradient of a float32 leaf is float32)
        # and nothing reaches the teacher
        assert torch.autograd.grad(jsd_topk_tail(S, T, 8, b).sum(), [S, T], allow_unused=True)[1] is None
    assert T.grad is None

    for b in (0.1, 0.5, 0.9):
        Sb, first = S.detach().clone().requires_grad_(True), None
        for _ in range(500):
            loss = jsd_topk_tail(Sb, T, 8, b).sum()
            first = first if first is not None else loss.item()
            (g,) = torch.autograd.grad(loss, Sb)
            assert torch.isfinite(g).all()
            Sb = (Sb - 4.0 * g).detach().requires_grad_(True)
        assert T.grad is None
        assert loss.item() < 0.1 * first, b
    # a student with zero tail mass gives a finite loss (bounded by log 2 per position)
    S0 = torch.full((1, 50), float("-inf"))
    S0[0, T[0].argmax()] = 0.0
    got = jsd_topk_tail(S0, T.detach()[:1], 8)
    assert torch.isfinite(got).all() and got.item() <= math.log(2) + 1e-6


# ---- the JSD through opsd_batch_loss, the teacher cache and train_opsd (tiny CPU model) ----

VOCAB = 64
MSGS = [{"role": "user", "content": "What is 6 * 7?"}]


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


def _adapter_lm(torch):
    """Base table plus a trainable 'adapter' delta that `disable_adapter` switches off."""

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.table = torch.nn.Parameter(torch.randn(VOCAB, 12, generator=g), requires_grad=False)
            self.head = torch.nn.Parameter(torch.randn(12, VOCAB, generator=g), requires_grad=False)
            self.lora_delta = torch.nn.ParameterDict(
                {"default": torch.nn.Parameter(0.3 * torch.randn(VOCAB, 12, generator=g))})
            self.enabled = True
            self.calls = []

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
            self.calls.append("student" if self.enabled else "teacher")
            ids = input_ids % VOCAB
            h = self.table[ids] + (self.lora_delta["default"][ids] if self.enabled else 0.0)
            h = torch.tanh(h.cumsum(1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1))
            return SimpleNamespace(logits=h @ self.head)

    return Fake()


def _rollout(sp, tp, out, rid, weight=1.0):
    return D.EncodedRollout(tuple(sp + out[:-1]), tuple(tp + out[:-1]), len(sp), len(tp), tuple(out), weight, rid)


def _batch():
    return [_rollout([1, 2, 3], [1, 2, 3, 30, 31], [4, 5, 6, 7], "a"),
            _rollout([8, 9], [8, 9, 40], [3, 2, 1], "b", weight=2.0)]


def test_opsd_loss_with_both_divergences_and_the_teacher_cache(tmp_path):
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import (
        TeacherCache,
        evaluate_divergences,
        evaluate_kl,
        kl_from_teacher,
        opsd_batch_loss,
        teacher_targets,
    )

    model, batch = _adapter_lm(torch), _batch()
    params = [model.lora_delta["default"]]

    def loss_and_grad(batch, cache, **kw):
        model.calls.clear()
        loss, _, _ = opsd_batch_loss(model, batch, top_k=6, cache=cache, **kw)
        (grad,) = torch.autograd.grad(loss, params)
        return loss.detach(), grad, list(model.calls)

    # the default is the reverse KL exactly as before: weighted token mean of kl_from_teacher
    plain_kl, plain_kl_grad, _ = loss_and_grad(batch, None)
    targets = teacher_targets(model, batch, top_k=6, frozen_teacher=False)
    rows = torch.tensor([i for i, r in enumerate(batch) for _ in range(r.n_output)])
    cols = torch.tensor([p for r in batch for p in r.student_pos])
    ids = torch.tensor(D.pad_batch([r.student_ids for r in batch], D.PAD_TOKEN_ID))
    mask = torch.tensor(D.pad_batch([[1] * len(r.student_ids) for r in batch], 0))
    kl = kl_from_teacher(model(input_ids=ids, attention_mask=mask).logits[rows, cols], *targets)
    w = torch.tensor([r.weight for r in batch])[rows]
    assert torch.equal(plain_kl, ((kl * w).sum() / w.sum().clamp_min(1e-8)).detach())
    explicit, explicit_grad, _ = loss_and_grad(batch, None, divergence="reverse_kl", jsd_beta=0.2)
    assert torch.equal(explicit, plain_kl) and torch.equal(explicit_grad, plain_kl_grad)

    plain_jsd, plain_jsd_grad, calls = loss_and_grad(batch, None, divergence="jsd")
    assert calls == ["teacher", "student"] and 0 < plain_jsd < math.log(2) and plain_jsd != plain_kl
    assert not torch.equal(plain_jsd_grad, plain_kl_grad)
    assert loss_and_grad(batch, None, divergence="jsd", jsd_beta=0.2)[0] != plain_jsd
    with pytest.raises(ValueError, match="divergence"):
        opsd_batch_loss(model, batch, top_k=6, divergence="kl")

    # the cache is unchanged by the divergence: miss then hit, bit-identical to no cache, for both
    for div, want, want_grad in (("jsd", plain_jsd, plain_jsd_grad), ("reverse_kl", plain_kl, plain_kl_grad)):
        cache = TeacherCache(tmp_path / div, teacher="t", top_k=6)
        first, first_grad, calls = loss_and_grad(batch, cache, divergence=div)
        assert calls == ["teacher", "student"] and (cache.hits, cache.misses, cache.written) == (0, 2, 2)
        again, again_grad, calls = loss_and_grad(batch, cache, divergence=div)
        assert calls == ["student"] and (cache.hits, cache.misses, cache.written) == (2, 2, 2)
        for loss, grad in ((first, first_grad), (again, again_grad)):
            assert torch.equal(loss, want) and torch.equal(grad, want_grad)
    # targets stored by a reverse-KL run serve a JSD run: same file names, same values
    later = TeacherCache(tmp_path / "reverse_kl", teacher="t", top_k=6)
    loss, grad, calls = loss_and_grad(batch, later, divergence="jsd")
    assert calls == ["student"] and torch.equal(loss, plain_jsd) and torch.equal(grad, plain_jsd_grad)
    assert sorted(p.name for p in (tmp_path / "jsd").iterdir()) == sorted(p.name for p in (tmp_path / "reverse_kl").iterdir())

    # evaluation: both divergences from one pass, the same with and without the cache
    model.calls.clear()
    both = evaluate_divergences(model, batch, top_k=6, divergences=("reverse_kl", "jsd"))
    assert model.calls == ["teacher", "student"] * 2
    assert both["reverse_kl"] == evaluate_kl(model, batch, top_k=6)
    assert both["jsd"] == evaluate_divergences(model, batch, top_k=6, divergences=("jsd",))["jsd"]
    assert 0 < both["jsd"] < math.log(2) and both["reverse_kl"] > 0
    fresh = TeacherCache(tmp_path / "eval", teacher="t", top_k=6)
    for _ in range(2):  # a miss that stores, then a hit
        model.calls.clear()
        assert evaluate_divergences(model, batch, top_k=6, cache=fresh, divergences=("reverse_kl", "jsd")) == both
    assert model.calls == ["student"] * 2 and (fresh.hits, fresh.misses, fresh.written) == (2, 2, 2)


def _fake_runtime(monkeypatch, torch, models):
    """Model loading / saving replaced by the tiny CPU model and a character tokenizer."""

    def tok(text, add_special_tokens=False):
        return {"input_ids": [8 + ord(c) % (VOCAB - 8) for c in text]}

    def load_model(base, **kw):
        models.append(_adapter_lm(torch))
        return models[-1], tok, {"base": base, "attention_only": kw["attention_only"], "servable": True,
                                 "rank": kw["rank"], "init_adapter": kw["init_adapter"]}

    def save_adapter(model, out_dir):
        blob = b"".join(p.detach().numpy().tobytes() for p in model.parameters())
        return {"adapter_dir": str(Path(out_dir) / "adapter"), "adapter_bytes": len(blob),
                "adapter_sha256": hashlib.sha256(blob).hexdigest(), "servable": True}

    monkeypatch.setattr(rt, "load_model", load_model)
    monkeypatch.setattr(rt, "save_adapter", save_adapter)


def test_train_opsd_with_the_jsd(no_gpu, monkeypatch, tmp_path):
    torch = no_gpu
    from rsi.train import opsd

    models = []
    _fake_runtime(monkeypatch, torch, models)
    monkeypatch.setattr(opsd, "check_against_template", lambda tok, exs: D.TemplateCheck(n_checked=len(exs)))
    rows = [{"id": f"r{i}", "messages": MSGS, "answer": ans, "reasoning": why, "reasoning_effort": "medium",
             "teacher_messages": [{"role": "user", "content": "The answer is 42.\n\n" + MSGS[0]["content"]}]}
            for i, (ans, why) in enumerate([("42", None), ("41", "6*7"), ("forty-two", "hm"), ("7", None)])]
    f = tmp_path / "rollouts.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kw = {"steps": 10, "lr": 0.02, "top_k": 8, "seed": 1, "warmup_steps": 2, "log": lambda s: None}

    def curve(m):
        return [{k: v for k, v in c.items() if k != "step_s"} for c in m["loss_curve"]]

    rkl = opsd.train_opsd(f, tmp_path / "rkl", **kw)
    assert rkl["divergence"] == "reverse_kl" and rkl["jsd_beta"] is None and "eval_jsd_after" not in rkl
    assert rkl["config"]["divergence"] == "reverse_kl"

    jsd = opsd.train_opsd(f, tmp_path / "jsd", divergence="jsd", **kw)
    assert models[-1].calls.count("teacher") == 2 + 4 + 10 + 4  # drift probes, eval before, steps, eval after
    assert (jsd["divergence"], jsd["jsd_beta"]) == ("jsd", 0.5)
    assert (jsd["config"]["divergence"], jsd["config"]["jsd_beta"]) == ("jsd", 0.5)
    assert jsd["eval_jsd_after"] < jsd["eval_jsd_before"] < math.log(2)
    assert jsd["eval_kl_after"] < jsd["eval_kl_before"] and jsd["adapter_sha256"] != rkl["adapter_sha256"]
    assert jsd["eval_kl_before"] == rkl["eval_kl_before"]  # the same untrained student, the same metric
    assert all(c["loss"] < math.log(2) for c in jsd["loss_curve"])
    stored = json.loads((tmp_path / "jsd" / "metrics.json").read_text())
    assert (stored["divergence"], stored["jsd_beta"], stored["config"]["divergence"]) == ("jsd", 0.5, "jsd")
    assert stored["eval_jsd_after"] == jsd["eval_jsd_after"]

    # the teacher cache gives the same adapter with the JSD, and one cache serves both divergences
    on = opsd.train_opsd(f, tmp_path / "on", divergence="jsd", teacher_cache_dir=tmp_path / "cache", **kw)
    assert on["adapter_sha256"] == jsd["adapter_sha256"] and curve(on) == curve(jsd)
    assert (on["eval_jsd_before"], on["eval_jsd_after"]) == (jsd["eval_jsd_before"], jsd["eval_jsd_after"])
    assert (on["teacher_cache"]["misses"], on["teacher_cache"]["written"]) == (4, 4)
    rerun = opsd.train_opsd(f, tmp_path / "rerun", teacher_cache_dir=tmp_path / "cache", **kw)  # reverse KL
    assert rerun["adapter_sha256"] == rkl["adapter_sha256"] and rerun["teacher_cache"]["misses"] == 0
    assert models[-1].calls.count("teacher") == 2

    jsd2 = opsd.train_opsd(f, tmp_path / "jsd2", divergence="jsd", jsd_beta=0.9, **kw)
    assert jsd2["jsd_beta"] == 0.9 and jsd2["adapter_sha256"] != jsd["adapter_sha256"]

    monkeypatch.setattr(rt, "load_model", lambda *a, **k: pytest.fail("the model must not be loaded"))
    for bad in ({"divergence": "forward_kl"}, {"divergence": "jsd", "jsd_beta": 0.0},
                {"divergence": "jsd", "jsd_beta": 1.0}, {"divergence": "jsd", "jsd_beta": -0.5}):
        with pytest.raises(ValueError):
            opsd.train_opsd(f, tmp_path / "x", **(kw | bad))


# ---------------------------------------------------------------- function-calling episodes

def _small_encode(text):
    """Special tokens -> one id in 0..7, every other character -> an id in 8..VOCAB-1."""
    import re

    ids = []
    for piece in re.split(r"(<\|[a-z_0-9]+\|>)", text):
        if piece.startswith("<|") and piece.endswith("|>"):
            ids.append(sum(piece.encode()) % 8)
        else:
            ids.extend(8 + ord(c) % (VOCAB - 8) for c in piece)
    return ids


def _episode(**kw):
    turns = [{"role": "assistant", "content": "", "reasoning_content": "look",
              "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file",
                                                                           "arguments": '{"path": "/a"}'}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "x\ny"}]
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    return D.Rollout(**{"messages": [{"role": "user", "content": "Count the lines of /a."}],
                        "teacher_messages": [{"role": "user", "content": "Count the lines of /a. (There are 2.)"}],
                        "turns": turns, "tools": tools, "answer": "2", "reasoning_effort": "medium", "id": "ep", **kw})


def test_opsd_loss_of_an_episode_is_taken_at_its_model_turns_on_both_sides(tmp_path):
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import TeacherCache, kl_topk_tail, opsd_batch_loss

    e = D.encode_rollout(_episode(), _small_encode)
    assert e.student_positions is not None and len(e.student_pos) == len(e.teacher_pos) == e.n_output
    model = _adapter_lm(torch)
    loss, n_in, _ = opsd_batch_loss(model, [e, _batch()[0]], top_k=None)
    with torch.no_grad():  # by hand: one forward per side, the KL at the positions of the model's tokens only
        s = model(input_ids=torch.tensor([list(e.student_ids)])).logits[0]
        with model.disable_adapter():
            t = model(input_ids=torch.tensor([list(e.teacher_ids)])).logits[0]
        kl_ep = kl_topk_tail(s[list(e.student_pos)], t[list(e.teacher_pos)], None)
        other = _batch()[0]
        s2 = model(input_ids=torch.tensor([list(other.student_ids)])).logits[0]
        with model.disable_adapter():
            t2 = model(input_ids=torch.tensor([list(other.teacher_ids)])).logits[0]
        kl_other = kl_topk_tail(s2[list(other.student_pos)], t2[list(other.teacher_pos)], None)
    assert loss.item() == pytest.approx(torch.cat([kl_ep, kl_other]).mean().item(), abs=1e-6)
    assert n_in == len(e.student_ids) + len(e.teacher_ids) + len(other.student_ids) + len(other.teacher_ids)
    # the tool result between the two model turns is never a predicted token: its positions are skipped
    gaps = [b - a for a, b in zip(e.student_pos, e.student_pos[1:])]
    assert max(gaps) == len(_small_encode('<|message_tool|>read_file<|content_text|>x\ny<|end_message|>')) + 1
    # the teacher cache tells apart two episodes that differ only in where the model's tokens are; the key
    # holds the format, the teacher, the pass count, K, the teacher's input tokens and the positions read
    cache = TeacherCache(tmp_path, teacher="t", top_k=4)
    a = D.EncodedRollout((1, 2, 3, 4, 5), (1, 2, 3, 4, 5), 2, 2, (3, 5), student_positions=(1, 3),
                         teacher_positions=(1, 3))
    b = D.EncodedRollout((1, 2, 3, 4, 5), (1, 2, 3, 4, 5), 2, 2, (3, 5), student_positions=(1, 3),
                         teacher_positions=(1, 2))
    assert cache.path(a) != cache.path(b)
    single = _batch()[0]
    key = json.dumps([2, "t", None, 4, single.n_teacher_prompt, single.n_output, list(single.teacher_ids),
                      list(single.teacher_pos)])
    assert TeacherCache.FORMAT == 2 and cache.key(single) == key
    assert cache.path(single).name == hashlib.sha256(key.encode()).hexdigest() + ".safetensors"


# ---------------------------------------------------------------- teacher cache: keys, compatibility, partial hits

def test_teacher_cache_keys_manifest_and_compatibility(tmp_path):
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import TeacherCache, base_fingerprint, teacher_identity, teacher_topk

    r = _batch()[0]
    base = TeacherCache(tmp_path / "c", teacher="m@rev:1|base", top_k=4, passes=3)
    # every input of the targets is in the key: teacher weights, pass count, K, tokens, positions
    for other in (TeacherCache(tmp_path / "c", teacher="m@rev:2|base", top_k=4, passes=3),
                  TeacherCache(tmp_path / "c", teacher="m@rev:1|adapter:ab", top_k=4, passes=3),
                  TeacherCache(tmp_path / "c", teacher="m@rev:1|base", top_k=4, passes=1),
                  TeacherCache(tmp_path / "c", teacher="m@rev:1|base", top_k=5, passes=3)):
        assert other.path(r) != base.path(r)
    moved = D.EncodedRollout(r.student_ids, r.teacher_ids, r.n_student_prompt, r.n_teacher_prompt, r.output_ids,
                             teacher_positions=tuple(p + 0 for p in r.teacher_pos[:-1]) + (r.teacher_pos[-1] - 1,))
    assert base.path(moved) != base.path(r)
    # the manifest lists every teacher written into the directory; a generation sees the others' entries
    assert len(base.compatibility()["other_teachers"]) == 4
    later = TeacherCache(tmp_path / "c", teacher="m@rev:1|base", top_k=4, passes=3)
    assert later.compatibility() == base.compatibility()
    man = json.loads((tmp_path / "c" / "manifest.json").read_text())
    assert man["format"] == 2 and len(man["teachers"]) == 5
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "manifest.json").write_text(json.dumps({"format": 1, "teachers": []}))
    with pytest.raises(ValueError, match="format"):
        TeacherCache(tmp_path / "old", teacher="t", top_k=4)
    # a file read back under another teacher's name is an error, not a hit
    idx, top, tail = teacher_topk(torch.randn(r.n_output, VOCAB), 4)
    base.put(r, idx, top, tail)
    impostor = TeacherCache(tmp_path / "c", teacher="m@rev:1|base", top_k=4, passes=2)
    impostor.path(r).write_bytes(base.path(r).read_bytes())
    with pytest.raises(RuntimeError, match="another teacher"):
        impostor.get(r)
    got = base.get(r)
    assert torch.equal(got[1], top) and base.bytes_read == base.bytes_written > 0 and base.read_s >= 0

    # base identity: a local directory by its weight files, a hub id by its cached snapshot
    d = tmp_path / "base"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"x" * 10)
    fp = base_fingerprint(str(d))
    assert fp.startswith("dir:") and base_fingerprint(str(d)) == fp
    (d / "model.safetensors").write_bytes(b"x" * 11)
    assert base_fingerprint(str(d)) != fp
    assert base_fingerprint("no-such-org/no-such-model-for-rsi-tests") == "unresolved"
    assert teacher_identity("no-such-org/no-such-model-for-rsi-tests", None) == \
        "no-such-org/no-such-model-for-rsi-tests@unresolved|base"


def test_a_partial_cache_hit_runs_the_teacher_on_the_missing_rollouts_only(tmp_path):
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import TeacherCache, opsd_batch_loss, teacher_targets

    model = _adapter_lm(torch)
    shapes = []
    forward = model.forward

    def spy(input_ids, attention_mask=None):
        shapes.append(("student" if model.enabled else "teacher", tuple(input_ids.shape)))
        return forward(input_ids, attention_mask)

    model.forward = spy
    a, b = _batch()
    c = _rollout([5], [5, 6, 7], [9, 8], "c")
    cache = TeacherCache(tmp_path, teacher="t", top_k=6)
    with torch.no_grad():
        teacher_targets(model, [a], top_k=6, frozen_teacher=False, cache=cache)
        teacher_targets(model, [c], top_k=6, frozen_teacher=False, cache=cache)
        shapes.clear()
        got = teacher_targets(model, [a, b, c], top_k=6, frozen_teacher=False, cache=cache)
        assert shapes == [("teacher", (1, len(b.teacher_ids)))]  # b alone, not the batch of three
        want = teacher_targets(model, [a, b, c], top_k=6, frozen_teacher=False)
    for x, y in zip(got, want):
        assert x.shape == y.shape and torch.allclose(x.float(), y.float(), atol=1e-6)
    st = cache.stats()
    assert (st["hits"], st["misses"], st["written"], st["dir_files"]) == (2, 3, 3, 3)
    assert st["hit_rate"] == pytest.approx(0.4)
    shapes.clear()
    loss, _, _ = opsd_batch_loss(model, [a, b, c], top_k=6, cache=cache)  # all stored now: no teacher at all
    assert [m for m, _ in shapes] == ["student"]
    assert torch.allclose(loss, opsd_batch_loss(model, [a, b, c], top_k=6)[0], atol=1e-6)


# ---------------------------------------------------------------- the diagnostic sample and interval

def test_simulated_misjudgement_of_the_diagnostic_sample_falls_with_its_size():
    from rsi.train.opsd import simulate_diagnostic

    rows = simulate_diagnostic(200, [8, 32, 128, 500], rounds=300, seed=1)
    assert [r["sample"] for r in rows] == [8, 32, 128, 200]
    miss = [r["misjudged"] for r in rows]
    err = [r["mean_abs_error_pp"] for r in rows]
    assert miss == sorted(miss, reverse=True) and err == sorted(err, reverse=True)
    assert miss[-1] == 0.0 and err[-1] == 0.0  # the whole set judges itself
    by_size = rows[2]
    # a large change is judged right far more often than a small one
    assert by_size["misjudged_ge_0.1"] <= by_size["misjudged_ge_0.02"] <= by_size["misjudged"]
    assert by_size["misjudged_ge_0.05"] < 0.05
    assert set(rows[0]) == {"sample", "rollouts", "rounds", "misjudged", "misjudged_ge_0.02", "misjudged_ge_0.05",
                            "misjudged_ge_0.1", "mean_abs_error_pp"}


def test_train_opsd_measures_the_diagnostic_on_a_fixed_sample_at_an_interval(no_gpu, monkeypatch, tmp_path):
    torch = no_gpu
    from rsi.train import opsd

    models = []
    _fake_runtime(monkeypatch, torch, models)
    monkeypatch.setattr(opsd, "check_against_template", lambda tok, exs: D.TemplateCheck(n_checked=len(exs)))
    answers = ["42", "41", "forty-two", "7", "6*7=42", "x" * 30]
    rows = [{"id": f"r{i}", "messages": MSGS, "answer": ans, "reasoning_effort": "medium",
             "teacher_messages": [{"role": "user", "content": "The answer is 42.\n\n" + MSGS[0]["content"]}]}
            for i, ans in enumerate(answers)]
    f = tmp_path / "rollouts.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kw = {"steps": 5, "lr": 0.02, "top_k": 8, "seed": 1, "warmup_steps": 0, "log": lambda s: None}

    full = opsd.train_opsd(f, tmp_path / "full", eval_rollouts=None, **kw)
    assert full["eval_rollouts"] == 6 and models[-1].calls.count("teacher") == 2 + 6 + 5 + 6
    sampled = opsd.train_opsd(f, tmp_path / "sampled", eval_rollouts=3, eval_every=2, **kw)
    # drift probes, 3 before, 5 steps, 3 after steps 2 and 4 each, 3 after the round
    assert models[-1].calls.count("teacher") == 2 + 3 + 5 + 3 * 2 + 3
    assert sampled["eval_rollouts"] == 3 and sampled["eval_tokens"] < full["eval_tokens"]
    assert [c["step"] for c in sampled["loss_curve"] if "eval_kl" in c] == [2, 4]
    # the diagnostic is not part of the training: the same adapter and losses
    assert sampled["adapter_sha256"] == full["adapter_sha256"]
    assert [c["loss"] for c in sampled["loss_curve"]] == [c["loss"] for c in full["loss_curve"]]
    assert sampled["eval_kl_after"] < sampled["eval_kl_before"]
    # the default sample covers rounds of up to 64 rollouts whole: unchanged from before
    default = opsd.train_opsd(f, tmp_path / "default", **kw)
    assert (default["eval_kl_before"], default["eval_kl_after"]) == (full["eval_kl_before"], full["eval_kl_after"])
    assert default["config"]["eval_rollouts"] == opsd.DEFAULT_EVAL_ROLLOUTS == 64
    monkeypatch.setattr(rt, "load_model", lambda *a, **k: pytest.fail("the model must not be loaded"))
    for bad in ({"eval_rollouts": 0}, {"eval_every": 0}, {"head": "rows"}, {"head_chunk": 0}):
        with pytest.raises(ValueError):
            opsd.train_opsd(f, tmp_path / "x", **(kw | bad))
