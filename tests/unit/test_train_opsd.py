import json
import math
import random
import struct

import pytest

from rsi.train import _runtime as rt
from rsi.train.opsd import kl_topk_tail_reference


def rand_logits(rng, v, scale=3.0):
    return [rng.gauss(0, scale) for _ in range(v)]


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
