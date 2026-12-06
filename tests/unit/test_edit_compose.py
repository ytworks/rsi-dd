"""Low-rank algebra and adapter files (CPU tensors; train image)."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from rsi.edit import compose as C
from rsi.edit.api import ModuleShape
from rsi.train import _runtime as rt
from rsi.train.adapter_convert import convert, convert_key

P = C.INKLING_KEY_PREFIX
Q, O, G = "layers.0.self_attn.q_proj.linear", "layers.0.self_attn.o_proj.linear", "layers.1.self_attn.o_proj.gate_proj"
LAYOUT = [ModuleShape(Q, 12, 8), ModuleShape(O, 8, 12), ModuleShape(G, 4, 12)]


def rnd(*shape, seed=0, dtype=torch.float64):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def dense_best(M, k):
    u, s, vt = torch.linalg.svd(M, full_matrices=False)
    return (u[:, :k] * s[:k]) @ vt[:k], s


# --- svd_factor / lowrank_fro --------------------------------------------------

def test_svd_factor_reproduces_the_product_and_its_norm():
    B, A = rnd(30, 5, seed=1), rnd(5, 20, seed=2)
    Bn, An, s = C.svd_factor(B, A)
    assert Bn.shape == (30, 5) and An.shape == (5, 20)
    assert torch.allclose(Bn @ An, B @ A, atol=1e-10)
    assert s.tolist() == sorted(s.tolist(), reverse=True)
    assert float(s.square().sum().sqrt()) == pytest.approx(float(torch.linalg.matrix_norm(B @ A)), rel=1e-12)
    assert C.lowrank_fro(B, A) == pytest.approx(float(torch.linalg.matrix_norm(B @ A)), rel=1e-12)
    # balanced: column i of B' and row i of A' both have norm sqrt(s_i)
    assert torch.allclose(Bn.norm(dim=0), s.sqrt(), rtol=1e-10) and torch.allclose(An.norm(dim=1), s.sqrt(), rtol=1e-10)


def test_truncation_is_the_best_low_rank_approximation():
    B, A = rnd(30, 12, seed=3), rnd(12, 20, seed=4)
    Bn, An, s = C.svd_factor(B, A, max_rank=4)
    best, s_dense = dense_best(B @ A, 4)
    assert Bn.shape == (30, 4) and torch.allclose(Bn @ An, best, atol=1e-9)
    assert torch.allclose(s, s_dense[:12], rtol=1e-9)


def test_numerical_rank_not_factor_width():
    core_b, core_a = rnd(30, 3, seed=5), rnd(3, 20, seed=6)
    mix = rnd(3, 40, seed=7)
    B, A = core_b @ mix, torch.linalg.pinv(mix) @ core_a  # width 40, rank 3
    Bn, An, _ = C.svd_factor(B, A)
    assert Bn.shape[1] == 3 and torch.allclose(Bn @ An, core_b @ core_a, atol=1e-8)
    # after a float32 round trip the tail is rounding noise: tiny, whatever the count says
    _, _, s32 = C.svd_factor(B.float(), A.float())
    assert float(s32[3:].square().sum().sqrt() / s32.square().sum().sqrt()) < 1e-5
    wide_b, wide_a = rnd(6, 50, seed=8), rnd(50, 9, seed=9)  # more columns than either dimension
    Bw, Aw, _ = C.svd_factor(wide_b, wide_a)
    assert Bw.shape == (6, 6) and torch.allclose(Bw @ Aw, wide_b @ wide_a, atol=1e-9)


def test_zero_and_empty_products():
    Bn, An, s = C.svd_factor(torch.zeros(5, 2), rnd(2, 7))
    assert Bn.shape == (5, 0) and An.shape == (0, 7) and float(s.sum()) == 0.0
    Bn, An, s = C.svd_factor(torch.zeros(5, 0), torch.zeros(0, 7))
    assert Bn.shape == (5, 0) and len(s) == 0
    assert C.lowrank_fro(torch.zeros(5, 0), torch.zeros(0, 7)) == 0.0
    with pytest.raises(ValueError):
        C.svd_factor(rnd(5, 2), rnd(3, 7))
    with pytest.raises(FloatingPointError):
        C.svd_factor(torch.full((4, 1), float("inf"), dtype=torch.float64), torch.ones(1, 4, dtype=torch.float64))


def test_cancelling_and_badly_scaled_factors_cannot_hide_their_norm():
    # two huge terms that cancel to a small product: a Gram-matrix norm would be pure rounding noise
    b, a, c = rnd(40, 1, seed=1), rnd(1, 30, seed=2), rnd(1, 30, seed=3)
    B = torch.cat([b * 1e7, b * 1e7], dim=1)
    A = torch.cat([a, -a + 1e-7 * c], dim=0)
    true = float(torch.linalg.matrix_norm(b @ c))  # the product is b @ c exactly up to rounding
    Bn, An, s = C.svd_factor(B, A)
    assert Bn.shape[1] == 1
    got = float(torch.linalg.matrix_norm(Bn @ An))
    assert got == pytest.approx(float(s[0]), rel=1e-9)        # what is reported is the norm of what is kept
    assert got == pytest.approx(true, rel=1e-6)
    # absurd scaling between the factors is rebalanced
    Bn, An, _ = C.svd_factor(rnd(10, 2, seed=4) * 1e12, rnd(2, 10, seed=5) * 1e-12)
    assert 0.1 < float(Bn.abs().max()) < 10 and 0.1 < float(An.abs().max()) < 10


# --- adding an edit to a parent ------------------------------------------------

def test_sum_is_exact_while_it_fits():
    p, e = (rnd(12, 3, seed=1), rnd(3, 8, seed=2)), (rnd(12, 2, seed=3), rnd(2, 8, seed=4))
    B, A, info = C.add_lowrank(p, e, max_rank=5)
    assert B.shape == (12, 5) and torch.equal(B[:, :3], p[0]) and torch.equal(A[3:], e[1])  # plain concatenation
    assert torch.allclose(B @ A, p[0] @ p[1] + e[0] @ e[1], atol=1e-12)
    assert info == {"rank_parent": 3, "rank_edit": 2, "recompressed": False, "discarded_rel": 0.0, "rank": 5}
    B, A, info = C.add_lowrank(None, e, max_rank=5)
    assert torch.equal(B, e[0]) and info["rank_parent"] == 0 and info["rank"] == 2


def test_sum_beyond_the_cap_is_recompressed_to_the_best_approximation():
    p, e = (rnd(12, 4, seed=1), rnd(4, 8, seed=2)), (rnd(12, 3, seed=3), rnd(3, 8, seed=4))
    total = p[0] @ p[1] + e[0] @ e[1]
    B, A, info = C.add_lowrank(p, e, max_rank=5)
    best, s = dense_best(total, 5)
    assert B.shape == (12, 5) and torch.allclose(B @ A, best, atol=1e-9)
    assert info["recompressed"] and info["rank"] == 5
    assert info["discarded_rel"] == pytest.approx(float(s[5:].square().sum().sqrt() / s.square().sum().sqrt()), rel=1e-9)
    assert float(torch.linalg.matrix_norm(B @ A - total) / torch.linalg.matrix_norm(total)) == pytest.approx(
        info["discarded_rel"], rel=1e-9)


def test_compose_per_module_and_keeps_untouched_parents():
    parent = {Q: (rnd(12, 2, seed=1), rnd(2, 8, seed=2)), O: (rnd(8, 2, seed=3), rnd(2, 12, seed=4))}
    edit = {Q: (rnd(12, 1, seed=5), rnd(1, 8, seed=6)), G: (rnd(4, 1, seed=7), rnd(1, 12, seed=8))}
    out, rep = C.compose(parent, edit, LAYOUT, max_rank=4)
    assert set(out) == {Q, O, G} and out[O] is parent[O]
    assert torch.allclose(out[Q][0] @ out[Q][1], parent[Q][0] @ parent[Q][1] + edit[Q][0] @ edit[Q][1], atol=1e-12)
    assert torch.equal(out[G][0], edit[G][0])
    assert rep["rank"] == 3 and rep["recompressed"] == [] and rep["max_discarded_rel"] == 0.0
    assert set(rep["modules"]) == {Q, G} and rep["modules"][Q]["rank_parent"] == 2

    out, rep = C.compose(parent, edit, LAYOUT, max_rank=2)
    assert rep["recompressed"] == [Q] and out[Q][0].shape[1] == 2 and rep["max_discarded_rel"] > 0
    out, rep = C.compose(None, {G: edit[G]}, LAYOUT)
    assert set(out) == {G} and rep["rank"] == 1


def test_compose_refuses_mismatched_factors():
    good = (rnd(12, 1), rnd(1, 8))
    with pytest.raises(C.AdapterFormatError, match="not in the adapter layout"):
        C.compose(None, {"layers.9.self_attn.q_proj.linear": good}, LAYOUT)
    with pytest.raises(C.AdapterFormatError, match="do not"):
        C.compose(None, {Q: (rnd(12, 1), rnd(1, 9))}, LAYOUT)
    with pytest.raises(C.AdapterFormatError, match="do not"):
        C.compose({Q: (rnd(12, 2), rnd(1, 8))}, {Q: good}, LAYOUT)
    with pytest.raises(C.AdapterFormatError, match="already has rank"):
        C.compose({O: (rnd(8, 6), rnd(6, 12))}, {Q: good}, LAYOUT, max_rank=4)


# --- adapter files -------------------------------------------------------------

def test_written_adapter_has_the_trained_layout_and_round_trips(tmp_path):
    factors = {Q: (rnd(12, 3, seed=1), rnd(3, 8, seed=2)), G: (rnd(4, 1, seed=3), rnd(1, 12, seed=4))}
    info = C.write_adapter(tmp_path / "a", factors, LAYOUT, base_model="unsloth/Inkling-2-Mini", metadata={"gen": "3"})
    assert info["rank"] == 3 and info["tensors"] == 6 and len(info["sha256"]) == 64
    names = rt.adapter_tensor_names(tmp_path / "a")
    assert names == sorted(f"{P}{m.id}.lora_{ab}.weight" for m in LAYOUT for ab in "AB")
    assert rt.is_servable(tmp_path / "a") and info["sha256"] == rt.tensors_sha256(tmp_path / "a")
    cfg = json.loads((tmp_path / "a" / "adapter_config.json").read_text())
    assert cfg["r"] == 3 and cfg["lora_alpha"] == 3 and cfg["peft_type"] == "LORA" and not cfg["use_rslora"]
    assert cfg["base_model_name_or_path"] == "unsloth/Inkling-2-Mini"
    assert cfg["target_modules"] == ["self_attn.o_proj.gate_proj", "self_attn.o_proj.linear", "self_attn.q_proj.linear"]

    from safetensors.torch import load_file
    raw = load_file(str(tmp_path / "a" / "adapter_model.safetensors"))
    assert all(t.dtype == torch.float32 for t in raw.values())
    assert raw[f"{P}{Q}.lora_B.weight"].shape == (12, 3) and raw[f"{P}{G}.lora_A.weight"].shape == (3, 12)
    assert float(raw[f"{P}{O}.lora_B.weight"].abs().sum()) == 0.0  # untouched module: zeros, but present
    assert float(raw[f"{P}{G}.lora_B.weight"][:, 1:].abs().sum()) == 0.0  # zero padding up to the common rank

    back, cfg2 = C.read_adapter(tmp_path / "a")
    assert cfg2 == cfg and set(back) == {Q, O, G} and back[O][0].shape == (8, 0) and back[G][0].shape == (4, 1)  # padding dropped
    for m in (Q, G):
        assert torch.allclose(back[m][0] @ back[m][1], factors[m][0] @ factors[m][1], atol=1e-5)
    assert C.adapter_layout(tmp_path / "a") == sorted(LAYOUT, key=lambda m: m.id)

    summary = convert(tmp_path / "a", tmp_path / "v")  # the path BUILD takes for a trained adapter
    assert summary["tensors"] == 6 and summary["r"] == 3
    assert rt.adapter_tensor_names(tmp_path / "v") == sorted(convert_key(n) for n in names)


def test_empty_factors_give_a_rank_one_zero_adapter(tmp_path):
    info = C.write_adapter(tmp_path / "a", {}, LAYOUT)
    assert info["rank"] == 1
    back, _ = C.read_adapter(tmp_path / "a")
    assert all(B.shape[1] == 0 for B, _ in back.values())


def test_parent_scale_is_folded_and_config_is_inherited(tmp_path):
    from safetensors.torch import save_file

    B, A = rnd(12, 4, seed=1, dtype=torch.float32), rnd(4, 8, seed=2, dtype=torch.float32)
    d = tmp_path / "parent"
    d.mkdir()
    tensors = {}
    for m in LAYOUT:
        tensors[f"{P}{m.id}.lora_A.weight"] = A if m.id == Q else torch.randn(4, m.in_features)
        tensors[f"{P}{m.id}.lora_B.weight"] = B if m.id == Q else torch.zeros(m.out_features, 4)  # fresh LoRA: B = 0
    save_file(tensors, str(d / "adapter_model.safetensors"))
    base_cfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["x"], "lora_dropout": 0.0,
                "bias": "none", "custom_field": "kept"}
    (d / "adapter_config.json").write_text(json.dumps(base_cfg))
    factors, cfg = C.read_adapter(d)
    assert torch.allclose(factors[Q][0] @ factors[Q][1], 2.0 * (B.double() @ A.double()))  # alpha / r = 2
    assert factors[O][0].shape[1] == 0  # B = 0: no contribution, whatever A holds

    (d / "adapter_config.json").write_text(json.dumps({**base_cfg, "use_rslora": True}))
    f2, _ = C.read_adapter(d)
    assert torch.allclose(f2[Q][0] @ f2[Q][1], 4.0 * (B.double() @ A.double()))  # alpha / sqrt(r) = 4

    edit = {Q: (rnd(12, 1, seed=5), rnd(1, 8, seed=6))}
    out, _ = C.compose(factors, edit, LAYOUT)
    C.write_adapter(tmp_path / "child", out, LAYOUT, parent_config=cfg, base_model="b")
    child_cfg = json.loads((tmp_path / "child" / "adapter_config.json").read_text())
    assert child_cfg["r"] == 5 and child_cfg["lora_alpha"] == 5 and child_cfg["custom_field"] == "kept"
    assert child_cfg["use_rslora"] is False and child_cfg["rank_pattern"] == {}
    back, _ = C.read_adapter(tmp_path / "child")
    want = 2.0 * (B.double() @ A.double()) + edit[Q][0] @ edit[Q][1]
    assert torch.allclose(back[Q][0] @ back[Q][1], want, atol=1e-4)


@pytest.mark.parametrize("extra", [{"use_dora": True}, {"rank_pattern": {"q": 8}}, {"alpha_pattern": {"q": 8}},
                                   {"bias": "all"}, {"modules_to_save": ["lm_head"]}, {"r": 0}, {"r": True},
                                   {"lora_alpha": None}])
def test_unsupported_adapter_configs_are_refused(tmp_path, extra):
    C.write_adapter(tmp_path / "a", {}, LAYOUT)
    cfg = json.loads((tmp_path / "a" / "adapter_config.json").read_text())
    (tmp_path / "a" / "adapter_config.json").write_text(json.dumps({**cfg, **extra}))
    with pytest.raises(C.AdapterFormatError):
        C.read_adapter(tmp_path / "a")


def test_write_adapter_refuses_bad_input(tmp_path):
    with pytest.raises(C.AdapterFormatError, match="outside the layout"):
        C.write_adapter(tmp_path / "a", {"layers.5.self_attn.q_proj.linear": (rnd(12, 1), rnd(1, 8))}, LAYOUT)
    with pytest.raises(C.AdapterFormatError, match="do not fit"):
        C.write_adapter(tmp_path / "a", {Q: (rnd(11, 1), rnd(1, 8))}, LAYOUT)
    with pytest.raises(C.AdapterFormatError, match="exceeds the maximum"):
        C.write_adapter(tmp_path / "a", {Q: (rnd(12, 9), rnd(9, 8))}, LAYOUT, max_rank=8)
    with pytest.raises(C.AdapterFormatError, match="non-finite"):
        C.write_adapter(tmp_path / "a", {Q: (rnd(12, 1) * 1e39, rnd(1, 8))}, LAYOUT)  # overflows float32
    with pytest.raises(C.AdapterFormatError, match="duplicate"):
        C.write_adapter(tmp_path / "a", {}, [*LAYOUT, LAYOUT[0]])
    assert C.MAX_ADAPTER_RANK == 64  # what vLLM is started with (--max-lora-rank)


def test_reading_rejects_foreign_tensors(tmp_path):
    from safetensors.torch import save_file

    C.write_adapter(tmp_path / "a", {}, LAYOUT)
    save_file({"base_model.model.lm_head.lora_A.weight": torch.zeros(1, 4)},
              str(tmp_path / "a" / "adapter_model.safetensors"))
    with pytest.raises(C.AdapterFormatError, match="unexpected adapter tensor"):
        C.read_adapter(tmp_path / "a")
    with pytest.raises(C.AdapterFormatError, match="unexpected adapter tensor"):
        C.adapter_layout(tmp_path / "a")
    save_file({f"{P}{Q}.lora_A.weight": torch.zeros(1, 8)}, str(tmp_path / "a" / "adapter_model.safetensors"))
    with pytest.raises(C.AdapterFormatError):
        C.read_adapter(tmp_path / "a")
    with pytest.raises(C.AdapterFormatError):
        C.adapter_layout(tmp_path / "a")


def test_default_target_modules_for_other_models():
    assert C.default_target_modules([ModuleShape("blocks.0.proj", 4, 4), ModuleShape("layers.1.mlp.up", 4, 4)]) == [
        "blocks.0.proj", "layers.1.mlp.up"]
