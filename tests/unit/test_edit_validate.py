"""Host-side validation and cap enforcement (CPU tensors; train image). The container
parser itself is tested in test_edit_container.py."""
import json

import pytest

torch = pytest.importorskip("torch")

from rsi.edit import api
from rsi.edit import testing as T
from rsi.edit.api import Caps
from rsi.edit.compose import lowrank_fro
from rsi.edit.validate import EditRejected, validate_edit, validate_file

Q, O = "layers.0.self_attn.q_proj.linear", "layers.0.self_attn.o_proj.linear"
BIG = "layers.3.self_attn.v_proj.linear"


def rejected(raw, reason, **kw):
    with pytest.raises(EditRejected) as e:
        validate_edit(raw, **kw)
    assert e.value.reason == reason, str(e.value)
    return e.value


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    d = T.minimal_inputs(tmp_path_factory.mktemp("in") / "inputs",
                         modules=((Q, 4, 6), (O, 6, 4), (BIG, 96, 128)))
    return api.load_manifest(d)


def rnd(*shape, seed=0, scale=1.0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) * scale


def rel(manifest, mid, B, A):
    return float(torch.linalg.matrix_norm(B.double() @ A.double())) / manifest.module(mid).fro_norm


def small(manifest, mid, r=1, seed=0, target=0.01):
    """Random rank-`r` factors for `mid` with relative norm `target`."""
    m = manifest.module(mid)
    B, A = rnd(m.out_features, r, seed=seed), rnd(r, m.in_features, seed=seed + 1)
    return B * (target / rel(manifest, mid, B, A)), A


def test_valid_edit_passes_unchanged_in_effect(manifest):
    f = {Q: small(manifest, Q, r=2, target=0.03), O: small(manifest, O, seed=5, target=0.07)}
    v = validate_edit(T.edit_container(f), manifest)
    assert set(v.factors) == {Q, O}
    for mid, (B, A) in f.items():
        vb, va = v.factors[mid]
        assert vb.dtype == torch.float32 and va.dtype == torch.float32
        assert torch.allclose(vb.double() @ va.double(), B.float().double() @ A.float().double(), atol=1e-6)
    r = v.report["modules"][Q]
    assert (r["width_in"], r["rank_in"], r["rank"], r["rank_truncated"], r["scaled_by"]) == (2, 2, 2, False, None)
    assert r["rel_fro"] == pytest.approx(0.03, rel=1e-5) and r["rel_fro_in"] == pytest.approx(0.03, rel=1e-5)
    assert v.report["projected"] == [] and v.report["max_rel_fro"] == pytest.approx(0.07, rel=1e-5)
    assert v.report["caps"] == Caps().to_dict() and v.report["zero_modules"] == []


def test_norm_cap_projects_onto_the_limit_or_rejects(manifest):
    B, A = small(manifest, Q, r=2, target=5.0)  # 50 times over the limit
    v = validate_edit(T.edit_container({Q: (B, A)}), manifest)
    vb, va = v.factors[Q]
    assert rel(manifest, Q, vb, va) == pytest.approx(0.1, rel=1e-5) and rel(manifest, Q, vb, va) <= 0.1
    r = v.report["modules"][Q]
    assert r["scaled_by"] == pytest.approx(0.02, rel=1e-4) and r["rel_fro_in"] == pytest.approx(5.0, rel=1e-5)
    assert v.report["projected"] == [Q]
    # scaling keeps the direction: the result is a positive multiple of the request
    want = B.float().double() @ A.float().double()
    got = vb.double() @ va.double()
    assert torch.allclose(got / got.norm(), want / want.norm(), atol=1e-6)

    e = rejected(T.edit_container({Q: (B, A)}), "norm_cap", manifest=manifest,
                 caps=Caps(on_violation="reject"))
    assert Q in e.detail
    # exactly at / just under the limit is not a violation
    ok = validate_edit(T.edit_container({Q: small(manifest, Q, target=0.0999)}), manifest, Caps(on_violation="reject"))
    assert ok.report["modules"][Q]["scaled_by"] is None


def test_rank_cap_is_about_numerical_rank(manifest):
    m = manifest.module(BIG)
    # 100 columns but rank 3: fine in both modes, and stored with rank 3
    core = small(manifest, BIG, r=3, target=0.05)
    mix = rnd(3, 100, seed=9)
    wide = (core[0] @ mix, torch.linalg.pinv(mix) @ core[1])
    for mode in ("project", "reject"):
        v = validate_edit(T.edit_container({BIG: wide}), manifest, Caps(on_violation=mode))
        r = v.report["modules"][BIG]
        assert r["width_in"] == 100 and r["rank"] <= 64 and r["rel_fro"] == pytest.approx(0.05, rel=1e-3)
        assert torch.allclose(v.factors[BIG][0].double() @ v.factors[BIG][1].double(), core[0] @ core[1], atol=1e-5)

    # genuinely rank 80
    B, A = small(manifest, BIG, r=80, target=0.05)
    rejected(T.edit_container({BIG: (B, A)}), "rank_cap", manifest=manifest, caps=Caps(on_violation="reject"))
    v = validate_edit(T.edit_container({BIG: (B, A)}), manifest)
    vb, va = v.factors[BIG]
    assert vb.shape == (m.out_features, 64) and va.shape == (64, m.in_features)
    dense = B.float().double() @ A.float().double()
    u, s, vt = torch.linalg.svd(dense, full_matrices=False)
    best = (u[:, :64] * s[:64]) @ vt[:64]
    assert torch.allclose(vb.double() @ va.double(), best, atol=1e-6)  # the best rank-64 approximation
    r = v.report["modules"][BIG]
    assert r["rank_truncated"] and r["rank_in"] == 80 and r["rank"] == 64
    assert r["discarded_rel"] == pytest.approx(float(s[64:].square().sum().sqrt() / s.square().sum().sqrt()), rel=1e-6)

    # a smaller cap from the caller
    v = validate_edit(T.edit_container({BIG: (B, A)}), manifest, Caps(max_rank=5, max_rel_fro=0.01))
    assert v.factors[BIG][0].shape[1] == 5 and rel(manifest, BIG, *v.factors[BIG]) <= 0.01


def test_both_caps_at_once(manifest):
    B, A = small(manifest, BIG, r=90, target=3.0)
    v = validate_edit(T.edit_container({BIG: (B, A)}), manifest)
    vb, va = v.factors[BIG]
    assert vb.shape[1] == 64 and rel(manifest, BIG, vb, va) <= 0.1
    assert rel(manifest, BIG, vb, va) == pytest.approx(0.1, rel=1e-4)
    assert torch.linalg.matrix_rank(vb.double() @ va.double()) == 64


@pytest.mark.parametrize("poison", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_are_rejected(manifest, poison):
    for which in (0, 1):
        f = list(small(manifest, Q, r=2))
        f[which] = f[which].clone()
        f[which][1, 1] = poison
        rejected(T.edit_container({Q: tuple(f)}), "non_finite", manifest=manifest)


def test_huge_finite_values_are_scaled_or_rejected_by_the_norm_cap(manifest):
    m = manifest.module(Q)
    B = torch.full((m.out_features, 1), 3e38, dtype=torch.float32)
    A = torch.full((1, m.in_features), 3e38, dtype=torch.float32)  # the product overflows float32, not the check
    v = validate_edit(T.edit_container({Q: (B, A)}), manifest)
    vb, va = v.factors[Q]
    assert bool(torch.isfinite(vb).all()) and rel(manifest, Q, vb, va) == pytest.approx(0.1, rel=1e-4)
    assert rel(manifest, Q, vb, va) <= 0.1
    rejected(T.edit_container({Q: (B, A)}), "norm_cap", manifest=manifest, caps=Caps(on_violation="reject"))


def test_structural_rejections(manifest):
    B, A = small(manifest, Q)
    rejected(T.make_container({f"{Q}.lora_B.weight": B}), "missing_factor", manifest=manifest)
    rejected(T.make_container({f"{Q}.lora_A.weight": A}), "missing_factor", manifest=manifest)
    for name in ("layers.99.self_attn.q_proj.linear", "../../etc/passwd", "", Q.upper(), f"x.{Q}"):
        rejected(T.edit_container({name: (B, A)}), "unknown_module", manifest=manifest)
    rejected(T.make_container({f"{Q}.lora_B.weight": B, f"{Q}.lora_A.weight": A, f"{Q}.lora_C.weight": A}),
             "unknown_module", manifest=manifest)
    for b_shape, a_shape in (((5, 1), (1, 6)), ((4, 1), (1, 5)), ((4, 2), (1, 6)), ((6, 1), (1, 4))):
        rejected(T.edit_container({Q: (rnd(*b_shape), rnd(*a_shape))}), "bad_shape", manifest=manifest)
    rejected(T.edit_container({Q: (B.reshape(1, 4), A.reshape(6, 1))}), "bad_shape", manifest=manifest)  # transposed


def test_nothing_or_zero_is_a_no_op(manifest):
    rejected(T.raw_container({}), "no_op", manifest=manifest)
    B, A = small(manifest, Q)
    rejected(T.edit_container({Q: (torch.zeros_like(B), A)}), "no_op", manifest=manifest)
    # zero for one module, real for another: the zero one is dropped, the edit stands
    v = validate_edit(T.edit_container({Q: (B, torch.zeros_like(A)), O: small(manifest, O)}), manifest)
    assert set(v.factors) == {O} and v.report["zero_modules"] == [Q]


def test_size_limit_and_file_checks(manifest, tmp_path):
    raw = T.edit_container({Q: small(manifest, Q)})
    rejected(raw, "too_large", manifest=manifest, max_bytes=len(raw) - 1)
    p = tmp_path / "edit.bin"
    p.write_bytes(raw)
    assert set(validate_file(p, manifest).factors) == {Q}
    with pytest.raises(EditRejected) as e:
        validate_file(p, manifest, max_bytes=10)
    assert e.value.reason == "too_large"
    link = tmp_path / "link.bin"
    link.symlink_to(p)
    with pytest.raises(EditRejected):
        validate_file(link, manifest)  # never follow a link the sandbox might have left
    with pytest.raises(EditRejected):
        validate_file(tmp_path / "missing.bin", manifest)


def test_zero_weight_module_cannot_be_edited(tmp_path):
    d = T.minimal_inputs(tmp_path / "inputs", modules=((Q, 4, 6),))
    man = json.loads((d / api.MANIFEST_NAME).read_text())
    man["modules"][0]["fro_norm"] = 0.0
    manifest = api.parse_manifest(json.dumps(man).encode())
    rejected(T.edit_container({Q: (rnd(4, 1), rnd(1, 6))}), "zero_weight", manifest=manifest)


def test_caps_hold_for_whatever_is_accepted(manifest):
    """Property: across magnitudes, ranks and scalings between the factors, an accepted edit
    obeys both caps when its float32 factors are multiplied out densely."""
    m = manifest.module(BIG)
    caps = Caps(max_rank=16, max_rel_fro=0.1)
    gen = torch.Generator().manual_seed(123)
    accepted = 0
    for trial in range(60):
        r = int(torch.randint(1, 40, (1,), generator=gen))
        mag = 10.0 ** float(torch.empty(1).uniform_(-12, 12, generator=gen))
        skew = 10.0 ** float(torch.empty(1).uniform_(-10, 10, generator=gen))
        B = torch.randn(m.out_features, r, generator=gen, dtype=torch.float64) * mag * skew
        A = torch.randn(r, m.in_features, generator=gen, dtype=torch.float64) / skew
        if trial % 5 == 0:  # nearly cancelling columns
            B = torch.cat([B, B], dim=1)
            A = torch.cat([A, -A * (1 - 1e-6)], dim=0)
        try:
            v = validate_edit(T.edit_container({BIG: (B, A)}), manifest, caps)
        except EditRejected as e:
            assert e.reason in ("non_finite", "no_op"), e  # only float32 overflow / underflow may reject here
            continue
        accepted += 1
        vb, va = v.factors[BIG]
        dense = vb.double() @ va.double()
        assert bool(torch.isfinite(dense).all())
        assert float(torch.linalg.matrix_norm(dense)) / m.fro_norm <= 0.1 * (1 + 1e-6)
        assert vb.shape[1] <= 16 and int(torch.linalg.matrix_rank(dense)) <= 16
        assert v.report["modules"][BIG]["rel_fro"] == pytest.approx(lowrank_fro(vb, va) / m.fro_norm, rel=1e-9)
    assert accepted >= 40


def test_caps_object_validation():
    for bad in ({"max_rank": 0}, {"max_rank": 2.5}, {"max_rank": True}, {"max_rel_fro": 0.0},
                {"max_rel_fro": float("inf")}, {"max_rel_fro": float("nan")}, {"on_violation": "ignore"}):
        with pytest.raises(ValueError):
            Caps(**bad)
    with pytest.raises(ValueError):
        Caps.from_dict({"max_rank": 4, "trust_me": True})
    assert Caps.from_dict(Caps(8, 0.05, "reject").to_dict()) == Caps(8, 0.05, "reject")
