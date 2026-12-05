import math
import random

import pytest

from rsi.select import grad_align as G


def test_cosine_from_terms():
    assert G.cosine_from_terms(6.0, 4.0, 9.0) == pytest.approx(1.0)
    assert G.cosine_from_terms(-3.0, 4.0, 9.0) == pytest.approx(-0.5)
    assert G.cosine_from_terms(0.0, 4.0, 9.0) == 0.0
    # a zero gradient aligns with nothing; rounding may not push the value outside [-1, 1]
    assert G.cosine_from_terms(1.0, 0.0, 9.0) == 0.0
    assert G.cosine_from_terms(1.0, 4.0, 0.0) == 0.0
    assert G.cosine_from_terms(7.0, 4.0, 9.0) == 1.0
    assert G.cosine_from_terms(-7.0, 4.0, 9.0) == -1.0
    assert G.cosine_from_terms(float("nan"), 4.0, 9.0) == 0.0
    assert G.cosine_from_terms(1.0, float("inf"), 9.0) == 0.0


def test_cosine_matches_accumulated_terms():
    rng = random.Random(0)
    a = [rng.gauss(0, 1) for _ in range(50)]
    b = [rng.gauss(0, 1) for _ in range(50)]
    want = sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    assert G.cosine(a, b) == pytest.approx(want)
    assert G.cosine(a, a) == pytest.approx(1.0)
    assert G.cosine(a, [-x for x in a]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        G.dot([1.0], [1.0, 2.0])


def test_align_and_harm_signs():
    # candidate g = (1, 0); reference (2, 0): aligned; retain (-3, 0): a step on g hurts it
    align, harm = G.align_and_harm(dot_ref=2.0, dot_retain=-3.0, norm_sq=1.0, ref_norm_sq=4.0, retain_norm_sq=9.0)
    assert align == pytest.approx(1.0) and harm == pytest.approx(1.0)
    align, harm = G.align_and_harm(0.0, 3.0, 1.0, 4.0, 9.0)
    assert align == 0.0 and harm == pytest.approx(-1.0)
    # no retain set: harm is exactly 0, not -0.0
    align, harm = G.align_and_harm(2.0, 0.0, 1.0, 4.0, 0.0)
    assert harm == 0.0 and math.copysign(1.0, harm) == 1.0


def test_mix64_is_splitmix64():
    # first outputs of splitmix64 seeded with 0 (reference implementation by Vigna)
    assert G.mix64(0) == 0xE220A8397B1DCDAF
    assert G.mix64(0x9E3779B97F4A7C15) == 0x6E789E6AA1B965F4
    assert 0 <= G.mix64(2**64 - 1) < 2**64


def test_sketch_hash_is_deterministic_and_seeded():
    dim = 64
    a = [G.sketch_bucket_sign(i, 7, dim) for i in range(2000)]
    assert a == [G.sketch_bucket_sign(i, 7, dim) for i in range(2000)]
    assert a != [G.sketch_bucket_sign(i, 8, dim) for i in range(2000)]
    assert all(0 <= b < dim and s in (-1, 1) for b, s in a)
    # roughly uniform buckets and balanced signs
    counts = [0] * dim
    for b, _ in a:
        counts[b] += 1
    assert min(counts) > 10 and max(counts) < 60
    assert abs(sum(s for _, s in a)) < 150
    # frozen values: a change of the hash silently invalidates stored sketches
    assert [G.sketch_bucket_sign(i, 0, 8192) for i in (0, 1, 123456789)] == [(7991, -1), (6791, 1), (3721, 1)]


def test_count_sketch_is_linear_and_offset_consistent():
    rng = random.Random(1)
    u = [rng.gauss(0, 1) for _ in range(300)]
    v = [rng.gauss(0, 1) for _ in range(300)]
    su, sv = G.count_sketch(u, 32, 3), G.count_sketch(v, 32, 3)
    both = G.count_sketch([2 * x - 3 * y for x, y in zip(u, v)], 32, 3)
    assert both == pytest.approx([2 * x - 3 * y for x, y in zip(su, sv)])
    # sketching a vector in two pieces (as tensors are concatenated) gives the same result
    head, tail = G.count_sketch(u[:100], 32, 3), G.count_sketch(u[100:], 32, 3, offset=100)
    assert su == pytest.approx([x + y for x, y in zip(head, tail)])
    # the sketch keeps the total energy in expectation and exactly preserves it without collisions
    assert sum(x * x for x in G.count_sketch([1.0, -2.0], 1 << 20, 0)) == pytest.approx(5.0)


def test_count_sketch_preserves_cosine():
    rng = random.Random(2)
    n, dim = 20000, 2048
    base = [rng.gauss(0, 1) for _ in range(n)]
    for mix in (0.0, 0.3, 0.9):
        other = [mix * b + math.sqrt(1 - mix * mix) * rng.gauss(0, 1) for b in base]
        exact = G.cosine(base, other)
        approx = G.cosine(G.count_sketch(base, dim, 5), G.count_sketch(other, dim, 5))
        assert abs(approx - exact) < 4 / math.sqrt(dim)


NAMES = [f"base_model.model.model.language_model.layers.{i}.self_attn.{proj}.linear.{part}"
         for i in range(6) for proj in ("q_proj", "o_proj")
         for part in ("base_layer.weight", "lora_A.default.weight", "lora_B.default.weight", "lora_A.teacher.weight")]
NAMES += [f"base_model.model.model.language_model.layers.{i}.mlp.experts.down_proj" for i in range(6)]
NAMES += ["base_model.model.model.language_model.embed_tokens.weight", "base_model.model.lm_head.weight",
          "base_model.model.model.vision_tower.layers.5.attn.weight"]
TRAINABLE = [n for n in NAMES if ".default." in n]


def test_param_layer():
    assert G.param_layer(NAMES[0]) == 0
    assert G.param_layer("base_model.model.model.language_model.layers.23.mlp.gate.weight") == 23
    assert G.param_layer("base_model.model.lm_head.weight") is None
    assert G.param_layer("base_model.model.model.vision_tower.layers.5.attn.weight") is None


def test_select_param_names_by_mode():
    lora = G.select_param_names(NAMES, G.GradConfig(mode="lora"), TRAINABLE)
    assert lora == sorted(TRAINABLE) and len(lora) == 24
    assert G.select_param_names(NAMES, G.GradConfig(mode="lora_sketch"), TRAINABLE) == lora
    assert G.first_layer(lora) == 0

    last2 = G.select_param_names(NAMES, G.GradConfig(mode="lora", lora_layers=2), TRAINABLE)
    assert len(last2) == 8 and {G.param_layer(n) for n in last2} == {4, 5}
    assert G.first_layer(last2) == 4

    b = G.select_param_names(NAMES, G.GradConfig(mode="last_layers", last_layers=2), TRAINABLE)
    assert {G.param_layer(n) for n in b} == {4, 5}
    assert all("lora_" not in n for n in b) and len(b) == 2 * (2 + 1)
    assert not any("vision_tower" in n or "lm_head" in n for n in b)
    # more layers than the model has: all of them, layer 0 included
    every = G.select_param_names(NAMES, G.GradConfig(mode="last_layers", last_layers=99), TRAINABLE)
    assert {G.param_layer(n) for n in every} == set(range(6))

    with pytest.raises(ValueError):
        G.select_param_names(NAMES, G.GradConfig(mode="lora"), trainable=[])
    with pytest.raises(ValueError):
        G.select_param_names(["a.weight"], G.GradConfig(mode="lora"))
    assert G.first_layer(["base_model.model.lm_head.weight", NAMES[0]]) is None


def test_grad_config_parse_and_key():
    assert G.GradConfig.parse("a").key == "lora"
    assert G.GradConfig.parse("b").key == "last_layers@4"
    assert G.GradConfig.parse("b@2").last_layers == 2
    c4 = G.GradConfig.parse("c@4", sketch_dim=1024, seed=3)
    assert (c4.mode, c4.lora_layers, c4.sketch_dim, c4.seed, c4.key) == ("lora_sketch", 4, 1024, 3, "lora_sketch@4")
    assert G.GradConfig.parse("lora_sketch@4") == G.GradConfig.parse("c@4")
    for bad in ({"mode": "x"}, {"sketch_dim": 0}, {"last_layers": 0}, {"lora_layers": 0}):
        with pytest.raises(ValueError):
            G.GradConfig(**bad)


# ---------------------------------------------------------------- torch (training image only)

def _toy(torch, n_layers=4, d=12, r=3, vocab=17, seed=0):
    nn = torch.nn
    torch.manual_seed(seed)

    class LoraLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(d, d, bias=False)
            self.lora_A = nn.ModuleDict({"default": nn.Linear(d, r, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d, bias=False)})

        def forward(self, x):
            return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj, self.mlp = LoraLinear(), nn.Linear(d, d)

        def forward(self, x):
            return x + torch.tanh(self.mlp(self.proj(x)))

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([Layer() for _ in range(n_layers)])

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model, self.head = LM(), nn.Linear(d, vocab)

        def get_input_embeddings(self):
            return self.language_model.embed_tokens

        def forward(self, ids):
            x = self.language_model.embed_tokens(ids)
            for layer in self.language_model.layers:
                x = layer(x)
            return self.head(x)

    model = Toy()
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n)
    return model


def _toy_loss(torch, model):
    def loss_fn(batch):
        ids = batch[0]
        logits = model(ids[None, :-1])[0]
        return torch.nn.functional.cross_entropy(logits, ids[1:]), int(ids.numel()), {}
    return loss_fn


def _brute(torch, model, names, loss_fn, examples):
    params = dict(model.named_parameters())
    flags = {n: p.requires_grad for n, p in params.items()}
    for n, p in params.items():
        p.requires_grad_(n in names)
    rows = []
    for ex in examples:
        grads = torch.autograd.grad(loss_fn([ex])[0], [params[n] for n in names])
        rows.append(torch.cat([g.reshape(-1) for g in grads]).double())
    for n, p in params.items():
        p.requires_grad_(flags[n])
    return rows


@pytest.mark.parametrize("spec", ["a", "a@2", "b@2", "c", "c@1"])
def test_features_match_brute_force_autograd(spec):
    torch = pytest.importorskip("torch")
    model = _toy(torch)
    loss_fn = _toy_loss(torch, model)
    gen = torch.Generator().manual_seed(1)
    data = [torch.randint(0, 17, (9,), generator=gen) for _ in range(11)]
    cands, ref, ret = data[:5], data[5:8], data[8:]
    cfg = G.GradConfig.parse(spec, sketch_dim=64, seed=4)
    before = {n: p.requires_grad for n, p in model.named_parameters()}
    model.eval()

    f = G.compute_grad_features(model, cands, ref, ret, cfg, loss_fn=loss_fn, ref_loss_fn=loss_fn,
                                extra_sketch_dims=(32,) if spec == "a" else ())

    assert {n: p.requires_grad for n, p in model.named_parameters()} == before
    assert all(p.grad is None for p in model.parameters()) and not model.training
    assert not model.get_input_embeddings()._forward_hooks and not model._forward_pre_hooks
    names = G.select_param_names(list(before), cfg, [n for n, v in before.items() if v])
    assert f.info["n_params"] == sum(dict(model.named_parameters())[n].numel() for n in names)
    g_c = _brute(torch, model, names, loss_fn, cands)
    g_ref = sum(_brute(torch, model, names, loss_fn, ref))
    g_ret = sum(_brute(torch, model, names, loss_fn, ret))
    if cfg.mode == "lora_sketch":
        sk = lambda g: G.count_sketch(g.tolist(), 64, 4)
        want_align = [G.cosine(sk(g), sk(g_ref)) for g in g_c]
        want_harm = [-G.cosine(sk(g), sk(g_ret)) for g in g_c]
    else:
        cos = torch.nn.functional.cosine_similarity
        want_align = [float(cos(g, g_ref, dim=0)) for g in g_c]
        want_harm = [-float(cos(g, g_ret, dim=0)) for g in g_c]
    assert f.align == pytest.approx(want_align, abs=2e-5)
    assert f.harm == pytest.approx(want_harm, abs=2e-5)
    assert f.loss == pytest.approx([float(loss_fn([c])[0]) for c in cands], rel=1e-5)
    assert f.info["backward_from_layer"] == {"a": 0, "a@2": 2, "b@2": 2, "c": 0, "c@1": 3}[spec]
    if cfg.mode == "last_layers":
        assert f.sketch_sim is None and f.sketches is None
    else:
        want = [[G.cosine(G.count_sketch(a.tolist(), 64, 4), G.count_sketch(b.tolist(), 64, 4)) for b in g_c]
                for a in g_c]
        assert [list(r) for r in f.sketch_sim] == [pytest.approx(w, abs=2e-5) for w in want]
        assert tuple(f.sketches.shape) == (5, 64)
    if spec == "a":
        assert set(f.extra_align) == {"sketch@64", "sketch@32"}
        want32 = [G.cosine(G.count_sketch(g.tolist(), 32, 4), G.count_sketch(g_ref.tolist(), 32, 4)) for g in g_c]
        assert f.extra_align["sketch@32"] == pytest.approx(want32, abs=2e-5)


def test_torch_hash_equals_reference_and_runs_are_identical():
    torch = pytest.importorskip("torch")
    for seed, dim, offset in ((0, 8192, 0), (5, 1000, 2**33), (2**40 + 3, 7, 12345)):
        b, s = G.torch_bucket_sign(300, seed, dim, offset=offset)
        want = [G.sketch_bucket_sign(offset + i, seed, dim) for i in range(300)]
        assert b.tolist() == [w[0] for w in want] and s.tolist() == [float(w[1]) for w in want]
        G.check_sketch_hash(seed, dim, offset=offset)
    runs = []
    for _ in range(2):
        model = _toy(torch, seed=3)
        gen = torch.Generator().manual_seed(2)
        data = [torch.randint(0, 17, (9,), generator=gen) for _ in range(8)]
        loss_fn = _toy_loss(torch, model)
        f = G.compute_grad_features(model, data[:4], data[4:6], data[6:], G.GradConfig(mode="lora_sketch", sketch_dim=16),
                                    loss_fn=loss_fn, ref_loss_fn=loss_fn)
        runs.append((f.align, f.harm, f.sketches.tolist()))
    assert runs[0] == runs[1]


def test_scope_survives_helpers_that_reenable_the_adapter():
    """`rsi.train._runtime.teacher_mode` turns every student LoRA tensor back on; the
    scope must switch them off again before the next forward."""
    torch = pytest.importorskip("torch")
    model = _toy(torch)
    names = [n for n, _ in model.named_parameters()]
    chosen = G.select_param_names(names, G.GradConfig(mode="last_layers", last_layers=1),
                                  [n for n, p in model.named_parameters() if p.requires_grad])
    seen = []  # a hook registered earlier (as Unsloth's are) must already see the scope's flags
    handle = model.register_forward_pre_hook(
        lambda m, a: seen.append({n for n, p in m.named_parameters() if p.requires_grad}))
    with G.grad_scope(model, chosen) as params:
        for n, p in model.named_parameters():
            p.requires_grad_("lora_" in n)
        model(torch.tensor([[1, 2, 3]])).sum().backward()
        assert seen == [set(chosen)]
        handle.remove()
        got = {n for n, p in model.named_parameters() if p.grad is not None}
        assert got == set(chosen) and len(params) == len(chosen)
    assert all(p.grad is None for p in model.parameters())
    assert {n for n, p in model.named_parameters() if p.requires_grad} == {n for n in names if "lora_" in n}
