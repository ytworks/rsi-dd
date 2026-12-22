"""Activation / weight extraction with forward hooks, on tiny CPU modules and on the tiny
Inkling-shaped PEFT model (train image; no GPU memory is touched)."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from torch import nn

from rsi.edit import api
from rsi.edit import extract as X
from rsi.edit import testing as T
from rsi.edit.api import Caps, ModuleShape


class Toy(nn.Module):
    """h = emb(ids); a applied once, b applied twice (weight sharing), c returns a tuple."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.emb = nn.Embedding(11, 4)
        self.a, self.b, self.c = nn.Linear(4, 6, bias=False), nn.Linear(6, 6, bias=True), nn.Linear(6, 3, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g))
        self.trace = {}

    def forward(self, ids):
        h = self.emb(ids)
        y = self.a(h)
        z1 = self.b(y)
        z2 = self.b(z1)
        self.trace = {"h": h, "y": y, "z1": z1, "z2": z2}
        return self.c(z2)


def fwd(model, inputs):
    return model(inputs)


def batches(ids, masks, labels, size=2):
    return [X.Batch(ids[i:i + size], masks[i:i + size], labels[i:i + size],
                    [{"n": j} for j in range(i, min(i + size, len(ids)))]) for i in range(0, len(ids), size)]


IDS = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 1, 2], [3, 4, 5, 6], [7, 8, 9, 10]])
MASKS = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1]], dtype=torch.float32)
LABELS = ["correct", "incorrect", "correct", "incorrect", "incorrect"]


def test_pooled_activations_match_a_manual_forward():
    model = Toy()
    acts = X.collect_activations(model, {"a": model.a, "b": model.b}, batches(IDS, MASKS, LABELS), fwd)
    assert acts.calls_per_forward == {"a": 1, "b": 2} and acts.skipped == {} and acts.pool == "mean"
    assert acts.items == {"correct": [{"n": 0}, {"n": 2}], "incorrect": [{"n": 1}, {"n": 3}, {"n": 4}]}
    model(IDS)
    tr = model.trace
    w = MASKS / MASKS.sum(1, keepdim=True)

    def pool(x):
        return torch.einsum("btd,bt->bd", x, w)

    order = {"correct": [0, 2], "incorrect": [1, 3, 4]}
    for label, idx in order.items():
        assert torch.allclose(acts.rows["a"]["in"][label], pool(tr["h"])[idx], atol=1e-6)
        assert torch.allclose(acts.rows["a"]["out"][label], pool(tr["y"])[idx], atol=1e-6)
        # the module called twice: mean over its two calls
        assert torch.allclose(acts.rows["b"]["in"][label], pool((tr["y"] + tr["z1"]) / 2)[idx], atol=1e-6)
        assert torch.allclose(acts.rows["b"]["out"][label], pool((tr["z1"] + tr["z2"]) / 2)[idx], atol=1e-6)
    # a linear map without bias commutes with pooling: pooled out == W @ pooled in
    assert torch.allclose(acts.rows["a"]["out"]["correct"], acts.rows["a"]["in"]["correct"] @ model.a.weight.T, atol=1e-5)
    assert acts.rows["a"]["in"]["correct"].dtype == torch.float32


def test_last_token_pooling_and_batching_do_not_change_rows():
    model = Toy()
    one = X.collect_activations(model, {"a": model.a}, batches(IDS, MASKS, LABELS, size=1), fwd, pool="last")
    many = X.collect_activations(model, {"a": model.a}, batches(IDS, MASKS, LABELS, size=5), fwd, pool="last")
    model(IDS)
    last = [3, 2, 0, 2, 3]  # last unmasked position of each example
    want = torch.stack([model.trace["h"][i, t] for i, t in enumerate(last)])
    assert torch.allclose(one.rows["a"]["in"]["incorrect"], want[[1, 3, 4]], atol=1e-6)
    for side in ("in", "out"):
        for label in ("correct", "incorrect"):
            assert torch.allclose(one.rows["a"][side][label], many.rows["a"][side][label], atol=1e-6)


def test_hooks_are_removed_and_mode_restored_even_on_failure():
    model = Toy().train()
    X.collect_activations(model, {"a": model.a}, batches(IDS, MASKS, LABELS), fwd)
    assert model.training and not model.a._forward_hooks

    def boom(m, inputs):
        m(inputs)
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        X.collect_activations(model, {"a": model.a, "b": model.b}, batches(IDS, MASKS, LABELS), boom)
    assert model.training and not model.a._forward_hooks and not model.b._forward_hooks
    assert all(p.grad is None for p in model.parameters())


def test_empty_label_gives_an_empty_matrix_with_the_right_width():
    model = Toy()
    acts = X.collect_activations(model, {"a": model.a}, batches(IDS[:2], MASKS[:2], ["correct", "correct"]), fwd)
    assert acts.rows["a"]["in"]["incorrect"].shape == (0, 4) and acts.rows["a"]["out"]["incorrect"].shape == (0, 6)
    assert acts.rows["a"]["in"]["correct"].shape == (2, 4)


def test_shape_mismatch_is_an_error_or_a_recorded_skip():
    class Flat(nn.Module):  # a module that sees [batch, features] only
        def __init__(self):
            super().__init__()
            self.a, self.head = nn.Linear(4, 4), nn.Linear(4, 2)
            self.emb = nn.Embedding(11, 4)

        def forward(self, ids):
            h = self.a(self.emb(ids))
            return self.head(h.mean(dim=1))

    model = Flat()
    with pytest.raises(X.ShapeMismatch, match="module head"):
        X.collect_activations(model, {"a": model.a, "head": model.head}, batches(IDS, MASKS, LABELS), fwd)
    acts = X.collect_activations(model, {"a": model.a, "head": model.head}, batches(IDS, MASKS, LABELS), fwd,
                                 on_shape_mismatch="skip")
    assert set(acts.rows) == {"a"} and "expected [2, 4, features]" in acts.skipped["head"]
    assert not model.head._forward_hooks


def test_bad_batches_and_unused_modules_are_errors():
    model = Toy()
    unused = nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="was not called"):
        X.collect_activations(model, {"a": model.a, "ghost": unused}, batches(IDS, MASKS, LABELS), fwd)
    with pytest.raises(ValueError, match="no token to pool"):
        X.collect_activations(model, {"a": model.a}, [X.Batch(IDS[:1], torch.zeros(1, 4), ["correct"])], fwd)
    with pytest.raises(ValueError, match="unknown review labels"):
        X.collect_activations(model, {"a": model.a}, [X.Batch(IDS[:1], MASKS[:1], ["maybe"])], fwd)
    with pytest.raises(ValueError, match="same length"):
        X.collect_activations(model, {"a": model.a}, [X.Batch(IDS[:2], MASKS[:2], ["correct"])], fwd)
    with pytest.raises(ValueError):
        X.collect_activations(model, {"a": model.a}, [], fwd, pool="max")


# --- the Inkling-shaped PEFT model ---------------------------------------------

pytest.importorskip("peft")


@pytest.fixture(scope="module")
def tiny():
    base = T.build_base()
    rev = T.items(48, 1)
    T.calibrate(base, rev)
    return SimpleNamespace(base=base, rev=rev, dims=T.TinyDims())


def test_adapter_modules_are_found_under_inkling_names(tiny):
    model = T.with_adapter(tiny.base)
    targets = X.find_adapter_modules(model)
    kinds = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj"]
    assert list(targets) == [f"layers.{n}.self_attn.{k}" for n in range(3) for k in kinds]
    saved = set()
    from peft import get_peft_model_state_dict
    for key in get_peft_model_state_dict(model):
        saved.add(key.rsplit(".lora_", 1)[0])
    assert saved == {T.key_prefix() + mid for mid in targets}  # id <-> adapter tensor name
    assert X.module_shape("layers.0.self_attn.k_proj.linear", targets["layers.0.self_attn.k_proj.linear"]) == \
        ModuleShape("layers.0.self_attn.k_proj.linear", 8, 16)
    assert X.module_layer("layers.17.self_attn.o_proj.gate_proj") == 17 and X.module_layer("blocks.0") is None


def test_non_servable_lora_modules_are_refused(tiny):
    import copy

    from peft import LoraConfig, get_peft_model

    from rsi.train.adapter_convert import UnsupportedAdapter

    model = get_peft_model(copy.deepcopy(tiny.base), LoraConfig(r=1, target_modules=["q_proj.linear", "lm_head"]))
    with pytest.raises(UnsupportedAdapter):
        X.find_adapter_modules(model)
    with pytest.raises(ValueError, match="no LoRA-wrapped modules"):
        X.find_adapter_modules(tiny.base)


def test_select_modules_by_layer_and_kind():
    ids = [f"layers.{n}.{k}" for n in range(3) for k in X.KINDS.values()]
    assert X.select_modules(ids) == ids
    assert X.select_modules(ids, layers=[2], kinds=["o", "gate"]) == [
        "layers.2.self_attn.o_proj.linear", "layers.2.self_attn.o_proj.gate_proj"]
    assert X.select_modules(ids, layers=[7]) == []
    with pytest.raises(ValueError, match="unknown module kinds"):
        X.select_modules(ids, kinds=["mlp"])
    with pytest.raises(ValueError, match="not an Inkling module id"):
        X.select_modules(["blocks.0.proj"])


def test_effective_weight_includes_the_active_adapter(tiny):
    model = T.with_adapter(tiny.base, rank=2)
    mod = X.find_adapter_modules(model)["layers.1.self_attn.o_proj.linear"]
    base_w = mod.base_layer.weight.detach().clone()
    assert torch.equal(X.effective_weight(mod), base_w)  # fresh LoRA: B = 0
    with torch.no_grad():
        mod.lora_B["default"].weight.copy_(torch.randn(mod.lora_B["default"].weight.shape))
    want = base_w + mod.scaling["default"] * mod.lora_B["default"].weight @ mod.lora_A["default"].weight
    assert torch.allclose(X.effective_weight(mod), want, atol=1e-6)
    with pytest.raises(TypeError):
        X.effective_weight(nn.ReLU())
    plain = nn.Linear(3, 2)
    assert torch.equal(X.effective_weight(plain), plain.weight.detach())


def test_extract_writes_weights_activations_and_a_valid_manifest(tiny, tmp_path):
    model = T.with_adapter(tiny.base)
    targets = X.find_adapter_modules(model)
    out = tmp_path / "inputs"
    man = X.extract(model, targets, T.review_batches(model, tiny.rev), T.forward, out, caps=Caps(max_rank=8),
                    source={"parent_adapter_sha256": None, "note": "test"})
    assert man == api.load_manifest(out) and man.caps == Caps(max_rank=8) and man.key_prefix == T.key_prefix()
    assert [m.id for m in man.modules] == list(targets) and len(man.layout) == 15
    assert man.source["note"] == "test"
    s = T.scores(model, tiny.rev)
    n_ok = int((s > 0).sum())
    assert (man.review["n_correct"], man.review["n_incorrect"]) == (n_ok, 48 - n_ok) and 0 < n_ok < 48
    assert [it["task_id"] for it in man.review["items"]["correct"]] == [f"toy-{i}" for i in range(48) if s[i] > 0]

    files = sorted(p.name for p in out.iterdir())
    assert files == sorted(["manifest.json"] + [api.weight_file(i) for i in range(15)]
                           + [api.acts_file(i, sd, lb) for i in range(15) for sd in api.SIDES for lb in api.LABELS])
    assert all((p.stat().st_mode & 0o777) == 0o644 for p in out.iterdir())
    for m in man.modules:
        w = np.load(out / api.weight_file(m.index), allow_pickle=False)
        assert w.dtype == np.float32 and w.shape == (m.out_features, m.in_features)
        assert np.array_equal(w, targets[m.id].base_layer.weight.detach().numpy())
        assert m.fro_norm == pytest.approx(float(np.linalg.norm(w.astype(np.float64))), rel=1e-12)
        assert m.calls_per_forward == (2 if m.id.startswith("layers.1.") else 1) and m.has_acts
        xin = {lb: np.load(out / api.acts_file(m.index, "in", lb)) for lb in api.LABELS}
        yout = {lb: np.load(out / api.acts_file(m.index, "out", lb)) for lb in api.LABELS}
        assert xin["correct"].shape == (n_ok, m.in_features) and yout["incorrect"].shape == (48 - n_ok, m.out_features)
        # every target is linear and bias-free: pooled output == W @ pooled input (also across loop passes)
        assert np.allclose(yout["correct"], xin["correct"] @ w.T, atol=1e-4)
        assert set(m.stats) == {"in", "out"} and 0 <= m.stats["out"]["contrast_rel"] < 2

    # the score of the toy task is a linear readout of the last o_proj output (rsi.edit.testing)
    last = man.module(T.last_o_proj())
    y = np.concatenate([np.load(out / api.acts_file(last.index, "out", lb)) for lb in api.LABELS])
    r = (tiny.base.lm_head.weight[T.YES] - tiny.base.lm_head.weight[T.NO]).detach().numpy()
    bias = tiny.base.lm_head.bias.detach()
    b = float(bias[T.YES] - bias[T.NO])
    order = [i for i in range(48) if s[i] > 0] + [i for i in range(48) if not s[i] > 0]
    assert np.allclose(y @ r + b, s.numpy()[order], atol=1e-4)

    with pytest.raises(FileExistsError):
        X.extract(model, targets, T.review_batches(model, tiny.rev), T.forward, out, caps=Caps())
    assert not list(tmp_path.glob(".tmp-*"))


def test_extract_a_subset_keeps_the_full_adapter_layout(tiny, tmp_path):
    model = T.with_adapter(tiny.base)
    targets = X.find_adapter_modules(model)
    chosen = X.select_modules(list(targets), layers=[2], kinds=["o"])
    man = X.extract(model, targets, T.review_batches(model, tiny.rev), T.forward, tmp_path / "in", caps=Caps(),
                    editable=chosen)
    assert [m.id for m in man.modules] == ["layers.2.self_attn.o_proj.linear"] and len(man.layout) == 15
    assert len(list((tmp_path / "in").iterdir())) == 1 + 1 + 4
    with pytest.raises(ValueError, match="distinct targets"):
        X.extract(model, targets, [], T.forward, tmp_path / "x", caps=Caps(), editable=["layers.9.self_attn.q_proj.linear"])
    assert not (tmp_path / "x").exists()


def test_extraction_with_a_parent_adapter_sees_the_edited_weights(tiny, tmp_path):
    from rsi.edit.compose import write_adapter

    base_model = T.with_adapter(tiny.base)
    targets = X.find_adapter_modules(base_model)
    layout = [X.module_shape(mid, mod) for mid, mod in targets.items()]
    mid = "layers.0.self_attn.v_proj.linear"
    g = torch.Generator().manual_seed(3)
    B, A = torch.randn(8, 2, generator=g) * 0.1, torch.randn(2, 16, generator=g)
    write_adapter(tmp_path / "parent", {mid: (B, A)}, layout)
    model = T.with_adapter(tiny.base, tmp_path / "parent")
    assert not torch.allclose(T.scores(model, tiny.rev), T.scores(base_model, tiny.rev))
    t2 = X.find_adapter_modules(model)
    man = X.extract(model, t2, T.review_batches(model, tiny.rev), T.forward, tmp_path / "in", caps=Caps())
    w = np.load(tmp_path / "in" / api.weight_file(man.module(mid).index))
    want = targets[mid].base_layer.weight.detach() + B @ A
    assert np.allclose(w, want.numpy(), atol=1e-6)
    # hooks sit on the LoRA layer: recorded outputs are those of the edited module
    x = np.load(tmp_path / "in" / api.acts_file(man.module(mid).index, "in", "correct"))
    y = np.load(tmp_path / "in" / api.acts_file(man.module(mid).index, "out", "correct"))
    assert np.allclose(y, x @ w.T, atol=1e-4)
    untouched = "layers.2.self_attn.q_proj.linear"
    assert np.array_equal(np.load(tmp_path / "in" / api.weight_file(man.module(untouched).index)),
                          targets[untouched].base_layer.weight.detach().numpy())


def test_write_inputs_checks_what_it_is_given(tmp_path):
    layout = [ModuleShape("m", 2, 3)]
    acts = X.Activations({}, {}, {"correct": [], "incorrect": []}, {}, "mean")
    with pytest.raises(ValueError, match="does not match the adapter layout"):
        X.write_inputs(tmp_path / "a", layout=layout, weights={"m": torch.zeros(3, 2)}, activations=acts, caps=Caps())
    with pytest.raises(ValueError, match="non-finite"):
        X.write_inputs(tmp_path / "a", layout=layout, weights={"m": torch.full((2, 3), float("nan"))},
                       activations=acts, caps=Caps())
    with pytest.raises(api.ManifestError):
        X.write_inputs(tmp_path / "a", layout=[ModuleShape("../m", 2, 3)], weights={}, activations=acts, caps=Caps())
    assert not (tmp_path / "a").exists() and not list(tmp_path.glob(".tmp-*"))
    man = X.write_inputs(tmp_path / "a", layout=layout, weights={"m": torch.ones(2, 3)}, activations=acts, caps=Caps())
    assert man.modules[0].has_acts is False and man.modules[0].fro_norm == pytest.approx(6 ** 0.5)
    raw = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert raw["modules"][0]["acts"] is None and raw["extractor_version"] == X.EXTRACTOR_VERSION


# --- review items -> teacher-forced batches ------------------------------------

def encode(text):
    return [ord(c) % 251 + 1 for c in text]


def review_item(i, correct, answer="42", reasoning="", truncated=False, prompt="What is 6 * 7?"):
    from rsi.edit.grading import ReviewItem

    return ReviewItem(task_id=f"diag-{i}", domain="d", kind="k", difficulty=1, seed=0, prompt=prompt, answer=answer,
                      reasoning=reasoning, correct=correct, truncated=truncated, failed=False, out_tokens=3,
                      reasoning_effort=0.7)


def test_review_batches_render_the_served_prompt_and_pool_the_models_turn():
    from rsi.train.data import render_prompt, render_target

    items = [review_item(0, True, reasoning="6*7=42"), review_item(1, False, answer="41"),
             review_item(2, False, answer="", reasoning=""),            # nothing was generated: skipped
             review_item(3, False, answer="4", truncated=True)]
    (b0, b1) = list(X.review_batches(items, encode, max_seq_len=10_000, batch_size=2, pad_token_id=0))
    assert b0.labels == ["correct", "incorrect"] and b1.labels == ["incorrect"]
    assert [m["task_id"] for m in b0.meta] == ["diag-0", "diag-1"] and b1.meta[0]["truncated"] is True

    prompt = encode(render_prompt([{"role": "user", "content": "What is 6 * 7?"}], "medium"))
    t0 = encode(render_target("42", "6*7=42"))
    t1 = encode(render_target("41", None))
    ids, attn, mask = b0.inputs["input_ids"], b0.inputs["attention_mask"], b0.mask
    assert ids.shape == (2, len(prompt) + len(t0)) and ids.dtype == torch.long
    assert ids[0].tolist() == prompt + t0 and ids[1, :len(prompt) + len(t1)].tolist() == prompt + t1
    assert attn[1].tolist() == [1] * (len(prompt) + len(t1)) + [0] * (len(t0) - len(t1))  # padding is not attended
    assert mask[0].tolist() == [0.0] * len(prompt) + [1.0] * len(t0)                      # only the model's turn
    assert mask[1].tolist() == [0.0] * len(prompt) + [1.0] * len(t1) + [0.0] * (len(t0) - len(t1))
    # a cut-off answer is rendered open, without the end-of-turn tokens
    cut = encode(render_target("4", None, complete=False))
    assert b1.inputs["input_ids"][0].tolist() == prompt + cut and b1.meta[0]["n_tokens"] == len(prompt) + len(cut)


def test_review_batches_spans_limits_and_truncation():
    items = [review_item(i, i % 2 == 0, answer=str(i)) for i in range(10)]
    got = list(X.review_batches(items, encode, max_seq_len=10_000, max_per_label=2))
    assert [b.meta[0]["task_id"] for b in got] == ["diag-0", "diag-1", "diag-2", "diag-3"]  # first two of each label
    from rsi.train.data import render_prompt

    n_prompt = len(encode(render_prompt([{"role": "user", "content": "What is 6 * 7?"}], "medium")))
    (p,) = list(X.review_batches(items[:1], encode, max_seq_len=10_000, span="prompt"))
    assert p.mask[0].tolist()[:n_prompt] == [1.0] * n_prompt and sum(p.mask[0].tolist()) == n_prompt
    (a,) = list(X.review_batches(items[:1], encode, max_seq_len=10_000, span="all"))
    assert sum(a.mask[0].tolist()) == a.inputs["input_ids"].shape[1]
    # sequences are cut to max_seq_len; an item whose turn is cut away entirely is skipped for span="turn"
    (c,) = list(X.review_batches(items[:1], encode, max_seq_len=n_prompt + 3))
    assert c.inputs["input_ids"].shape[1] == n_prompt + 3 and sum(c.mask[0].tolist()) == 3
    assert list(X.review_batches(items[:1], encode, max_seq_len=n_prompt)) == []
    assert len(list(X.review_batches(items[:1], encode, max_seq_len=n_prompt, span="prompt"))) == 1
    with pytest.raises(ValueError):
        list(X.review_batches(items, encode, max_seq_len=100, span="answer"))
    with pytest.raises(ValueError):
        list(X.review_batches(items, encode, max_seq_len=0))


def test_review_batches_feed_the_extractor(tmp_path):
    # the tiny model takes any token ids below its vocabulary: use the real batch builder end to end
    base = T.build_base()
    model = T.with_adapter(base)
    items = [review_item(i, i % 3 != 0, answer=str(i)) for i in range(9)]
    small = lambda text: [ord(c) % 38 + 2 for c in text]
    man = X.extract(model, X.find_adapter_modules(model),
                    X.review_batches(items, small, max_seq_len=1000, batch_size=4, pad_token_id=2),
                    lambda m, inp: m(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]),
                    tmp_path / "in", caps=Caps())
    assert (man.review["n_correct"], man.review["n_incorrect"]) == (6, 3)
    first = man.review["items"]["incorrect"][0]
    assert {k: first[k] for k in ("task_id", "domain", "difficulty", "truncated", "seed")} == {
        "task_id": "diag-0", "domain": "d", "difficulty": 1, "truncated": False, "seed": 0}
    assert 64 < first["n_tokens"] < 1000
