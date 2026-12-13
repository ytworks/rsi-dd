import hashlib
import importlib.util
import inspect
import json
import math
import random
import re
import statistics
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi.train import _runtime as rt
from rsi.train import data as D
from rsi.train import grpo as G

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


def rec(rid, group, reward, answer="42", **kw):
    return {"id": rid, "group": group, "messages": MSGS, "answer": answer, "reasoning": None,
            "reward": reward, "reasoning_effort": "medium", **kw}


# ---------------------------------------------------------------- group filter and advantages

def test_filter_groups_drops_equal_reward_groups():
    rewards = [1, 0, 0, 0, 1, 0.5, 0.5, 1]
    groups = ["a", "a", "b", "b", "c", "d", "d", "a"]
    keep, dropped = G.filter_groups(rewards, groups)
    assert keep == [0, 1, 7] and dropped == 3  # b: all 0, c: one rollout, d: all 0.5
    assert G.filter_groups([1, 1, 1], ["a", "a", "a"]) == ([], 1)
    assert G.filter_groups([], []) == ([], 0)
    # a shaped reward: groups whose rewards differ by no more than min_spread go too
    r, g = [0.95, 0.9, 1.0, 0.0], ["x", "x", "y", "y"]
    assert G.filter_groups(r, g) == ([0, 1, 2, 3], 0)
    assert G.filter_groups(r, g, min_spread=0.1) == ([2, 3], 1)
    with pytest.raises(ValueError):
        G.filter_groups([1], ["a", "b"])
    with pytest.raises(ValueError):
        G.filter_groups([1], ["a"], min_spread=-1)


def test_group_advantages_by_hand():
    # one success out of four: mean 0.25, sample std 0.5
    adv = G.group_advantages([1, 0, 0, 0], ["t"] * 4)
    assert adv == pytest.approx([0.75 / 0.5001] + [-0.25 / 0.5001] * 3, rel=1e-12)
    assert G.group_advantages([1, 0, 0, 0], ["t"] * 4, eps=1.0) == pytest.approx([0.5] + [-1 / 6] * 3)
    # equal rewards and single rollouts carry no signal
    assert G.group_advantages([0.3, 0.3, 7.0], ["a", "a", "b"]) == [0.0, 0.0, 0.0]


def test_group_advantages_use_each_rollouts_own_group():
    rng = random.Random(0)
    groups = [rng.choice("abcde") for _ in range(60)]
    rewards = [rng.choice([0.0, 1.0, 0.6]) for _ in range(60)]
    adv = G.group_advantages(rewards, groups)
    for g in set(groups):
        idx = [i for i, x in enumerate(groups) if x == g]
        rs = [rewards[i] for i in idx]
        mean, std = statistics.mean(rs), statistics.stdev(rs)
        assert [adv[i] for i in idx] == pytest.approx([(r - mean) / (std + 1e-4) for r in rs])
        assert sum(adv[i] for i in idx) == pytest.approx(0.0, abs=1e-9)
    # interleaving the groups differently changes nothing
    order = list(range(60))
    rng.shuffle(order)
    shuffled = G.group_advantages([rewards[i] for i in order], [groups[i] for i in order])
    assert shuffled == pytest.approx([adv[i] for i in order])
    with pytest.raises(ValueError):
        G.group_advantages([1.0], ["a"], eps=0.0)


# ---------------------------------------------------------------- clipped surrogate

def test_clipped_surrogate_reference_by_hand():
    up, down = math.log(1.5), math.log(0.5)

    def one(delta, adv, **kw):
        (v,) = G.clipped_surrogate_reference([-1.0 + delta], [-1.0], adv, **kw)
        return v

    assert one(0.0, 2.0) == pytest.approx(2.0)      # ratio 1: the advantage itself
    assert one(up, 2.0) == pytest.approx(2.56)      # good token already much likelier: capped at 1.28 A
    assert one(down, 2.0) == pytest.approx(1.0)     # good token made unlikelier: not capped (0.5 A)
    assert one(down, -2.0) == pytest.approx(-1.6)   # bad token already much unlikelier: capped at 0.8 A
    assert one(up, -2.0) == pytest.approx(-3.0)     # bad token made likelier: not capped (1.5 A)
    assert one(up, 0.0) == 0.0
    # the two bounds are independent
    assert one(up, 2.0, clip_low=0.2, clip_high=0.2) == pytest.approx(2.4)
    assert one(down, -2.0, clip_low=0.4, clip_high=0.28) == pytest.approx(-1.2)
    for bad in ({"clip_low": 1.0}, {"clip_low": -0.1}, {"clip_high": -0.1}):
        with pytest.raises(ValueError):
            one(0.0, 1.0, **bad)
    with pytest.raises(ValueError):
        G.clipped_surrogate_reference([0.0, 0.0], [0.0], 1.0)


def test_loss_reference_is_a_token_mean_over_the_batch():
    long = ([-1.0] * 3, [-1.0] * 3, 1.0)   # 3 tokens, advantage +1, ratio 1
    short = ([-2.0], [-2.0], -1.0)         # 1 token, advantage -1
    # token mean: -(3 - 1) / 4. A mean of per-rollout means would give 0.
    assert G.grpo_loss_reference([long, short]) == pytest.approx(-0.5)
    assert G.grpo_loss_reference([long, short], n_tokens=8) == pytest.approx(-0.25)
    clipped = ([math.log(1.5) - 1.0], [-1.0], 2.0)
    assert G.grpo_loss_reference([clipped]) == pytest.approx(-2.56)
    assert G.grpo_loss_reference([clipped], clip_high=0.1) == pytest.approx(-2.2)
    with pytest.raises(ValueError):
        G.grpo_loss_reference([])


# ---------------------------------------------------------------- records and encoding

def test_rollout_records_are_validated(tmp_path):
    r = G.GRPORollout.from_dict(rec("a", "t1", 1))
    assert r.reward == 1.0 and isinstance(r.reward, float) and r.group == "t1" and r.complete
    assert G.GRPORollout.from_dict(r.to_dict()) == r
    assert G.GRPORollout.from_dict(rec("b", 7, 0.5, output_token_ids=[5, 6], complete=False)).output_token_ids == (5, 6)
    for bad in (rec("x", "", 1), rec("x", None, 1), rec("x", True, 1), rec("x", "t", "1"),
                rec("x", "t", float("nan")), rec("x", "t", float("inf")), rec("x", "t", None),
                rec("x", "t", 1, answer=""), rec("x", "t", 1, reasoning_effort="extreme"),
                rec("x", "t", 1, label=3), {"id": "x", "messages": MSGS, "answer": "4", "reward": 1},
                {"id": "x", "group": "t", "messages": MSGS, "answer": "4"},
                rec("x", "t", 1) | {"messages": MSGS + [{"role": "assistant", "content": "42"}]}):
        with pytest.raises(ValueError):
            G.GRPORollout.from_dict(bad)

    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps(rec("a", "t", 1)) + "\n\n" + json.dumps(rec("b", "t", 0)) + "\n")
    assert [r.id for r in G.load_grpo_rollouts(f)] == ["a", "b"]
    f.write_text(json.dumps(rec("a", "t", 1)) + "\n" + json.dumps(rec("b", "t", "high")) + "\n")
    with pytest.raises(ValueError, match=r"r\.jsonl:2"):
        G.load_grpo_rollouts(f)


def test_encoding_puts_the_loss_on_the_models_turn():
    r = G.GRPORollout.from_dict(rec("a", "t", 1, answer="42", reasoning="6*7"))
    e = G.encode_grpo(r, fake_encode, 1.5)
    prompt = fake_encode(D.render_prompt(MSGS, "medium"))
    out = fake_encode(D.render_target("42", "6*7"))
    assert e.input_ids == tuple(prompt + out[:-1]) and e.output_ids == tuple(out)
    assert e.n_prompt == len(prompt) and e.n_output == len(out) and len(e) == len(prompt) + len(out) - 1
    assert e.advantage == 1.5 and e.id == "a"
    # the logit at positions[t] is computed from the prompt and the output tokens before t
    assert list(e.positions) == list(range(len(prompt) - 1, len(e)))
    # the same example as SFT sees it: identical tokens, labels exactly on the output
    sft = D.encode_example(D.SFTExample(messages=MSGS, answer="42", reasoning="6*7",
                                        reasoning_effort="medium"), fake_encode)
    assert sft.input_ids[:-1] == e.input_ids and sft.input_ids[sft.n_prompt:] == e.output_ids

    # sampled token ids are used as they are; a cut-off rollout is not closed
    ids = G.encode_grpo(G.GRPORollout.from_dict(rec("b", "t", 0, output_token_ids=[9, 10, 11])), fake_encode, 0.0)
    assert ids.output_ids == (9, 10, 11) and ids.input_ids[-2:] == (9, 10)
    cut = G.encode_grpo(G.GRPORollout.from_dict(rec("c", "t", 0, answer="4", complete=False)), fake_encode, 0.0)
    assert cut.output_ids == tuple(fake_encode("<|message_model|><|content_text|>4"))


EP_TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
EP_TURNS = [  # one model turn with a call (the arguments as the server returns them) and its result
    {"role": "assistant", "content": "", "reasoning_content": "look",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "/a"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "x\ny"},
]


def test_an_episode_record_trains_its_model_turns_and_not_the_tool_results():
    r = G.GRPORollout.from_dict(rec("e", "t", 1, answer="2", tools=EP_TOOLS, turns=EP_TURNS))
    d = r.to_dict()
    assert d["tools"] == EP_TOOLS and d["turns"][0]["tool_calls"][0]["function"]["arguments"] == {"path": "/a"}
    assert G.GRPORollout.from_dict(json.loads(json.dumps(d))) == r
    assert set(G.GRPORollout.from_dict(rec("p", "t", 1)).to_dict()) == {  # a plain record: as before
        "group", "reward", "messages", "answer", "reasoning", "complete", "output_token_ids", "reasoning_effort", "id"}
    e = G.encode_grpo(r, fake_encode, 0.7)
    ids, idx = D.episode_tokens(r.rollout(), fake_encode)
    assert list(e.input_ids) + [e.output_ids[-1]] == ids and [p + 1 for p in e.positions] == idx
    assert e.output_ids == tuple(ids[j] for j in idx) and e.n_prompt == idx[0] and len(e) == len(ids) - 1
    # the output is the model's turn with its call, then the final reply; the tool result between them is input
    sft = D.encode_example(D.SFTExample(messages=[*MSGS, *EP_TURNS], answer="2", reasoning_effort="medium",
                                        tools=EP_TOOLS, train_turns="all"), fake_encode)
    assert list(sft.input_ids) == ids and [j for j, t in enumerate(sft.labels) if t != D.IGNORE_INDEX] == idx
    result = fake_encode('<|message_tool|>read_file<|content_text|>x\ny<|end_message|>')
    start = next(j for j in range(len(ids)) if ids[j:j + len(result)] == result)
    assert not set(range(start, start + len(result))) & set(idx)
    # an episode that ended after its tool results (no final reply) is a record too: its turn is the output
    cut = G.encode_grpo(G.GRPORollout.from_dict(rec("c", "t", 0, answer="", tools=EP_TOOLS, turns=EP_TURNS)),
                        fake_encode, -0.7)
    assert cut.output_ids == e.output_ids[:len(cut.output_ids)] and cut.positions == e.positions[:len(cut.output_ids)]
    with pytest.raises(ValueError, match="needs 'output_token_ids' or 'answer'"):
        G.GRPORollout.from_dict(rec("x", "t", 0, answer=""))
    with pytest.raises(ValueError, match="must end with the tool results"):
        G.GRPORollout.from_dict(rec("x", "t", 0, turns=EP_TURNS[:1]))


def test_token_logps_and_loss_of_an_episode_are_taken_at_its_model_turns():
    torch = pytest.importorskip("torch")
    model = _tiny_lm(torch)
    ep = G.encode_grpo(G.GRPORollout.from_dict(rec("e", "t", 1, answer="2", tools=EP_TOOLS, turns=EP_TURNS)),
                       fake_encode, 0.7)
    plain = _enc([1, 2, 3], [4, 5, 6, 7], -0.4)
    full = list(ep.input_ids) + [ep.output_ids[-1]]
    with torch.no_grad():
        want = []
        for p, tok in zip(ep.positions, ep.output_ids):  # one forward per model-turn token, on what precedes it
            logits = model(input_ids=torch.tensor([full[:p + 1]])).logits[0, -1].tolist()
            m = max(logits)
            want.append(logits[tok] - m - math.log(sum(math.exp(x - m) for x in logits)))
        got = G.token_logps(model, [ep, plain])
        assert got[:ep.n_output].tolist() == pytest.approx(want, abs=1e-5)
        old = [G.token_logps(model, [x]) for x in (ep, plain)]
    loss, _, _ = G.grpo_batch_loss(model, [ep, plain], old)
    ref = G.grpo_loss_reference([(want, want, 0.7), (_ref_logps(torch, model, plain), _ref_logps(torch, model, plain),
                                                    -0.4)])
    assert loss.item() == pytest.approx(ref, abs=1e-5)  # the token mean over both rollouts' model-written tokens


def test_micro_batches_carry_their_old_logps_and_token_count():
    enc = [G.EncodedGRPO(tuple(range(3 + n - 1)), 3, tuple(range(n)), 0.0, str(n)) for n in (2, 5, 1, 4, 3)]
    old = [f"old{i}" for i in range(5)]
    mbs = G.micro_batches([[0, 1], [2], [3], [4, 0]], enc, old)
    assert [[e.id for e in mb.items] for mb in mbs] == [["2", "5"], ["1"], ["4"], ["3", "2"]]
    assert mbs[3].old_logps == ("old4", "old0")
    # what run_loop normalises a step's summed losses by: the output tokens of its micro-batches
    assert [mb.n_output for mb in mbs] == [7, 1, 4, 5]
    assert rt.step_groups(len(mbs), 2) == [range(2), range(2, 4)]
    with pytest.raises(ValueError):
        rt.step_groups(1, 0)


def test_modules_import_without_torch_and_fail_before_loading_a_model(tmp_path, monkeypatch):
    import rsi.train.srt  # noqa: F401

    monkeypatch.setattr(rt, "load_model", lambda *a, **k: pytest.fail("the model must not be loaded"))
    f = tmp_path / "r.jsonl"
    f.write_text("".join(json.dumps(rec(f"r{i}", f"t{i // 2}", 1.0)) + "\n" for i in range(4)))
    with pytest.raises(G.NoLearningSignal, match="all 2 groups"):
        G.train_grpo(f, tmp_path / "out")
    with pytest.raises(ValueError):
        G.train_grpo(f, tmp_path / "out", steps=0)
    with pytest.raises(ValueError):
        G.train_grpo(f, tmp_path / "out", clip_low=1.5)
    assert not (tmp_path / "out").exists()


def test_script_passes_its_flags_to_train_grpo(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "train_grpo_script", Path(__file__).resolve().parents[2] / "scripts" / "train_grpo.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    seen = {}
    accepted = set(inspect.signature(G.train_grpo).parameters)

    def fake(rollouts, out_dir, **kw):
        seen.update(kw, rollouts=rollouts, out_dir=out_dir)
        return {"kind": "grpo", "loss_curve": [1, 2]}

    monkeypatch.setattr(G, "train_grpo", fake)
    monkeypatch.setattr(sys, "argv", ["train_grpo.py", "r.jsonl", "out", "--steps", "3", "--lr", "2e-5",
                                      "--clip-high", "0.3", "--init-adapter", "/a", "--gc-keep-layers", "unset",
                                      "--grad-accum", "4", "--min-reward-spread", "0.05"])
    script.main()
    assert seen["rollouts"] == "r.jsonl" and seen["out_dir"] == "out" and seen["steps"] == 3
    assert seen["lr"] == 2e-5 and seen["clip_low"] == 0.2 and seen["clip_high"] == 0.3
    assert seen["init_adapter"] == "/a" and seen["gc_keep_layers"] is None and seen["attention_only"] is True
    assert seen["grad_accum"] == 4 and seen["min_reward_spread"] == 0.05 and seen["schedule"] == "constant"
    assert capsys.readouterr().out.strip() == 'TRAIN_JSON {"kind": "grpo"}'
    # every keyword the script passes exists in train_grpo
    assert set(seen) - {"rollouts", "out_dir"} <= accepted


# ---------------------------------------------------------------- torch (training image only, CPU)

def _tiny_lm(torch, seed=0):
    """A causal next-token model: the logits at position t depend on tokens <= t only
    (running mean of embeddings), so right padding cannot change real positions."""

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.emb = torch.nn.Parameter(torch.randn(VOCAB, 12, generator=g))
            self.out = torch.nn.Parameter(0.7 * torch.randn(12, VOCAB, generator=g))
            self.calls = []

        @property
        def device(self):
            return self.emb.device

        def forward(self, input_ids, attention_mask=None):
            self.calls.append((tuple(input_ids.shape), torch.is_grad_enabled()))
            h = self.emb[input_ids % VOCAB]  # padding is a real token id; its positions are never read
            h = torch.tanh(h.cumsum(1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1))
            return SimpleNamespace(logits=h @ self.out)

    return Tiny()


def _enc(prompt, out, adv, rid=""):
    return G.EncodedGRPO(tuple(prompt + out[:-1]), len(prompt), tuple(out), adv, rid)


def _ref_logps(torch, model, e):
    """Token log-probs of one rollout, the slow way: one forward per output token."""
    out = []
    for t, tok in enumerate(e.output_ids):
        prefix = list(e.input_ids[:e.n_prompt]) + list(e.output_ids[:t])
        logits = model(input_ids=torch.tensor([prefix])).logits[0, -1].tolist()
        m = max(logits)
        out.append(logits[tok] - m - math.log(sum(math.exp(x - m) for x in logits)))
    return out


BATCH = [([1, 2, 3], [4, 5, 6, 7], 1.2), ([8, 9], [3, 2], -0.7), ([10, 11, 12, 13], [20, 21, 22], 0.4)]


@pytest.fixture
def no_gpu(monkeypatch):
    """Run the training loop on CPU without ever creating a CUDA context (the GPUs
    of the test machine are in use). `run_loop` reads CUDA timers and memory
    counters, and `Optimizer.step` asks the current accelerator for its stream:
    these are stubbed, and any other attempt to initialise CUDA fails the test."""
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


def test_token_logps_match_one_forward_per_token():
    torch = pytest.importorskip("torch")
    model = _tiny_lm(torch)
    batch = [_enc(*b) for b in BATCH]
    with torch.no_grad():
        got = G.token_logps(model, batch)
        want = [v for e in batch for v in _ref_logps(torch, model, e)]
        assert got.shape == (9,) and got.dtype == torch.float32
        assert got.tolist() == pytest.approx(want, abs=1e-5)
        # padding and batch partners do not matter
        alone = torch.cat([G.token_logps(model, [e]) for e in batch])
        assert torch.allclose(got, alone, atol=1e-6)
        cached = G.round_start_logps(model, batch)
    assert [c.shape[0] for c in cached] == [4, 2, 3] and torch.equal(torch.cat(cached), alone)
    assert all(not c.requires_grad and c.device.type == "cpu" for c in cached)


def test_torch_surrogate_matches_reference_and_clipping_stops_the_gradient():
    torch = pytest.importorskip("torch")
    rng = random.Random(3)
    new = [rng.uniform(-6, -0.01) for _ in range(40)]
    old = [n + rng.uniform(-0.6, 0.6) for n in new]
    adv = [rng.choice([-1.3, 0.0, 0.8, 2.0]) for _ in range(40)]
    x = torch.tensor(new, requires_grad=True)
    for lo, hi in ((0.2, 0.28), (0.2, 0.2), (0.05, 0.5)):
        got = G.clipped_surrogate(x, torch.tensor(old), torch.tensor(adv), clip_low=lo, clip_high=hi)
        want = [G.clipped_surrogate_reference([n], [o], a, clip_low=lo, clip_high=hi)[0]
                for n, o, a in zip(new, old, adv)]
        assert got.tolist() == pytest.approx(want, rel=1e-5, abs=1e-6)
        (grad,) = torch.autograd.grad(got.sum(), x)
        for g, n, o, a in zip(grad.tolist(), new, old, adv):
            ratio = math.exp(n - o)
            removed = (a > 0 and ratio > 1 + hi) or (a < 0 and ratio < 1 - lo) or a == 0
            assert g == (0.0 if removed else pytest.approx(ratio * a, rel=1e-5))
    assert any(math.exp(n - o) > 1.28 and a > 0 for n, o, a in zip(new, old, adv))  # the case is covered
    assert any(math.exp(n - o) < 0.8 and a < 0 for n, o, a in zip(new, old, adv))


def test_batch_loss_matches_the_reference():
    torch = pytest.importorskip("torch")
    model = _tiny_lm(torch)
    batch = [_enc(*b) for b in BATCH]
    with torch.no_grad():
        new = [_ref_logps(torch, model, e) for e in batch]
    rng = random.Random(5)
    old = [[v + rng.uniform(-0.5, 0.5) for v in row] for row in new]
    old_t = [torch.tensor(row) for row in old]
    triples = [(n, o, e.advantage) for n, o, e in zip(new, old, batch)]
    model.calls.clear()
    loss, n_in, ex = G.grpo_batch_loss(model, batch, old_t)
    assert model.calls == [((3, 6), True)]  # one forward, padded to the longest input
    assert loss.item() == pytest.approx(G.grpo_loss_reference(triples), rel=1e-5)
    assert n_in == 6 + 3 + 6
    ratios = [math.exp(n - o) for nr, orow in zip(new, old) for n, o in zip(nr, orow)]
    advs = [e.advantage for e in batch for _ in range(e.n_output)]
    clipped = sum((a > 0 and r > 1.28) or (a < 0 and r < 0.8) for r, a in zip(ratios, advs))
    assert 0 < clipped < 9
    assert ex["clip_frac"] == pytest.approx(clipped / 9)
    assert ex["ratio_mean"] == pytest.approx(sum(ratios) / 9, rel=1e-5)
    assert ex["approx_kl"] == pytest.approx(
        sum(o - n for nr, orow in zip(new, old) for n, o in zip(nr, orow)) / 9, rel=1e-4, abs=1e-6)

    for kw in ({"clip_low": 0.1, "clip_high": 0.1}, {"n_tokens": 30}):
        got, _, ex2 = G.grpo_batch_loss(model, batch, old_t, **kw)
        assert got.item() == pytest.approx(G.grpo_loss_reference(triples, **kw), rel=1e-5)
    assert ex2["ratio_mean"] == pytest.approx(sum(ratios) / 30, rel=1e-5)
    with pytest.raises(ValueError, match="cached log-probs"):
        G.grpo_batch_loss(model, batch, old_t[:2])


def test_first_step_gradient_is_the_policy_gradient():
    torch = pytest.importorskip("torch")
    model = _tiny_lm(torch)
    batch = [_enc(*b) for b in BATCH]
    old = G.round_start_logps(model, batch)
    loss, _, ex = G.grpo_batch_loss(model, batch, old)
    assert ex["clip_frac"] == 0.0 and ex["ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert ex["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    grads = torch.autograd.grad(loss, list(model.parameters()))
    # at θ = θ_old the loss gradient is −(1/N) Σ_i A_i ∇ Σ_t log π(o_it)
    adv = torch.tensor([e.advantage for e in batch for _ in range(e.n_output)])
    plain = -(adv * G.token_logps(model, batch)).sum() / 9
    for g, w in zip(grads, torch.autograd.grad(plain, list(model.parameters()))):
        assert torch.allclose(g, w, atol=1e-6)
    assert loss.item() == pytest.approx(-adv.sum().item() / 9, rel=1e-5)


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


def test_micro_batch_gradients_add_up_to_the_token_mean_gradient():
    torch = pytest.importorskip("torch")
    model = _tiny_lm(torch)
    batch = [_enc(*b) for b in BATCH]
    rng = random.Random(7)
    old = [o + torch.tensor([rng.uniform(-0.5, 0.5) for _ in o]) for o in G.round_start_logps(model, batch)]
    params = list(model.parameters())
    full, _, full_ex = G.grpo_batch_loss(model, batch, old)
    want = torch.autograd.grad(full, params)
    mbs = G.micro_batches([[0], [1, 2]], batch, old)
    step_tokens = sum(mb.n_output for mb in mbs)
    parts = [G.grpo_batch_loss(model, mb.items, mb.old_logps, n_tokens=step_tokens) for mb in mbs]
    assert sum(loss.item() for loss, _, _ in parts) == pytest.approx(full.item(), rel=1e-5)
    for key in full_ex:
        assert sum(ex[key] for _, _, ex in parts) == pytest.approx(full_ex[key], rel=1e-5)
    got = [sum(g) for g in zip(*(torch.autograd.grad(loss, params) for loss, _, _ in parts))]
    for g, w in zip(got, want):
        assert torch.allclose(g, w, atol=1e-7)
    # a mean of the micro-batch means is a different loss: 4 tokens against 5
    means = [G.grpo_batch_loss(model, mb.items, mb.old_logps)[0].item() for mb in mbs]
    assert abs(sum(means) / 2 - full.item()) > 1e-3


def test_micro_batches_of_a_step_add_up_to_the_full_batch_update(no_gpu):
    torch = no_gpu
    batch = [_enc(*b) for b in BATCH]
    results = []
    for batch_size, grad_accum in ((3, 1), (1, 3)):
        model = _tiny_lm(torch)
        loop, stats = G.grpo_round(model, batch, steps=1, lr=0.05, seed=0, batch_size=batch_size,
                                   grad_accum=grad_accum, log=lambda s: None)
        assert stats["micro_batches"] == grad_accum and loop["steps"] == 1
        results.append((_params(model), loop["curve"][0]))
    (p_full, c_full), (p_micro, c_micro) = results
    for a, b in zip(p_full, p_micro):
        assert torch.allclose(a, b, atol=1e-4)
    assert not torch.equal(p_full[0], _params(_tiny_lm(torch))[0])  # and the step did move the weights
    for key in ("loss", "grad_norm", "clip_frac", "approx_kl", "ratio_mean"):
        assert c_micro[key] == pytest.approx(c_full[key], abs=2e-5)
    adv = [e.advantage for e in batch for _ in range(e.n_output)]
    assert c_full["loss"] == pytest.approx(-sum(adv) / 9, abs=1e-5)  # token mean, ratio 1


def test_old_logps_of_the_used_rows_only_give_the_same_round(no_gpu):
    """The micro-batches are fixed from the seed before any forward; π_old is then computed for the
    rollouts they use, once each. Against scoring every rollout (the earlier implementation): the same
    batches, the same cached log-probs, the same losses and the same updated weights, bit for bit."""
    torch = no_gpu
    rng = random.Random(4)
    encoded = []
    for g in range(8):  # 8 tasks x 3 rollouts
        prompt = [rng.randrange(VOCAB) for _ in range(4)]
        for adv in G.group_advantages([1, 0, 0], [g] * 3):
            encoded.append(_enc(prompt, [rng.randrange(VOCAB) for _ in range(rng.randint(2, 6))], adv, f"r{len(encoded)}"))
    kw = {"steps": 3, "lr": 0.03, "seed": 5, "batch_size": 2, "grad_accum": 2, "log": lambda s: None}
    idx = D.epoch_batches([len(e) for e in encoded], 2, seed=5, n_batches=6)
    used = G.used_rows(idx)
    assert len(used) < len(encoded)  # 6 micro-batches of up to 2 out of 24 rollouts: some are never used
    runs = {}
    for mode in ("all", "used"):
        model = _tiny_lm(torch)
        seen = []
        real = G.round_start_logps

        def spy(m, rows, **k):
            seen.extend(e.id for e in rows)
            out = real(m, rows, **k)
            runs.setdefault(mode + "_old", dict(zip((e.id for e in rows), out)))
            return out

        G.round_start_logps, saved = spy, G.round_start_logps
        try:
            loop, stats = G.grpo_round(model, encoded, old_logps=mode, **kw)
        finally:
            G.round_start_logps = saved
        no_grad = [c for c in model.calls if not c[1]]
        runs[mode] = (_params(model), loop, stats, seen, no_grad)
    (p_all, l_all, s_all, seen_all, ng_all), (p_used, l_used, s_used, seen_used, ng_used) = runs["all"], runs["used"]
    assert seen_all == [e.id for e in encoded] and seen_used == [encoded[i].id for i in used]
    assert len(ng_all) == len(encoded) and len(ng_used) == len(used)  # one no-grad forward per scored rollout
    for rid, o in runs["used_old"].items():
        assert torch.equal(o, runs["all_old"][rid])
    for a, b in zip(p_all, p_used):
        assert torch.equal(a, b)
    strip = [[{k: v for k, v in c.items() if k != "step_s"} for c in lp["curve"]] for lp in (l_all, l_used)]
    assert strip[0] == strip[1]
    assert (s_all["old_logp_rows"], s_used["old_logp_rows"]) == (len(encoded), len(used))
    assert s_used["rollouts_unused"] == s_all["rollouts_unused"] == len(encoded) - len(used)
    assert s_used["old_logp_tokens"] == sum(encoded[i].n_output for i in used)
    assert s_used["label_tokens"] == s_all["label_tokens"] == sum(encoded[i].n_output for b in idx for i in b)
    with pytest.raises(ValueError, match="old_logps"):
        G.grpo_round(_tiny_lm(torch), encoded, old_logps="some", **kw)


def test_a_round_raises_good_rollouts_and_lowers_bad_ones_within_the_clip(no_gpu):
    torch = no_gpu
    model = _tiny_lm(torch)
    rng = random.Random(1)
    encoded = []
    for g in range(6):  # 6 tasks x 4 rollouts, one success each
        prompt = [rng.randrange(VOCAB) for _ in range(5)]
        for adv in G.group_advantages([1, 0, 0, 0], [g] * 4):
            encoded.append(_enc(prompt, [rng.randrange(VOCAB) for _ in range(rng.randint(3, 7))], adv))
    old = G.round_start_logps(model, encoded)
    before = [float(o.sum()) for o in old]
    with torch.no_grad():
        objective_before = -float(G.grpo_batch_loss(model, encoded, old)[0])
    model.calls.clear()
    loop, stats = G.grpo_round(model, encoded, steps=30, lr=0.02, seed=0, batch_size=4, grad_accum=2,
                               max_batch_tokens=40, log=lambda s: None)
    assert model.calls[:24] == [((1, len(e)), False) for e in encoded]  # π_old: once per rollout, no grad
    assert all(grad for _, grad in model.calls[24:]) and len(model.calls) == 24 + 60
    assert all(rows * width <= 40 for (rows, width), _ in model.calls[24:])
    assert stats["old_logp_mean"] == pytest.approx(sum(before) / sum(e.n_output for e in encoded), rel=1e-5)
    with torch.no_grad():
        after = [float(G.token_logps(model, [e]).sum()) for e in encoded]
        assert -float(G.grpo_batch_loss(model, encoded, old)[0]) > objective_before
    good = [a - b for a, b, e in zip(after, before, encoded) if e.advantage > 0]
    bad = [a - b for a, b, e in zip(after, before, encoded) if e.advantage < 0]
    assert len(good) == 6 and min(good) > 0 and sum(bad) < 0
    curve = loop["curve"]
    assert curve[0]["clip_frac"] == 0.0 and curve[0]["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert curve[-1]["approx_kl"] != 0 and curve[-1]["clip_frac"] > 0  # the policy moved; the clip is active


def _fake_runtime(monkeypatch, torch, module, models):
    """Replace model loading / saving by a tiny CPU model and a character tokenizer."""

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": fake_encode(text)}

    def load_model(base, **kw):
        models.append(module(torch))
        return models[-1], Tok(), {"base": base, "attention_only": kw["attention_only"], "servable": True,
                                   "rank": kw["rank"], "init_adapter": kw["init_adapter"]}

    def save_adapter(model, out_dir):
        blob = b"".join(p.detach().numpy().tobytes() for p in model.parameters())
        return {"adapter_dir": str(Path(out_dir) / "adapter"), "adapter_bytes": len(blob),
                "adapter_sha256": hashlib.sha256(blob).hexdigest(), "servable": True}

    monkeypatch.setattr(rt, "load_model", load_model)
    monkeypatch.setattr(rt, "save_adapter", save_adapter)


def test_train_grpo_end_to_end_on_a_tiny_model(no_gpu, monkeypatch, tmp_path):
    torch = no_gpu
    models = []
    _fake_runtime(monkeypatch, torch, _tiny_lm, models)
    monkeypatch.setattr(G, "check_against_template", lambda tok, exs: D.TemplateCheck(n_checked=len(exs)))
    rows = [rec("a0", "t1", 1, "42"), rec("a1", "t1", 0, "41"), rec("a2", "t1", 0, "forty", reasoning="hm"),
            rec("a3", "t1", 1, "42", reasoning="6*7=42"),
            rec("b0", "t2", 0, "1"), rec("b1", "t2", 0, "2"), rec("b2", "t2", 0, "3"),   # all failed
            rec("c0", "t3", 1, "42"), rec("c1", "t3", 0, "x" * 300),                    # c1 is too long
            rec("d0", "t4", 1, "42")]                                                   # a single rollout
    f = tmp_path / "rollouts.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    logs = []
    kw = {"steps": 4, "lr": 0.01, "seed": 3, "rank": 8, "max_seq_len": 200, "grad_accum": 2, "log": logs.append}
    m = G.train_grpo(f, tmp_path / "o1", **kw)

    assert m["kind"] == "grpo" and m["seed"] == 3 and m["servable"] and m["rank"] == 8
    assert (m["n_rollouts_read"], m["n_groups"], m["n_groups_dropped_equal_reward"]) == (10, 4, 2)
    assert (m["n_rollouts_dropped_equal_reward"], m["n_dropped_too_long"], m["n_rollouts"]) == (4, 1, 5)
    assert m["steps"] == 4 and m["micro_batches"] == 8 and len(m["loss_curve"]) == 4
    assert m["template_check"] == 6 and m["reward_mean"] == pytest.approx(0.4)
    assert m["approx_kl_first"] == pytest.approx(0.0, abs=1e-6) and m["clip_frac_first"] == 0.0
    assert m["approx_kl_last"] != 0 and math.isfinite(m["loss_last"]) and m["old_logp_mean"] < 0
    assert m["config"]["clip_high"] == 0.28 and m["config"]["gc_keep_layers"] == 0 and "log" not in m["config"]
    # the keys the pipeline's TRAIN stage reads from any trainer
    assert {"loss_last", "servable", "adapter_sha256", "steps", "wall_s"} <= set(m)
    saved = json.loads((tmp_path / "o1" / "metrics.json").read_text())
    assert saved["adapter_sha256"] == m["adapter_sha256"] and saved["kind"] == "grpo"
    assert any("2 of 4 groups dropped" in line for line in logs)

    # the surviving rollout of t3 keeps the advantage of its full group (std of [1, 0])
    enc = G.encode_grpo(G.GRPORollout.from_dict(rows[7]), fake_encode,
                        G.group_advantages([1, 0], ["t3"] * 2)[0])
    assert enc.advantage == pytest.approx(0.5 / (math.sqrt(0.5) + 1e-4))

    # deterministic given the seed; another seed batches differently
    again = G.train_grpo(f, tmp_path / "o2", **kw)
    assert again["adapter_sha256"] == m["adapter_sha256"]
    assert [c["loss"] for c in again["loss_curve"]] == [c["loss"] for c in m["loss_curve"]]
    other = G.train_grpo(f, tmp_path / "o3", **(kw | {"seed": 4}))
    assert other["adapter_sha256"] != m["adapter_sha256"]

    with pytest.raises(G.NoLearningSignal, match="max_seq_len"):
        G.train_grpo(f, tmp_path / "o4", **(kw | {"max_seq_len": 5}))

    def diverge(model, batch, **kw):
        return torch.full((sum(e.n_output for e in batch),), float("nan"), requires_grad=True)

    monkeypatch.setattr(G, "token_logps", diverge)
    with pytest.raises(FloatingPointError):
        G.train_grpo(f, tmp_path / "o5", **kw)
    assert not (tmp_path / "o5" / "metrics.json").exists()


# ---------------------------------------------------------------- OPSD teacher-target cache
# (rsi.train.opsd.TeacherCache; kept here because this is the test file its author owns)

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


def _opsd_rollout(sp, tp, out, rid, weight=1.0):
    return D.EncodedRollout(tuple(sp + out[:-1]), tuple(tp + out[:-1]), len(sp), len(tp), tuple(out), weight, rid)


def _opsd_batch():
    return [_opsd_rollout([1, 2, 3], [1, 2, 3, 30, 31], [4, 5, 6, 7], "a"),
            _opsd_rollout([8, 9], [8, 9, 40], [3, 2, 1], "b", weight=2.0)]


def test_teacher_cache_returns_exactly_what_was_stored(tmp_path):
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import TeacherCache, teacher_topk

    a, b = _opsd_batch()
    cache = TeacherCache(tmp_path / "c", teacher="base-model|base", top_k=5)
    assert not cache.has(a) and cache.get(a) is None
    idx, top, tail = teacher_topk(torch.randn(4, VOCAB, generator=torch.Generator().manual_seed(1)), 5)
    cache.put(a, idx, top, tail)
    got = cache.get(a)
    assert cache.has(a) and not cache.has(b) and cache.written == 1
    assert torch.equal(got[0], idx) and torch.equal(got[1], top) and torch.equal(got[2], tail)
    assert [t.dtype for t in got] == [idx.dtype, top.dtype, tail.dtype] == [torch.int64, torch.float32, torch.float32]
    assert sorted(p.name for p in (tmp_path / "c").iterdir()) == sorted([cache.path(a).name, "manifest.json"])  # no temporary file

    # the file name covers everything the targets depend on, and not the rollout id
    same_tokens = _opsd_rollout([1, 2, 3], [1, 2, 3, 30, 31], [4, 5, 6, 99], "other id")
    assert cache.path(same_tokens) == cache.path(a)  # the last output token is never an input
    for other in (TeacherCache(tmp_path / "c", teacher="base-model|adapter:abc", top_k=5),
                  TeacherCache(tmp_path / "c", teacher="base-model|base", top_k=6)):
        assert other.path(a) != cache.path(a) and other.get(a) is None
    assert cache.path(_opsd_rollout([1, 2, 3], [1, 2, 3, 30, 32], [4, 5, 6, 7], "a")) != cache.path(a)
    assert cache.path(_opsd_rollout([1, 2, 3], [1, 2, 3, 30, 31], [4, 5, 6], "a")) != cache.path(a)

    # full-vocabulary targets (no indices, no tail) round-trip as well
    full = TeacherCache(tmp_path / "c", teacher="t", top_k=None)
    none_idx, logp, none_tail = teacher_topk(torch.randn(3, VOCAB), None)
    full.put(b, none_idx, logp, none_tail)
    got = full.get(b)
    assert got[0] is None and got[2] is None and torch.equal(got[1], logp)
    # a file that does not fit its rollout is an error, not a miss
    cache.put(b, idx, top, tail)  # 4 positions stored for a 3-token rollout
    with pytest.raises(RuntimeError, match="does not match"):
        cache.get(b)
    st = cache.stats()
    assert {k: st[k] for k in ("dir", "teacher", "top_k", "passes", "hits", "misses", "written", "hit_rate")} == {
        "dir": str(tmp_path / "c"), "teacher": "base-model|base", "top_k": 5, "passes": None,
        "hits": 0, "misses": 0, "written": 2, "hit_rate": None}
    # three files: two of this teacher's, one of the full-vocabulary teacher's
    assert st["dir_files"] == 3 and 0 < st["bytes_written"] < st["dir_bytes"] and st["other_teachers"] == 3


def test_opsd_loss_is_bit_identical_with_the_cache_and_skips_the_teacher(tmp_path):
    torch = pytest.importorskip("torch")
    from rsi.train.opsd import TeacherCache, evaluate_kl, opsd_batch_loss

    def loss_and_grad(model, batch, cache):
        model.calls.clear()
        loss, _, _ = opsd_batch_loss(model, batch, top_k=6, cache=cache)
        (grad,) = torch.autograd.grad(loss, [model.lora_delta["default"]])
        return loss.detach(), grad, list(model.calls)

    model, batch = _adapter_lm(torch), _opsd_batch()
    plain, plain_grad, calls = loss_and_grad(model, batch, None)
    assert calls == ["teacher", "student"]
    cache = TeacherCache(tmp_path / "c", teacher="t", top_k=6)
    first, first_grad, calls = loss_and_grad(model, batch, cache)   # miss: computed as without a cache, stored
    assert calls == ["teacher", "student"] and (cache.hits, cache.misses, cache.written) == (0, 2, 2)
    again, again_grad, calls = loss_and_grad(model, batch, cache)   # hit: no teacher forward
    assert calls == ["student"] and (cache.hits, cache.misses, cache.written) == (2, 2, 2)
    for loss, grad in ((first, first_grad), (again, again_grad)):
        assert torch.equal(loss, plain) and torch.equal(grad, plain_grad)
    assert model.enabled and model.lora_delta["default"].requires_grad

    # a new cache object on the same directory (a later run) reads the same files
    later = TeacherCache(tmp_path / "c", teacher="t", top_k=6)
    loss, grad, calls = loss_and_grad(model, [batch[1]], later)
    # (stored from a padded batch of two, compared with the rollout alone: equal up to rounding)
    assert calls == ["student"] and torch.allclose(loss, loss_and_grad(model, [batch[1]], None)[0], atol=1e-6)
    # a half-stored batch: the stored rollout is read, the teacher runs on the other one only
    c = _opsd_rollout([5], [5, 6, 7], [9, 8], "c")
    mixed, _, calls = loss_and_grad(model, [batch[0], c], later)
    assert calls == ["teacher", "student"] and later.has(c)
    assert (later.hits, later.misses, later.written) == (2, 1, 1)
    # (the stored targets of batch[0] came from a padded batch with batch[1]: equal up to rounding)
    assert torch.allclose(mixed, loss_and_grad(model, [batch[0], c], None)[0], atol=1e-6)

    # evaluation fills and uses the cache too, with the same value
    fresh = TeacherCache(tmp_path / "d", teacher="t", top_k=6)
    want = evaluate_kl(model, batch + [c], top_k=6)
    model.calls.clear()
    assert evaluate_kl(model, batch + [c], top_k=6, cache=fresh) == want and fresh.written == 3
    model.calls.clear()
    assert evaluate_kl(model, batch + [c], top_k=6, cache=fresh) == want
    assert model.calls == ["student"] * 3
    with pytest.raises(ValueError, match="top_k"):
        opsd_batch_loss(model, batch, top_k=5, cache=fresh)


def test_train_opsd_gives_the_same_adapter_with_and_without_the_cache(no_gpu, monkeypatch, tmp_path):
    torch = no_gpu
    from rsi.train import opsd

    models = []
    _fake_runtime(monkeypatch, torch, _adapter_lm, models)
    monkeypatch.setattr(opsd, "check_against_template", lambda tok, exs: D.TemplateCheck(n_checked=len(exs)))
    rows = [{"id": f"r{i}", "messages": MSGS, "answer": ans, "reasoning": why, "reasoning_effort": "medium",
             "teacher_messages": [{"role": "user", "content": "The answer is 42.\n\n" + MSGS[0]["content"]}]}
            for i, (ans, why) in enumerate([("42", None), ("41", "6*7"), ("forty-two", "hm"), ("7", None)])]
    f = tmp_path / "rollouts.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kw = {"steps": 10, "lr": 0.02, "top_k": 8, "seed": 1, "warmup_steps": 2, "log": lambda s: None}

    def curve(m):
        return [{k: v for k, v in c.items() if k != "step_s"} for c in m["loss_curve"]]

    off = opsd.train_opsd(f, tmp_path / "off", **kw)
    assert "teacher_cache" not in off and off["config"]["teacher_cache_dir"] is None
    assert models[-1].calls.count("teacher") == 2 + 4 + 10 + 4   # drift probes, KL before, steps, KL after

    on = opsd.train_opsd(f, tmp_path / "on", teacher_cache_dir=tmp_path / "cache", **kw)
    assert on["adapter_sha256"] == off["adapter_sha256"] and curve(on) == curve(off)
    assert 0 < on["label_tokens"] == off["label_tokens"] < on["tokens"]
    assert (on["eval_kl_before"], on["eval_kl_after"]) == (off["eval_kl_before"], off["eval_kl_after"])
    assert on["eval_kl_after"] < on["eval_kl_before"]
    # every rollout is scored once (by the first evaluation); only the drift probes run the teacher after that
    tc = on["teacher_cache"]
    assert {k: tc[k] for k in ("dir", "top_k", "hits", "misses", "written", "hit_rate")} == {
        "dir": str(tmp_path / "cache"), "top_k": 8, "hits": 14, "misses": 4, "written": 4,
        "hit_rate": pytest.approx(14 / 18, abs=1e-6)}
    assert tc["teacher"].startswith("unsloth/Inkling-2-Mini@") and tc["teacher"].endswith("|base")
    assert tc["bytes_read"] > 0 and tc["dir_files"] == 4 and tc["other_teachers"] == 0
    assert models[-1].calls.count("teacher") == 2 + 4
    assert len(list((tmp_path / "cache").glob("*.safetensors"))) == 4

    rerun = opsd.train_opsd(f, tmp_path / "rerun", teacher_cache_dir=tmp_path / "cache", **kw)
    assert rerun["adapter_sha256"] == off["adapter_sha256"]
    assert (rerun["teacher_cache"]["misses"], rerun["teacher_cache"]["hits"]) == (0, 18)
    assert models[-1].calls.count("teacher") == 2

    monkeypatch.setattr(rt, "load_model", lambda *a, **k: pytest.fail("the model must not be loaded"))
    with pytest.raises(ValueError, match="top_k"):
        opsd.train_opsd(f, tmp_path / "x", teacher_cache_dir=tmp_path / "cache", **(kw | {"top_k": None}))
