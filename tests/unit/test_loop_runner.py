"""rsi.serve.loop_runner on a tiny looped module (CPU). The torch tests are skipped in the dev image."""
import functools
import math
from types import SimpleNamespace

import pytest

from rsi.serve import loop_runner as lr
from rsi.train import loop_utils as lu

VOCAB, STOP, PAD = 13, 12, 0


# ---------------------------------------------------------------- torch-free

def test_decode_config_validation():
    assert lr.DecodeConfig().pass_counts == (3,)
    assert lr.DecodeConfig(mode="loopcd", passes=5, first_passes=2).pass_counts == (2, 5)
    for bad in (dict(mode="beam"), dict(cache="shared"), dict(passes=0), dict(passes=6),
                dict(mode="loopcd", passes=1), dict(mode="loopcd", first_passes=3, passes=3),
                dict(mode="loopcd", omega=-0.1), dict(mode="loopcd", omega=float("nan")),
                dict(mode="loopcd", plausibility=1.0), dict(temperature=-1.0), dict(top_k=-1), dict(top_p=0.0),
                dict(max_new_tokens=0), dict(cache_check_steps=(0,)), dict(cache_check_tol=-1.0)):
        with pytest.raises(ValueError):
            lr.DecodeConfig(**bad)
    with pytest.raises(TypeError):
        lr.DecodeConfig(passes=True)
    lr.DecodeConfig(passes=7, max_passes=None)  # an explicit opt-out of the trained range


def test_requests_and_length_batches():
    assert lr.GenRequest([3, 4], seed=1).prompt_ids == (3, 4)
    with pytest.raises(ValueError):
        lr.GenRequest([], seed=1)
    with pytest.raises(ValueError):
        lr.GenRequest([1], seed=1, max_new_tokens=0)
    assert lr.length_batches([4, 5, 4, 4, 5], 2) == [[0, 2], [3], [1, 4]]
    assert lr.length_batches([], 4) == []
    with pytest.raises(ValueError):
        lr.length_batches([1], 0)


# ---------------------------------------------------------------- the fake looped model

@functools.cache
def _classes():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class Inkling2LoopTextModel(nn.Module):  # found by class name, like the real one
        """Prelude, a core that runs `config.loop_num_passes` times (every pass restarts from the
        prelude state and reads a message from the pass before), coda. Mixing over the sequence
        is a causal running mean, which a cache can resume. A cache remembers the pass count
        that created it and refuses any other."""

        def __init__(self, dim=8, passes=3, seed=0, broken_cache=False):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.config = SimpleNamespace(loop_num_passes=passes, loop_layer_index_start=1,
                                          loop_layer_index_end=2, loop_gate_rank=1, num_hidden_layers=3)
            self.embed = nn.Parameter(torch.randn(VOCAB, dim, generator=g))
            for name in ("pre", "core", "msg", "post"):
                setattr(self, name, nn.Parameter(torch.randn(dim, dim, generator=g)))
            self.broken_cache = broken_cache
            self.calls = []  # (passes, input tokens, tokens already in the cache or None)

        def mix(self, x, cache, key):
            n_new = x.shape[1]
            if cache is None or key not in cache:
                total, n_old = torch.zeros_like(x[:, 0]), 0
            else:
                total, n_old = cache[key]
            sums = total.unsqueeze(1) + x.cumsum(dim=1)
            counts = torch.arange(1, n_new + 1, dtype=x.dtype) + (0 if self.broken_cache else n_old)
            if cache is not None:
                cache[key] = (sums[:, -1], n_old + n_new)
            return sums / counts[None, :, None]

        def forward(self, input_ids, cache=None):
            passes = self.config.loop_num_passes
            seen = None
            if cache is not None:
                seen = cache.get("tokens", 0)
                assert cache.setdefault("passes", passes) == passes, "cache used at another pass count"
                cache["tokens"] = seen + input_ids.shape[1]
            self.calls.append((passes, input_ids.shape[1], seen))
            h0 = torch.tanh(self.mix(self.embed[input_ids], cache, "pre") @ self.pre)
            h = torch.tanh(self.mix(h0, cache, "core1") @ self.core)
            for r in range(2, passes + 1):
                h = torch.tanh(self.mix(h0, cache, f"core{r}") @ self.core + self.mix(h, cache, f"msg{r}") @ self.msg)
            return self.mix(h, cache, "post") @ self.post

    class Softcap(nn.Module):
        def forward(self, z):
            return 30.0 * torch.tanh(z / 30.0)

    class FakeLoopLM(nn.Module):
        """The call signature of `Inkling2LoopForConditionalGeneration.forward` that the runner uses."""

        def __init__(self, **kw):
            super().__init__()
            self.model = Inkling2LoopTextModel(**kw)
            g = torch.Generator().manual_seed(kw.get("seed", 0) + 1)
            self.lm_head = nn.Linear(8, VOCAB, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(0.5 * torch.randn(VOCAB, 8, generator=g))
            self.logit_softcap = Softcap()

        @property
        def device(self):
            return self.lm_head.weight.device

        def forward(self, input_ids=None, attention_mask=None, cache=None, use_cache=None, logits_to_keep=0):
            if use_cache and cache is None:
                cache = {}
            if not use_cache:
                assert cache is None
            past = cache.get("tokens", 0) if cache is not None else 0
            assert attention_mask is None or attention_mask.shape == (input_ids.shape[0], past + input_ids.shape[1])
            h = self.model(input_ids, cache)
            if logits_to_keep:
                h = h[:, -logits_to_keep:]
            return SimpleNamespace(logits=self.logit_softcap(self.lm_head(h).float()), cache=cache)

    return torch, FakeLoopLM


def make_model(**kw):
    torch, cls = _classes()
    return torch, cls(**kw)


PROMPTS = [(1, 2, 3, 4), (5, 6, 7, 8), (2, 2, 9, 1), (3, 1, 4, 1, 5), (9, 8, 7)]


def run(model, cfg, prompts=PROMPTS, seeds=None, **kw):
    reqs = [lr.GenRequest(p, seed=(seeds[i] if seeds else 100 + i)) for i, p in enumerate(prompts)]
    return lr.LoopRunner(model, batch_rows=kw.pop("batch_rows", 4), **kw).generate(reqs, cfg)


def cfg(**kw):
    base = dict(max_new_tokens=12, stop_token_ids=(STOP,), pad_token_id=PAD, cache_check_tol=1e-4,
                cache_check_steps=(1, 2, 5))
    return lr.DecodeConfig(**{**base, **kw})


# ---------------------------------------------------------------- step math

def test_loopcd_step_matches_a_hand_computed_case():
    torch = pytest.importorskip("torch")
    z_last = torch.tensor([[2.0, 0.5, -1.0], [0.0, 1.0, 3.0]])
    z_first = torch.tensor([[1.0, 1.5, -1.0], [0.5, 1.0, 1.0]])
    z, w = lr.loopcd_step(z_last, z_first, 0.5)
    # z' = z_R + 0.5 (z_R - z_1): [2 + .5, .5 - .5, -1 + 0] and [0 - .25, 1 + 0, 3 + 1]
    assert z.tolist() == [[2.5, 0.0, -1.0], [-0.25, 1.0, 4.0]]
    assert w.tolist() == [0.5, 0.5]
    assert z[0].tolist() == lu.loopcd_reference(z_last[0].tolist(), z_first[0].tolist(), 0.5)
    # omega = 0 is the last-pass logits, bit for bit
    z0, w0 = lr.loopcd_step(z_last, z_first, 0.0)
    assert torch.equal(z0, z_last) and w0.tolist() == [0.0, 0.0]


def test_adaptive_omega_matches_a_hand_computed_case():
    torch = pytest.importorskip("torch")
    # last-pass distributions: (0.6, 0.3, 0.1) -> gap 0.3; uniform -> gap 0; (0.98, 0.01, 0.01) -> gap 0.97
    p = torch.tensor([[0.6, 0.3, 0.1], [1 / 3, 1 / 3, 1 / 3], [0.98, 0.01, 0.01]])
    z_last = p.log()
    w = lr.adaptive_omega(z_last, 2.0)
    assert w.tolist() == pytest.approx([2.0 * 0.7, 2.0, 2.0 * 0.03], abs=1e-5)
    z_first = torch.zeros(3, 3)
    z, used = lr.loopcd_step(z_last, z_first, 2.0, adaptive=True)
    assert used.tolist() == pytest.approx(w.tolist())
    for row in range(3):  # z' = z_R + omega_row (z_R - z_1), with z_1 = 0: (1 + omega_row) z_R
        want = [(1 + w[row].item()) * v for v in z_last[row].tolist()]
        assert z[row].tolist() == pytest.approx(want, abs=1e-5)


def test_plausibility_masks_tokens_the_last_pass_finds_implausible():
    torch = pytest.importorskip("torch")
    z_last = torch.tensor([[0.6, 0.3, 0.1]]).log()
    z_first = torch.tensor([[0.0, 0.0, -50.0]])  # the contrast alone would promote token 2
    free, _ = lr.loopcd_step(z_last, z_first, 1.0)
    assert int(free.argmax()) == 2
    z, _ = lr.loopcd_step(z_last, z_first, 1.0, plausibility=0.4)  # keeps p >= 0.4 * 0.6 = 0.24
    assert z[0, 2] == float("-inf") and math.isfinite(z[0, 0]) and math.isfinite(z[0, 1])
    assert int(z.argmax()) == 0


def test_sampling_filters():
    torch = pytest.importorskip("torch")
    z = torch.tensor([[0.5, 0.25, 0.15, 0.10]]).log()
    assert lr.sampling_probs(z).tolist()[0] == pytest.approx([0.5, 0.25, 0.15, 0.10])
    assert lr.sampling_probs(z, top_k=2).tolist()[0] == pytest.approx([2 / 3, 1 / 3, 0, 0])
    # nucleus 0.7: 0.5 is not enough, 0.5 + 0.25 reaches it
    assert lr.sampling_probs(z, top_p=0.7).tolist()[0] == pytest.approx([2 / 3, 1 / 3, 0, 0])
    assert lr.sampling_probs(z, top_p=0.5).tolist()[0] == pytest.approx([1, 0, 0, 0])
    sharp = lr.sampling_probs(z, temperature=0.5).tolist()[0]
    assert sharp == pytest.approx([v / 0.345 for v in (0.25, 0.0625, 0.0225, 0.01)])
    with pytest.raises(ValueError):
        lr.sampling_probs(z, temperature=0.0)
    gens = [torch.Generator().manual_seed(s) for s in (0, 1)]
    two = torch.cat([z, z])
    assert lr.pick_tokens(two, gens, [0, 1], temperature=0.0) == {0: 0, 1: 0}
    assert lr.pick_tokens(two, gens, [1], top_k=1) == {1: 0}
    assert lr.pick_tokens(two, gens, []) == {}


# ---------------------------------------------------------------- decoding

def test_plain_decoding_follows_the_requested_pass_count():
    torch, model = make_model()
    ids = torch.tensor([PROMPTS[0]])
    per_pass = lu.logits_at_passes(model, ids, passes=(1, 3))
    assert not torch.allclose(per_pass[1], per_pass[3])  # the passes disagree, so the tests mean something
    for p in (1, 3):
        got = run(model, cfg(passes=p, temperature=0.0, max_new_tokens=1), prompts=PROMPTS[:1])[0]
        assert got.token_ids == (int(per_pass[p][0, -1].argmax()),)
        assert got.n_prompt_tokens == 4 and got.omega_mean is None
    assert lu.get_passes(model) == 3  # restored


def test_loopcd_first_token_is_the_contrast_of_the_two_pass_counts():
    torch, model = make_model()
    ids = torch.tensor([PROMPTS[0]])
    z = lu.logits_at_passes(model, ids, passes=(1, 3))
    z1, z3 = z[1][0, -1].detach(), z[3][0, -1].detach()
    omega = next(w for w in (0.5, 1.0, 2.0, 4.0, 8.0)
                 if int((z3 + w * (z3 - z1)).argmax()) != int(z3.argmax()))  # an omega that changes the choice
    got = run(model, cfg(mode="loopcd", passes=3, first_passes=1, omega=omega, temperature=0.0,
                         max_new_tokens=1), prompts=PROMPTS[:1])[0]
    assert got.token_ids == (int((z3 + omega * (z3 - z1)).argmax()),)
    assert got.token_ids != (int(z3.argmax()),)
    assert got.omega_mean == pytest.approx(omega)
    # adaptive: omega_max [1 - (p1 - p2)] of the 3-pass distribution
    top = torch.softmax(z3, -1).topk(2).values
    want = 2.0 * (1 - float(top[0] - top[1]))
    got = run(model, cfg(mode="loopcd", omega=2.0, adaptive=True, temperature=0.0, max_new_tokens=1),
              prompts=PROMPTS[:1])[0]
    assert got.omega_mean == pytest.approx(want, abs=1e-5)
    assert got.token_ids == (int((z3 + want * (z3 - z1)).argmax()),)


@pytest.mark.parametrize("cache", ["none", "per_pass"])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_omega_zero_reproduces_plain_last_pass_decoding_exactly(cache, temperature):
    _, model = make_model()
    plain = run(model, cfg(passes=3, temperature=temperature, cache=cache))
    cd = run(model, cfg(mode="loopcd", passes=3, first_passes=1, omega=0.0, temperature=temperature, cache=cache))
    assert [g.token_ids for g in cd] == [g.token_ids for g in plain]
    assert [g.finish_reason for g in cd] == [g.finish_reason for g in plain]
    assert all(g.omega_mean == 0.0 for g in cd)
    # ... and omega > 0 does change what is generated
    other = run(model, cfg(mode="loopcd", passes=3, first_passes=1, omega=4.0, temperature=temperature, cache=cache))
    assert [g.token_ids for g in other] != [g.token_ids for g in plain]


def test_a_seed_determines_the_sample():
    _, model = make_model()
    c = cfg(mode="loopcd", omega=1.0, max_new_tokens=16)
    a, b = run(model, c), run(model, c)
    assert [g.token_ids for g in a] == [g.token_ids for g in b]
    other = run(model, c, seeds=[7, 8, 9, 10, 11])
    assert [g.token_ids for g in other] != [g.token_ids for g in a]
    # the same prompt with two seeds gives two samples; with one seed, one
    twice = run(model, c, prompts=[PROMPTS[0]] * 3, seeds=[5, 6, 5])
    assert twice[0].token_ids == twice[2].token_ids != twice[1].token_ids


def test_a_row_does_not_depend_on_its_batch():
    _, model = make_model()
    for c in (cfg(mode="loopcd", omega=1.5), cfg(passes=1)):
        together = run(model, c, batch_rows=8)
        alone = run(model, c, batch_rows=1)
        assert [g.token_ids for g in together] == [g.token_ids for g in alone]
        assert {g.batch_rows for g in together} == {3, 1} and {g.batch_rows for g in alone} == {1}


def test_stop_tokens_and_token_limits():
    _, model = make_model()
    greedy = run(model, cfg(temperature=0.0, stop_token_ids=()), prompts=PROMPTS[:1])[0]
    assert len(greedy.token_ids) == 12 and greedy.finish_reason == "length"
    stop_at = greedy.token_ids[3]
    cut = run(model, cfg(temperature=0.0, stop_token_ids=(stop_at, 99)), prompts=PROMPTS[:1])[0]
    n = greedy.token_ids.index(stop_at) + 1
    assert cut.token_ids == greedy.token_ids[:n] and cut.finish_reason == "stop"  # the stop token is kept
    # a per-request limit wins over the config's; the other rows of the batch go on
    reqs = [lr.GenRequest(PROMPTS[0], seed=1, max_new_tokens=2), lr.GenRequest(PROMPTS[1], seed=2)]
    short, full = lr.LoopRunner(model).generate(reqs, cfg(temperature=0.0, stop_token_ids=()))
    assert short.token_ids == greedy.token_ids[:2] and short.finish_reason == "length"
    assert len(full.token_ids) == 12


@pytest.mark.parametrize("mode", ["passes", "loopcd"])
def test_per_pass_cache_decodes_what_the_recompute_decodes(mode):
    _, model = make_model()
    kw = dict(mode=mode, omega=1.0, max_new_tokens=10, stop_token_ids=())
    slow = run(model, cfg(cache="none", **kw))
    model.model.calls.clear()
    fast = run(model, cfg(cache="per_pass", **kw))
    assert [g.token_ids for g in fast] == [g.token_ids for g in slow]
    assert all(g.cache_check_max_diff is not None and g.cache_check_max_diff < 1e-4 for g in fast)
    assert all(g.cache_check_max_diff is None for g in slow)
    calls = model.model.calls
    cached = [c for c in calls if c[2] is not None]
    # every cached forward after the first of a batch takes one token, and a cache only ever saw
    # the pass count that created it (the fake model asserts that)
    assert {c[1] for c in cached if c[2] > 0} == {1}
    assert {c[0] for c in cached} == ({1, 3} if mode == "loopcd" else {3})
    assert [c for c in calls if c[2] is None]  # the self-checks ran without a cache


def test_a_wrong_cache_is_caught_by_the_self_check():
    _, model = make_model(broken_cache=True)
    with pytest.raises(lr.CacheMismatch, match="cache='none'"):
        run(model, cfg(cache="per_pass", mode="loopcd", omega=1.0))
    assert lu.get_passes(model) == 3
    # without the check the wrong logits would go unnoticed; without a cache there is nothing to break
    run(model, cfg(cache="per_pass", cache_check_steps=()))
    run(model, cfg(cache="none"))


def test_runner_checks_and_restores_state():
    torch, model = make_model(passes=5)
    model.train()
    runner = lr.LoopRunner(model, varloop=False, trained_passes=3)
    with pytest.raises(ValueError, match="fixed-loop"):
        runner.generate([lr.GenRequest((1, 2), seed=0)], cfg(passes=1))
    runner.generate([lr.GenRequest((1, 2), seed=0)], cfg(passes=3))
    assert model.training and lu.get_passes(model) == 5
    with pytest.raises(ValueError, match="no adapter"):
        runner.generate([lr.GenRequest((1, 2), seed=0)], cfg(use_adapter=True))
    assert runner.generate([], cfg()) == []
    with pytest.raises(ValueError, match="tokenizer"):
        runner.encode([{"role": "user", "content": "hi"}])
    with pytest.raises(TypeError):
        lr.LoopRunner(torch.nn.Linear(2, 2))


def test_adapter_is_switched_per_call():
    """A PEFT-like model: `disable_adapter()` must be entered exactly when the base weights are asked for."""
    from contextlib import contextmanager

    _, model = make_model()
    states = []

    @contextmanager
    def disable_adapter():
        states.append("off")
        yield

    model.disable_adapter = disable_adapter
    model.set_adapter = lambda name: None
    runner = lr.LoopRunner(model)
    runner.generate([lr.GenRequest((1, 2), seed=0)], cfg(use_adapter=False, max_new_tokens=2))
    assert states == ["off"]
    runner.generate([lr.GenRequest((1, 2), seed=0)], cfg(use_adapter=True, max_new_tokens=2))
    assert states == ["off"]


# ---------------------------------------------------------------- the runner behind the ladder's interface

class CharTokenizer:
    """One token per character (ids 1..11, never the test's stop tokens); decodes to the ids as text."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + ord(c) % 11 for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


def test_loopcd_client_on_the_runner_is_a_step_of_ladder_level_five():
    import asyncio

    from rsi.pipeline import trackb
    from rsi.store.schemas import InferenceConfig, Role, Task, Verdict
    from rsi.teacher.loopcd import LoopCDClient

    _, model = make_model()
    runner = lr.LoopRunner(model, CharTokenizer(), batch_rows=4)
    stops = (0, 2, 4, 6, 8, 10, 12)  # half the vocabulary: every sample ends after a few tokens
    decode = cfg(mode="loopcd", passes=3, first_passes=1, omega=1.0, stop_token_ids=stops, max_new_tokens=50)
    client = LoopCDClient(runner, decode, batch_wait_s=0.0)
    config = InferenceConfig(reasoning_effort=0.7, max_tokens=50, loop_num_passes=3)

    async def three():
        return await asyncio.gather(*[
            client.complete_full(task_id="t", prompt="the same prompt", config=config, seed=s, role=Role.teacher,
                                 level=5, ckpt="base") for s in (1, 2, 1)])

    a, b, c = asyncio.run(three())
    assert a.attempt == c.attempt and a.attempt.attempt_id != b.attempt.attempt_id  # the seed decides
    assert a.usage["batch_rows"] == 3 and a.attempt.gpu_s == pytest.approx(a.attempt.wall_s / 3)  # one batch
    assert a.finish_reason == "stop" and 0 < a.attempt.out_tokens < 50
    # the same tokens as the runner asked directly
    ids = runner.encode([{"role": "user", "content": "the same prompt"}], "medium")
    direct = runner.generate([lr.GenRequest(ids, seed=1, max_new_tokens=50)], decode)[0]
    assert a.attempt.text == runner.decode(direct.token_ids) and a.usage["omega_mean"] == pytest.approx(1.0)

    # as steps of level 5: LoopCD, then plain decoding at 5 passes from the same loaded model
    more = LoopCDClient(runner, cfg(passes=5, stop_token_ids=stops, max_new_tokens=50), batch_wait_s=0.0)
    task = Task(task_id="q", gen=0, domain="math", kind="deduction", prompt="What is q?", verifier_spec={},
                proposer_ckpt="base", seed=0)
    seen = []

    def verify(task, text):
        seen.append(text)
        return Verdict(attempt_id="", passed=len(seen) == 3, verifier_id="t", verifier_version="1",
                       evidence_hash=text, flags=())

    steps = [trackb.PassStep("loopcd", client, "base", 3, samples=2), trackb.PassStep("passes5", more, "base", 5)]
    res = asyncio.run(trackb.more_passes(steps, task, verify, seed=9, budget_tokens=1000, reasoning_effort=0.7,
                                         max_tokens=50))
    assert res.solved and [a.config.loop_num_passes for a in res.attempts] == [3, 3, 5]
    assert all(a.level == 5 and a.role == Role.teacher and a.text for a in res.attempts)
    assert res.winner is res.attempts[2] and res.total_tokens == sum(a.out_tokens for a in res.attempts)
    assert lu.get_passes(model) == 3
