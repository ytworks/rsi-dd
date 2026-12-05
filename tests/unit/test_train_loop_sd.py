import importlib.util
import json
import random
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi.train import loop_sd as ls
from rsi.train.data import EOS_TOKEN_ID, EncodedRollout, Rollout, render_prompt
from rsi.train.opsd import kl_topk_tail_reference

MSGS = [{"role": "user", "content": "What is 2 + 2?"}]


def test_parse_prompt_and_rollout_records():
    p = ls.parse_record({"id": "a", "messages": MSGS, "reasoning_effort": "low"})
    assert isinstance(p, ls.LoopPrompt)
    assert p.prompt_text() == render_prompt(MSGS, "low")
    r = ls.parse_record({"id": "b", "messages": MSGS, "output_token_ids": [5, 6, 7], "complete": False})
    assert isinstance(r, Rollout)
    assert r.teacher_messages == r.messages  # the loop teacher sees the same prompt
    r = ls.parse_record({"id": "c", "messages": MSGS, "teacher_messages": MSGS, "answer": "4"})
    assert isinstance(r, Rollout) and r.answer == "4"


def test_parse_rejects_privileged_and_malformed_records():
    priv = {"id": "p", "messages": MSGS, "answer": "4",
            "teacher_messages": [{"role": "user", "content": "The answer is 4.\n\nWhat is 2 + 2?"}]}
    with pytest.raises(ValueError, match="privileged"):
        ls.parse_record(priv)
    assert isinstance(ls.parse_record(priv, allow_privileged=True), Rollout)
    with pytest.raises(ValueError, match="privileged"):
        ls.parse_record({"id": "e", "messages": MSGS, "answer": "4", "reasoning_effort": "low",
                         "teacher_reasoning_effort": "high"})
    with pytest.raises(ValueError, match="unknown fields"):
        ls.parse_record({"id": "x", "messages": MSGS, "label": 1})
    with pytest.raises(ValueError):
        ls.parse_record({"id": "x", "messages": MSGS + [{"role": "assistant", "content": "4"}]})
    with pytest.raises(ValueError):
        ls.parse_record({"id": "x", "messages": []})
    with pytest.raises(ValueError):
        ls.parse_record({"id": "x", "messages": MSGS, "reasoning_effort": "extreme"})
    with pytest.raises(ValueError):
        ls.parse_record({"id": "x", "messages": MSGS,
                         "teacher_messages": [{"role": "user", "content": "other"}]})
    with pytest.raises(TypeError):
        ls.parse_record([1, 2])


def test_load_loop_data_reports_the_line(tmp_path):
    f = tmp_path / "d.jsonl"
    f.write_text(json.dumps({"id": "a", "messages": MSGS}) + "\n\n"
                 + json.dumps({"id": "b", "messages": MSGS, "answer": "4"}) + "\n")
    data = ls.load_loop_data(f)
    assert [type(d).__name__ for d in data] == ["LoopPrompt", "Rollout"]
    f.write_text(json.dumps({"id": "a", "messages": MSGS}) + "\n" + json.dumps({"id": "b"}) + "\n")
    with pytest.raises(ValueError, match=r"d\.jsonl:2"):
        ls.load_loop_data(f)


def test_split_holdout_is_deterministic_and_order_independent():
    ids = [f"task-{i}" for i in range(30)]
    tr, he = ls.split_holdout(ids, 7, seed=3)
    assert len(he) == 7 and sorted(tr + he) == list(range(30)) and not set(tr) & set(he)
    assert ls.split_holdout(ids, 7, seed=3) == (tr, he)
    assert ls.split_holdout(ids, 7, seed=4)[1] != he
    held_ids = {ids[i] for i in he}
    shuffled = ids[:]
    random.Random(0).shuffle(shuffled)
    assert {shuffled[i] for i in ls.split_holdout(shuffled, 7, seed=3)[1]} == held_ids
    # adding records can push at most that many ids out of the held-out set
    more = ids + ["new-1", "new-2"]
    assert len({more[i] for i in ls.split_holdout(more, 7, seed=3)[1]} & held_ids) >= 5
    assert ls.split_holdout(ids, 0) == (list(range(30)), [])
    assert ls.split_holdout(["", ""], 0) == ([0, 1], [])  # ids only matter when splitting


def test_split_holdout_rejects_ambiguous_input():
    with pytest.raises(ValueError):
        ls.split_holdout(["a", "b"], 2)
    with pytest.raises(ValueError):
        ls.split_holdout(["a", "b"], -1)
    with pytest.raises(ValueError, match="unique"):
        ls.split_holdout(["a", "a", "b"], 1)
    with pytest.raises(ValueError, match="unique"):
        ls.split_holdout(["a", "", "b"], 1)


def test_cut_at_eos():
    assert ls.cut_at_eos([1, 2, EOS_TOKEN_ID, 199999, 199999]) == ([1, 2, EOS_TOKEN_ID], True)
    assert ls.cut_at_eos([1, 2, 3]) == ([1, 2, 3], False)
    assert ls.cut_at_eos([EOS_TOKEN_ID, EOS_TOKEN_ID]) == ([EOS_TOKEN_ID], True)
    assert ls.cut_at_eos([]) == ([], False)


def test_check_setup():
    ls.check_setup(1, 3, "base", 1, 200)
    ls.check_setup(3, 5, "live", 2, 0, None)
    ls.check_setup(1, 1, "snapshot", 3, 10)  # same count is meaningful only against a frozen copy
    for args in ((1, 1, "base", 1, 10), (3, 3, "live", 1, 10), (1, 3, "ema", 1, 10),
                 (0, 3, "base", 1, 10), (1, 6, "base", 1, 10), (1, 3, "base", 0, 10),
                 (1, 3, "base", 1, -1), (1, 3, "base", 1, 10, 0)):
        with pytest.raises(ValueError):
            ls.check_setup(*args)


def _cfg(is_varloop, num_passes=3):
    return {"text_config": {"loop_config": {"core_start": 6, "core_end": 18, "num_passes": num_passes,
                                            "gate_rank": 64, "is_varloop": is_varloop}}}


def test_check_checkpoint_refuses_untrained_pass_counts():
    assert ls.is_varloop_config(_cfg(True)) and not ls.is_varloop_config(_cfg(False))
    assert not ls.is_varloop_config({})
    ls.check_checkpoint(_cfg(True), 1, 3)
    ls.check_checkpoint(_cfg(False), 3, 3)
    with pytest.raises(ValueError, match="fixed-loop"):
        ls.check_checkpoint(_cfg(False), 1, 3)  # Inkling 2 Mini: only 3 passes were trained
    with pytest.raises(ValueError, match="not a looped model"):
        ls.check_checkpoint({"text_config": {}}, 1, 3)


def test_generation_batches_never_mix_lengths():
    lengths = [30, 31, 30, 30, 31, 29, 30]
    batches = ls.generation_batches(lengths, samples_per_prompt=1, batch_rows=2)
    assert batches == [[0, 2], [3, 6], [1, 4], [5]]
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    assert all(len({lengths[i] for i in b}) == 1 for b in batches)
    # rows = prompts x samples: 4 samples each leave room for 2 prompts in 8 rows
    assert ls.generation_batches([5] * 5, samples_per_prompt=4, batch_rows=8) == [[0, 1], [2, 3], [4]]
    # more samples than rows: still one prompt per batch
    assert ls.generation_batches([5, 5], samples_per_prompt=9, batch_rows=4) == [[0], [1]]
    assert ls.generation_batches([], 1, 4) == []
    with pytest.raises(ValueError):
        ls.generation_batches([5], 0, 4)


def test_synthetic_prompts_script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "train_loop_sd.py"
    spec = importlib.util.spec_from_file_location("train_loop_sd_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = mod.synthetic_prompts(12, seed=1)
    assert rows == mod.synthetic_prompts(12, seed=1) and rows != mod.synthetic_prompts(12, seed=2)
    assert len({r["id"] for r in rows}) == 12
    assert all(isinstance(ls.parse_record(r), ls.LoopPrompt) for r in rows)


# ---------------------------------------------------------------- torch (training image only)

def _fake_model(torch, vocab=12):
    """A next-token model whose logits depend on the pass count and on an 'adapter':
    logits = passes * E[ids] + (delta[ids] if the adapter is enabled)."""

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
            passes = self.text.config.loop_num_passes
            self.calls.append((passes, self.enabled, torch.is_grad_enabled()))
            ids = input_ids.clamp(max=vocab - 1)  # padding (a real token id) is never read
            logits = passes * self.table[ids]
            if self.enabled:
                logits = logits + self.lora_delta["default"][ids]
            return SimpleNamespace(logits=logits)

    return Fake()


def _rollout(prompt, out, rid, weight=1.0):
    ids = tuple(prompt + out[:-1])
    return EncodedRollout(ids, ids, len(prompt), len(prompt), tuple(out), weight, rid)


def test_loss_uses_the_right_passes_and_matches_the_reference():
    torch = pytest.importorskip("torch")
    model = _fake_model(torch)
    batch = [_rollout([1, 2, 3], [4, 5, 6, 7], "a"), _rollout([8, 9], [3, 2], "b", weight=2.0)]
    loss, n_in, _ = ls.loop_sd_batch_loss(model, batch, student_passes=1, teacher_passes=3,
                                          teacher="base", top_k=4)
    # teacher: 3 passes, adapter off, no grad; student: 1 pass, adapter on, grad
    assert model.calls == [(3, False, False), (1, True, True)]
    assert model.text.config.loop_num_passes == 3 and model.enabled
    assert n_in == 6 + 3
    table, delta = model.table.tolist(), model.lora_delta["default"].tolist()
    num = den = 0.0
    for r in batch:
        for pos in r.student_pos:
            tok = r.student_ids[pos]
            s = [a + d for a, d in zip(table[tok], delta[tok])]
            t = [3 * a for a in table[tok]]
            num += r.weight * kl_topk_tail_reference(s, t, 4)
            den += r.weight
    assert float(loss) == pytest.approx(num / den, rel=1e-4)
    loss.backward()
    assert model.lora_delta["default"].grad.abs().sum() > 0

    model.calls.clear()
    live, _, _ = ls.loop_sd_batch_loss(model, batch, teacher="live", top_k=4)
    assert model.calls == [(3, True, False), (1, True, True)]
    assert float(live) != pytest.approx(float(loss))


def test_teacher_cache_gives_the_same_loss_and_skips_the_teacher_forward():
    torch = pytest.importorskip("torch")
    model = _fake_model(torch)
    batch = [_rollout([1, 2, 3], [4, 5, 6, 7], "a"), _rollout([8, 9], [3, 2, 1], "b")]
    plain, _, _ = ls.loop_sd_batch_loss(model, batch, top_k=4)
    cache: dict = {}
    first, _, _ = ls.loop_sd_batch_loss(model, batch, top_k=4, cache=cache)
    assert len(cache) == 2 and float(first) == pytest.approx(float(plain), rel=1e-6)
    model.calls.clear()
    again, _, _ = ls.loop_sd_batch_loss(model, list(reversed(batch)), top_k=4, cache=cache)
    assert model.calls == [(1, True, True)]  # only the student forward ran
    assert float(again) == pytest.approx(float(plain), rel=1e-6)
    # a live teacher moves with the student and must never be cached
    cache.clear()
    ls.loop_sd_batch_loss(model, batch, teacher="live", top_k=4, cache=cache)
    assert cache == {}


def test_evaluate_reports_zero_kl_for_identical_models():
    torch = pytest.importorskip("torch")
    model = _fake_model(torch)
    rs = [_rollout([1, 2, 3], [4, 5, 6, 7], "a")]
    same = ls.evaluate_loop_kl(model, rs, student_passes=3, teacher_passes=3, student="base", top_k=4)
    assert same["kl"] == pytest.approx(0.0, abs=1e-6) and same["top1_agreement"] == 1.0
    assert same["tokens"] == 4
    rs.append(_rollout([8, 9], [3, 2], "b"))
    diff = ls.evaluate_loop_kl(model, rs, student_passes=1, teacher_passes=3, top_k=None)
    assert diff["kl"] > 0 and len(diff["per_rollout"]) == 2
    # the total is the token-weighted mean of the per-rollout means
    assert diff["kl"] == pytest.approx((4 * diff["per_rollout"][0] + 2 * diff["per_rollout"][1]) / 6)
    assert model.text.config.loop_num_passes == 3 and model.enabled
