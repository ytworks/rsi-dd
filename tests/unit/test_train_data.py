import re

import pytest

from rsi.serve.client import effort_level
from rsi.train import data as D

SPECIAL = re.compile(r"(<\|[a-z_0-9]+\|>)")


def fake_encode(text):
    """Special tokens -> one id >= 1000 each, every other character -> its code point."""
    ids = []
    for piece in SPECIAL.split(text):
        if SPECIAL.fullmatch(piece):
            ids.append(1000 + sum(piece.encode()) % 997)
        else:
            ids.extend(ord(c) for c in piece)
    return ids


U = {"role": "user", "content": "Hi there"}


def test_prompt_matches_what_the_server_tokenises():
    # token strings returned by vLLM /tokenize for this request (2026-12-05)
    assert D.render_prompt([U]) == (
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        "<|message_user|><|content_text|>Hi there<|end_message|>")
    assert D.render_prompt([{"role": "system", "content": "Be brief."}, U], "low") == (
        "<|message_system|><|content_text|>Be brief.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>Hi there<|end_message|>")
    assert "Thinking effort level: 0<|end_message|>" in D.render_prompt([U], "none")


def test_effort_rendering_and_validation():
    assert [D.effort_value(n) for n in ("minimal", "medium", "high", "xhigh", "max")] == \
        [0.1, 0.7, 0.9, 0.99, 0.99]
    assert D.render_effort(0.5).endswith("level: 0.5<|end_message|>")
    assert D.render_effort(0).endswith("level: 0<|end_message|>")
    for bad in ("extreme", 1.0, -0.1):
        with pytest.raises(D.RenderError):
            D.effort_value(bad)
    # system-only conversation: the effort line goes last
    assert D.render_prompt([{"role": "system", "content": "s"}]).endswith("level: 0.9<|end_message|>")


def test_served_effort_name_agrees_with_the_serving_client():
    for i in range(100):
        assert D.served_effort_name(i / 100) == effort_level(i / 100)


def test_target_rendering_with_and_without_reasoning():
    # the exact token sequence the server generated for a reasoning answer
    assert D.render_target("22", "17+5 = 22.") == (
        "<|message_model|><|content_thinking|>17+5 = 22.<|end_message|>"
        "<|message_model|><|content_text|>22<|end_message|><|content_model_end_sampling|>")
    assert D.render_target("22") == \
        "<|message_model|><|content_text|>22<|end_message|><|content_model_end_sampling|>"
    assert D.render_target("", "think") == \
        "<|message_model|><|content_thinking|>think<|end_message|><|content_model_end_sampling|>"
    assert D.render_target("par", "r", complete=False).endswith("<|content_text|>par")
    assert D.render_target("", "cut off", complete=False) == \
        "<|message_model|><|content_thinking|>cut off"


def test_unsupported_messages_are_rejected():
    with pytest.raises(D.RenderError):
        D.render_prompt([{"role": "narrator", "content": "x"}])
    with pytest.raises(D.RenderError):
        D.render_prompt([U, {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}])
    with pytest.raises(D.RenderError):
        D.render_prompt([{"role": "user", "content": [{"type": "image"}]}])


def test_history_with_assistant_turn_and_tool_result():
    text = D.render_prompt([U, {"role": "assistant", "content": "Hello", "reasoning_content": "greet"},
                            {"role": "tool", "name": "calc", "content": "4"}, U], "medium")
    assert ("<|message_model|><|content_thinking|>greet<|end_message|>"
            "<|message_model|><|content_text|>Hello<|end_message|><|content_model_end_sampling|>"
            "<|message_tool|>calc<|content_text|>4<|end_message|>") in text


def test_labels_cover_exactly_the_models_turn():
    ex = D.SFTExample(messages=[U], answer="22", reasoning="think", reasoning_effort="low", weight=2.0)
    enc = D.encode_example(ex, fake_encode)
    assert list(enc.input_ids) == fake_encode(ex.prompt_text() + ex.target_text())
    assert enc.n_prompt == len(fake_encode(ex.prompt_text()))
    assert all(l == D.IGNORE_INDEX for l in enc.labels[:enc.n_prompt])
    assert enc.labels[enc.n_prompt:] == enc.input_ids[enc.n_prompt:]
    # first supervised token is <|message_model|>, last is the end-of-sampling token
    assert enc.labels[enc.n_prompt] == fake_encode(D.MESSAGE_MODEL)[0]
    assert enc.labels[-1] == fake_encode(D.END_SAMPLING)[0]
    assert enc.n_target == len(fake_encode(ex.target_text())) and enc.weight == 2.0


def test_label_mask_bounds():
    assert D.label_mask(2, 5) == [False, False, True, True, True]
    assert D.make_labels([7, 8, 9], 3) == [D.IGNORE_INDEX] * 3
    with pytest.raises(ValueError):
        D.label_mask(6, 5)


def test_example_validation_and_jsonl_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        D.SFTExample(messages=[U, {"role": "assistant", "content": "x"}], answer="y")
    with pytest.raises(ValueError):
        D.SFTExample(messages=[U], answer="")
    with pytest.raises(ValueError):
        D.SFTExample(messages=[U], answer="x", weight=-1)
    with pytest.raises(D.RenderError):
        D.SFTExample(messages=[U], answer="x", reasoning_effort="extreme")
    exs = [D.SFTExample(messages=[U], answer="a", id="1"),
           D.SFTExample(messages=[U], answer="b", reasoning="r", reasoning_effort=0.2, weight=0.5, id="2")]
    D.write_jsonl(tmp_path / "x.jsonl", exs)
    assert D.load_examples(tmp_path / "x.jsonl") == exs
    (tmp_path / "bad.jsonl").write_text('{"messages": [], "answer": "a"}\n')
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        D.load_examples(tmp_path / "bad.jsonl")
    (tmp_path / "extra.jsonl").write_text('{"messages": [{"role":"user","content":"q"}], "answer": "a", "x": 1}\n')
    with pytest.raises(ValueError, match="unknown fields"):
        D.load_examples(tmp_path / "extra.jsonl")


def test_rollout_alignment_between_student_and_teacher(tmp_path):
    r = D.Rollout(messages=[U], teacher_messages=[{"role": "user", "content": "Solution: 22\n\nHi there"}],
                  answer="21", reasoning="guess", reasoning_effort="low", id="r")
    e = D.encode_rollout(r, fake_encode)
    out = fake_encode(r.output_text())
    assert list(e.output_ids) == out
    assert e.n_teacher_prompt > e.n_student_prompt
    assert len(e.student_pos) == len(e.teacher_pos) == e.n_output == len(out)
    # the input at position p+1 is the token predicted at p, on both sides
    for t, (sp, tp) in enumerate(zip(e.student_pos, e.teacher_pos)):
        if t + 1 < e.n_output:
            assert e.student_ids[sp + 1] == e.teacher_ids[tp + 1] == out[t]
    assert e.student_pos[-1] == len(e.student_ids) - 1 and e.teacher_pos[-1] == len(e.teacher_ids) - 1
    assert len(e) == len(e.teacher_ids)
    # sampled token ids win over re-rendered text; truncation keeps alignment
    r2 = D.Rollout(messages=[U], teacher_messages=[U], output_token_ids=[5, 6, 7, 8])
    e2 = D.encode_rollout(r2, fake_encode, max_output_tokens=3)
    assert e2.output_ids == (5, 6, 7) and e2.student_ids[-2:] == (5, 6)
    D.write_jsonl(tmp_path / "r.jsonl", [r, r2])
    assert D.load_rollouts(tmp_path / "r.jsonl") == [r, r2]
    with pytest.raises(ValueError):
        D.Rollout(messages=[U], teacher_messages=[U])


def test_bucket_batches_partition_determinism_and_bucketing():
    lengths = [(i * 37) % 101 + 1 for i in range(203)]
    a = D.bucket_batches(lengths, 8, seed=3)
    assert a == D.bucket_batches(lengths, 8, seed=3)
    assert a != D.bucket_batches(lengths, 8, seed=4)
    assert sorted(i for b in a for i in b) == list(range(203))
    assert all(1 <= len(b) <= 8 for b in a)
    pad = sum(len(b) * max(lengths[i] for i in b) - sum(lengths[i] for i in b) for b in a)
    naive = [list(range(s, min(s + 8, 203))) for s in range(0, 203, 8)]
    pad_naive = sum(len(b) * max(lengths[i] for i in b) - sum(lengths[i] for i in b) for b in naive)
    assert pad < pad_naive / 3


def test_bucket_batches_token_cap_and_epochs():
    lengths = [10, 10, 10, 90, 95, 100]
    b = D.bucket_batches(lengths, 4, seed=0, max_batch_tokens=200)
    assert sorted(i for x in b for i in x) == list(range(6))
    assert all(len(x) * max(lengths[i] for i in x) <= 200 for x in b)
    # a single over-long example still forms its own batch
    assert D.bucket_batches([500], 4, seed=0, max_batch_tokens=200) == [[0]]
    e = D.epoch_batches(lengths, 2, seed=1, n_batches=7)
    assert len(e) == 7 and sorted(i for x in e[:3] for i in x) == list(range(6))
    assert e == D.epoch_batches(lengths, 2, seed=1, n_batches=7)
    with pytest.raises(ValueError):
        D.epoch_batches([], 2, seed=1, n_batches=1)


def test_pad_and_drop():
    assert D.pad_batch([[1, 2, 3], [4]], 0) == [[1, 2, 3], [4, 0, 0]]
    assert D.drop_too_long(["ab", "abcd", "a"], 2) == (["ab", "a"], 1)
    assert D.drop_too_long(["ab"], None) == (["ab"], 0)


def test_template_check_with_the_real_tokenizer():
    """Runs only where transformers + the model's tokenizer files exist (training image)."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini",
                                                         local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer not available: {e}")
    sys_m = {"role": "system", "content": "Be brief."}
    exs = [D.SFTExample(messages=[U], answer="22", id="plain"),
           D.SFTExample(messages=[sys_m, U], answer="22", reasoning="17+5", reasoning_effort="low", id="r"),
           D.SFTExample(messages=[U, {"role": "assistant", "content": "a", "reasoning_content": "b"}, U],
                        answer="", reasoning="only thinking", reasoning_effort="none", id="hist"),
           D.SFTExample(messages=[U], answer="x", reasoning_effort=0.5, id="num"),
           D.Rollout(messages=[U], teacher_messages=[sys_m, U], answer="x", reasoning="y",
                     reasoning_effort="max", id="ro")]
    res = D.check_against_template(tok, exs)
    assert res.n_checked == 5 and res.ok, res.mismatches
    enc = D.encode_example(exs[1], D.make_encoder(tok))
    assert tok.convert_ids_to_tokens(enc.labels[enc.n_prompt]) == "<|message_model|>"
    assert enc.labels[-1] == D.EOS_TOKEN_ID == tok.eos_token_id and tok.pad_token_id == D.PAD_TOKEN_ID
