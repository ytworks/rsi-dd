import glob
import json
import os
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
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Return the content of a text file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "calc"}}]


def call(cid, name, **args):
    """A tool call as the server returns it (OpenAI format: the arguments are a JSON string)."""
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


# a function-calling episode as rsi.curriculum.families.tool_use sends it, with the reasoning of the turns
EPISODE = [
    U,
    {"role": "assistant", "content": "", "reasoning_content": "look first",
     "tool_calls": [call("c1", "read_file", path="/a.csv"), call("c2", "calc", expression="2*3")]},
    {"role": "tool", "tool_call_id": "c1", "content": '{"result": "x,1"}'},
    {"role": "tool", "tool_call_id": "c2", "content": '{"result": 6}'},
    {"role": "assistant", "content": "One more.", "tool_calls": [call("c3", "calc", expression="6+1")]},
    {"role": "tool", "tool_call_id": "c3", "content": '{"result": 7}'},
]
# The pieces of that episode with the final answer. Token for token what vLLM's native Inkling renderer
# builds (vllm.renderers.inkling_encoding.render_inkling2_messages, 0.35.0rc1.dev208, checked 2026-12-05
# with the model's tokenizer) and what chat_template.jinja renders.
EPISODE_PIECES = [
    (False, '<|message_system|>tool_declare<|content_xml|>[{"description":"Return the content of a text file.",'
            '"name":"read_file","parameters":{"properties":{"path":{"type":"string"}},"required":["path"],'
            '"type":"object"},"type":"function"},{"description":"","name":"calc","parameters":{},'
            '"type":"function"}]<|end_message|>'
            "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"
            "<|message_user|><|content_text|>Hi there<|end_message|>"),
    (True, "<|message_model|><|content_thinking|>look first<|end_message|>"
           '<|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"/a.csv"}}'
           "<|end_message|>"
           '<|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":{"expression":"2*3"}}'
           "<|end_message|><|content_model_end_sampling|>"),
    (False, '<|message_tool|>read_file<|content_text|>{"result": "x,1"}<|end_message|>'
            '<|message_tool|>calc<|content_text|>{"result": 6}<|end_message|>'),
    (True, "<|message_model|><|content_text|>One more.<|end_message|>"
           '<|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":{"expression":"6+1"}}'
           "<|end_message|><|content_model_end_sampling|>"),
    (False, '<|message_tool|>calc<|content_text|>{"result": 7}<|end_message|>'),
    (True, "<|message_model|><|content_thinking|>6+1<|end_message|>"
           "<|message_model|><|content_text|>Answer: 7<|end_message|><|content_model_end_sampling|>"),
]


def episode_example(**kw):
    return D.SFTExample(**{"messages": EPISODE, "answer": "Answer: 7", "reasoning": "6+1",
                           "reasoning_effort": "medium", "tools": TOOLS, "train_turns": "all", "id": "ep", **kw})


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


def test_tool_episode_renders_as_the_server_does():
    ex = episode_example()
    assert ex.segments() == [(text, trained) for trained, text in EPISODE_PIECES]
    assert ex.prompt_text() == "".join(text for _, text in EPISODE_PIECES[:-1])
    assert ex.target_text() == EPISODE_PIECES[-1][1]
    assert D.render_prompt(EPISODE, "medium", TOOLS) == ex.prompt_text()
    # without tools nothing is declared; the effort line is still the first thing after leading system messages
    assert D.render_prompt([{"role": "system", "content": "s"}, U], "low", TOOLS).startswith(
        D.TOOL_DECLARE + "[{") and D.render_tools(None) == D.render_tools([]) == ""
    assert D.render_prompt(EPISODE, "medium").startswith("<|message_system|><|content_text|>Thinking effort")


def test_tool_calls_are_written_canonically():
    def rendered(arguments):
        tc = {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}
        return D.render_prompt([U, {"role": "assistant", "content": None, "tool_calls": [tc]}]).split(
            "<|content_invoke_tool_json|>")[1].split("<|end_message|>")[0]

    # top-level argument names sorted, nested objects as given, compact, no ASCII escapes
    args = {"zeta": {"b": 1, "a": [True, None, 2.5, -7]}, "Alpha": 'q"uote', "beta": "caf\u00e9 \u65e5\u672c"}
    want = '{"name":"f","args":{"Alpha":"q\\"uote","beta":"caf\u00e9 \u65e5\u672c","zeta":{"b":1,"a":[true,null,2.5,-7]}}}'
    assert rendered(args) == rendered(json.dumps(args)) == want  # the wire format (a JSON string) is parsed
    assert rendered("") == rendered(None) == rendered({}) == rendered("  ") == '{"name":"f","args":{}}'
    # the caller's messages are not modified
    msgs = [U, {"role": "assistant", "content": "", "tool_calls": [call("c1", "f", x=1)]}]
    before = json.dumps(msgs)
    assert D.canonical_messages(msgs)[1]["tool_calls"][0]["function"]["arguments"] == {"x": 1}
    assert json.dumps(msgs) == before
    # an empty tool_calls list is an ordinary assistant message
    assert D.render_prompt([U, {"role": "assistant", "content": "a", "tool_calls": []}]) == \
        D.render_prompt([U, {"role": "assistant", "content": "a"}])
    # text next to calls is kept, an empty text is not a block; a result names its call's function
    text = D.render_prompt(EPISODE, "medium")
    assert "<|message_model|><|content_text|>One more.<|end_message|><|message_model|>calc<|content_invoke" in text
    assert "<|message_model|><|content_text|><|end_message|>" not in text
    assert '<|message_tool|>read_file<|content_text|>{"result": "x,1"}<|end_message|>' in text
    # a result without a known call has a bare header, an explicit name wins
    assert "<|message_tool|><|content_text|>r<|end_message|>" in D.render_prompt(
        [U, {"role": "tool", "tool_call_id": "nobody", "content": "r"}])
    assert "<|message_tool|>mine<|content_text|>r<|end_message|>" in D.render_prompt(
        [*EPISODE[:2], {"role": "tool", "tool_call_id": "c1", "name": "mine", "content": "r"}])


BAD_TOOL_CONVERSATIONS = {
    "JSON that is no object": [U, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "function": {"name": "f", "arguments": "[1, 2]"}}]}],
    "invalid JSON": [U, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "function": {"name": "f", "arguments": "{oops"}}]}],
    "no function name": [U, {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {}}]}],
    "tool_calls is no list": [U, {"role": "assistant", "content": "", "tool_calls": {"id": "c"}}],
    "assistant name differs from the call": [U, {"role": "assistant", "name": "g", "content": "", "tool_calls": [
        {"id": "c", "function": {"name": "f", "arguments": {}}}]}],
    # what the chat template and vLLM's renderer spell differently is not rendered at all
    "number with an exponent": [U, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "function": {"name": "f", "arguments": {"x": 1e-7}}}]}],
    "float beyond 1e16": [U, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "function": {"name": "f", "arguments": {"x": [1e16]}}}]}],
    "non-finite number": [U, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "function": {"name": "f", "arguments": {"x": float("nan")}}}]}],
    "integer beyond 64 bits": [U, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "function": {"name": "f", "arguments": {"x": {"y": 1 << 64}}}}]}],
    "call id used twice": [*EPISODE[:3], {"role": "assistant", "content": "", "tool_calls": [call("c1", "calc")]},
                           {"role": "tool", "tool_call_id": "c1", "content": "r"}],
    "result before its call": [U, {"role": "tool", "tool_call_id": "c9", "content": "r"},
                               {"role": "assistant", "content": "", "tool_calls": [call("c9", "calc")]}],
    "call id that is no string": [*EPISODE[:2], {"role": "tool", "tool_call_id": 7, "content": "r"}],
}


@pytest.mark.parametrize("why", BAD_TOOL_CONVERSATIONS)
def test_tool_conversations_that_cannot_be_rendered_faithfully_are_refused(why):
    with pytest.raises(D.RenderError):
        D.render_prompt(BAD_TOOL_CONVERSATIONS[why])
    with pytest.raises(ValueError):  # ... and an example is refused when it is built, not in the trainer
        D.SFTExample(messages=[*BAD_TOOL_CONVERSATIONS[why], U], answer="a")


@pytest.mark.parametrize("tools", [
    [{"type": "function"}], [{"function": {"name": 3}}], ["read_file"], [{"name": "flat", "parameters": {}}],
    [{"function": {"name": "f", "parameters": [1]}}], [{"function": {"name": "f", "parameters": {"minimum": 1e-9}}}],
    [{"function": {"name": "f", "description": 3}}],
])
def test_tool_declarations_that_cannot_be_rendered_are_refused(tools):
    with pytest.raises(D.RenderError):
        D.render_tools(tools)
    with pytest.raises(ValueError):
        D.SFTExample(messages=[U], answer="a", tools=tools)


def test_tool_declaration_fields():
    # absent or null description / parameters / type take the template's defaults; other fields are not declared
    full = [{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}]
    for same in ([{"function": {"name": "f"}}], [{"type": None, "function": {"name": "f", "description": None,
                                                                             "parameters": None, "strict": True}}]):
        assert D.render_tools(same) == D.render_tools(full) == (
            D.TOOL_DECLARE + '[{"description":"","name":"f","parameters":{},"type":"function"}]<|end_message|>')
    # keys sorted at every depth
    deep = [{"function": {"name": "f", "parameters": {"z": {"b": 1, "a": 2}, "a": ["y", "x"]}}}]
    assert '"parameters":{"a":["y","x"],"z":{"a":2,"b":1}}' in D.render_tools(deep)


def test_loss_covers_every_model_turn_and_never_a_tool_result():
    ex = episode_example()
    enc = D.encode_example(ex, fake_encode)
    assert list(enc.input_ids) == fake_encode(ex.prompt_text() + ex.target_text())  # split == joint tokenisation
    want: list[int] = []
    for trained, text in EPISODE_PIECES:
        ids = fake_encode(text)
        want += ids if trained else [D.IGNORE_INDEX] * len(ids)
    assert list(enc.labels) == want
    assert enc.n_prompt == len(fake_encode(EPISODE_PIECES[0][1])) and enc.n_target == sum(t != D.IGNORE_INDEX for t in want)
    # every model turn starts with <|message_model|> and ends with the end-of-sampling token, both in the loss
    start, stop, tool = (fake_encode(t)[0] for t in (D.MESSAGE_MODEL, D.END_SAMPLING, "<|message_tool|>"))
    runs = re.findall(r"1+", "".join("1" if t != D.IGNORE_INDEX else "0" for t in enc.labels))
    assert len(runs) == 3 and enc.labels.count(stop) == enc.input_ids.count(stop) == 3
    pos = 0
    for trained, text in EPISODE_PIECES:
        ids = fake_encode(text)
        if trained:
            assert enc.labels[pos] == start and enc.labels[pos + len(ids) - 1] == stop
        pos += len(ids)
    assert tool not in enc.labels and enc.input_ids.count(tool) == 3
    declared = fake_encode(D.render_tools(TOOLS))
    assert list(enc.input_ids[:len(declared)]) == declared and set(enc.labels[:len(declared)]) == {D.IGNORE_INDEX}
    # train_turns="last" (the default): the same tokens, only the final turn in the loss
    last = D.encode_example(episode_example(train_turns="last"), fake_encode)
    assert last.input_ids == enc.input_ids and last.n_target == len(fake_encode(EPISODE_PIECES[-1][1]))
    assert last.n_prompt == len(last) - last.n_target and set(last.labels[:last.n_prompt]) == {D.IGNORE_INDEX}
    # an earlier answer of the model that is context only (a failed answer before a revision) stays out of the loss
    rev = D.SFTExample(messages=[U, {"role": "assistant", "content": "wrong"}, U], answer="right")
    assert D.encode_example(rev, fake_encode).n_target == len(fake_encode(rev.target_text()))
    both = D.SFTExample(messages=[U, {"role": "assistant", "content": "first"}, U], answer="right", train_turns="all")
    assert D.encode_example(both, fake_encode).n_target == len(fake_encode(
        D.render_target("first") + D.render_target("right")))


def test_tool_example_roundtrip_and_unchanged_plain_records(tmp_path):
    ex = episode_example()
    d = ex.to_dict()
    assert d["tools"] == TOOLS and d["train_turns"] == "all"
    # stored canonically: the arguments are objects
    assert d["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"path": "/a.csv"}
    assert D.SFTExample.from_dict(json.loads(json.dumps(d))) == ex
    D.write_jsonl(tmp_path / "t.jsonl", [ex, D.SFTExample(messages=[U], answer="a", id="plain")])
    assert D.load_examples(tmp_path / "t.jsonl") == [ex, D.SFTExample(messages=[U], answer="a", id="plain")]
    # a record without tools is written exactly as before the fields existed
    assert set(D.SFTExample(messages=[U], answer="a").to_dict()) == {"messages", "answer", "reasoning",
                                                                      "reasoning_effort", "weight", "id"}
    assert D.SFTExample(messages=[U], answer="a", tools=[]).tools is None
    with pytest.raises(ValueError, match="train_turns"):
        D.SFTExample(messages=[U], answer="a", train_turns="some")
    with pytest.raises(ValueError, match="tools must be a list"):
        D.SFTExample(messages=[U], answer="a", tools={"name": "f"})


class TemplateTokenizer:
    """A tokenizer whose chat template is this module's own rendering, optionally with a twist."""

    def __init__(self, twist=lambda text, tools: text):
        self.twist, self.seen = twist, []

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": fake_encode(text)}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None,
                            reasoning_effort=None):
        self.seen.append(tools)
        return self.twist(D.render_prompt(messages, reasoning_effort, tools), tools)


def test_template_check_reaches_tool_examples_wherever_they_are():
    plain = [D.SFTExample(messages=[U], answer=f"a{i}", id=f"p{i}") for i in range(20)]
    tk = TemplateTokenizer()
    res = D.check_against_template(tk, [*plain, episode_example()])
    assert res.ok and res.n_checked == 9 and TOOLS in tk.seen  # the first 8, and the tool example at index 20
    # a template that writes tool calls differently is noticed although the first 8 examples are plain
    other = TemplateTokenizer(lambda text, tools: text.replace('"args":', '"arguments":'))
    res = D.check_against_template(other, [*plain, episode_example()])
    assert res.mismatches == ["ep: prompt differs from the chat template"]
    # ... and one that refuses the conversation is a mismatch, not a crash
    def refuse(text, tools):
        if tools:
            raise RuntimeError("no tools here")
        return text
    res = D.check_against_template(TemplateTokenizer(refuse), [episode_example()])
    assert len(res.mismatches) == 1 and "refuses the conversation" in res.mismatches[0]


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


PRIVILEGED = {"role": "user", "content": "Hi there\n\n[Reference solution] Answer: 7"}


def episode_rollout(**kw):
    """The student's function-calling episode of `EPISODE` as an OPSD rollout: the same turns and final reply,
    a teacher prompt with privileged context."""
    return D.Rollout(**{"messages": [U], "teacher_messages": [PRIVILEGED], "turns": EPISODE[1:], "tools": TOOLS,
                        "answer": "Answer: 7", "reasoning": "6+1", "reasoning_effort": "medium", "id": "ep-rollout",
                        **kw})


def test_an_episode_rollout_is_the_sequence_the_server_renders():
    r = episode_rollout()
    # the student's side is the SFT example's sequence, piece for piece: tools, prompt, turns, results, final reply
    assert r.segments() == episode_example().segments() == [(t, trained) for trained, t in EPISODE_PIECES]
    assert r.prompt_text() == D.render_prompt([U], "medium", TOOLS) and r.output_text() == EPISODE_PIECES[-1][1]
    teacher = r.teacher_segments()
    assert teacher[0] == (D.render_prompt([PRIVILEGED], "medium", TOOLS), False) and teacher[1:] == r.segments()[1:]
    assert r.teacher_prompt_text() == teacher[0][0]
    # stored canonically and read back; a rollout without turns and tools is written as before they existed
    d = r.to_dict()
    assert d["tools"] == TOOLS and d["turns"][0]["tool_calls"][0]["function"]["arguments"] == {"path": "/a.csv"}
    assert D.Rollout.from_dict(json.loads(json.dumps(d))) == r
    plain = D.Rollout(messages=[U], teacher_messages=[U], answer="a")
    assert set(plain.to_dict()) == {"messages", "teacher_messages", "answer", "reasoning", "complete",
                                    "output_token_ids", "reasoning_effort", "teacher_reasoning_effort", "weight", "id"}
    assert plain.tools is None and plain.turns == () and plain.has_final
    # an episode that ended after its tool results has no final reply; its turns are still the student's
    cut = episode_rollout(answer="", reasoning=None)
    assert not cut.has_final and cut.output_text() == "" and cut.segments() == r.segments()[:-1]


@pytest.mark.parametrize("turns, match", [
    (EPISODE[2:], "start with a model turn"),
    (EPISODE[1:-1] + [{"role": "assistant", "content": "x", "tool_calls": [call("c4", "calc")]}], "must end with"),
    (EPISODE[1:3] + [{"role": "assistant", "content": "a reply"}, EPISODE[5]], "every model turn in 'turns' calls"),
    (EPISODE[1:4] + [U], "not 'user' messages"),
    (EPISODE[1:3] + [{"role": "tool", "tool_call_id": "c1", "content": "again"}] + [
        {"role": "assistant", "content": "", "tool_calls": [call("c1", "calc")]},
        {"role": "tool", "tool_call_id": "c1", "content": "r"}], "does not name exactly one"),
    ([{"role": "assistant", "content": "", "tool_calls": [{"id": "b", "function": {"name": "f", "arguments": "{oops"}}]},
      {"role": "tool", "tool_call_id": "b", "content": "r"}], "not valid JSON"),
])
def test_episode_rollouts_that_cannot_be_rendered_faithfully_are_refused(turns, match):
    with pytest.raises(ValueError, match=match):
        episode_rollout(turns=turns)


def test_an_encoded_episode_puts_the_model_turns_and_only_them_at_the_loss_positions():
    r = episode_rollout()
    e = D.encode_rollout(r, fake_encode)
    sft = D.encode_example(episode_example(), fake_encode)  # the same sequence, its labels are the model's turns
    whole = fake_encode("".join(t for _, t in EPISODE_PIECES))
    assert list(e.student_ids) + [e.output_ids[-1]] == list(sft.input_ids) == whole
    trained = [j for j, t in enumerate(sft.labels) if t != D.IGNORE_INDEX]
    assert [p + 1 for p in e.student_pos] == trained and list(e.output_ids) == [whole[j] for j in trained]
    assert e.n_student_prompt == trained[0] == sft.n_prompt and e.student_pos[-1] == len(e.student_ids) - 1
    # three model turns; no tool result and no declaration among the outputs
    stop, tool = (fake_encode(t)[0] for t in (D.END_SAMPLING, "<|message_tool|>"))
    assert e.output_ids.count(stop) == 3 and tool not in e.output_ids and e.student_ids.count(tool) == 3
    # the teacher: its own prompt, then token for token the student's sequence, the same outputs at the same offsets
    tp = len(fake_encode(r.teacher_prompt_text()))
    assert e.teacher_ids[tp:] == e.student_ids[len(fake_encode(r.prompt_text())):]
    assert [p - e.n_teacher_prompt for p in e.teacher_pos] == [p - e.n_student_prompt for p in e.student_pos]
    for p, q, t in zip(e.student_pos[:-1], e.teacher_pos[:-1], e.output_ids):
        assert e.student_ids[p + 1] == e.teacher_ids[q + 1] == t
    assert len(e) == max(len(e.student_ids), len(e.teacher_ids))
    # max_output_tokens keeps the first outputs and the input up to them (here: the first turn and a bit)
    k = e.output_ids.index(stop) + 3
    short = D.encode_rollout(r, fake_encode, max_output_tokens=k)
    assert short.output_ids == e.output_ids[:k] and short.student_pos == e.student_pos[:k]
    assert short.student_ids == e.student_ids[:short.student_pos[-1] + 1]
    # sampled tokens of the final reply win over its text; an episode without a final reply ends with its last turn
    tok = D.encode_rollout(episode_rollout(output_token_ids=[5, 6, 7]), fake_encode)
    assert tok.output_ids[-3:] == (5, 6, 7) and tok.output_ids[:-3] == e.output_ids[:-len(fake_encode(r.output_text()))]
    cut = D.encode_rollout(episode_rollout(answer="", reasoning=None), fake_encode)
    assert cut.output_ids.count(stop) == 2 and cut.output_ids[-1] == stop
    assert cut.output_ids == e.output_ids[:len(cut.output_ids)] and cut.student_ids == e.student_ids[:len(cut.student_ids)]
    # an open final reply (cut off at the token limit) ends without its closing tokens
    open_ = D.encode_rollout(episode_rollout(complete=False), fake_encode)
    assert open_.output_ids == e.output_ids[:-2]
    # a tool-free reply to a task with tools: the declaration is in the prompt, the reply follows it
    offered = D.encode_rollout(D.Rollout(messages=[U], teacher_messages=[PRIVILEGED], answer="7", tools=TOOLS),
                               fake_encode)
    assert offered.student_positions is None and offered.student_ids[:3] == tuple(fake_encode(D.TOOL_DECLARE)[:3])


def test_a_revision_of_an_episode_trains_the_episode_and_not_the_failed_answer():
    failed = {"role": "assistant", "content": "Answer: 8"}
    feedback = {"role": "user", "content": "Your previous answer was wrong."}
    ex = D.SFTExample(messages=[U, failed, feedback, *EPISODE[1:]], answer="Answer: 7", reasoning="6+1",
                      reasoning_effort="medium", tools=TOOLS, train_turns="episode")
    enc = D.encode_example(ex, fake_encode)
    stop = fake_encode(D.END_SAMPLING)[0]
    assert enc.input_ids.count(stop) == 4 and enc.labels.count(stop) == 3  # the failed answer is context
    in_loss = [text for text, trained in ex.segments() if trained]
    assert in_loss == [t for trained, t in EPISODE_PIECES[1:] if trained]
    # "all" would train the failed answer too; "last" only the final reply
    assert D.encode_example(ex.__class__(**{**ex.__dict__, "train_turns": "all"}), fake_encode).labels.count(stop) == 4
    assert D.encode_example(ex.__class__(**{**ex.__dict__, "train_turns": "last"}), fake_encode).labels.count(stop) == 1
    assert ex.to_dict()["train_turns"] == "episode" and D.SFTExample.from_dict(ex.to_dict()) == ex


def test_template_check_covers_both_sides_of_an_episode():
    plain = [D.Rollout(messages=[U], teacher_messages=[U], answer=f"a{i}", id=f"p{i}") for i in range(10)]
    exs = [*plain, episode_rollout(), episode_rollout(answer="", reasoning=None, id="no-final"),
           episode_rollout(complete=False, id="open")]
    res = D.check_against_template(TemplateTokenizer(), exs)
    assert res.ok and res.n_checked == 11
    # a template that writes tool calls differently: the prompt agrees (it has none), the episode does not
    other = TemplateTokenizer(lambda text, tools: text.replace('"args":', '"arguments":'))
    res = D.check_against_template(other, [episode_rollout()])
    assert res.mismatches == ["ep-rollout: the student's episode differs from the chat template"]
    # a teacher prompt the template renders differently is noticed on the teacher's side
    shy = TemplateTokenizer(lambda text, tools: text.replace("[Reference solution]", "[Reference]"))
    res = D.check_against_template(shy, [episode_rollout()])
    assert res.mismatches == ["ep-rollout: the teacher's episode differs from the chat template"]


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


SYS = {"role": "system", "content": "Be brief."}


def tool_use_episode():
    """An episode of the built-in tool-use family as SELECT writes it: the simulator's tool specs, a
    call, parallel calls next to a remark, the answer; the results as the simulator returns them."""
    from rsi.verify import toolsim

    sim = toolsim.ToolSim(toolsim.World(5))
    files = sorted(p for p in sim.world.files if p.startswith("/inventory/"))
    first = [call("call-0", "list_dir", path="/inventory")]
    second = [call(f"call-1-{i}", "read_file", path=p) for i, p in enumerate(files)]
    messages = [{"role": "user", "content": "What is the total quantity of all items in stock?"}]
    for text, reasoning, calls in (("", "list the directory", first), ("Reading all files.", "read them", second)):
        messages.append({"role": "assistant", "content": text, "reasoning_content": reasoning, "tool_calls": calls})
        messages += [{"role": "tool", "tool_call_id": c["id"],
                      "content": sim.call(c["function"]["name"], json.loads(c["function"]["arguments"])).content()}
                     for c in calls]
    assert all(ok == "ok" for _, ok in sim.trace) and len(sim.trace) == 1 + len(files)
    return D.SFTExample(messages=messages, answer="The quantities add up.\nAnswer: 42", reasoning="sum the column",
                        reasoning_effort="medium", tools=toolsim.TOOL_SPECS, train_turns="all", id="tool_use")


def real_examples():
    """Conversations of every shape this module renders, for the checks against the real template."""
    odd = [
        U,
        {"role": "assistant", "content": None, "tool_calls": [
            call("x1", "weird", zeta={"b": 1, "a": [True, None, 2.5, -7]}, Alpha='q"uote <tag> & \\',
                 beta="caf\u00e9 \u65e5\u672c\n", gamma=1 << 62, delta=0.001),
            {"id": "x2", "type": "function", "function": {"name": "noargs", "arguments": ""}},
            {"id": "x3", "type": "function", "function": {"name": "objargs", "arguments": {"k": "v"}}}]},
        {"role": "tool", "tool_call_id": "x1", "content": ""},
        {"role": "tool", "tool_call_id": "x2", "content": "ok \u2014 fine"},
        {"role": "tool", "name": "objargs", "content": "named result"},
        {"role": "tool", "tool_call_id": "unknown-id", "content": "orphan"},
    ]
    odd_tools = [
        {"type": "function", "function": {"name": "weird", "description": None, "parameters": None}},
        {"type": "function", "function": {"name": "noargs"}},
        {"type": "function", "function": {"name": "objargs", "description": "d\u00e9j\u00e0 vu <b>", "strict": True,
                                          "parameters": {"type": "object", "zz": 1, "aa": [3, 1], "properties": {
                                              "k": {"type": "string", "minimum": 0.5, "enum": ["z", "a"]}}}}},
    ]
    return [
        D.SFTExample(messages=[U], answer="22", id="plain"),
        D.SFTExample(messages=[SYS, U], answer="22", reasoning="17+5", reasoning_effort="low", id="r"),
        D.SFTExample(messages=[U, {"role": "assistant", "content": "a", "reasoning_content": "b"}, U],
                     answer="", reasoning="only thinking", reasoning_effort="none", id="hist"),
        D.SFTExample(messages=[U], answer="x", reasoning_effort=0.5, id="num"),
        D.Rollout(messages=[U], teacher_messages=[SYS, U], answer="x", reasoning="y", reasoning_effort="max",
                  id="ro"),
        episode_example(),
        episode_example(messages=[SYS, *EPISODE], reasoning=None, reasoning_effort="high", id="ep-sys"),
        D.SFTExample(messages=[U], answer="Answer: 3", reasoning="no tool needed", tools=TOOLS, id="offered"),
        D.SFTExample(messages=odd, answer="done", reasoning_effort=0.25, tools=odd_tools, train_turns="all", id="odd"),
        tool_use_episode(),
    ]


@pytest.fixture(scope="module")
def real_template():
    """thinkingmachines/Inkling-2-Mini/chat_template.jinja itself, compiled as transformers compiles chat
    templates: (template, jinja2). Needs jinja2 and the model's files in the HF cache; the tokenizer is
    not needed, so this runs in the dev image."""
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    found = sorted(glob.glob(os.path.join(home, "hub", "models--thinkingmachines--Inkling-2-Mini", "snapshots", "*",
                                          "chat_template.jinja")))
    if not found:
        pytest.skip("chat_template.jinja of thinkingmachines/Inkling-2-Mini is not in the HF cache")

    class Generation(Extension):  # `{% generation %}` marks the model's turns; it renders its body unchanged
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method("_pass"), [], [], body).set_lineno(lineno)

        def _pass(self, caller):
            return caller()

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    with open(found[-1], encoding="utf-8") as f:
        return env.from_string(f.read()), jinja2


def test_rendering_matches_the_real_template_file(real_template):
    """The renderer against the real template file (`real_template`)."""
    template, jinja2 = real_template

    def render(messages, ex, effort):
        kw = {} if effort is None else {"reasoning_effort": effort}
        return template.render(messages=messages, tools=list(ex.tools) if getattr(ex, "tools", None) else None,
                               add_generation_prompt=False, **kw)

    for ex in real_examples():
        turn = {"role": "assistant", "content": ex.answer, **({"reasoning_content": ex.reasoning} if ex.reasoning else {})}
        assert render(list(ex.messages), ex, ex.reasoning_effort) == ex.prompt_text(), ex.id
        target = ex.target_text() if isinstance(ex, D.SFTExample) else ex.output_text()
        assert render([*ex.messages, turn], ex, ex.reasoning_effort) == ex.prompt_text() + target, ex.id
        if isinstance(ex, D.Rollout):
            assert render(list(ex.teacher_messages), ex, ex.reasoning_effort) == ex.teacher_prompt_text()
    # what the template refuses, the renderer refuses too
    for why in ("JSON that is no object", "no function name", "assistant name differs from the call"):
        with pytest.raises(jinja2.exceptions.TemplateError):
            template.render(messages=BAD_TOOL_CONVERSATIONS[why], tools=None)


def test_template_check_with_the_real_tokenizer():
    """Runs only where transformers + the model's tokenizer files exist (training image)."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini",
                                                         local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer not available: {e}")
    exs = real_examples()
    res = D.check_against_template(tok, exs, limit=len(exs))
    assert res.n_checked == len(exs) and res.ok, res.mismatches
    encode = D.make_encoder(tok)
    enc = D.encode_example(exs[1], encode)
    assert tok.convert_ids_to_tokens(enc.labels[enc.n_prompt]) == "<|message_model|>"
    assert enc.labels[-1] == D.EOS_TOKEN_ID == tok.eos_token_id and tok.pad_token_id == D.PAD_TOKEN_ID
    # the tool episode with the real tokenizer: the loss is the three model turns, token for token
    ep = D.encode_example(exs[5], encode)
    want: list[int] = []
    for trained, text in EPISODE_PIECES:
        ids = encode(text)
        want += ids if trained else [D.IGNORE_INDEX] * len(ids)
    assert list(ep.labels) == want and list(ep.input_ids) == encode("".join(t for _, t in EPISODE_PIECES))
    in_loss = [tok.convert_ids_to_tokens(t) for t in ep.labels if t != D.IGNORE_INDEX]
    assert in_loss.count("<|content_model_end_sampling|>") == 3 and in_loss.count("<|content_invoke_tool_json|>") == 3
    assert "<|message_tool|>" not in in_loss and "<|message_system|>" not in in_loss
    assert tok.convert_ids_to_tokens(list(ep.input_ids)).count("<|message_tool|>") == 3
    # the template's own marking of the model's turns ({% generation %}) is the loss mask, token for token,
    # for every example that trains all of its model turns: every tool-call turn and the answer, no tool result
    every_turn = [ex for ex in exs if isinstance(ex, D.SFTExample) and ex.train_turns == "all"]
    assert [ex.id for ex in every_turn] == ["ep", "ep-sys", "odd", "tool_use"]
    for ex in every_turn:
        kw = {} if ex.reasoning_effort is None else {"reasoning_effort": ex.reasoning_effort}
        turn = {"role": "assistant", "content": ex.answer, **({"reasoning_content": ex.reasoning} if ex.reasoning else {})}
        marked = tok.apply_chat_template([*ex.messages, turn], tools=list(ex.tools), tokenize=True, return_dict=True,
                                         return_assistant_tokens_mask=True, add_generation_prompt=False, **kw)
        enc = D.encode_example(ex, encode)
        assert list(marked["input_ids"]) == list(enc.input_ids), ex.id
        assert [bool(m) for m in marked["assistant_masks"]] == [t != D.IGNORE_INDEX for t in enc.labels], ex.id
        n_turns = sum(m["role"] == "assistant" for m in ex.messages) + 1
        in_loss = [tok.convert_ids_to_tokens(t) for t in enc.labels if t != D.IGNORE_INDEX]
        assert in_loss.count("<|content_model_end_sampling|>") == n_turns and "<|message_tool|>" not in in_loss, ex.id


def tool_use_rollout(**kw):
    """The built-in tool-use family's episode (`tool_use_episode`) as the student sampled it, for OPSD."""
    ex = tool_use_episode()
    return D.Rollout(**{"messages": ex.messages[:1], "turns": ex.messages[1:], "tools": ex.tools,
                        "teacher_messages": [{"role": "user", "content": ex.messages[0]["content"] + "\n\nAnswer: 42"}],
                        "answer": ex.answer, "reasoning": ex.reasoning, "reasoning_effort": "medium", "id": "tool_use",
                        **kw})


def episode_rollouts():
    return [episode_rollout(), episode_rollout(answer="", reasoning=None, id="no-final"),
            episode_rollout(messages=[SYS, U], reasoning_effort="high", teacher_reasoning_effort="low", id="sys"),
            tool_use_rollout()]


def test_episode_rollouts_render_as_the_real_template(real_template):
    """Both sides of an OPSD / GRPO episode, tools block included, against the real template file."""
    template, _ = real_template
    for r in episode_rollouts():
        final = [{"role": "assistant", "content": r.answer, **({"reasoning_content": r.reasoning} if r.reasoning else {})}]
        for messages, effort, pieces in ((r.messages, r.reasoning_effort, r.segments()),
                                         (r.teacher_messages, r._teacher_effort(), r.teacher_segments())):
            msgs = [*messages, *r.turns] + (final if r.has_final else [])
            assert template.render(messages=msgs, tools=list(r.tools), add_generation_prompt=False,
                                   reasoning_effort=effort) == "".join(t for t, _ in pieces), r.id
            assert template.render(messages=list(messages), tools=list(r.tools), add_generation_prompt=False,
                                   reasoning_effort=effort) == pieces[0][0], r.id


def test_encoded_episodes_with_the_real_tokenizer():
    """An encoded tool-use episode (OPSD: both sides; GRPO) is the template's own tokenisation with the tools
    block, and its loss positions are exactly the template's marking of the model's turns
    (`{% generation %}`, the assistant mask). Training image only."""
    transformers = pytest.importorskip("transformers")
    from rsi.train.grpo import GRPORollout, encode_grpo

    try:
        tok = transformers.AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer not available: {e}")
    encode = D.make_encoder(tok)
    rollouts = episode_rollouts()
    res = D.check_against_template(tok, rollouts, limit=len(rollouts))
    assert res.n_checked == len(rollouts) and res.ok, res.mismatches
    for r in rollouts:
        final = [{"role": "assistant", "content": r.answer, **({"reasoning_content": r.reasoning} if r.reasoning else {})}]
        e = D.encode_rollout(r, encode)
        sides = ((r.messages, r.reasoning_effort, e.student_ids, e.student_pos),
                 (r.teacher_messages, r._teacher_effort(), e.teacher_ids, e.teacher_pos))
        for messages, effort, ids, pos in sides:
            marked = tok.apply_chat_template([*messages, *r.turns] + (final if r.has_final else []), tools=list(r.tools),
                                             tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                                             add_generation_prompt=False, reasoning_effort=effort)
            # the input ends before the last token the model wrote (what follows it is never predicted:
            # nothing, or the tool results after the last turn of an episode without a final reply)
            n = len(ids) + 1
            assert list(marked["input_ids"][:n]) == list(ids) + [e.output_ids[-1]], r.id
            assert len(marked["input_ids"]) == n or not r.has_final, r.id
            assert [j for j, m in enumerate(marked["assistant_masks"]) if m] == [p + 1 for p in pos], r.id
        in_loss = tok.convert_ids_to_tokens(list(e.output_ids))
        n_turns = sum(m["role"] == "assistant" for m in r.turns) + r.has_final
        assert in_loss.count("<|content_model_end_sampling|>") == n_turns and "<|message_tool|>" not in in_loss
        assert "<|message_system|>" not in in_loss
        g = encode_grpo(GRPORollout(group="g", reward=1.0, messages=r.messages, turns=r.turns, tools=r.tools,
                                    answer=r.answer, reasoning=r.reasoning, reasoning_effort=r.reasoning_effort,
                                    id=r.id), encode, 0.5)
        assert (g.input_ids, tuple(g.positions), g.output_ids) == (e.student_ids, tuple(e.student_pos), e.output_ids)


# ---------------------------------------------------------------- the tool loop's inputs are the training prefixes

class _ThinkingClient:
    """Plays the built-in tool-use family's loop and reports reasoning, as the serving client does:
    list the inventory, read every file (with a remark), answer. Keeps every request."""

    def __init__(self, files):
        self.files, self.requests, self.made = files, [], []

    async def complete_full(self, *, task_id, prompt, config, seed, role, level=0, ckpt="", messages=None, tools=None):
        from rsi.serve.client import Completion, attempt_id_for
        from rsi.store.schemas import Attempt

        turn = len(self.requests)
        self.requests.append({"messages": json.loads(json.dumps(messages)), "tools": tools, "config": config})
        text, calls = "", ()
        if turn == 0:
            calls = (call("call-0", "list_dir", path="/inventory"),)
        elif turn == 1:
            text, calls = "Reading all files.", tuple(call(f"call-1-{i}", "read_file", path=p)
                                                      for i, p in enumerate(self.files))
        else:
            text = "The quantities add up.\nAnswer: 42"
        att = Attempt(attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level,
                                                seed=seed),
                      task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, tool_calls=calls,
                      n_api_calls=1, out_tokens=40, wall_s=0.1, gpu_s=0.1, seed=seed)
        full = Completion(attempt=att, reasoning=f"thinking at turn {turn}", finish_reason="stop")
        self.made.append(full)
        return full

    async def complete(self, **kw):
        return (await self.complete_full(**kw)).attempt


def loop_episode_records():
    """One episode of the real tool-use loop (`ToolUseFamily.attempt`) and every training record made
    of it: (the requests the loop sent, the reasoning effort the client sends, [(name, record)]) with
    the SFT example as SELECT builds it, the OPSD rollout and the GRPO line as TRAIN's rounds build them."""
    import asyncio

    from rsi.curriculum.families import tool_use as tu
    from rsi.pipeline import rollout as ro
    from rsi.pipeline import select as sel
    from rsi.store.schemas import InferenceConfig, Role, Task, content_hash
    from rsi.train.grpo import GRPORollout
    from rsi.verify import toolsim

    world = toolsim.World(5)
    files = sorted(p for p in world.files if p.startswith("/inventory/"))
    spec = {"type": tu.TYPE, "version": tu.VERSION, "answer_type": "int", "expected": 42,
            "world": {"seed": 5, "value_seed": 5, "generator": toolsim.VERSION}}
    task = Task(task_id="tool-" + content_hash(spec), gen=0, domain="tool_use", kind=tu.KIND,
                prompt=tu.task_prompt("What is the total quantity of all items in stock?", "int"), verifier_spec=spec,
                proposer_ckpt="base", seed=1)
    client = _ThinkingClient(files)
    cfg = InferenceConfig(reasoning_effort=0.7, max_tokens=1000, max_tool_calls=16)
    att = asyncio.run(tu.ToolUseFamily().attempt(client, task, config=cfg, seed=3, ckpt="c", role=Role.student))
    assert att.n_api_calls == 3 and len(att.tool_calls) == 1 + len(files)
    effort = D.served_effort_name(cfg.reasoning_effort)
    made = [(c.attempt, c.reasoning, c.finish_reason) for c in client.made]
    # OPSD and GRPO: the sample as TRAIN's rounds record it
    sample = ro.sample_record(task.task_id, 0, att, made, passed=True, source="sampled", tools=toolsim.TOOL_SPECS)
    item = ro.Item(exp_id="e", task=task, answer="Answer: 42", tools=tuple(toolsim.TOOL_SPECS))
    (opsd,) = ro.opsd_rollouts([item], [sample], effort=effort, round_no=1)
    (line,) = ro.grpo_rollouts([item], [sample], effort=effort, round_no=1, b_std=1000, lambda_len=0.0)
    # SFT: the example as SELECT builds it from the stored requests and their reasoning
    reqs = {c.attempt.attempt_id: c.attempt for c in client.made}
    turns = sel.episode_turns(sel.trace_records(att), reqs, {c.attempt.attempt_id: c.reasoning for c in client.made})
    sft = D.SFTExample(messages=[{"role": "user", "content": task.prompt}, *turns], answer=att.text,
                       reasoning=client.made[-1].reasoning, reasoning_effort=effort, tools=toolsim.TOOL_SPECS,
                       train_turns="all", id="sft")
    return client.requests, effort, [("sft", sft), ("opsd", opsd), ("grpo", GRPORollout.from_dict(line).rollout())]


def test_every_turn_of_the_tool_loop_saw_its_training_prefix(real_template):
    """What the model saw at every turn of a tool episode (the request the loop sent, rendered by the real
    chat template, as the server renders it) is exactly the sequence that SFT, OPSD and GRPO train on, up
    to that turn: the earlier turns with their reasoning, the tools declared, the same effort."""
    template, _ = real_template
    requests, effort, records = loop_episode_records()
    seen = [template.render(messages=D.canonical_messages(r["messages"]), tools=r["tools"], reasoning_effort=effort,
                            add_generation_prompt=False) for r in requests]
    assert all(r["tools"] == requests[0]["tools"] and r["tools"] for r in requests)
    assert "thinking at turn 0" in seen[1] and "thinking at turn 1" in seen[2]  # earlier reasoning went back
    for name, rec in records:
        pieces = rec.segments()
        whole = "".join(text for text, _ in pieces)
        starts, at = [], 0
        for text, trained in pieces:
            if trained:
                starts.append(at)
            at += len(text)
        assert len(starts) == len(requests), name  # one trained piece per model turn
        for k, prefix in enumerate(seen):
            assert whole[:starts[k]] == prefix, f"{name}: turn {k} was sampled after another input"
        # and the template renders the whole sequence as the trainers do
        msgs = [*D.canonical_messages(requests[-1]["messages"]),
                {"role": "assistant", "content": rec.answer, "reasoning_content": rec.reasoning}]
        assert template.render(messages=msgs, tools=requests[-1]["tools"], reasoning_effort=effort,
                               add_generation_prompt=False) == whole, name


def test_every_turn_of_the_tool_loop_saw_its_training_tokens():
    """The same with the model's tokenizer (training image): the tokens of every request the loop sent are
    the encoded training record up to that turn's first token in the loss, for SFT, OPSD and GRPO."""
    transformers = pytest.importorskip("transformers")
    from rsi.train.grpo import GRPORollout, encode_grpo

    try:
        tok = transformers.AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer not available: {e}")
    encode = D.make_encoder(tok)
    requests, effort, records = loop_episode_records()
    seen = []
    for r in requests:
        ids = tok.apply_chat_template(D.canonical_messages(r["messages"]), tools=r["tools"], reasoning_effort=effort,
                                      tokenize=True, add_generation_prompt=False)
        seen.append(list(ids["input_ids"] if hasattr(ids, "keys") else ids))
    res = D.check_against_template(tok, [rec for _, rec in records], limit=3)
    assert res.n_checked == 3 and res.ok, res.mismatches

    def turn_starts(ids, in_loss):
        """Index of the first token of every model turn: where a run of loss tokens begins."""
        return [j for j in range(len(ids)) if in_loss[j] and (j == 0 or not in_loss[j - 1])]

    for name, rec in records:
        if name == "sft":
            e = D.encode_example(rec, encode)
            ids, in_loss = list(e.input_ids), [t != D.IGNORE_INDEX for t in e.labels]
        else:
            if name == "opsd":
                e = D.encode_rollout(rec, encode)
                inp, pos, out = e.student_ids, e.student_pos, e.output_ids
            else:
                g = encode_grpo(GRPORollout(group="g", reward=1.0, messages=rec.messages, turns=rec.turns,
                                            tools=rec.tools, answer=rec.answer, reasoning=rec.reasoning,
                                            reasoning_effort=rec.reasoning_effort), encode, 1.0)
                inp, pos, out = g.input_ids, g.positions, g.output_ids
            ids = list(inp) + [out[-1]]
            in_loss = [False] * len(ids)
            for p in pos:
                in_loss[p + 1] = True
        starts = turn_starts(ids, in_loss)
        assert len(starts) == len(seen), name
        for k, want in enumerate(seen):
            assert ids[:starts[k]] == want, f"{name}: turn {k} was sampled after other tokens"


# ---------------------------------------------------------------- the diagnostic sample

def test_stratified_sample_is_fixed_covers_every_length_and_weights_back_to_the_set():
    import random

    rng = random.Random(3)
    sizes = [rng.randint(5, 6000) for _ in range(250)]
    keys = [f"roll-{i}" for i in range(250)]
    idx, w = D.stratified_sample(sizes, 40, seed=7, keys=keys)
    assert len(idx) == 40 == len(w) and idx == sorted(set(idx))
    assert sum(w) == pytest.approx(250)  # every stratum weighted back to its count
    assert D.stratified_sample(sizes, 40, seed=7, keys=keys) == (idx, w)  # fixed
    assert D.stratified_sample(sizes, 40, seed=8, keys=keys)[0] != idx
    # every quarter of the lengths is drawn from, the long ones (most of the tokens) the most
    order = sorted(range(250), key=lambda i: (sizes[i], keys[i]))
    quarter = {i: q * 4 // 250 for q, i in enumerate(order)}
    drawn = [sum(quarter[i] == q for i in idx) for q in range(4)]
    assert min(drawn) >= 1 and drawn[3] == max(drawn)
    # by key, the draw does not depend on the order of the input
    perm = list(range(250))
    rng.shuffle(perm)
    idx2, _ = D.stratified_sample([sizes[i] for i in perm], 40, seed=7, keys=[keys[i] for i in perm])
    assert sorted(keys[perm[j]] for j in idx2) == sorted(keys[i] for i in idx)
    # the whole set when it is not larger than the sample
    assert D.stratified_sample(sizes[:30], 40, seed=7) == (list(range(30)), [1.0] * 30)
    assert D.stratified_sample(sizes, None, seed=7) == (list(range(250)), [1.0] * 250)
    # fewer draws than strata, and duplicate keys (then the index is the key)
    small, w_small = D.stratified_sample(sizes, 2, seed=1, keys=["same"] * 250)
    assert len(small) == 2 and sum(w_small) == pytest.approx(250)
    with pytest.raises(ValueError):
        D.stratified_sample(sizes, 0, seed=1)


def test_on_policy_rollouts_are_cut_to_the_training_length_not_dropped():
    """A rollout of the usual length (output longer than max_seq_len minus the prompt) keeps the output tokens
    that fit, on both sides; one whose prompt alone is too long is dropped. Found on the real model: a round of
    OPSD whose every rollout ran to the output cap had nothing left to train on."""
    from rsi.train.data import EncodedRollout, fit_rollouts

    out = tuple(range(100, 110))  # 10 output tokens
    sp, tp = tuple(range(1, 5)), tuple(range(1, 7))  # prompts of 4 and 6 tokens
    r = EncodedRollout(sp + out[:-1], tp + out[:-1], len(sp), len(tp), out, 1.0, "a")
    assert len(r) == 15
    (cut,), n_cut, n_dropped = fit_rollouts([r], 10)
    assert (n_cut, n_dropped) == (1, 0) and len(cut) <= 10
    assert cut.output_ids == out[:5] and cut.teacher_ids == tp + out[:4] and cut.student_ids == sp + out[:4]
    assert list(cut.teacher_pos) == list(range(5, 10)) and list(cut.student_pos) == list(range(3, 8))
    assert fit_rollouts([r], 15) == ([r], 0, 0) and fit_rollouts([r], None) == ([r], 0, 0)
    assert fit_rollouts([r], 5) == ([], 0, 1)  # the teacher's prompt alone is 6 tokens
    # an episode: output tokens at given positions (tool results in between)
    ep = EncodedRollout(tuple(range(20)), tuple(range(22)), 3, 5, (7, 8, 9, 10), 1.0, "e",
                        student_positions=(2, 3, 10, 19), teacher_positions=(4, 5, 12, 21))
    (cut,), n_cut, _ = fit_rollouts([ep], 13)
    assert n_cut == 1 and cut.output_ids == (7, 8, 9) and cut.teacher_positions == (4, 5, 12)
    assert len(cut.teacher_ids) == 13 and len(cut.student_ids) == 11
