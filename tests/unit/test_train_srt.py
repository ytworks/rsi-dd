import json
import re

import pytest

from rsi.serve.client import attempt_id_for
from rsi.store.schemas import Attempt, Role, Task, Verdict
from rsi.teacher.ladder import LadderPolicy, failure_feedback, solve
from rsi.train import data as D
from rsi.train import srt as S

TASK = Task(task_id="t1", gen=0, domain="code", kind="deduction", prompt="What is 6 * 7?",
            verifier_spec={"type": "test", "secret": 42}, proposer_ckpt="c0", seed=0, est_difficulty=0.5)


def verdict(*flags):
    return Verdict(attempt_id="", passed=False, verifier_id="fake", verifier_version="1", evidence_hash="e",
                   flags=flags)


def statement(flag):
    """The ladder's sentence for one verifier flag (its only bullet)."""
    return failure_feedback(verdict(flag)).split("\n")[1].removeprefix("- ")


WRONG, SLOW = statement("wrong_answer"), statement("timeout")


# ---------------------------------------------------------------- the revision prompt

def test_revision_instruction_wraps_the_feedback_in_the_fixed_text():
    one = S.revision_instruction("The answer is too large.")
    assert one == ("Your previous answer was checked by an automatic verifier and did not pass.\n"
                   "- The answer is too large.\n\n"
                   "Find the mistake, correct it, and give a complete new answer in exactly the format "
                   "the task asks for.")
    assert S.revision_instruction(["a", "b", "a", " ", "c "]) == S.REVISION_HEADER + "- a\n- b\n- c" + S.REVISION_FOOTER
    generic = S.REVISION_HEADER + "- The verifier rejected the answer." + S.REVISION_FOOTER
    for empty in (None, "", "  \n", [], ("",)):
        assert S.revision_instruction(empty) == generic
    # a complete instruction is not wrapped again
    assert S.revision_instruction(one) == one and S.revision_instruction(generic) == generic
    with pytest.raises(TypeError):
        S.revision_instruction(["a", 3])


def test_wording_is_the_teacher_ladders():
    for flags in (("wrong_answer",), ("wrong_answer", "timeout", "wrong_answer"), (), ("forbidden_import:os",),
                  ("some_new_check",), ("truncated",)):
        text = failure_feedback(verdict(*flags))
        assert text.startswith(S.REVISION_HEADER) and text.endswith(S.REVISION_FOOTER)
        assert S.revision_instruction(text) == text
    assert S.revision_instruction([WRONG, SLOW]) == failure_feedback(verdict("wrong_answer", "timeout"))
    assert S.revision_instruction(WRONG) == failure_feedback(verdict("wrong_answer"))
    assert S.revision_instruction(None) == failure_feedback(verdict())


def test_wording_is_the_task_families():
    base = pytest.importorskip("rsi.curriculum.families.base")
    text = base.feedback_text(verdict("wrong_answer", "slow"), {"slow": "Too slow for this family."})
    assert S.revision_instruction(text) == text
    assert S.revision_instruction([base.FLAG_TEXT["wrong_answer"], "Too slow for this family."]) == text


class FakeClient:
    def __init__(self, texts):
        self.texts, self.calls = texts, []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                       messages=None, tools=None):
        text = self.texts[len(self.calls)]
        self.calls.append({"prompt": prompt, "messages": messages})
        return Attempt(
            attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, n_api_calls=1,
            out_tokens=10, wall_s=0.1, gpu_s=0.1, seed=seed)


async def test_training_prompt_is_the_request_the_ladder_sent():
    client = FakeClient(["41", "", "42"])
    flags = {"41": ("wrong_answer", "timeout"), "": ("parse_error",)}

    def verify(task, text):
        return verdict(*flags[text]) if text in flags else verdict().model_copy(update={"passed": True})

    res = await solve(client, TASK, verify, ckpt="c", seed=1, budget_tokens=10**6,
                      policy=LadderPolicy(start_level=3, max_level=3, max_revisions=2))
    assert res.solved and [a.text for a in res.attempts] == ["41", "", "42"]
    first, second, winner = res.attempts
    # inference: each revision request is revision_messages of the answer it revises
    assert client.calls[1]["messages"] == S.revision_messages(TASK.prompt, first.text,
                                                              failure_feedback(res.verdicts[0]))
    assert client.calls[2]["messages"] == S.revision_messages(TASK.prompt, second.text,
                                                              failure_feedback(res.verdicts[1]))
    assert client.calls[2]["messages"][1] == {"role": "assistant", "content": "(no answer)"}
    assert client.calls[1]["messages"] == S.revision_messages(TASK.prompt, "41", [WRONG, SLOW])

    # training: the record of the solved task gives the same conversation as the winning request
    record = {"id": TASK.task_id, "task_prompt": TASK.prompt, "failed_answer": second.text,
              "feedback": failure_feedback(res.verdicts[1]), "solution_answer": winner.text,
              "solution_reasoning": None}
    gen, rev = S.build_srt_examples([record], reasoning_effort="medium")
    assert rev["messages"] == client.calls[2]["messages"] and rev["answer"] == "42"
    assert gen["messages"] == [{"role": "user", "content": client.calls[0]["prompt"]}]


# ---------------------------------------------------------------- examples

RECORDS = [
    {"id": "solved-first-time", "task_prompt": "2+2?", "failed_answer": None, "feedback": None,
     "solution_answer": "4", "solution_reasoning": None},
    {"id": "revised", "task_prompt": "6*7?", "failed_answer": "41", "feedback": "Off by one.",
     "solution_answer": "42", "solution_reasoning": "6*7 = 42"},
    {"id": "revised-again", "task_prompt": "6*7?", "failed_answer": "43", "feedback": ["Too big.", "Off by one."],
     "solution_answer": "42", "solution_reasoning": "6*7 = 42", "weight": 0.5},
    {"task_prompt": "3*3?", "failed_answer": "", "solution_answer": "9"},
]


def test_build_examples_generation_and_revision():
    out = S.build_srt_examples(RECORDS, reasoning_effort="low")
    assert [e["id"] for e in out] == ["solved-first-time:gen", "revised:gen", "revised:rev",
                                      "revised-again:rev", "srt-3:gen", "srt-3:rev"]
    examples = [D.SFTExample.from_dict(e) for e in out]  # every dict is a valid SFT example
    assert all(e.reasoning_effort == "low" for e in examples)
    assert [e.weight for e in examples] == [1.0, 1.0, 1.0, 0.5, 1.0, 1.0]
    by_id = {e.id: e for e in examples}

    gen, rev = by_id["revised:gen"], by_id["revised:rev"]
    assert list(gen.messages) == [{"role": "user", "content": "6*7?"}]
    assert list(rev.messages) == S.revision_messages("6*7?", "41", "Off by one.")
    assert [m["role"] for m in rev.messages] == ["user", "assistant", "user"]
    # both examples train the same target; only the context differs
    assert (gen.answer, gen.reasoning) == (rev.answer, rev.reasoning) == ("42", "6*7 = 42")
    assert gen.target_text() == rev.target_text()
    assert rev.prompt_text() == (
        gen.prompt_text()
        + "<|message_model|><|content_text|>41<|end_message|><|content_model_end_sampling|>"
        + "<|message_user|><|content_text|>" + S.revision_instruction("Off by one.") + "<|end_message|>")
    assert "- Too big.\n- Off by one." in by_id["revised-again:rev"].messages[2]["content"]
    # an empty failed answer and missing feedback use the ladder's stand-ins
    last = by_id["srt-3:rev"]
    assert last.messages[1]["content"] == "(no answer)"
    assert last.messages[2]["content"] == S.revision_instruction(None)
    assert by_id["solved-first-time:gen"].reasoning is None

    # the loss covers exactly the solution in both examples
    special = re.compile(r"(<\|[a-z_0-9]+\|>)")

    def encode(text):
        return [1000 + i if special.fullmatch(p) else ord(p[0]) for i, p in enumerate(special.split(text)) if p]

    for ex in (gen, rev):
        enc = D.encode_example(ex, encode)
        assert enc.n_target == len(encode(ex.target_text())) and enc.labels[:enc.n_prompt] == (-100,) * enc.n_prompt
    assert S.build_srt_examples([], reasoning_effort="low") == []


TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
SOLUTION_TURNS = [
    {"role": "assistant", "content": "", "reasoning_content": "look",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "/a"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "x\ny"},
]


def test_a_tool_episode_is_the_solution_of_both_examples_with_its_tools():
    rec = {"task_prompt": "How many lines has /a?", "solution_answer": "Answer: 2", "solution_reasoning": "two",
           "failed_answer": "Answer: 3", "feedback": "Wrong.", "tools": TOOLS, "solution_turns": SOLUTION_TURNS,
           "id": "tool"}
    gen, rev = (D.SFTExample.from_dict(e) for e in S.build_srt_examples([rec], reasoning_effort="low"))
    assert gen.id == "tool:gen" and rev.id == "tool:rev" and list(gen.tools) == list(rev.tools) == TOOLS
    turns = D.canonical_messages(SOLUTION_TURNS)
    assert list(gen.messages) == [{"role": "user", "content": rec["task_prompt"]}, *turns] and gen.train_turns == "all"
    # the revision conversation the ladder sends at level 3, then the episode the family's loop continues it with
    assert list(rev.messages) == [*S.revision_messages(rec["task_prompt"], "Answer: 3", "Wrong."), *turns]
    assert rev.train_turns == "episode"
    # the loss: the episode's model turn and the final reply in both; never the failed answer or the tool result
    trained = [[t for t, ok in ex.segments() if ok] for ex in (gen, rev)]
    assert trained[0] == trained[1] and len(trained[0]) == 2 and "Answer: 3" not in "".join(trained[1])
    assert trained[0][0].startswith("<|message_model|><|content_thinking|>look") and "x\ny" not in "".join(trained[0])
    assert gen.prompt_text().startswith(D.TOOL_DECLARE) and rev.prompt_text().startswith(D.TOOL_DECLARE)
    # without them the records are what they were
    plain = S.build_srt_examples([{k: v for k, v in rec.items() if k not in ("tools", "solution_turns")}],
                                 reasoning_effort="low")
    assert all("tools" not in e and "train_turns" not in e for e in plain)
    with pytest.raises(ValueError, match="record 0: 'solution_turns' must be a list"):
        S.build_srt_examples([{**rec, "solution_turns": "turns"}], reasoning_effort="low")


@pytest.mark.parametrize("bad, message", [
    ({"task_prompt": "q", "solution_answer": "a", "failed_anwser": "x"}, "record 1: unknown fields"),
    ({"solution_answer": "a"}, "record 1: missing or empty"),
    ({"task_prompt": "q", "solution_answer": ""}, "record 1: missing or empty"),
    ({"task_prompt": "q", "solution_answer": "a", "feedback": "f"}, "record 1: 'feedback' without"),
    ({"task_prompt": "q", "solution_answer": "a", "failed_answer": 3}, "record 1: 'failed_answer'"),
    ({"task_prompt": "q", "solution_answer": "a", "weight": -1}, "record 1: weight"),
    ({"task_prompt": "q", "solution_answer": "a", "failed_answer": "x", "feedback": [1]}, "record 1: feedback"),
])
def test_bad_records_are_rejected_with_their_position(bad, message):
    with pytest.raises(ValueError, match=message):
        S.build_srt_examples([RECORDS[0], bad], reasoning_effort="low")


def test_bad_effort_and_non_object_records():
    with pytest.raises(ValueError, match="record 0"):
        S.build_srt_examples(RECORDS, reasoning_effort="extreme")
    with pytest.raises(TypeError):
        S.build_srt_examples(["text"], reasoning_effort="low")


# ---------------------------------------------------------------- files, CLI, training wrapper

def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_cli_writes_examples_the_sft_trainer_reads(tmp_path, capsys):
    records = _write(tmp_path / "records.jsonl", RECORDS)
    S.main([str(records), str(tmp_path / "sub" / "examples.jsonl"), "--reasoning-effort", "0.5"])
    counts = json.loads(capsys.readouterr().out)
    assert counts == {"n_records": 4, "n_generation": 3, "n_revision": 3,
                      "examples_path": str(tmp_path / "sub" / "examples.jsonl")}
    examples = D.load_examples(tmp_path / "sub" / "examples.jsonl")
    assert len(examples) == 6 and all(e.reasoning_effort == 0.5 for e in examples)
    assert [e.to_dict() for e in examples] == S.build_srt_examples(RECORDS, reasoning_effort=0.5)
    S.main([str(records), str(tmp_path / "named.jsonl")])
    assert all(e.reasoning_effort == "medium" for e in D.load_examples(tmp_path / "named.jsonl"))

    (tmp_path / "bad.jsonl").write_text(json.dumps(RECORDS[0]) + "\n{not json\n")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        S.load_srt_records(tmp_path / "bad.jsonl")
    _write(tmp_path / "bad.jsonl", [RECORDS[0], {"task_prompt": "q"}])
    with pytest.raises(ValueError, match=r"bad\.jsonl: record 1"):
        S.write_srt_examples(tmp_path / "bad.jsonl", tmp_path / "x.jsonl", reasoning_effort="low")
    (tmp_path / "empty.jsonl").write_text("\n")
    with pytest.raises(ValueError, match="no records"):
        S.write_srt_examples(tmp_path / "empty.jsonl", tmp_path / "x.jsonl", reasoning_effort="low")
    assert not (tmp_path / "x.jsonl").exists()


def test_train_srt_runs_sft_on_the_built_examples(tmp_path, monkeypatch):
    from rsi.train import sft

    seen = {}

    def fake_train_sft(examples_path, out_dir, **kw):
        seen.update(kw, examples=D.load_examples(examples_path), out_dir=out_dir)
        return {"kind": "sft", "steps": 7, "loss_last": 0.25, "adapter_sha256": "abc", "servable": True}

    monkeypatch.setattr(sft, "train_sft", fake_train_sft)
    records = _write(tmp_path / "records.jsonl", RECORDS)
    out = tmp_path / "out"
    m = S.train_srt(records, out, reasoning_effort="medium", lr=1e-4, epochs=2, seed=5, init_adapter="/a")
    assert len(seen.pop("examples")) == 6 and seen.pop("out_dir") == out
    assert seen == {"lr": 1e-4, "epochs": 2, "seed": 5, "init_adapter": "/a"}
    assert m["kind"] == "srt" and (m["n_records"], m["n_generation"], m["n_revision"]) == (4, 3, 3)
    assert m["steps"] == 7 and m["loss_last"] == 0.25 and m["adapter_sha256"] == "abc" and m["servable"]
    assert m["examples_path"] == str(out / "srt_examples.jsonl") and m["reasoning_effort"] == "medium"
    assert json.loads((out / "metrics.json").read_text()) == m
