"""SELECT on its own: tool episodes as training examples, and the silent benchmark filter.

The stage runs on hand-made VERIFY output; the tool episodes are produced by the real tool-use
family through `RecordingClient`, so the records SELECT reads are the ones the pipeline writes."""
import asyncio
import json
import os
import random
import re
from pathlib import Path

import pytest

from rsi.curriculum.families import tool_use as tu
from rsi.curriculum.families.testing import tool_call
from rsi.eval import isolation
from rsi.eval.benchmarks import target
from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import SelectInput, StageFailure, State
from rsi.pipeline import select as sel
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import RecordingClient, Runtime, family_attempt
from rsi.pipeline.testing import make_ctx
from rsi.serve.client import Completion, attempt_id_for
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import (
    Attempt,
    Experience,
    InferenceConfig,
    Role,
    Task,
    Verdict,
    content_hash,
    derive_seed,
)
from rsi.train import data as D
from rsi.verify import toolsim

REPO = Path(__file__).resolve().parents[2]
SPECIAL = re.compile(r"(<\|[a-z_0-9]+\|>)")
WORLD = toolsim.World(5)
FILES = sorted(p for p in WORLD.files if p.startswith("/inventory/"))
TOTAL = sum(int(r.split(",")[1]) for p in FILES for r in WORLD.files[p].splitlines()[1:])


def fake_encode(text):
    ids = []
    for piece in SPECIAL.split(text):
        ids += [1000 + sum(piece.encode()) % 997] if SPECIAL.fullmatch(piece) else [ord(c) for c in piece]
    return ids


def episode_script(answer=f"The quantities add up.\nAnswer: {TOTAL}"):
    """Three requests: list the directory, read every file (with a remark), answer."""
    return [{"reasoning": "start with the directory", "tool_calls": [tool_call("list_dir", "call-0", path="/inventory")]},
            {"reasoning": "read them all", "text": "Reading all files.",
             "tool_calls": [tool_call("read_file", f"call-1-{i}", path=p) for i, p in enumerate(FILES)]},
            {"reasoning": "sum the second column", "text": answer}]


class Scripted:
    """A server that answers the requests of one conversation from a script, reasoning included."""

    def __init__(self, script):
        self.script, self.n = script, 0
        self.requests: list[tuple[list[dict], list[dict] | None]] = []  # (messages, tools) of every request

    async def complete_full(self, *, task_id, prompt, config, seed, role, level, ckpt, messages=None, tools=None):
        item = self.script[self.n]
        self.n += 1
        self.requests.append((json.loads(json.dumps(messages)), tools))
        att = Attempt(attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level,
                                                seed=seed),
                      task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=item.get("text", ""),
                      tool_calls=tuple(item.get("tool_calls", ())), n_api_calls=1, out_tokens=50, wall_s=0.1,
                      gpu_s=0.1, seed=seed)
        return Completion(attempt=att, reasoning=item.get("reasoning", ""), finish_reason="stop")


class World:
    """A data root with a `Runtime`, tasks, recorded answers and the candidates VERIFY would hand over."""

    def __init__(self, tmp_path, overrides=()):
        self.root = tmp_path / "data"
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [
            "inference.standard.max_tokens=1000", "inference.standard.max_tool_calls=8",
            "strategy.select.min_experiences=1", *overrides])
        self.config, self.strategy = load_config(conf, str(self.root))
        reg = Registry(self.root)
        self.sv = Services(self.config, reg, ArtifactStore(self.root), StrategyStore(self.root), Lineage(reg))
        self.rt = Runtime.from_services(self.sv, urls=("http://fake/v1",), client_factory=lambda model: None)
        self.sid = self.sv.strategies.put(self.strategy)
        self.rows: list[dict] = []
        self.solved: list[dict] = []
        self.n = 0

    def ctx(self, state=State.SELECT):
        self.n += 1
        return make_ctx(self.root, state, parent="base", strategy_id=self.sid, input_hash=f"h{self.n}")

    def tool_task(self, question="What is the total quantity of all items in stock?"):
        spec = {"type": tu.TYPE, "version": tu.VERSION, "answer_type": "int", "expected": TOTAL,
                "world": {"seed": 5, "value_seed": 5, "generator": toolsim.VERSION}, "question": question}
        task = Task(task_id="tool-" + content_hash(spec), gen=0, domain="tool_use", kind=tu.KIND,
                    prompt=tu.task_prompt(question, "int"), verifier_spec=spec, proposer_ckpt="base", seed=1,
                    novelty=1.0, est_difficulty=0.3)
        self.rt.registry.put(task)
        return task

    def plain_task(self, prompt, kind="deduction"):
        task = Task(task_id="t-" + content_hash(prompt), gen=0, domain="code", kind=kind, prompt=prompt,
                    verifier_spec={"type": "x"}, proposer_ckpt="base", seed=1, novelty=1.0, est_difficulty=0.3)
        self.rt.registry.put(task)
        return task

    def episode(self, task, script, *, seed=7, role=Role.teacher, level=2):
        """One function-calling episode of the real tool-use family, recorded as the stages record it."""
        ctx = self.ctx(State.TEACH)
        self.server = Scripted(script)
        client = RecordingClient(self.rt, ctx, self.server)
        return asyncio.run(family_attempt(self.rt, ctx, client, task, config=self.rt.standard, seed=seed, ckpt="base",
                                          role=role, level=level))

    def answer(self, task, text, *, reasoning="thought about it", seed=3, role=Role.teacher, level=1, **update):
        cfg = self.rt.standard
        att = Attempt(attempt_id=attempt_id_for(task_id=task.task_id, ckpt="base", role=role, config=cfg, level=level,
                                                seed=seed),
                      task_id=task.task_id, ckpt="base", role=role, config=cfg, level=level, text=text, n_api_calls=1,
                      out_tokens=20, wall_s=0.1, gpu_s=0.1, seed=seed).model_copy(update=update)
        if reasoning:
            self.rt.extras.append(0, att.attempt_id, reasoning, "stop")
        self.rt.registry.put(att, gen=0)
        return att

    def candidate(self, task, att, *, p_s=0.0, family="azr"):
        row = {"task_id": task.task_id, "family": family, "domain": task.domain, "kind": task.kind, "p_s": p_s,
               "carried": False, "teacher_cost_tokens": att.out_tokens, "redundancy": 0.0, "student_attempt_ids": [],
               "solution": {"attempt_id": att.attempt_id, "role": att.role.value, "level": att.level,
                            "out_tokens": att.out_tokens}}
        (self.solved if p_s >= 1.0 else self.rows).append(row)
        return row

    def select(self, **extra):
        """SELECT on the candidates so far; `extra` are further keys of VERIFY's candidates file."""
        ctx = self.ctx()
        ref = self.rt.artifacts.put_bytes(json.dumps({"gen": 0, "candidates": self.rows, "solved": self.solved,
                                                      "flagged_families": [], **extra}).encode())
        out = sel.Select(self.rt)(ctx, SelectInput(candidate_refs=(ref,), min_experiences=1))
        summary = json.loads((ctx.work_dir / "select_summary.json").read_text())
        return ctx, out, summary, D.load_examples(self.rt.artifacts.get_path(out.selected_set_ref))


# ------------------------------------------------------------------- tool episodes

def test_a_verified_tool_episode_becomes_one_example_that_trains_every_model_turn(tmp_path):
    w = World(tmp_path)
    task = w.tool_task()
    att = w.episode(task, episode_script())
    assert att.n_api_calls == 3 and len(att.tool_calls) == 1 + len(FILES) and tu.ToolUseFamily().verify_attempt(
        task, att).passed
    w.candidate(task, att, family="tool_use")
    ctx, out, summary, (ex,) = w.select()
    assert (out.n_candidates, out.n_selected, summary["n_tool_trace"]) == (1, 1, 0)
    assert summary["tool_traces"] == {"include": True, "n_rendered": 1, "left_out": {},
                                      "reason": "default: every loss of TRAIN trains on a tool episode with the "
                                                "tools that were offered and every model turn"}
    # the whole episode: the offered tools, both tool-call turns with what the model wrote, every result, the answer
    assert list(ex.tools) == toolsim.TOOL_SPECS and ex.train_turns == "all"
    assert [m["role"] for m in ex.messages] == ["user", "assistant", "tool", "assistant"] + ["tool"] * len(FILES)
    assert ex.messages[0]["content"] == task.prompt and ex.answer == att.text
    first, second = ex.messages[1], ex.messages[3]
    assert first == {"role": "assistant", "content": "", "reasoning_content": "start with the directory",
                     "tool_calls": [{"id": "call-0", "type": "function",
                                     "function": {"name": "list_dir", "arguments": {"path": "/inventory"}}}]}
    assert second["content"] == "Reading all files." and second["reasoning_content"] == "read them all"
    assert [c["function"]["arguments"]["path"] for c in second["tool_calls"]] == FILES
    assert ex.messages[2] == {"role": "tool", "tool_call_id": "call-0", "content": att.tool_calls[0]["content"]}
    assert [m["content"] for m in ex.messages[4:]] == [c["content"] for c in att.tool_calls[1:]]
    # the reasoning of the final turn is that of the request that gave the answer (found by its derived id)
    assert ex.reasoning == "sum the second column"
    # it is the conversation the family's loop sent with its last request (the arguments there are JSON
    # strings, as they came from the server), plus the reasoning of the turns; the same tools were offered
    sent, tools = w.server.requests[-1]
    assert tools == toolsim.TOOL_SPECS and isinstance(sent[1]["tool_calls"][0]["function"]["arguments"], str)
    # the loop sends every earlier turn back with its reasoning (vLLM's renderer keeps it), so the training
    # conversation is exactly what the model saw at sampling time
    assert D.canonical_messages(sent) == list(ex.messages)
    assert ex.prompt_text() == D.render_prompt(sent, ex.reasoning_effort, tools)
    # the loss: three model turns, no tool result, no tool declaration
    enc = D.encode_example(ex, fake_encode)
    in_loss = "".join("1" if t != D.IGNORE_INDEX else "0" for t in enc.labels)
    assert len(re.findall("1+", in_loss)) == 3
    stop, tool = fake_encode(D.END_SAMPLING)[0], fake_encode("<|message_tool|>")[0]
    assert enc.labels.count(stop) == 3 and tool not in enc.labels and enc.input_ids.count(tool) == 1 + len(FILES)
    assert enc.n_prompt == len(fake_encode(D.render_prompt([ex.messages[0]], ex.reasoning_effort, ex.tools)))
    # the record of the experience and the files TRAIN reads carry the same example
    (exp,) = w.rt.registry.iter_records(Experience, 0)
    assert exp.selected and exp.exp_id == ex.id and exp.teacher_attempt_id == att.attempt_id
    assert exp.scores["solution_tokens"] == att.out_tokens == 150
    ((again, meta),) = sel.load_experiences(ctx.work_dir / sel.EXPERIENCES)
    assert again == ex and meta["family"] == "tool_use" and meta["selected"]
    # select.params.include_reasoning: false would drop the reasoning the earlier turns had when the model
    # saw them, so the episode is no longer as sampled: it is left out (review #1, 4810501685)
    bare = World(tmp_path / "bare", ["strategy.select.params={include_reasoning: false}"])
    again_task = bare.tool_task()
    bare.candidate(again_task, bare.episode(again_task, episode_script()), family="tool_use")
    _, _, bare_summary, bare_examples = bare.select()
    assert bare_examples == [] and bare_summary["tool_traces"]["left_out"] == {sel.NOT_AS_SAMPLED: 1}


def test_a_tool_episode_the_student_always_solves_is_kept_for_the_retain_set(tmp_path):
    w = World(tmp_path)
    task, easy = w.tool_task(), w.plain_task("What is 1 + 1?")
    w.candidate(task, w.episode(task, episode_script(), role=Role.student, level=0), p_s=1.0, family="tool_use")
    w.candidate(easy, w.answer(easy, "2", role=Role.student, level=0), p_s=1.0)
    ctx, out, summary, examples = w.select()
    assert examples == [] and summary["n_retain"] == 2 and summary["tool_traces"]["n_rendered"] == 1
    kept = dict((meta["task_id"], ex) for ex, meta in sel.load_experiences(ctx.work_dir / sel.EXPERIENCES))
    assert kept[task.task_id].train_turns == "all" and kept[task.task_id].tools and kept[easy.task_id].tools is None
    assert list(w.rt.registry.iter_records(Experience, 0)) == []


@pytest.mark.parametrize("overrides,include,why", [
    ((), True, "default: every loss of TRAIN"),
    (("strategy.train.params={loss: opsd}",), True, "default: every loss of TRAIN"),
    (("strategy.train.params={loss: srt}",), True, "default: every loss of TRAIN"),
    (("strategy.train.params={loss: grpo}", "strategy.select.params={include_tool_traces: true}"), True,
     "select.params.include_tool_traces is true"),
    (("strategy.train.params={loss: opsd}", "strategy.select.params={include_tool_traces: false}"), False,
     "select.params.include_tool_traces is false"),
])
def test_whether_tool_episodes_are_included_follows_the_strategy_and_is_reported(tmp_path, overrides, include, why):
    w = World(tmp_path, overrides)
    task, other = w.tool_task(), w.plain_task("What is 2 + 2?")
    w.candidate(task, w.episode(task, episode_script()), family="tool_use")
    w.candidate(other, w.answer(other, "4"))
    ctx, out, summary, examples = w.select()
    traces = summary["tool_traces"]
    assert traces["include"] is include and traces["reason"].startswith(why)
    assert out.n_candidates == 2 and out.n_selected == len(examples) == 1 + include
    assert summary["n_tool_trace"] == (0 if include else 1)
    assert traces["left_out"] == ({} if include else {"not included": 1}) and traces["n_rendered"] == int(include)
    # never the bare prompt -> answer pair of a tool task
    assert [ex for ex in examples if ex.messages[0]["content"] == task.prompt and not ex.tools] == []
    assert summary["keep"] == summary["n_tool_trace"] + summary["n_scored_out"] + summary["n_redundant"] \
        + summary["n_over_limit"] + summary["n_selected"]


def test_tool_episodes_are_included_by_default_for_every_loss():
    """Every loss of TRAIN trains on a tool episode with its tools and turns (the srt phase as a
    generation and a revision example, the on-policy rounds through the family's loop), so the
    default does not depend on the loss; an explicit value wins."""
    from rsi.orchestrator.config import load_strategy
    from rsi.pipeline import train

    base = load_strategy(REPO / "configs" / "strategy" / "default.yaml")
    assert "loss" not in base.train.params and "include_tool_traces" not in base.select.params
    assert "target" not in base.select.params and sel.answer_target(base.select.params) == sel.SHORTEST
    for loss in train.LOSSES + train.EXTRA_LOSSES:
        spec = base.model_copy(update={"train": base.train.model_copy(update={"params": {"loss": loss}})})
        include, why = sel.tool_trace_policy(spec)
        assert include is True and why.startswith("default: every loss of TRAIN")
        for value in (True, False):
            forced = spec.model_copy(update={"select": spec.select.model_copy(
                update={"params": {"include_tool_traces": value}})})
            assert sel.tool_trace_policy(forced) == (value, f"select.params.include_tool_traces is {str(value).lower()}")


def test_an_answer_without_tool_calls_to_a_tool_task_declares_the_tools(tmp_path):
    """The server declared the tools to the model whether it called one or not: the example does too."""
    w = World(tmp_path)
    task, plain = w.tool_task(), w.plain_task("What is 3 + 3?")
    att = w.answer(task, f"I know this one.\nAnswer: {TOTAL}")
    w.candidate(task, att, family="tool_use")
    w.candidate(plain, w.answer(plain, "6"))
    _, _, summary, examples = w.select()
    by_prompt = {ex.messages[0]["content"]: ex for ex in examples}
    ex = by_prompt[task.prompt]
    assert list(ex.tools) == toolsim.TOOL_SPECS and ex.messages == ({"role": "user", "content": task.prompt},)
    assert ex.train_turns == "last" and ex.answer == att.text
    assert ex.prompt_text().startswith(D.TOOL_DECLARE) and by_prompt[plain.prompt].tools is None
    assert summary["n_tool_trace"] == 0 and summary["tool_traces"]["n_rendered"] == 0
    # the family's loop answered without a call: the reasoning is that of its request (stored under that id)
    loop = World(tmp_path / "loop")
    looped = loop.tool_task()
    att = loop.episode(looped, [{"reasoning": "no tool needed", "text": f"Answer: {TOTAL}"}])
    assert not att.tool_calls and loop.rt.extras.load(0, [att.attempt_id]) == {}
    loop.candidate(looped, att, family="tool_use")
    (direct,) = loop.select()[3]
    assert direct.reasoning == "no tool needed" and list(direct.tools) == toolsim.TOOL_SPECS and not direct.messages[1:]
    # ... also with tool episodes left out: it is no episode
    off = World(tmp_path / "off", ["strategy.select.params={include_tool_traces: false}"])
    again = off.tool_task()
    off.candidate(again, off.answer(again, f"Answer: {TOTAL}"), family="tool_use")
    (kept,) = off.select()[3]
    assert list(kept.tools) == toolsim.TOOL_SPECS


class Pools:
    """Tasks with several verified answers, and the attempt sets VERIFY names next to its candidates."""

    def __init__(self, w, n_tasks=6, flaky=()):
        self.w, self.student, self.teacher, self.recheck_failed = w, {"attempts": {}, "passed": {}}, {}, []
        self.tasks, self.shortest, self.answers = [], {}, {}
        for i in range(n_tasks):
            task = w.plain_task(f"Question {i}: how many lighthouses stand on island number {7 * i + 3}?")
            # student samples: right (30 tokens), wrong, right (20 tokens), right (40 tokens); the teacher's winner
            atts = [w.answer(task, f"right {i}.{k}" + (" flaky" if (i, k) in flaky else ""), seed=100 + k,
                             role=Role.student, level=0, out_tokens=n)
                    for k, n in enumerate((30, 25, 20, 40))]
            passed = [True, False, True, True]
            winner = w.answer(task, f"right {i}.teacher", seed=200, role=Role.teacher, level=2, out_tokens=60)
            self.student["attempts"][task.task_id] = [a.attempt_id for a in atts]
            self.student["passed"][task.task_id] = passed
            self.teacher[task.task_id] = {"winner": winner.attempt_id}
            self.shortest[task.task_id] = atts[2]
            self.answers[task.task_id] = [atts[0], atts[2], atts[3], winner]  # the verified ones
            w.candidate(task, atts[2], p_s=0.75, family="azr")
            w.rows[-1]["student_attempt_ids"] = self.student["attempts"][task.task_id]
            self.tasks.append(task)

    def refs(self):
        art = self.w.rt.artifacts
        return {"student_attempt_set_ref": art.put_bytes(json.dumps(self.student).encode()),
                "teacher_attempt_set_ref": art.put_bytes(json.dumps({"results": self.teacher}).encode()),
                "recheck_failed": self.recheck_failed}


def test_target_any_draws_a_verified_answer_by_stage_seed_and_task(tmp_path):
    w = World(tmp_path, ["strategy.select.params={target: any, max_similarity: 1.0}"])
    pools = Pools(w, flaky={(1, 0)})  # the first answer of task 1 passed once and fails a second verification
    checked = []

    def verify(task, text, attempt_id=""):  # the second verification of SELECT; "flaky" answers fail it
        checked.append(attempt_id)
        return Verdict(attempt_id=attempt_id, passed=text.startswith("right") and "flaky" not in text,
                       verifier_id="t", verifier_version="1", evidence_hash=content_hash(text))

    w.rt.verify = verify
    # one task's 40-token answer failed VERIFY's recheck: it is no candidate
    t0, t1 = pools.tasks[0].task_id, pools.tasks[1].task_id
    pools.recheck_failed.append(pools.answers[t0][2].attempt_id)
    flaky = pools.answers[t1][0]
    ctx, out, summary, examples = w.select(**pools.refs())
    exps = {e.task_id: e for e in w.rt.registry.iter_records(Experience, 0)}
    chosen = {tid: e.teacher_attempt_id for tid, e in exps.items()}
    assert out.n_selected == len(examples) == 6
    for task in pools.tasks:
        tid = task.task_id
        pool = sorted(a.attempt_id for a in pools.answers[tid] if a.attempt_id not in pools.recheck_failed)
        order = list(pool)
        random.Random(derive_seed(ctx.seed, "select-target", tid)).shuffle(order)
        if tid == t1:
            order = [a for a in order if a != flaky.attempt_id]  # failed its second verification
        want = order[0]
        assert chosen[tid] == want
        att = w.rt.registry.get(Attempt, want)
        e = exps[tid]
        assert e.exp_id == content_hash([tid, want, ctx.input_hash]) and e.scores["solution_tokens"] == att.out_tokens
        assert e.scores["from_student"] == float(att.role == Role.student)
        ex = next(x for x in examples if x.id == e.exp_id)
        assert ex.answer == att.text and ex.reasoning == "thought about it"
    assert pools.answers[t0][2].attempt_id not in chosen.values() and flaky.attempt_id not in chosen.values()
    # the shortest answer passed twice in VERIFY; every other one that was drawn was verified again here
    shortest = {a.attempt_id for a in pools.shortest.values()}
    assert not shortest & set(checked) and set(chosen.values()) - shortest <= set(checked)
    assert summary["target"] == {"mode": "any", "n_tasks": 6, "n_verified_answers": 23,
                                 "n_not_shortest": sum(c not in shortest for c in chosen.values()),
                                 "n_rechecked": len(checked), "n_recheck_failed": int(flaky.attempt_id in checked)}
    assert summary["target"]["n_not_shortest"] >= 3  # a draw, not the shortest answer in disguise
    # experiences.jsonl keeps the length of the shortest answer for the brevity score
    for ex, meta in sel.load_experiences(ctx.work_dir / sel.EXPERIENCES):
        assert meta["shortest_tokens"] == 20 and meta["solved_by"] == w.rt.registry.get(
            Attempt, exps[meta["task_id"]].teacher_attempt_id).role.value
    # the draw depends on the stage seed and the task only: another input, the rows in another order
    w.rows.reverse()
    _, _, again, _ = w.select(**pools.refs())
    assert {e.task_id: e.teacher_attempt_id for e in w.rt.registry.iter_records(Experience, 0)} == chosen
    assert again["target"]["n_not_shortest"] == summary["target"]["n_not_shortest"]


def test_target_shortest_is_the_default_and_unchanged(tmp_path):
    outs = []
    for name, params in (("default", ()), ("explicit", ("strategy.select.params={target: shortest}",))):
        w = World(tmp_path / name, params)
        pools = Pools(w, n_tasks=3)
        w.rt.verify = lambda *a, **k: pytest.fail("target shortest verifies nothing again")
        ctx, out, summary, _ = w.select(**pools.refs())
        assert "target" not in summary
        assert {e.task_id: e.teacher_attempt_id for e in w.rt.registry.iter_records(Experience, 0)} == \
            {tid: att.attempt_id for tid, att in pools.shortest.items()}
        outs.append((w.rt.artifacts.get_bytes(out.selected_set_ref), (ctx.work_dir / sel.EXPERIENCES).read_bytes()))
    assert outs[0] == outs[1]


def test_bad_targets_and_missing_attempt_sets_are_named(tmp_path):
    w = World(tmp_path, ["strategy.select.params={target: random}"])
    Pools(w, n_tasks=1)
    with pytest.raises(StageFailure, match="select.params.target: expected one of shortest, any, got 'random'"):
        w.select()
    w = World(tmp_path / "any", ["strategy.select.params={target: any}"])
    Pools(w, n_tasks=1)
    with pytest.raises(StageFailure, match="target=any needs the attempt sets VERIFY names"):
        w.select()
    # a task carried over from the unsolved pool has one verified answer: the teacher's winner
    w = World(tmp_path / "carried", ["strategy.select.params={target: any}"])
    pools = Pools(w, n_tasks=2)
    w.rows[0]["carried"] = True
    w.rt.verify = lambda *a, **k: Verdict(attempt_id="x", passed=True, verifier_id="t", verifier_version="1",
                                          evidence_hash="e")
    w.select(**pools.refs())
    chosen = {e.task_id: e.teacher_attempt_id for e in w.rt.registry.iter_records(Experience, 0)}
    assert chosen[pools.tasks[0].task_id] == pools.shortest[pools.tasks[0].task_id].attempt_id


def test_include_tool_traces_must_be_a_boolean(tmp_path):
    w = World(tmp_path, ["strategy.select.params={include_tool_traces: sometimes}"])
    with pytest.raises(StageFailure, match="include_tool_traces: expected true or false"):
        w.select()


def test_traces_that_cannot_be_rendered_faithfully_are_left_out_with_the_reason(tmp_path):
    w = World(tmp_path)
    task = w.tool_task()
    good = w.episode(task, episode_script())
    cases = {
        # the server's raw tool calls of a single request: nothing was executed
        "not a trace of executed tool calls": (tool_call("list_dir", path="/inventory"),),
        # a trace edited after the fact (here: a call id used twice) no longer matches the digests the loop
        # recorded of what it sent; the renderer's own refusal of such a trace is tested in test_train_data
        sel.NOT_AS_SAMPLED: tuple({**c, "id": "same"} for c in good.tool_calls),
    }
    for i, (why, trace) in enumerate(cases.items()):
        t = w.tool_task(f"Question number {i}: what is the total quantity of all items?")
        w.candidate(t, w.answer(t, f"Answer: {TOTAL}", seed=10 + i, tool_calls=trace), family="tool_use")
    # a family whose tools are not known here
    foreign = w.plain_task("Use your tools to add 2 and 3.", kind="sum")
    w.candidate(foreign, w.answer(foreign, "5", tool_calls=tuple(good.tool_calls[:1])), family="sums")
    ctx, out, summary, examples = w.select()
    assert examples == [] and summary["n_tool_trace"] == 3 and list(w.rt.registry.iter_records(Experience, 0)) == []
    assert summary["tool_traces"]["left_out"] == {**dict.fromkeys(cases, 1),
                                                  "the tools offered by family sums are not known": 1}


def test_offered_tools_and_the_final_request_of_an_episode(tmp_path, monkeypatch):
    from rsi.curriculum import registry

    assert sel.offered_tools("tool_use") == tuple(toolsim.TOOL_SPECS) and sel.offered_tools("azr") is None
    assert sel.offered_tools("no-such-family") is None

    class Own:
        name, kinds, tool_specs = "own", ("own",), [{"type": "function", "function": {"name": "f"}}]

    monkeypatch.setitem(registry.FAMILIES, "own", Own())
    assert sel.offered_tools("own") == ({"type": "function", "function": {"name": "f"}},)
    # the request that gave the final answer has the id the family's loop gave it; a missing turn record: None
    w = World(tmp_path)
    task = w.tool_task()
    att = w.episode(task, episode_script())
    turns = [w.rt.registry.get(Attempt, i) for i in dict.fromkeys(c["attempt_id"] for c in att.tool_calls)]
    final = w.rt.registry.get(Attempt, sel.final_turn_id(att, turns))
    assert final.text == att.text and final.task_id == f"{task.task_id}/turn2" and final.config.max_tokens == 900
    assert sel.final_turn_id(att, [turns[0], None]) is None
    # an episode whose requests were never recorded cannot be rebuilt as the model saw it (its turns had
    # text and reasoning): it is left out rather than trained without them
    lone = att.model_copy(update={"attempt_id": "lone", "tool_calls": tuple(
        {**c, "attempt_id": "gone-" + c["attempt_id"]} for c in att.tool_calls)})
    eps = sel._Episodes(w.rt, [lone])
    why, cand = eps.build(lone, sel.Candidate(task.task_id, task.prompt, lone.text, "r", 150, 1.0, 0.0, "tool_use",
                                               tu.KIND), {})
    assert why == sel.NOT_AS_SAMPLED and cand is None


@pytest.mark.parametrize("overrides,n_selected", [
    ((), 4),
    (("strategy.select.params={fraction: 0.5}",), 2),
    (("strategy.select.params={fraction: 0.5, max_examples: 1}",), 1),
    # with gradient selection TRAIN cuts by the gradient score: SELECT hands over everything
    (("strategy.select.params={fraction: 0.5, max_examples: 1, gradient_mode: lora}",), 4),
])
def test_the_size_cut_is_selects_only_without_gradient_selection(tmp_path, overrides, n_selected):
    w = World(tmp_path, overrides)
    for i, word in enumerate(("apples", "harbours", "violins", "glaciers")):
        task = w.plain_task(f"How many {word} are listed in table {i}? Reply with the number.")
        w.candidate(task, w.answer(task, str(i + 2), seed=30 + i), p_s=0.25 * i)
    _, out, summary, examples = w.select()
    assert out.n_candidates == 4 and out.n_selected == len(examples) == n_selected
    assert summary["n_over_limit"] == 4 - n_selected
    # best frontier score first (lowest student pass rate), whatever is cut
    assert [ex.answer for ex in examples] == ["2", "3", "4", "5"][:n_selected]


# ------------------------------------------------------------------- benchmark items stay out

class NearIndex:
    """Stands in for the index of the benchmarks: a text that holds the marker is 'near' an item."""

    def __init__(self, marker):
        self.marker, self.seen = marker, []

    def is_near(self, text, **kw):
        self.seen.append(text)
        return self.marker in text


def bench_world(tmp_path, monkeypatch, marker="LEAKED-ITEM"):
    bench, home = tmp_path / "bench", tmp_path / "evalbox"
    (bench / "some_benchmark").mkdir(parents=True)
    (home / isolation.DROP).mkdir(parents=True)
    monkeypatch.setenv("RSI_BENCH_ROOT", str(bench))
    monkeypatch.setenv("RSI_EVAL_HOME", str(home))
    index = NearIndex(marker)
    monkeypatch.setattr(target, "training_index", lambda root=None, **kw: index)
    w = World(tmp_path)
    tasks = {name: w.plain_task(prompt) for name, prompt in {
        "clean": "What is 3 + 4? Reply with the number.", "leak": f"{marker}: what does f(2) return?",
        "leak_in_answer": "Write the first line of a well-known test.",
        "easy_leak": f"{marker} once more, an easy one."}.items()}
    answers = {"clean": "7", "leak": "4", "leak_in_answer": f"{marker} begins like this", "easy_leak": "yes"}
    for i, (name, task) in enumerate(tasks.items()):
        w.candidate(task, w.answer(task, answers[name], seed=20 + i), p_s=1.0 if name == "easy_leak" else 0.0)
    return w, tasks, index, home


def test_near_duplicates_of_benchmark_items_are_dropped_without_a_trace(tmp_path, monkeypatch):
    w, tasks, index, home = bench_world(tmp_path, monkeypatch)
    ctx, out, summary, examples = w.select()
    # checked on the text that would be trained on: prompt, answer and reasoning
    assert f"{tasks['leak_in_answer'].prompt}\nLEAKED-ITEM begins like this\nthought about it" in index.seen
    assert [ex.answer for ex in examples] == ["7"] and (out.n_candidates, out.n_selected) == (3, 1)
    # the dropped tasks are in none of the stage's files and have no experience record ...
    dropped = {tasks[n].task_id for n in ("leak", "leak_in_answer", "easy_leak")}
    assert [e.task_id for e in w.rt.registry.iter_records(Experience, 0)] == [tasks["clean"].task_id]
    written = {p.name: p.read_text() for p in ctx.work_dir.iterdir()}
    assert set(written) == {"experiences.jsonl", "proposer_examples.jsonl", "proposals.jsonl", "select_summary.json"}
    for text in (*written.values(), w.rt.artifacts.get_bytes(out.selected_set_ref).decode()):
        assert "LEAKED-ITEM" not in text and not any(tid in text for tid in dropped)
    # ... and no count of them: the summary has the fields it always has, and the two are among the redundant
    assert summary["n_redundant"] == 2 and summary["n_retain"] == 0 and summary["labels"]["student_failed"] == 1
    assert summary["keep"] == summary["n_tool_trace"] + summary["n_scored_out"] + summary["n_redundant"] \
        + summary["n_over_limit"] + summary["n_selected"]
    assert not any(word in key for key in summary for word in ("bench", "leak", "filter", "dropped", "near"))
    # the count is where only the evaluation side reads it
    (note,) = (home / isolation.DROP).iterdir()
    assert json.loads(note.read_text()) | {"at": 0} == {"at": 0, "n_in": 4, "n_dropped": 3}


def test_without_benchmark_data_nothing_is_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(target, "training_index", lambda *a, **kw: pytest.fail("no benchmark data: no index"))
    for bench in (None, tmp_path / "missing", tmp_path / "empty"):
        if bench is not None:
            monkeypatch.setenv("RSI_BENCH_ROOT", str(bench))
            (tmp_path / "empty").mkdir(exist_ok=True)
        assert not os.path.exists(os.environ["RSI_BENCH_ROOT"]) or not os.listdir(os.environ["RSI_BENCH_ROOT"])
        w = World(tmp_path / f"w-{bench.name if bench else 'default'}")
        task = w.plain_task("LEAKED-ITEM: what does f(2) return?")
        w.candidate(task, w.answer(task, "4"))
        assert [ex.answer for ex in w.select()[3]] == ["4"]
    assert sel.trainable([], text_of=str) == []


TOPICS = ("lighthouse keepers trimming copper wicks", "beekeepers weighing heather honey",
          "ferry pilots charting tidal channels", "weavers dyeing indigo linen")


def bench_statement(i: int) -> str:
    return (f"Item {i} about {TOPICS[i % len(TOPICS)]}: a register lists {i + 4} sacks holding {9 * i + 13} grams "
            f"each and {i + 6} jars holding {17 * i + 5} grams each; give the total after discarding the "
            f"{i % 5 + 2} lightest sacks from shelf number {700 + i}.")


@pytest.fixture
def user_benchmark(tmp_path, monkeypatch):
    """A user benchmark registered from a spec file outside any bench root (as RSI_BENCHMARK_PLUGINS
    or a plug-in module registers one); the bench root does not exist."""
    import yaml

    from rsi.eval.benchmarks import plugins

    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "no-bench-root"))
    src = tmp_path / "src_mine"
    src.mkdir()
    (src / "items.jsonl").write_text("".join(json.dumps({"id": f"q{i}", "prompt": bench_statement(i),
                                                         "answer": 5000 + i}) + "\n" for i in range(60)))
    (src / "mine.yaml").write_text(yaml.safe_dump({"name": "mine", "format": "exact", "data": "items.jsonl",
                                                   "canary": "MINE-CANARY-4b1e77d2-never-train"}))
    plugins.reset()
    plugins.register_spec(src / "mine.yaml")
    yield plugins
    plugins.reset()


def test_registered_user_benchmarks_are_covered_without_a_bench_root(tmp_path, monkeypatch, user_benchmark):
    calls = []
    real = target.training_index
    monkeypatch.setattr(target, "training_index", lambda root=None, **kw: calls.append(root) or real(root, **kw))
    assert not os.path.exists(os.environ["RSI_BENCH_ROOT"]) and user_benchmark.user_benchmarks() == ["mine"]
    w = World(tmp_path / "w")
    rows = {"clean": ("How many sheep graze on the two hills together? Reply with the number.", "11"),
            "copy": (f"Solve this: {bench_statement(7)}", "5007"),
            "canary": ("Name the colour of the sky.", "Blue. mine-canary-4b1e 77d2-never-train")}
    tasks = {}
    for i, (name, (prompt, answer)) in enumerate(rows.items()):
        tasks[name] = w.plain_task(prompt)
        w.candidate(tasks[name], w.answer(tasks[name], answer, seed=40 + i))
    ctx, out, summary, examples = w.select()
    assert calls and [ex.answer for ex in examples] == ["11"] and (out.n_candidates, out.n_selected) == (3, 1)
    assert [e.task_id for e in w.rt.registry.iter_records(Experience, 0)] == [tasks["clean"].task_id]
    written = [p.read_text() for p in ctx.work_dir.iterdir()] + [w.rt.artifacts.get_bytes(out.selected_set_ref).decode()]
    assert not any(tasks[n].task_id in text for text in written for n in ("copy", "canary"))
    assert summary["n_redundant"] == 2 and not any(word in key for key in summary for word in ("bench", "filter"))
    # without the registration (and still no bench root) there is nothing to check against: no index at all
    user_benchmark.reset()
    calls.clear()
    again = World(tmp_path / "again")
    task = again.plain_task(f"Solve this: {bench_statement(7)}")
    again.candidate(task, again.answer(task, "5007"))
    assert [ex.answer for ex in again.select()[3]] == ["5007"] and calls == []


def proposal(w, i, text, reasoning):
    """A recorded proposal call with its reasoning (role and kind do not matter to SELECT)."""
    cfg = w.rt.standard
    att = Attempt(attempt_id=attempt_id_for(task_id=f"propose/{i}", ckpt="base", role=Role.student, config=cfg,
                                            level=0, seed=i),
                  task_id=f"propose/{i}", ckpt="base", role=Role.student, config=cfg, level=0, text=text,
                  n_api_calls=1, out_tokens=30, wall_s=0.1, gpu_s=0.1, seed=i)
    w.rt.extras.append(0, att.attempt_id, reasoning, "stop")
    w.rt.registry.put(att, gen=0)
    return att


def test_the_proposers_examples_pass_the_same_silent_benchmark_check(tmp_path, monkeypatch, user_benchmark):
    """Review 4810501653: a string removed on the solver side stayed in proposer_examples.jsonl."""
    w = World(tmp_path / "w")
    canary = "MINE-CANARY-4b1e77d2-never-train"
    shown = {"clean": ("### Program\ndef f(x):\n    return x * 3 + 1\n### Input\n4", "tripled, then one more"),
             "canary": (f"### Program\ndef f(x):\n    return x  # {canary}\n### Input\n2", "kept it simple"),
             "copied": ("### Program\ndef f(x):\n    return x - 1\n### Input\n9", f"Like this: {bench_statement(7)}")}
    records, prompts, atts = [], {}, {}
    for i, (name, (text, why)) in enumerate(shown.items()):
        task = w.plain_task(f"Proposed task {name}: what does f return?")
        w.candidate(task, w.answer(task, str(i), seed=60 + i))  # p_S 0 and solved: reward 1 > 0.2
        atts[name] = proposal(w, i, text, why)
        records.append({"family": "azr", "index": i, "attempt_id": atts[name].attempt_id, "status": "accepted",
                        "task_ids": [task.task_id], "redundancy": 0.0})
        prompts[atts[name].attempt_id] = [{"role": "user", "content": "Write ONE new function and an input."}]
    leak = w.plain_task("Name the colour of the sky.")  # the same canary on the solver side
    w.candidate(leak, w.answer(leak, f"Blue. {canary}", seed=70))
    task_set = {"round": 0, "records": records, "prompts_ref": w.rt.artifacts.put_bytes(json.dumps(prompts).encode())}
    ctx, out, summary, examples = w.select(task_set_ref=w.rt.artifacts.put_bytes(json.dumps(task_set).encode()))
    assert len(examples) == 3 and not any(canary in ex.answer for ex in examples)
    # the trainer's own loader reads the proposer's examples: only the clean proposal is in them
    (kept,) = D.load_examples(ctx.work_dir / sel.PROPOSER_EXAMPLES)
    assert kept.id == f"proposal:{atts['clean'].attempt_id}" and kept.reasoning == "tripled, then one more"
    selected = w.rt.artifacts.get_bytes(out.selected_set_ref).decode()
    for text in [p.read_text() for p in ctx.work_dir.iterdir()] + [selected]:
        assert canary.lower() not in text.lower() and bench_statement(7)[:40] not in text and leak.task_id not in text
    # silent: every proposal above the threshold is "rewarded" alike, and nothing names the check
    proposals = [json.loads(line) for line in (ctx.work_dir / sel.PROPOSALS).read_text().splitlines()]
    assert [p["rewarded"] for p in proposals] == [True] * 3 and summary["n_proposer_examples"] == 1
    assert not any(word in key for key in summary for word in ("bench", "filter", "leak", "dropped", "canary"))


def test_reasoning_and_tool_turns_are_checked_like_prompt_and_answer(tmp_path, monkeypatch):
    w, tasks, index, home = bench_world(tmp_path, monkeypatch)
    quiet = w.plain_task("What is 2 + 2? Reply with the number.")
    w.candidate(quiet, w.answer(quiet, "4", reasoning="as LEAKED-ITEM puts it", seed=31))
    tool = w.tool_task()
    script = episode_script()
    script[1] = {**script[1], "reasoning": "LEAKED-ITEM says: read them all"}  # a turn in the middle of the episode
    w.candidate(tool, w.episode(tool, script), family="tool_use")
    ctx, out, summary, examples = w.select()
    assert [ex.answer for ex in examples] == ["7"] and summary["n_redundant"] == 4
    assert any("LEAKED-ITEM says: read them all" in t and t.startswith(tool.prompt) for t in index.seen)
    for text in [p.read_text() for p in ctx.work_dir.iterdir()]:
        assert "LEAKED-ITEM" not in text and quiet.task_id not in text and tool.task_id not in text
    # every text a training example holds, in order
    ex = D.SFTExample(messages=({"role": "user", "content": "q"}, {"role": "assistant", "content": "a1",
                                                                  "reasoning_content": "r1", "tool_calls": [
                                                                      {"id": "c", "type": "function", "function": {
                                                                          "name": "read_file",
                                                                          "arguments": {"path": "/x"}}}]},
                                {"role": "tool", "tool_call_id": "c", "content": "result"}),
                      answer="final", reasoning="why", tools=toolsim.TOOL_SPECS, train_turns="all")
    assert sel.trained_text(ex).split("\n") == ["q", "a1", "r1", "read_file", "/x", "result", "final", "why"]


def test_a_benchmark_that_cannot_be_covered_stops_select(tmp_path, monkeypatch):
    w, *_ = bench_world(tmp_path, monkeypatch)

    def unavailable(root=None, **kw):
        raise target.FilterUnavailable("benchmark 'mine' is registered but cannot be read here")

    monkeypatch.setattr(target, "training_index", unavailable)
    with pytest.raises(StageFailure, match="cannot check the training examples against the benchmarks.*'mine'"):
        w.select()
    assert list(w.rt.registry.iter_records(Experience, 0)) == []


JA_ITEMS = ["配送予定日の変更手順を教えてください。",
            "注文番号ＡＢ１２３４５の配送先住所を、東京都新宿区西新宿二丁目に変更したいのですが、どのような手続きが必要ですか。",
            "パスワードを忘れてしまい、ログインできません。登録済みのメールアドレスに再設定用のリンクを送ってもらうことはできますか。"]


def test_japanese_items_are_kept_out_of_solver_and_proposer_examples_by_the_installed_index(tmp_path, monkeypatch):
    """Review 4810811449 at SELECT: a Japanese benchmark, installed by the admin import (keyed hashed
    index, not registered here), copied exactly into a solver's prompt, in other widths and kana into
    a solver's answer, and into the PROMPT of a proposer example (what the proposer was shown)."""
    import yaml

    from rsi.eval.benchmarks import plugins

    bench, src = tmp_path / "bench", tmp_path / "src_ja"
    monkeypatch.setenv("RSI_BENCH_ROOT", str(bench))
    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    src.mkdir()
    (src / "items.jsonl").write_text("".join(json.dumps({"id": f"q{i}", "prompt": p, "answer": i}, ensure_ascii=False)
                                             + "\n" for i, p in enumerate(JA_ITEMS)), encoding="utf-8")
    (src / "ja.yaml").write_text(yaml.safe_dump({"name": "ja", "format": "exact", "data": "items.jsonl"}))
    plugins.reset()
    plugins.install(plugins.load_spec(src / "ja.yaml"), src / "items.jsonl", bench)
    plugins.reset()
    try:
        w = World(tmp_path / "w")
        wide = JA_ITEMS[1].translate({ord(c): ord(c) - 0xFEE0 for c in "ＡＢ１２３４５"}).replace("パスワード", "ぱすわーど")
        rows = {"clean": ("一から十までの整数の和を求めてください。", "55"),
                "exact": (JA_ITEMS[0], "マイページから変更できます。"),
                "variant": ("次の問い合わせへの返答を書いてください。", f"了解です。{wide}への返答は以下の通りです。")}
        tasks = {}
        for i, (name, (prompt, answer)) in enumerate(rows.items()):
            tasks[name] = w.plain_task(prompt)
            w.candidate(tasks[name], w.answer(tasks[name], answer, seed=80 + i))
        records, prompts, atts = [], {}, {}
        shown = {"clean": "注文の確認方法を説明する問題を一つ作ってください。",
                 "quoted": "次の文に似た問題を作ってください：" + JA_ITEMS[2].replace("。", "．")}
        for i, (name, prompt) in enumerate(shown.items()):
            atts[name] = proposal(w, 90 + i, f"### Program\ndef f(x):\n    return x + {i}\n### Input\n1", "ok")
            task = w.plain_task(f"Proposed task {name}: what does f return?")
            w.candidate(task, w.answer(task, str(i), seed=95 + i))
            records.append({"family": "azr", "index": i, "attempt_id": atts[name].attempt_id, "status": "accepted",
                            "task_ids": [task.task_id], "redundancy": 0.0})
            prompts[atts[name].attempt_id] = [{"role": "user", "content": prompt}]
        task_set = {"round": 0, "records": records,
                    "prompts_ref": w.rt.artifacts.put_bytes(json.dumps(prompts, ensure_ascii=False).encode())}
        ctx, _, _, examples = w.select(task_set_ref=w.rt.artifacts.put_bytes(json.dumps(task_set).encode()))
        kept = {ex.messages[0]["content"] for ex in examples}
        assert rows["clean"][0] in kept and rows["exact"][0] not in kept and rows["variant"][0] not in kept
        (proposer,) = D.load_examples(ctx.work_dir / sel.PROPOSER_EXAMPLES)
        assert proposer.id == f"proposal:{atts['clean'].attempt_id}"
        for text in [p.read_text(encoding="utf-8") for p in ctx.work_dir.iterdir()]:
            assert "配送予定日" not in text and "西新宿" not in text and "再設定用" not in text
    finally:
        plugins.reset()


def test_a_teacher_revision_is_trained_in_the_conversation_it_was_written_in(tmp_path):
    """A revision (ladder L3) answered the task, its failed answer and the verifier's feedback; its reasoning
    refers to that feedback ("the previous answer did not pass ..."). It becomes an example of that conversation
    whose loss covers the revision only - never an answer to the bare task. Found on the COST experiment."""
    from rsi.pipeline.runtime import family_for

    w = World(tmp_path)

    def verify(task, text, attempt_id=""):
        return Verdict(attempt_id=attempt_id, passed=text.startswith("right"), verifier_id="t", verifier_version="1",
                       evidence_hash=content_hash(text), flags=() if text.startswith("right") else ("wrong_answer",))

    w.rt.verify = verify
    task = w.plain_task("Question: how many lighthouses stand on island number 3?")
    parent = w.answer(task, "wrong 2", seed=1, level=2)
    rev = w.answer(task, "right 3", seed=2, level=3, reasoning="The previous answer did not pass; recount: 3.")
    w.candidate(task, rev)["solution"]["revision_of"] = parent.attempt_id
    # one whose revised answer passes now cannot be rebuilt, nor can a search revision (L4): left out, counted
    t2 = w.plain_task("Question: how many lighthouses stand on island number 10?")
    p2, r2 = w.answer(t2, "right 10", seed=1, level=2), w.answer(t2, "right 10.", seed=2, level=3)
    w.candidate(t2, r2)["solution"]["revision_of"] = p2.attempt_id
    t3 = w.plain_task("Question: how many lighthouses stand on island number 17?")
    p3, r3 = w.answer(t3, "wrong 16", seed=1, level=2), w.answer(t3, "right 17", seed=2, level=4)
    w.candidate(t3, r3)["solution"]["revision_of"] = p3.attempt_id
    ctx, out, summary, examples = w.select()
    (ex,) = examples
    feedback = family_for(task).feedback(verify(task, parent.text, parent.attempt_id))
    assert [m["role"] for m in ex.messages] == ["user", "assistant", "user"] and ex.train_turns == "last"
    assert ex.messages[0]["content"] == task.prompt and ex.messages[1]["content"] == "wrong 2"
    assert ex.messages[2]["content"] == feedback and "did not pass" in feedback
    assert ex.answer == "right 3" and ex.reasoning.startswith("The previous answer did not pass")
    assert summary["revisions"] == {"n_in_conversation": 1, "n_selected": 1}
    assert summary["tool_traces"]["left_out"] == {"a revision of an answer that passes now": 1,
                                                  "a search revision (its chain of turns is not rebuilt)": 1}
    assert summary["tool_traces"]["n_rendered"] == 0
    # rendered as the server rendered the revision request; the loss starts after the feedback turn
    sent = [{"role": "user", "content": task.prompt}, {"role": "assistant", "content": "wrong 2"},
            {"role": "user", "content": feedback}]
    assert ex.prompt_text() == D.render_prompt(sent, ex.reasoning_effort, None)
    enc = D.encode_example(ex, fake_encode)
    assert enc.n_prompt == len(fake_encode(ex.prompt_text())) and enc.n_prompt < len(enc.input_ids)


def test_verify_names_the_answer_a_teacher_revision_revised():
    from rsi.pipeline.verify import UNKNOWN_PARENT, _solution, revised

    res = {"attempts": ["a", "b", "c"], "revision_of": [None, None, "b"]}
    assert revised(res, "c", 3) == "b" and revised(res, "a", 2) is None and revised(None, "c", 3) is None
    assert revised({"attempts": ["a", "c"]}, "c", 3) == UNKNOWN_PARENT  # a ladder run before revision_of
    assert revised({"attempts": ["a", "c"]}, "c", 2) is None
    att = Attempt(attempt_id="c", task_id="t", ckpt="base", role=Role.teacher, config=InferenceConfig(reasoning_effort=0.7, max_tokens=100), level=3,
                  text="x", n_api_calls=1, out_tokens=5, wall_s=0.1, gpu_s=0.1, seed=1)
    assert _solution(att, "b")["revision_of"] == "b" and "revision_of" not in _solution(att)
