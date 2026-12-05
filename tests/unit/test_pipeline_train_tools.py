"""TRAIN on tool-use experiences: the samples of the on-policy rounds go through the family's
function-calling loop, and OPSD, GRPO and SRT records carry the offered tools and every model turn.

The model is a scripted fake that plays the loop; the tool simulator, the tool-use family and its
verifier, RecordingClient, SELECT and TRAIN are the real ones; the trainers are fakes with the real
signatures (`rsi.pipeline.testing`)."""
import asyncio
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from rsi.curriculum.families import tool_use as tu
from rsi.curriculum.families.testing import tool_call
from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import SelectInput, State, TrainInput
from rsi.pipeline import rollout as ro
from rsi.pipeline import select as sel
from rsi.pipeline import train as tr
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import (
    RecordingClient,
    Runtime,
    adapter_name,
    family_attempt,
    tool_call_cap,
    verify_answer,
    with_tool_calls,
)
from rsi.pipeline.testing import FakeRoundTrainer, FakeTrainer, make_ctx
from rsi.serve.client import Completion, attempt_id_for
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Checkpoint, Role, Task, content_hash, derive_seed
from rsi.train import data as D
from rsi.train.grpo import GRPORollout, encode_grpo, load_grpo_rollouts
from rsi.verify import toolsim

REPO = Path(__file__).resolve().parents[2]
SPECIAL = re.compile(r"(<\|[a-z_0-9]+\|>)")
WORLD = toolsim.World(5)
FILES = sorted(p for p in WORLD.files if p.startswith("/inventory/"))
TOTAL = sum(int(r.split(",")[1]) for p in FILES for r in WORLD.files[p].splitlines()[1:])
TOKENS = 50  # output tokens of every request
STOP = 1000 + sum(D.END_SAMPLING.encode()) % 997


def fake_encode(text):
    ids = []
    for piece in SPECIAL.split(text):
        ids += [1000 + sum(piece.encode()) % 997] if SPECIAL.fullmatch(piece) else [ord(c) for c in piece]
    return ids


class ToolServer:
    """A fake model that plays the tool-use loop (a `client_factory`). Every episode follows one
    behaviour, chosen at its first request from `plan[(model, role, task id)]` in the order the
    episodes start ("right" without a plan):

        right     list_dir, then read_file of every inventory file (with a remark), then the right answer
        wrong     the same calls, then a wrong answer
        direct    the right answer at once, without a tool call
        rejected  a call of a tool that does not exist (the loop stops there: no final reply)
        badjson   a call whose arguments are no JSON (rejected too)

    Later requests of an episode find its behaviour in the id of its first call. A request that
    offers no tools is answered directly."""

    def __init__(self):
        self.plan: dict = {}
        self.started: dict = {}
        self.requests: list[dict] = []

    def __call__(self, model):
        return _Client(self, model)

    def reply(self, call):
        tid, _, turn = call["task_id"].partition("/turn")
        turn = int(turn or 0)
        if turn == 0:
            seen = self.started.setdefault((call["model"], call["role"], tid), [])
            if call["seed"] not in seen:
                seen.append(call["seed"])
            plan = self.plan.get((call["model"], call["role"], tid), ["right"])
            how = plan[seen.index(call["seed"]) % len(plan)] if call["tools"] else "direct"
        else:
            how = call["messages"][1]["tool_calls"][0]["id"].split("-")[0]
        think = f"{how} thinking at turn {turn}"
        if how == "direct" or turn == 2:
            return {"text": f"The quantities add up.\nAnswer: {TOTAL if how in ('right', 'direct') else TOTAL + 1}",
                    "reasoning": think}
        if turn == 0 and how == "rejected":
            return {"reasoning": think, "tool_calls": [tool_call("no_such_tool", "rejected-0", x=1)]}
        if turn == 0 and how == "badjson":
            return {"reasoning": think, "tool_calls": [
                {"id": "badjson-0", "type": "function", "function": {"name": "list_dir", "arguments": "{oops"}}]}
        if turn == 0:
            return {"reasoning": think, "tool_calls": [tool_call("list_dir", f"{how}-0", path="/inventory")]}
        return {"text": "Reading all files.", "reasoning": think,
                "tool_calls": [tool_call("read_file", f"{how}-1-{i}", path=p) for i, p in enumerate(FILES)]}


class _Client:
    def __init__(self, server, model):
        self.server, self.model = server, model

    async def complete_full(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                            messages=None, tools=None, extra_body=None):
        call = {"task_id": task_id, "prompt": prompt, "config": config, "seed": seed, "role": role, "level": level,
                "ckpt": ckpt, "messages": json.loads(json.dumps(messages)) if messages is not None else None,
                "tools": tools, "model": self.model}
        self.server.requests.append(call)
        r = self.server.reply(call)
        att = Attempt(attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level,
                                                seed=seed),
                      task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=r.get("text", ""),
                      tool_calls=tuple(r.get("tool_calls", ())), n_api_calls=1,
                      out_tokens=min(TOKENS, config.max_tokens), wall_s=0.1, gpu_s=0.1, seed=seed)
        return Completion(attempt=att, reasoning=r.get("reasoning", ""), finish_reason="stop")

    async def complete(self, **kw):
        return (await self.complete_full(**kw)).attempt

    async def aclose(self):
        pass


class Env:
    """A data root with a base checkpoint, tool-use tasks, the STUDENT stage's episodes and the teacher's
    verified episode of each task, SELECT's selected set, and a TRAIN stage with fake trainers."""

    def __init__(self, tmp_path, *overrides, name="data"):
        self.root = tmp_path / name
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / f"conf-{name}",
                      ["inference.standard.max_tokens=1000", "strategy.select.min_experiences=1",
                       "strategy.select.params={max_similarity: 1.0}", *overrides])
        self.config, strategy = load_config(conf, str(self.root))
        reg = Registry(self.root)
        lineage = Lineage(reg)
        sv = Services(self.config, reg, ArtifactStore(self.root), StrategyStore(self.root), lineage)
        self.server, self.served = ToolServer(), {self.config.base_model}
        self.rt = Runtime.from_services(sv, urls=("http://fake/v1",), client_factory=self.server,
                                        list_models=lambda url: sorted(self.served),
                                        load_adapter=lambda url, n, path: self.served.add(n),
                                        unload_adapter=lambda url, n: self.served.discard(n))
        self.sid = sv.strategies.put(strategy)
        h = content_hash(["base", self.config.track.value, self.config.base_model])
        self.base = f"base-{h}"
        lineage.bootstrap(Checkpoint(ckpt_id=self.base, parent_id=None, track=self.config.track, adapter_hash=None,
                                     master_hash=h, served_hash=h, strategy_id="base", train_budget_gpu_s=0.0,
                                     distill_kind="self"))
        self.n = 0
        self.rows: list[dict] = []
        self.sft, self.rounds = FakeTrainer(), FakeRoundTrainer()
        self.stage = tr.Train(self.rt, trainers={"opsd": self.rounds, "grpo": self.rounds, "sft": self.sft})

    def ctx(self, state, **kw):
        self.n += 1
        kw.setdefault("input_hash", f"h{self.n}")
        return make_ctx(self.root, state, parent=self.base, strategy_id=self.sid, **kw)

    def task(self, question):
        spec = {"type": tu.TYPE, "version": tu.VERSION, "answer_type": "int", "expected": TOTAL,
                "world": {"seed": 5, "value_seed": 5, "generator": toolsim.VERSION}, "question": question}
        task = Task(task_id="tool-" + content_hash(spec), gen=0, domain="tool_use", kind=tu.KIND,
                    prompt=tu.task_prompt(question, "int"), verifier_spec=spec, proposer_ckpt="base", seed=1,
                    novelty=1.0, est_difficulty=0.3)
        self.rt.registry.put(task)
        return task

    def attempts(self, task, plan, role, level):
        """Episodes of the real family through RecordingClient, verified, as STUDENT / TEACH record them."""
        ctx = self.ctx(State.STUDENT if role == Role.student else State.TEACH)
        self.server.plan[(self.config.base_model, role, task.task_id)] = plan

        async def main():
            client = RecordingClient(self.rt, ctx, self.server(self.config.base_model))
            out = []
            for i in range(len(plan)):
                att = await family_attempt(self.rt, ctx, client, task, config=with_tool_calls(self.rt, task, self.rt.standard),
                                           seed=derive_seed(ctx.seed, task.task_id, role.value, i), ckpt=self.base,
                                           role=role, level=level)
                verdict = await verify_answer(self.rt, task, att, asyncio.Semaphore(1))
                self.rt.put_verdict(ctx, verdict)
                out.append((att, verdict))
            return out

        return asyncio.run(main())

    def experience(self, question, student_plan):
        """A task, the STUDENT stage's samples of it, the teacher's verified episode, VERIFY's row."""
        task = self.task(question)
        students = self.attempts(task, student_plan, Role.student, 0)
        ((winner, v),) = self.attempts(task, ["right"], Role.teacher, 2)
        assert v.passed
        passed = [v.passed for _, v in students]
        self.rows.append({"task_id": task.task_id, "family": "tool_use", "domain": task.domain, "kind": task.kind,
                          "p_s": sum(passed) / len(passed), "carried": False, "teacher_cost_tokens": winner.out_tokens,
                          "redundancy": 0.0, "student_attempt_ids": [a.attempt_id for a, _ in students],
                          "solution": {"attempt_id": winner.attempt_id, "role": "teacher", "level": 2,
                                       "out_tokens": winner.out_tokens}})
        return task, students, winner

    def select(self):
        ref = self.rt.artifacts.put_bytes(json.dumps({"gen": 0, "candidates": self.rows, "solved": [],
                                                      "flagged_families": []}).encode())
        out = sel.Select(self.rt)(self.ctx(State.SELECT), SelectInput(candidate_refs=(ref,), min_experiences=1))
        self.selected = out.selected_set_ref
        return D.load_examples(self.rt.artifacts.get_path(out.selected_set_ref))

    def train(self):
        ctx = self.ctx(State.TRAIN, input_hash="tr", key="lr_scale=1")
        out = self.stage(ctx, TrainInput(selected_set_ref=self.selected, parent_ckpt=self.base, learning_rate=1e-4,
                                         lr_scale=1.0))
        return out, json.loads((self.rt.adapter_dir(out.adapter_hash) / "train_record.json").read_text())


# ---------------------------------------------------------------- sampling through the family

def test_round_samples_are_episodes_of_the_family_loop_with_its_tool_call_cap(tmp_path):
    env = Env(tmp_path)
    task = env.task("What is the total quantity of all items in stock?")
    env.server.plan[("m", Role.student, task.task_id)] = ["right", "wrong", "direct", "rejected", "badjson"]
    ctx = env.ctx(State.TRAIN)
    recs = ro.sample_rollouts(env.rt, ctx, model="m", ckpt="c", tasks=[task], k=5, config=env.rt.standard, seed=3,
                              verify=True, cache_dir=ctx.work_dir / "s", family_loop=True)
    right, wrong, direct, rejected, badjson = recs
    assert [r["index"] for r in recs] == list(range(5)) and all(r["tools"] == toolsim.TOOL_SPECS for r in recs)
    # every request of the tool task: the family's loop, the tools offered, the run configuration's call cap
    assert env.rt.standard.max_tool_calls == 0 and tool_call_cap(env.rt.config) > 0
    assert all(c["config"].max_tool_calls == tool_call_cap(env.rt.config) and c["tools"] == toolsim.TOOL_SPECS
               for c in env.server.requests)
    assert len(env.server.requests) == 3 + 3 + 1 + 1 + 1 and ctx.budget.spent.tokens == 9 * TOKENS
    # an episode: the model turns with their reasoning and calls (as the server returned them), the results
    turns = right["turns"]
    assert [m["role"] for m in turns] == ["assistant", "tool", "assistant"] + ["tool"] * len(FILES)
    assert turns[0] == {"role": "assistant", "content": "", "reasoning_content": "right thinking at turn 0",
                        "tool_calls": [tool_call("list_dir", "right-0", path="/inventory")]}
    assert turns[2]["content"] == "Reading all files." and turns[2]["reasoning_content"] == "right thinking at turn 1"
    assert turns[1] == {"role": "tool", "tool_call_id": "right-0",
                        "content": toolsim.ToolSim(WORLD).call("list_dir", {"path": "/inventory"}).content()}
    # ... exactly the conversation the loop sent with its last request: the turns went back with their reasoning
    last = next(c for c in env.server.requests if c["task_id"] == f"{task.task_id}/turn2")["messages"]
    assert last[1:] == turns
    assert right["answer"] == f"The quantities add up.\nAnswer: {TOTAL}" and right["reasoning"] == "right thinking at turn 2"
    assert (right["passed"], right["complete"], right["out_tokens"], right["tool_calls"]) == (True, True, 150, True)
    assert (wrong["passed"], wrong["flags"]) == (False, ["wrong_answer"])
    assert "turns" not in direct and direct["passed"] and not direct["tool_calls"] and direct["out_tokens"] == 50
    # a rejected call ends the episode: its turn and the rejection are recorded, there is no final reply,
    # and the verdict covers the trace
    assert [m["role"] for m in rejected["turns"]] == ["assistant", "tool"] and rejected["answer"] == ""
    assert rejected["reasoning"] is None and rejected["complete"] and not rejected["passed"]
    assert "rejected_tool_call" in rejected["flags"] and "rejected_tool_call" in badjson["flags"]
    # without the family loop (Track B) a sample is one plain request without tools, as before
    plain = ro.sample_rollouts(env.rt, env.ctx(State.TRAIN), model="p", ckpt="c", tasks=[task], k=1,
                               config=env.rt.standard, seed=3, verify=False, cache_dir=ctx.work_dir / "p")
    assert env.server.requests[-1]["tools"] is None and env.server.requests[-1]["config"] == env.rt.standard
    assert set(plain[0]) == {"task_id", "index", "answer", "reasoning", "out_tokens", "complete", "passed", "flags",
                             "source", "tool_calls"}

    # OPSD records: the episode on both sides, the teacher's prompt privileged; unrenderable ones counted
    item = ro.Item(exp_id="e", task=task, answer=f"Answer: {TOTAL}", tools=tuple(toolsim.TOOL_SPECS))
    left = Counter()
    rollouts = ro.opsd_rollouts([item], recs, effort="medium", round_no=1, left_out=left)
    assert [r.id for r in rollouts] == ["e:r1:0", "e:r1:1", "e:r1:2", "e:r1:3"]
    assert left == {ro.UNRENDERABLE: 1}  # the call whose arguments are no JSON object
    r0 = rollouts[0]
    assert list(r0.tools) == toolsim.TOOL_SPECS and r0.turns == tuple(D.canonical_messages(turns))
    assert r0.teacher_messages[0]["content"].endswith(ro.PRIVILEGED_HEADER + f"Answer: {TOTAL}" + ro.PRIVILEGED_FOOTER)
    e = D.encode_rollout(r0, fake_encode)
    assert e.output_ids.count(STOP) == 3 and e.student_ids.count(fake_encode("<|message_tool|>")[0]) == 1 + len(FILES)
    assert e.teacher_ids[e.n_teacher_prompt:] == e.student_ids[e.n_student_prompt:]
    no_final = D.encode_rollout(rollouts[3], fake_encode)
    assert not rollouts[3].has_final and no_final.output_ids.count(STOP) == 1 and no_final.output_ids[-1] == STOP
    assert rollouts[2].turns == () and rollouts[2].prompt_text().startswith(D.TOOL_DECLARE)
    # the rollouts file is what train_opsd reads
    D.write_jsonl(tmp_path / "r.jsonl", rollouts)
    assert D.load_rollouts(tmp_path / "r.jsonl") == rollouts

    # GRPO lines: the verifier's verdict over answer and trace, all output tokens in the reward
    left = Counter()
    lines = ro.grpo_rollouts([item], recs, effort="medium", round_no=1, b_std=1000, lambda_len=0.1, left_out=left)
    assert [ln["reward"] for ln in lines] == [pytest.approx(1 - 0.1 * 150 / 1000), 0.0, pytest.approx(0.995), 0.0]
    assert left == {ro.UNRENDERABLE: 1} and ro.mixed_groups(lines) == 1
    assert lines[0]["turns"][0]["tool_calls"][0]["function"]["arguments"] == {"path": "/inventory"}
    assert "turns" not in lines[2] and lines[2]["tools"] == toolsim.TOOL_SPECS
    g = [GRPORollout.from_dict(ln) for ln in lines]
    enc = encode_grpo(g[0], fake_encode, 1.0)
    assert (enc.input_ids, tuple(enc.positions)) == (e.student_ids, tuple(e.student_pos))


def test_the_student_stages_episodes_are_round_one_as_they_were_sampled(tmp_path):
    env = Env(tmp_path)
    task, students, _ = env.experience("What is the total quantity of all items in stock?",
                                       ["right", "wrong", "direct", "rejected", "badjson"])
    item = ro.Item(exp_id="e", task=task, answer=f"Answer: {TOTAL}",
                   student_attempt_ids=tuple(a.attempt_id for a, _ in students))
    reused = ro.student_samples(env.rt, 0, [item], 5, None, env.rt.standard, need_verdicts=True)
    assert [r["source"] for r in reused] == ["student_stage"] * 5
    # the same behaviours sampled live from another model give the same records
    env.server.plan[("live", Role.student, task.task_id)] = ["right", "wrong", "direct", "rejected", "badjson"]
    ctx = env.ctx(State.TRAIN)
    live = ro.sample_rollouts(env.rt, ctx, model="live", ckpt="c", tasks=[task], k=5, config=env.rt.standard, seed=9,
                              verify=True, cache_dir=ctx.work_dir / "s", family_loop=True)
    assert [{k: v for k, v in r.items() if k != "source"} for r in reused] == \
        [{k: v for k, v in r.items() if k != "source"} for r in live]
    # not on-policy for another adapter; a missing turn record makes the episode unusable
    assert ro.student_samples(env.rt, 0, [item], 5, "some-adapter", env.rt.standard) is None
    first = students[0][0]
    assert ro.recorded_requests(env.rt, first) is not None and len(ro.recorded_requests(env.rt, first)) == 3
    gone = first.model_copy(update={"tool_calls": tuple({**c, "attempt_id": "gone"} for c in first.tool_calls)})
    assert ro.recorded_requests(env.rt, gone) is None


# ---------------------------------------------------------------- TRAIN

def test_opsd_round_one_trains_the_student_stages_episodes_with_their_tools(tmp_path):
    env = Env(tmp_path, "strategy.train.params={loss: opsd, rounds: 1, steps_per_round: 3}")
    env.experience("What is the total quantity of all items in stock?", ["wrong", "right"])
    env.experience("Add up every quantity listed under /inventory.", ["rejected", "direct"])
    examples = env.select()
    assert len(examples) == 2 and all(ex.tools and ex.train_turns == "all" for ex in examples)  # the default now
    n0 = len(env.server.requests)
    _, rec = env.train()
    assert len(env.server.requests) == n0  # round 1: the STUDENT stage's episodes, no request
    (call,) = env.rounds.calls
    rollouts = D.load_rollouts(call["rollouts_path"])
    assert len(rollouts) == 2 and all(list(r.tools) == toolsim.TOOL_SPECS for r in rollouts)
    wrong, rejected = sorted(rollouts, key=lambda r: len(r.turns), reverse=True)
    assert wrong.has_final and wrong.answer.endswith(f"Answer: {TOTAL + 1}") and len(wrong.turns) == 3 + len(FILES)
    assert not rejected.has_final and [m["role"] for m in rejected.turns] == ["assistant", "tool"]
    for r in rollouts:  # the privileged context is the selected example's answer
        ex = next(x for x in examples if r.id.startswith(x.id))
        assert r.teacher_messages[0]["content"].startswith(ex.messages[0]["content"] + ro.PRIVILEGED_HEADER + ex.answer)
    r1 = rec["rounds"]["rounds"][0]["rollouts"]
    assert r1["source"] == "student_stage" and r1["n_episodes"] == 2 and r1["left_out"] == {}


def test_sft_then_opsd_samples_episodes_from_the_new_adapter(tmp_path):
    env = Env(tmp_path, "strategy.train.params={loss: sft_then_opsd, rounds: 1, steps_per_round: 3, "
                        "rollouts_per_task: 2}")
    task, _, _ = env.experience("What is the total quantity of all items in stock?", ["wrong", "right"])
    (example,) = env.select()
    n0 = len(env.server.requests)
    _, rec = env.train()
    # the sft phase trains on the selected episode as SELECT wrote it
    assert D.load_examples(env.sft.calls[0]["examples_path"]) == [example]
    sft_sha = rec["phases"][0]["adapter_hash"]
    new = env.server.requests[n0:]
    assert {c["model"] for c in new} == {adapter_name(sft_sha)} and len(new) == 2 * 3  # two right episodes
    cfg = with_tool_calls(env.rt, task, env.rt.standard)
    assert cfg.max_tool_calls == tool_call_cap(env.rt.config) and all(c["tools"] == toolsim.TOOL_SPECS for c in new)
    assert [c["config"] for c in new if c["task_id"].endswith("/turn0")] == [cfg, cfg]
    assert {c["config"].max_tool_calls for c in new} == {cfg.max_tool_calls}
    rollouts = D.load_rollouts(env.rounds.calls[0]["rollouts_path"])
    assert len(rollouts) == 2 and all(len(r.turns) == 3 + len(FILES) and r.tools for r in rollouts)
    assert rec["rounds"]["rounds"][0]["rollouts"]["source"] == "sampled"


def test_grpo_groups_episodes_and_rewards_them_by_the_verdict_over_answer_and_trace(tmp_path):
    env = Env(tmp_path, "strategy.train.params={loss: grpo, rounds: 1, steps_per_round: 3, lambda_len: 0.5}")
    env.experience("What is the total quantity of all items in stock?", ["right", "rejected", "badjson", "wrong"])
    env.select()
    _, rec = env.train()
    (call,) = env.rounds.calls
    rewards = {ln["id"].rsplit(":", 1)[1]: ln["reward"] for ln in call["rollouts"]}
    assert rewards == {"0": pytest.approx(1 - 0.5 * 150 / 1000), "1": 0.0, "3": 0.0}  # sample 2 is no record
    assert [len(r.turns) for r in load_grpo_rollouts(call["rollouts_path"])] == [3 + len(FILES), 2, 3 + len(FILES)]
    r1 = rec["rounds"]["rounds"][0]["rollouts"]
    assert r1["left_out"] == {ro.UNRENDERABLE: 1} and r1["mixed_groups"] == 1 and r1["n_episodes"] == 4
    assert rec["notes"] == [f"round 1: 1 of 4 samples became no grpo record: 1 {ro.UNRENDERABLE}"]


def test_srt_trains_the_episode_after_the_task_and_after_a_revision_request(tmp_path):
    env = Env(tmp_path, "strategy.train.params={loss: srt}")
    _, students, _ = env.experience("What is the total quantity of all items in stock?",
                                    ["wrong", "rejected", "right"])
    (example,) = env.select()
    env.train()
    examples = {ex.id.rsplit(":", 1)[1]: ex for ex in D.load_examples(env.sft.calls[0]["examples_path"])}
    gen, rev = examples["gen"], examples["rev"]  # one failed answer per task (srt_failures_per_task 1)
    assert (gen.messages, gen.answer, gen.reasoning, gen.tools, gen.train_turns) == (
        example.messages, example.answer, example.reasoning, example.tools, "all")
    # the revision request shows the failed episode as the ladder does: its final reply; then the solution
    failed = students[0][0]
    assert [m["role"] for m in rev.messages[:3]] == ["user", "assistant", "user"]
    assert rev.messages[1] == {"role": "assistant", "content": failed.text}
    assert rev.messages[2]["content"] == tu.ToolUseFamily().feedback(students[0][1])
    assert rev.messages[3:] == example.messages[1:] and rev.train_turns == "episode" and rev.tools == example.tools
    enc = D.encode_example(rev, fake_encode)
    assert enc.input_ids.count(STOP) == 4 and enc.labels.count(STOP) == 3  # the failed reply is context
    # the rejected episode has no reply to show: it is not revised
    assert set(examples) == {"gen", "rev"}


# ---------------------------------------------------------------- the tool-call cap and what the model saw

def test_an_explicit_tool_use_cap_wins_over_the_standard_one(tmp_path):
    """`tool_use.max_tool_calls` bounds the tool tasks even when the standard config allows more calls;
    every other task keeps the config it is given (the same object)."""
    from rsi.orchestrator.stages import StudentInput
    from rsi.pipeline.student import Student

    env = Env(tmp_path, "inference.standard.max_tool_calls=8", "tool_use.max_tool_calls=1")
    std = env.rt.standard
    assert std.max_tool_calls == 8 and tool_call_cap(env.rt.config) == 1
    task = env.task("What is the total quantity of all items in stock?")
    plain = Task(task_id="plain", gen=0, domain="code", kind="deduction", prompt="What is f(2)?",
                 verifier_spec={"type": "exact", "answer": "4"}, proposer_ckpt="base", seed=1)
    assert with_tool_calls(env.rt, task, std).max_tool_calls == 1
    assert with_tool_calls(env.rt, task, std.model_copy(update={"max_tool_calls": 3})).max_tool_calls == 1
    assert with_tool_calls(env.rt, plain, std) is std
    # STUDENT: the "right" behaviour lists the directory, then reads every file in one turn; with one call
    # allowed the reads are rejected and the episode fails, whatever it would have answered
    ctx = env.ctx(State.STUDENT)
    out = Student(env.rt)(ctx, StudentInput(task_set_ref=env.rt.put_json(ctx, "t.json", {"task_ids": [task.task_id]}),
                                            n_attempts=2, inference=std))
    student = env.rt.get_json(out.attempt_set_ref)
    assert student["p_s"] == {task.task_id: 0.0}
    for aid in student["attempts"][task.task_id]:
        att = env.rt.registry.get(Attempt, aid)
        assert att.config.max_tool_calls == 1 and sum(c["status"] == "ok" for c in att.tool_calls) == 1
        assert [c["status"] for c in att.tool_calls][1:] == ["rejected"] * len(FILES)
    assert {c["config"].max_tool_calls for c in env.server.requests} == {1}
    # without the explicit cap the standard one applies, as before
    free = Env(tmp_path, "inference.standard.max_tool_calls=8", name="free")
    free_std = free.rt.standard
    assert with_tool_calls(free.rt, task, free_std) is free_std


def test_stored_episodes_replay_their_reasoning_and_unmatched_turns_are_left_out(tmp_path):
    """A rerun of a STUDENT episode gets every turn's reasoning back from the store, so it sends the
    same conversation and rebuilds the same record; an episode whose turns do not match what the loop
    sent back (no digest: recorded before turns went back with their reasoning; a reasoning that was not
    kept) becomes no training record."""
    env = Env(tmp_path)
    task, students, _ = env.experience("What is the total quantity of all items in stock?", ["right", "wrong"])
    n0 = len(env.server.requests)
    ctx = env.ctx(State.STUDENT, input_hash="again")

    async def rerun():
        client = RecordingClient(env.rt, ctx, env.server(env.config.base_model))
        return [await family_attempt(env.rt, ctx, client, task, config=with_tool_calls(env.rt, task, env.rt.standard),
                                     seed=a.seed, ckpt=env.base, role=Role.student, level=0) for a, _ in students]

    again = asyncio.run(rerun())  # family_attempt refuses an episode that differs from the stored one
    assert again == [a for a, _ in students] and len(env.server.requests) == n0  # all from the store
    item = ro.Item(exp_id="e", task=task, answer=f"Answer: {TOTAL}",
                   student_attempt_ids=tuple(a.attempt_id for a, _ in students))
    reused = ro.student_samples(env.rt, 0, [item], 2, None, env.rt.standard, need_verdicts=True)
    assert all(r["turns"] and "not_as_sampled" not in r for r in reused)
    left = Counter()
    assert len(ro.opsd_rollouts([item], reused, effort="medium", round_no=1, left_out=left)) == 2 and not left

    right = students[0][0]
    reqs = ro.recorded_requests(env.rt, right)
    extra = env.rt.extras.load(0, [r.attempt_id for r in reqs])
    made = [(r, extra[r.attempt_id]["reasoning"], "stop") for r in reqs]
    ok = ro.sample_record(task.task_id, 0, right, made, passed=True, source="t")
    assert ok["turns"] and "not_as_sampled" not in ok
    lost = ro.sample_record(task.task_id, 0, right, [(made[0][0], "", "stop"), *made[1:]], passed=True, source="t")
    old = right.model_copy(update={"tool_calls": tuple({k: v for k, v in c.items() if k != "turn_sha256"}
                                                       for c in right.tool_calls)})
    unsigned = ro.sample_record(task.task_id, 0, old, made, passed=True, source="t")
    for rec in (lost, unsigned):
        assert rec["not_as_sampled"] and "turns" not in rec
    left = Counter()
    assert ro.opsd_rollouts([item], [ok, lost, unsigned], effort="medium", round_no=1, left_out=left)[0].turns
    assert left == {ro.NOT_AS_SAMPLED: 2}
    left = Counter()
    assert len(ro.grpo_rollouts([item], [ok, lost, unsigned], effort="medium", round_no=1, b_std=1000,
                                lambda_len=0.0, left_out=left)) == 1 and left == {ro.NOT_AS_SAMPLED: 2}
