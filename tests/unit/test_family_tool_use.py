import json

import pytest

from rsi.curriculum import registry
from rsi.curriculum.families import tool_use as tu
from rsi.curriculum.families.testing import ScriptedClient, tool_call
from rsi.serve.client import Completion, attempt_id_for
from rsi.store.schemas import InferenceConfig, Role, derive_seed
from rsi.verify import toolsim
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
SOLVE_CFG = InferenceConfig(reasoning_effort=0.2, max_tokens=1000, max_tool_calls=8)
FAM = tu.ToolUseFamily(limits=FAST, per_run_s=2.0)

TOTAL = '''def solve(tools):
    total = 0
    for name in tools.list_dir("/inventory"):
        rows = tools.read_file("/inventory/" + name).splitlines()[1:]
        total += sum(int(r.split(",")[1]) for r in rows)
    return total
'''
TOTAL_Q = "What is the total quantity of all items in stock, summed over every warehouse?"
CITY = '''def solve(tools):
    best, where = -1, None
    for name in sorted(tools.list_dir("/inventory")):
        rows = [r.split(",") for r in tools.read_file("/inventory/" + name).splitlines()[1:]]
        value = sum(int(q) * int(p) for _, q, p in rows)
        if value > best:
            best, where = value, name[:-4]
    return tools.kv_get("warehouse:" + where + ":city")
'''
CITY_Q = "In which city is the warehouse whose stock has the highest total value (quantity times unit price)?"


def proposal(question, program):
    return f"### Question\n{question}\n### Program\n```python\n{program}```\n"


async def propose(tmp_path, script, *, fam=FAM, gen=0, seed=1, difficulty=0.0):
    client = ScriptedClient(script)
    batch = await fam.propose(client, len(script), gen=gen, ckpt="ck0", seed=seed, difficulty=difficulty,
                              state_dir=tmp_path, inference=CFG)
    return batch, client


def world_of(task):
    w = task.verifier_spec["world"]
    return toolsim.World(w["seed"], w["value_seed"])


def expected_total(world):
    return sum(int(r.split(",")[1]) for p, text in world.files.items() if p.startswith("/inventory/")
               for r in text.splitlines()[1:])


# --- reference programs in the sandbox ---------------------------------------

def test_run_tool_program_serves_calls_and_records_the_trace():
    batch = tu.run_tool_program(TOTAL, [(5, 5), (5, 6)], limits=FAST)
    assert batch.flags == () and len(batch.runs) == 2
    main, sibling = batch.runs
    assert main.clean and main.value == {"__i__": str(expected_total(toolsim.World(5)))}
    assert sibling.value == {"__i__": str(expected_total(toolsim.World(5, 6)))} != main.value
    assert main.trace[0] == ("list_dir", "ok") and {n for n, _ in main.trace[1:]} == {"read_file"}
    assert tu.run_tool_program(TOTAL, [], limits=FAST) == tu.ToolBatch(())


def test_run_tool_program_reports_failures_per_run():
    def run(src, **kw):
        return tu.run_tool_program(src, [(5, 5)], limits=FAST, per_run_s=1.0, **kw).runs[0]

    assert run("def solve(tools):\n    return tools.kv_get('nope')\n").status == "runtime_error"
    caught = run("def solve(tools):\n    try:\n        tools.kv_get('nope')\n    except ToolError:\n        pass\n"
                 "    return tools.kv_get('config:tax_percent')\n")
    assert caught.status == "ok" and not caught.clean and caught.trace == (("kv_get", "error"), ("kv_get", "ok"))
    bad_args = run("def solve(tools):\n    try:\n        tools.read_file(3)\n    except ToolError:\n        return 'x'\n")
    assert bad_args.trace == (("read_file", "rejected"),)
    assert run("def solve(tools):\n    while True:\n        pass\n").status == "timeout"
    assert run("def other(tools):\n    return 1\n").status == "load_error"
    assert run("def solve(tools):\n    return tools\n").value == {"__x__": "Tools"}
    greedy = run("def solve(tools):\n    n = 0\n    try:\n        while True:\n            tools.kv_keys()\n"
                 "            n += 1\n    except ToolError:\n        return n\n", max_calls=5)
    assert greedy.value == {"__i__": "5"} and greedy.trace[-1] == ("kv_keys", "rejected") and len(greedy.trace) == 6


# --- proposing ---------------------------------------------------------------

async def test_valid_proposals_become_tasks_with_the_executed_answer(tmp_path):
    batch, client = await propose(tmp_path, [proposal(TOTAL_Q, TOTAL), proposal(CITY_Q, CITY)])
    assert [r["status"] for r in batch.records] == ["accepted", "accepted"]
    total, city = batch.tasks
    assert (total.kind, total.domain) == ("tool_use", "tool_use") and registry.family_for(total).name == "tool_use"
    assert total.verifier_spec["answer_type"] == "int" and city.verifier_spec["answer_type"] == "str"
    assert total.verifier_spec["expected"] == expected_total(world_of(total))
    assert city.verifier_spec["expected"] in toolsim._CITIES
    assert total.verifier_spec["world"] != city.verifier_spec["world"]          # each proposal has its own world
    assert TOTAL_Q in total.prompt and "Answer: <value>" in total.prompt and "an integer" in total.prompt
    assert "def solve" not in total.prompt and str(total.verifier_spec["expected"]) not in total.prompt

    # the proposer saw the outline of exactly that world, and no values
    prompt = client.calls[0]["prompt"]
    world = world_of(total)
    assert world.outline() in prompt and "tools.read_file(path)" in prompt
    assert client.calls[0]["task_id"] == "propose-tool_use-g0-s1-0"
    assert not any(v in prompt for k, v in world.kv.items() if k.startswith("warehouse:") and k.endswith(":city"))
    assert world.seed == tu.world_seed(client.calls[0]["seed"])


async def test_programs_that_do_not_earn_their_answer_are_rejected(tmp_path):
    script = [
        proposal("How many warehouses are there in total, counting all of them?",                      # 0 structure only
                 "def solve(tools):\n    tools.kv_keys()\n    return len(tools.list_dir('/inventory'))\n"),
        proposal("What is the answer to everything in this environment?",                              # 1 constant
                 "def solve(tools):\n    tools.kv_keys()\n    tools.list_dir('/')\n    return 42\n"),
        proposal("What is the tax rate, in percent, according to the configuration?",                  # 2 one call
                 "def solve(tools):\n    return int(tools.kv_get('config:tax_percent'))\n"),
        proposal("Which city hosts the warehouse named atlantis, if there is one?",                    # 3 failing call
                 "def solve(tools):\n    tools.kv_keys()\n    return tools.kv_get('warehouse:atlantis:city')\n"),
        proposal("Is the tax rate above ten percent according to the configuration?",                  # 4 boolean
                 "def solve(tools):\n    tools.kv_keys()\n    return int(tools.kv_get('config:tax_percent')) > 10\n"),
        proposal("What is the average quantity per item over all warehouses?",                         # 5 float
                 TOTAL.replace("return total", "return total / 7")),
        proposal("What is the total quantity over all warehouses, read directly?",                     # 6 private attr
                 "def solve(tools):\n    tools.kv_keys()\n    return len(tools._world.files)\n"),
        proposal("What is the total quantity over all warehouses, via the module?",                    # 7 import
                 "import os\n" + TOTAL),
        proposal("short?", TOTAL),                                                                     # 8 no question
        "### Question\nWhat is the total quantity of all items?\n### Program\nno code",                # 9 no program
        proposal(TOTAL_Q, TOTAL),                                                                      # 10 accepted
        proposal("Summed over every warehouse, how many units are in stock?",                          # 11 same program
                 TOTAL.replace("total", "acc")),
    ]
    batch, _ = await propose(tmp_path, script)
    assert [r["status"] for r in batch.records] == [
        "invalid:answer_independent_of_world", "invalid:answer_independent_of_world", "invalid:too_few_tool_calls",
        "invalid:runtime_error", "invalid:answer_type", "invalid:answer_type", "invalid:forbidden_attr",
        "invalid:forbidden_import", "parse:no_question", "parse:no_program", "accepted", "duplicate"]
    assert len(batch.tasks) == 1


async def test_difficulty_raises_the_number_of_required_calls(tmp_path):
    two_calls = proposal("What is the tax rate in percent plus the reorder level, as one number?",
                         "def solve(tools):\n    return int(tools.kv_get('config:tax_percent')) + "
                         "int(tools.kv_get('config:reorder_level'))\n")
    easy, _ = await propose(tmp_path / "e", [two_calls], difficulty=0.0)
    hard, client = await propose(tmp_path / "h", [two_calls], difficulty=1.0)
    assert easy.records[0]["status"] == "accepted" and hard.records[0]["status"] == "invalid:too_few_tool_calls"
    assert "at least 5 tool calls" in client.calls[0]["prompt"]


# --- the function-calling loop -----------------------------------------------

async def make_task(tmp_path):
    batch, _ = await propose(tmp_path, [proposal(TOTAL_Q, TOTAL)])
    return batch.tasks[0]


def honest_script(world):
    files = sorted(p for p in world.files if p.startswith("/inventory/"))
    return [{"tool_calls": [tool_call("list_dir", path="/inventory")]},
            {"tool_calls": [tool_call("read_file", path=p) for p in files], "text": "Reading all files."},
            f"The quantities add up.\nAnswer: {expected_total(world)}"]


async def test_attempt_runs_the_loop_and_returns_one_attempt(tmp_path):
    task = await make_task(tmp_path)
    world = world_of(task)
    client = ScriptedClient(honest_script(world))
    att = await FAM.attempt(client, task, config=SOLVE_CFG, seed=7, ckpt="ck1", role=Role.student, level=0)

    assert att.task_id == task.task_id and att.role is Role.student and att.config == SOLVE_CFG and att.seed == 7
    assert att.attempt_id == attempt_id_for(task_id=task.task_id, ckpt="ck1", role=Role.student, config=SOLVE_CFG,
                                            level=0, seed=7)
    assert att.n_api_calls == 3 and att.out_tokens == 150 and att.text.endswith(str(expected_total(world)))
    n_files = len([p for p in world.files if p.startswith("/inventory/")])
    assert [c["name"] for c in att.tool_calls] == ["list_dir"] + ["read_file"] * n_files
    assert all(c["status"] == "ok" and set(c) == {"turn", "attempt_id", "id", "name", "arguments", "status",
                                                 "content", "turn_sha256"} for c in att.tool_calls)
    assert [c["turn"] for c in att.tool_calls] == [0] + [1] * n_files
    json.dumps(att.model_dump(mode="json"))

    # requests: own task ids and seeds per turn, tools offered, conversation grows in the OpenAI format
    assert [c["task_id"] for c in client.calls] == [f"{task.task_id}/turn{i}" for i in range(3)]
    assert [c["seed"] for c in client.calls] == [derive_seed(7, task.task_id, "turn", i) for i in range(3)]
    assert len({a for a in (att.attempt_id, *(c["attempt_id"] for c in att.tool_calls))}) == 3
    assert all(c["tools"] == toolsim.TOOL_SPECS and c["ckpt"] == "ck1" for c in client.calls)
    assert client.calls[0]["messages"] == [{"role": "user", "content": task.prompt}]
    last = client.calls[2]["messages"]
    assert [m["role"] for m in last] == ["user", "assistant", "tool", "assistant"] + ["tool"] * n_files
    assert last[1]["tool_calls"][0]["function"]["name"] == "list_dir" and last[3]["content"] == "Reading all files."
    assert json.loads(last[2]["content"])["result"] == sorted(p.split("/")[-1] for p in world.files
                                                             if p.startswith("/inventory/"))
    assert last[2]["tool_call_id"] == last[1]["tool_calls"][0]["id"]
    # every trace record names the digest of its turn's message as the loop sent it back
    assert [c["turn_sha256"] for c in att.tool_calls] == \
        [tu.turn_digest(last[1])] + [tu.turn_digest(last[3])] * n_files
    # this client reports no reasoning: none goes back
    assert not any("reasoning_content" in m for m in last)
    # token budget is shared: later turns may only use what is left
    assert [c["config"].max_tokens for c in client.calls] == [1000, 950, 900]

    assert FAM.verify(task, att.text, attempt_id=att.attempt_id).passed
    assert FAM.verify_attempt(task, att).passed


class ReasoningClient(ScriptedClient):
    """A ScriptedClient that also reports the reasoning of every reply (`complete_full`), as the
    serving client, RecordingClient and the rollout sampler do."""

    async def complete_full(self, **kw):
        att = await self.complete(**kw)
        return Completion(attempt=att, reasoning=f"thinking at turn {len(self.calls) - 1}", finish_reason="stop")


async def test_every_earlier_turn_goes_back_with_its_reasoning(tmp_path):
    """The model sees its earlier turns as the training records render them: with their reasoning
    (the served renderer and the chat template both render an earlier turn's reasoning)."""
    task = await make_task(tmp_path)
    world = world_of(task)
    script = honest_script(world)
    client = ReasoningClient(script)
    att = await FAM.attempt(client, task, config=SOLVE_CFG, seed=7, ckpt="ck1")
    assert att.n_api_calls == 3 and FAM.verify_attempt(task, att).passed
    second, last = client.calls[1]["messages"], client.calls[2]["messages"]
    assert last[:len(second)] == second  # every request extends the previous one
    turn0, turn1 = last[1], last[3]
    assert turn0 == tu.turn_message("", "thinking at turn 0", script[0]["tool_calls"])
    assert turn1 == tu.turn_message("Reading all files.", "thinking at turn 1", script[1]["tool_calls"])
    assert turn0["reasoning_content"] == "thinking at turn 0" and turn1["reasoning_content"] == "thinking at turn 1"
    assert [m["role"] for m in last] == ["user", "assistant", "tool", "assistant"] + ["tool"] * (len(last) - 4)
    # the digest of what was sent is in the trace, and it changes with the reasoning
    assert att.tool_calls[0]["turn_sha256"] == tu.turn_digest(turn0) != tu.turn_digest(
        {k: v for k, v in turn0.items() if k != "reasoning_content"})
    assert {c["turn_sha256"] for c in att.tool_calls[1:]} == {tu.turn_digest(turn1)}


def test_turn_digest_is_what_the_renderers_use():
    raw = tool_call("read_file", "c1", path="/a.csv")
    msg = tu.turn_message("text", "why", [raw])
    assert msg == {"role": "assistant", "content": "text", "reasoning_content": "why", "tool_calls": [raw]}
    assert tu.turn_message(None, "", [raw]) == {"role": "assistant", "content": "", "tool_calls": [raw]}
    # the arguments as the JSON text the server returned, or as the object it encodes: the same turn
    parsed = {**raw, "function": {"name": "read_file", "arguments": {"path": "/a.csv"}}}
    assert tu.turn_digest(msg) == tu.turn_digest({**msg, "tool_calls": [parsed]})
    assert tu.turn_digest({**msg, "tool_calls": [{**raw, "type": "function", "index": 0}]}) == tu.turn_digest(msg)
    for other in ({**msg, "reasoning_content": "other"}, {**msg, "content": "x"},
                  {**msg, "tool_calls": [{**raw, "id": "c2"}]}, {**msg, "tool_calls": [raw, raw]},
                  {k: v for k, v in msg.items() if k != "reasoning_content"}):
        assert tu.turn_digest(other) != tu.turn_digest(msg)


async def test_a_rejected_call_ends_the_episode_without_an_answer(tmp_path):
    task = await make_task(tmp_path)
    for bad in (tool_call("delete_everything"), tool_call("read_file", path=3),
                {"id": "x", "function": {"name": "read_file", "arguments": "{not json"}}):
        client = ScriptedClient([{"tool_calls": [bad]}, f"Answer: {task.verifier_spec['expected']}"])
        att = await FAM.attempt(client, task, config=SOLVE_CFG, seed=1, ckpt="c")
        assert len(client.calls) == 1 and att.text == "" and att.tool_calls[0]["status"] == "rejected"
        assert FAM.verify(task, att.text).flags == ("no_answer",)
        assert FAM.verify_attempt(task, att).flags == ("rejected_tool_call", "no_answer")
    # an error result (well-formed call, nothing there) is not a rejection: the episode goes on
    client = ScriptedClient([{"tool_calls": [tool_call("read_file", path="/nope")]},
                             f"Answer: {task.verifier_spec['expected']}"])
    att = await FAM.attempt(client, task, config=SOLVE_CFG, seed=1, ckpt="c")
    assert att.tool_calls[0]["status"] == "error" and FAM.verify_attempt(task, att).passed
    # even a right answer does not pass with a rejected call in the trace
    trace = [{"status": "ok"}, {"status": "rejected"}]
    v = FAM.verify(task, f"Answer: {task.verifier_spec['expected']}", tool_calls=trace)
    assert not v.passed and v.flags == ("rejected_tool_call",)
    assert "not valid" in FAM.feedback(v)


async def test_tool_call_and_token_budgets_bound_the_loop(tmp_path):
    task = await make_task(tmp_path)
    looping = ScriptedClient(lambda call: {"tool_calls": [tool_call("kv_keys")]})
    cfg = InferenceConfig(reasoning_effort=0.2, max_tokens=1000, max_tool_calls=3)
    att = await FAM.attempt(looping, task, config=cfg, seed=1, ckpt="c")
    # the tools stay declared on every turn (as training renders the episode); a call beyond the cap
    # is rejected and ends the episode
    assert len(looping.calls) == 4 and all(c["tools"] == toolsim.TOOL_SPECS for c in looping.calls)
    assert [c["status"] for c in att.tool_calls] == ["ok", "ok", "ok", "rejected"] and att.text == ""
    assert json.loads(att.tool_calls[-1]["content"]) == {"error": "invalid call: no tool calls left"}
    answers = ScriptedClient([{"tool_calls": [tool_call("kv_keys")]}, "Answer: 1"])
    att = await FAM.attempt(answers, task, config=cfg.model_copy(update={"max_tool_calls": 1}), seed=1, ckpt="c")
    assert [c["tools"] for c in answers.calls] == [toolsim.TOOL_SPECS] * 2 and att.text == "Answer: 1"

    two_at_once = ScriptedClient([{"tool_calls": [tool_call("kv_keys"), tool_call("kv_keys", prefix="a")]}, "x"])
    att = await FAM.attempt(two_at_once, task, config=cfg.model_copy(update={"max_tool_calls": 1}), seed=1, ckpt="c")
    assert [c["status"] for c in att.tool_calls] == ["ok", "rejected"] and att.text == ""

    none_allowed = ScriptedClient(["Answer: 5"])
    att = await FAM.attempt(none_allowed, task, config=InferenceConfig(reasoning_effort=0.2, max_tokens=100), seed=1,
                            ckpt="c")
    assert none_allowed.calls[0]["tools"] is None and att.tool_calls == () and att.n_api_calls == 1

    hungry = ScriptedClient(lambda call: {"tool_calls": [tool_call("kv_keys")], "tokens": 400})
    cfg = InferenceConfig(reasoning_effort=0.2, max_tokens=1000, max_tool_calls=50)
    att = await FAM.attempt(hungry, task, config=cfg, seed=1, ckpt="c")
    assert [c["config"].max_tokens for c in hungry.calls] == [1000, 600, 200]
    assert att.out_tokens == 1000 and att.text == ""          # reads as truncated: out_tokens >= max_tokens


async def test_attempt_continues_a_supplied_conversation(tmp_path):
    task = await make_task(tmp_path)
    convo = [{"role": "user", "content": task.prompt}, {"role": "assistant", "content": "Answer: 1"},
             {"role": "user", "content": "That was wrong, try again."}]
    client = ScriptedClient([{"tool_calls": [tool_call("kv_keys", prefix="config:")]}, "Answer: 2"])
    att = await FAM.attempt(client, task, config=SOLVE_CFG, seed=3, ckpt="c", role=Role.teacher, level=3,
                            messages=convo)
    assert client.calls[0]["messages"] == convo and len(convo) == 3            # the caller's list is not modified
    assert [m["role"] for m in client.calls[1]["messages"]] == ["user", "assistant", "user", "assistant", "tool"]
    assert att.role is Role.teacher and att.level == 3 and client.calls[0]["level"] == 3


# --- verification ------------------------------------------------------------

async def test_verify_matches_the_answer_exactly_by_type(tmp_path):
    batch, _ = await propose(tmp_path, [
        proposal(TOTAL_Q, TOTAL), proposal(CITY_Q, CITY),
        proposal("List the names of the warehouse files in /inventory sorted by their total quantity, largest first.",
                 "def solve(tools):\n    out = []\n    for name in tools.list_dir('/inventory'):\n"
                 "        rows = tools.read_file('/inventory/' + name).splitlines()[1:]\n"
                 "        out.append((-sum(int(r.split(',')[1]) for r in rows), name))\n"
                 "    return [n for _, n in sorted(out)]\n")])
    total, city, order = batch.tasks
    n, c, names = total.verifier_spec["expected"], city.verifier_spec["expected"], order.verifier_spec["expected"]
    assert order.verifier_spec["answer_type"] == "list" and "JSON list" in order.prompt

    assert FAM.verify(total, f"Answer: {n}").passed and FAM.verify(total, f"It is {n}.\n**Answer:** `{n}`").passed
    assert FAM.verify(total, f"Answer: {n:,}").passed
    assert FAM.verify(total, f"Answer: {n + 1}").flags == ("wrong_answer",)
    assert FAM.verify(total, f"Answer: {n}.0").flags == ("parse_error",)
    assert FAM.verify(total, f"Answer: about {n}").flags == ("parse_error",)
    assert FAM.verify(total, "").flags == ("no_answer",)

    assert FAM.verify(city, f"Answer: {c}").passed and FAM.verify(city, f'Answer: "{c}"').passed
    assert FAM.verify(city, f"Answer: {c.lower()}x").flags == ("wrong_answer",)
    assert FAM.verify(city, f"Answer: {c.upper()}").flags == ("wrong_answer",)      # exact, case included

    assert FAM.verify(order, "Answer: " + json.dumps(names)).passed
    assert FAM.verify(order, "Answer: " + repr(names)).passed
    assert FAM.verify(order, "Answer: " + json.dumps(names[::-1])).flags == ("wrong_answer",)
    assert FAM.verify(order, "Answer: " + ", ".join(names)).flags == ("parse_error",)
    assert FAM.verify(order, "Answer: [[1]]").flags == ("parse_error",)
    assert c not in FAM.feedback(FAM.verify(city, "Answer: nowhere"))


def test_answer_type():
    assert [tu.answer_type(v) for v in (5, "x", [1, "a"], ("a",))] == ["int", "str", "list", "list"]
    for bad in (True, None, 1.5, "", " padded", "two\nlines", "x" * 201, [], [[1]], [1.0], {"a": 1}, [True],
                list(range(21)), 10 ** 40):
        assert tu.answer_type(bad) is None, bad


async def test_attempt_refuses_a_task_from_another_simulator_version(tmp_path):
    task = await make_task(tmp_path)
    spec = {**task.verifier_spec, "world": {**task.verifier_spec["world"], "generator": "0.0.0"}}
    old = task.model_copy(update={"verifier_spec": spec})
    with pytest.raises(ValueError, match="tool simulator"):
        await FAM.attempt(ScriptedClient(["x"]), old, config=SOLVE_CFG, seed=1, ckpt="c")
