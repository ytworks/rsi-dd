"""Ladder level 4: verifier-guided best-first search over revision chains."""
import pytest

from rsi.curriculum import azr_tasks as az
from rsi.serve.client import attempt_id_for
from rsi.store.schemas import Attempt, InferenceConfig, Role, Task, Verdict
from rsi.teacher import search
from rsi.teacher.ladder import LadderPolicy, solve

GOOD = "GOOD"
SECRET = 424242
TASK = Task(task_id="t1", gen=0, domain="code", kind="deduction", prompt="What is 651 * 652?",
            verifier_spec={"type": "test", "secret": SECRET}, proposer_ckpt="c0", seed=0, est_difficulty=0.5)


class FakeClient:
    """script(call) -> text | (text, tokens) | Exception; `call` has the request plus its index `i`."""

    def __init__(self, script, tokens=100):
        self.script, self.tokens, self.calls = script, tokens, []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                       messages=None, tools=None):
        call = dict(i=len(self.calls), task_id=task_id, prompt=prompt, config=config, seed=seed, role=role,
                    level=level, ckpt=ckpt, messages=messages)
        self.calls.append(call)
        item = self.script(call)
        if isinstance(item, Exception):
            raise item
        text, tokens = item if isinstance(item, tuple) else (item, self.tokens)
        return Attempt(
            attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, n_api_calls=1,
            out_tokens=min(tokens, config.max_tokens), wall_s=0.5, gpu_s=0.25, seed=seed)


def verify(task, text):
    """Flags by what the answer says: 'parse' -> parse_error, 'crash' -> runtime_error, else wrong_answer."""
    flags = () if text == GOOD else ("parse_error",) if "parse" in text else \
        ("runtime_error",) if "crash" in text else ("wrong_answer",)
    return Verdict(attempt_id="", passed=text == GOOD, verifier_id="fake", verifier_version="1",
                   evidence_hash="e", flags=flags)


def parent_text(call):
    """The answer a revision request answers (None for a fresh sample)."""
    return call["messages"][-2]["content"] if call["messages"] else None


async def run(script, policy, budget=10**9, tokens=100, **kw):
    client = FakeClient(script, tokens)
    result = await solve(client, TASK, verify, ckpt="ckT", seed=5, policy=policy, budget_tokens=budget, **kw)
    return client, result


def v(*flags):
    return Verdict(attempt_id="a", passed=False, verifier_id="f", verifier_version="1", evidence_hash="e",
                   flags=flags)


# ------------------------------------------------------------------- scoring

def test_evidence_score_orders_failure_classes():
    order = [v("wrong_answer"), v("runtime_error"), v("timeout"), v("zzz"), v("forbidden_import:os"),
             v("parse_error"), v("truncated")]
    scores = [search.evidence_score(x) for x in order]
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == len(scores)
    # the worst flag decides; no flags at all is "other"
    assert search.evidence_score(v("wrong_answer", "runtime_error")) == search.evidence_score(v("runtime_error"))
    assert search.evidence_score(v()) == search.CLASS_SCORE["other"]


def test_share_of_checks_passed_adds_to_the_score():
    assert search.checks_passed(("wrong_answer", "checks_passed:3/4")) == 0.75
    assert search.checks_passed(("passed:5/5",)) == 1.0 and search.checks_passed(("visible_passed=0/3",)) == 0.0
    assert search.checks_passed(("wrong_answer",)) is None and search.checks_passed(("passed:1/0",)) is None
    few, many = v("wrong_answer", "passed:1/4"), v("runtime_error", "passed:3/4")
    assert search.evidence_score(many) > search.evidence_score(few)
    assert search.evidence_score(v("wrong_answer"), 0.5) == pytest.approx(0.6 + 0.5)
    assert search.evidence_score(v("wrong_answer"), 7) == pytest.approx(1.6)


def test_visible_example_score_runs_only_the_examples_in_the_prompt():
    program = az.ValidatedProgram("def f(x):\n    return x * 2\n",
                                  (((1,), 2), ((2,), 4), ((5,), 10), ((7,), 14), ((9,), 18)), "Doubles.")
    task = az.induction_task(program, gen=0, proposer_ckpt="c", seed=0)   # 3 shown, 2 held back

    def att(text):
        cfg = InferenceConfig(reasoning_effort=0.7, max_tokens=100)
        return Attempt(attempt_id="a", task_id=task.task_id, ckpt="c", role=Role.teacher, config=cfg, level=4,
                       text=text, n_api_calls=1, out_tokens=5, wall_s=0, gpu_s=0, seed=0)

    assert search.visible_example_score(task, att("```python\ndef f(x):\n    return x + x\n```")) == 1.0
    # right on f(1) and f(2) only
    partial = "```python\ndef f(x):\n    return x * 2 if x < 3 else 0\n```"
    assert search.visible_example_score(task, att(partial)) == pytest.approx(2 / 3)
    assert search.visible_example_score(task, att("```python\ndef f(x):\n    return 1 // 0\n```")) == 0.0
    assert search.visible_example_score(task, att("no code here")) is None
    assert search.visible_example_score(TASK, att(partial)) is None      # the prompt shows no examples
    # only the prompt is read: the held-back pairs are not in it
    assert "f(7)" not in task.prompt and "f(9)" not in task.prompt


# -------------------------------------------------------------------- search

async def test_expands_the_most_promising_candidate_first():
    def script(call):
        if call["level"] == 2:
            return ["parse A", "wrong B"][call["i"]]
        parent = parent_text(call)
        if parent == "wrong B":
            return "crash C"                       # every child of B crashes
        if parent == "crash C":
            return GOOD
        return "parse again"

    pol = LadderPolicy(start_level=2, max_level=2 + 2, k_schedule=(2,), max_revisions=1, search_children=2)
    client, r = await run(script, pol)
    assert r.solved and r.final_level == 4 and r.stop_reason == "solved"
    # L2: A, B. L3 revises B (wrong answer beats parse error) -> C. L4 candidates: B 0.6 > C 0.45 > A 0.15:
    # B is expanded (two more C), then the first C, whose first child passes.
    assert [(c["level"], parent_text(c)) for c in client.calls] == [
        (2, None), (2, None), (3, "wrong B"), (4, "wrong B"), (4, "wrong B"), (4, "crash C"), (4, "crash C")]
    assert r.search_expansions == 2 and r.winner.level == 4
    ids = [a.attempt_id for a in r.attempts]
    assert r.revision_of == (None, None, ids[1], ids[1], ids[1], ids[2], ids[2])
    assert len({c["seed"] for c in client.calls}) == len(client.calls)


async def test_revision_prompt_carries_the_chain_and_never_the_hidden_value():
    def script(call):
        parent = parent_text(call)
        return "wrong 0" if parent is None else f"wrong {int(parent.split()[1]) + 1}"

    pol = LadderPolicy(start_level=4, max_level=4, search_children=1, search_expansions=3, search_history=2)
    client, r = await run(script, pol)
    assert not r.solved and r.stop_reason == "exhausted" and r.search_expansions == 3
    assert [parent_text(c) for c in client.calls] == [None, "wrong 0", "wrong 1", "wrong 2"]
    last = client.calls[-1]["messages"]
    # the task, then the two latest (answer, feedback) turns of the chain
    assert [m["role"] for m in last] == ["user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in last[1::2]] == ["wrong 1", "wrong 2"] and last[0]["content"] == TASK.prompt
    assert "did not pass" in last[-1]["content"]
    shown = "\n".join(m["content"] for c in client.calls for m in c["messages"] or [])
    assert str(SECRET) not in shown and "secret" not in shown


async def test_depth_beam_and_expansion_limits():
    def script(call):
        parent = parent_text(call)
        return "wrong r" if parent is None else parent + "+"

    # depth 1: only the starting candidates are expanded, each once
    pol = LadderPolicy(start_level=4, max_level=4, search_children=2, search_depth=1, search_expansions=50)
    client, r = await run(script, pol)
    assert [parent_text(c) for c in client.calls] == [None, None, "wrong r", "wrong r", "wrong r", "wrong r"]
    assert r.search_expansions == 2 and r.stop_reason == "exhausted"
    # beam 1 keeps a single line of revisions going
    pol = LadderPolicy(start_level=4, max_level=4, search_children=2, search_beam=1, search_depth=3,
                       search_expansions=50)
    client, r = await run(script, pol)
    assert [parent_text(c) for c in client.calls[2::2]] == ["wrong r", "wrong r+", "wrong r++"]
    assert r.search_expansions == 3 and len(client.calls) == 2 + 3 * 2
    # the expansion limit cuts a deep search
    pol = LadderPolicy(start_level=4, max_level=4, search_children=1, search_depth=3, search_expansions=2)
    client, r = await run(script, pol)
    assert r.search_expansions == 2 and len(client.calls) == 3


async def test_stays_within_the_token_budget():
    pol = LadderPolicy(start_level=4, max_level=4, max_tokens=100, min_call_tokens=64, search_children=3,
                       search_expansions=50, search_depth=3)
    client, r = await run(lambda call: "wrong", pol, budget=450)
    assert not r.solved and r.stop_reason == "budget" and r.total_tokens == 400 <= 450
    assert len(client.calls) == 4 and all(c["config"].max_tokens == 100 for c in client.calls)


async def test_score_fn_reorders_candidates():
    def script(call):
        if call["level"] == 2:
            return ["wrong A", "crash B"][call["i"]]
        return GOOD if parent_text(call) == "crash B" else "wrong again"

    def share(task, attempt, verdict):
        return 0.9 if attempt.text == "crash B" else 0.0   # e.g. B passes most of the visible checks

    pol = LadderPolicy(start_level=2, max_level=4, k_schedule=(2,), max_revisions=1, search_children=1)
    # level 3 revises A (flags only), level 4 with the scores starts from B
    client, r = await run(script, pol, score_fn=share)
    assert r.solved and [parent_text(c) for c in client.calls] == [None, None, "wrong A", "crash B"]

    async def ashare(task, attempt, verdict):
        return share(task, attempt, verdict)

    client, r = await run(script, pol, score_fn=ashare)
    assert r.solved and len(client.calls) == 4
    # without it the wrong answers are expanded first
    client, r = await run(script, pol)
    assert parent_text(client.calls[3]) == "wrong A"


async def test_family_hooks_replace_request_and_feedback():
    seen = []

    async def attempt_fn(task, *, config, seed, level, messages):
        seen.append((level, messages[-1]["content"] if messages else None))
        cfg = InferenceConfig(reasoning_effort=0.7, max_tokens=config.max_tokens)
        return Attempt(attempt_id=f"x{len(seen)}", task_id=task.task_id, ckpt="fam", role=Role.teacher, config=cfg,
                       level=level, text=GOOD if len(seen) == 3 else "wrong", n_api_calls=1, out_tokens=10,
                       wall_s=0, gpu_s=0, seed=seed)

    pol = LadderPolicy(start_level=3, max_level=4, max_revisions=1, search_children=1)
    client, r = await run(lambda call: AssertionError("the client must not be called"), pol,
                          attempt_fn=attempt_fn, feedback_fn=lambda verdict: "FAMILY FEEDBACK")
    assert r.solved and client.calls == []
    assert seen == [(3, None), (3, "FAMILY FEEDBACK"), (4, "FAMILY FEEDBACK")]
    assert r.revision_of == (None, "x1", "x1")


async def test_a_composed_attempt_is_verified_even_above_the_cap():
    async def attempt_fn(task, *, config, seed, level, messages):
        return Attempt(attempt_id="x", task_id=task.task_id, ckpt="fam", role=Role.teacher, config=config,
                       level=level, text=GOOD, n_api_calls=3, out_tokens=config.max_tokens + 50, wall_s=0,
                       gpu_s=0, seed=seed)

    client, r = await run(lambda call: "unused", LadderPolicy(start_level=2, k_schedule=(1,)), attempt_fn=attempt_fn)
    assert r.solved and r.verdicts[0].flags == ()
