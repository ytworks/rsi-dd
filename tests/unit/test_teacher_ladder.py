import pytest

from rsi.curriculum import azr_tasks as az
from rsi.serve.client import attempt_id_for
from rsi.store.schemas import Attempt, Role, Task, Verdict
from rsi.teacher import ladder
from rsi.teacher.cost_policy import CostPolicy
from rsi.teacher.ladder import LadderPolicy, failure_feedback, solve
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
GOOD = "GOOD"
TASK = Task(task_id="t1", gen=0, domain="code", kind="deduction", prompt="What is 6 * 7?",
            verifier_spec={"type": "test", "secret": 42}, proposer_ckpt="c0", seed=0, est_difficulty=0.5)


class FakeClient:
    """script(i, call) -> text | (text, tokens) | Exception for the i-th request."""

    def __init__(self, script, tokens=100):
        self.script = script
        self.tokens = tokens
        self.calls = []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                       messages=None, tools=None):
        i = len(self.calls)
        call = dict(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role, level=level, ckpt=ckpt,
                    messages=messages)
        self.calls.append(call)
        item = self.script(i, call) if callable(self.script) else self.script[i]
        if isinstance(item, Exception):
            raise item
        text, tokens = item if isinstance(item, tuple) else (item, self.tokens)
        return Attempt(
            attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, n_api_calls=1,
            out_tokens=min(tokens, config.max_tokens), wall_s=0.5, gpu_s=0.25, seed=seed,
        )

    def sent_text(self):
        """Everything the model was shown, across all requests."""
        parts = []
        for c in self.calls:
            parts.append(c["prompt"])
            parts.extend(m["content"] for m in c["messages"] or [])
        return "\n".join(parts)


def succeed_at(n):
    return lambda i, call: GOOD if i == n else f"bad {i}"


class Verifier:
    def __init__(self, flags=("wrong_answer",)):
        self.flags = flags
        self.seen = []

    def __call__(self, task, text):
        self.seen.append(text)
        ok = text == GOOD
        return Verdict(attempt_id="", passed=ok, verifier_id="fake", verifier_version="1", evidence_hash="e",
                       flags=() if ok else self.flags)


async def run(script, *, policy=None, budget=10**9, verifier=None, tokens=100):
    client, verifier = FakeClient(script, tokens), verifier or Verifier()
    result = await solve(client, TASK, verifier, ckpt="ckptT", seed=3, policy=policy, budget_tokens=budget)
    return client, verifier, result


# --- stopping and order ------------------------------------------------------

async def test_l1_success_is_one_sample_at_highest_effort():
    client, verifier, r = await run(succeed_at(0))
    assert r.solved and r.stop_reason == "solved" and r.start_level == 1 and r.final_level == 1
    assert len(client.calls) == 1 and verifier.seen == [GOOD]
    call = client.calls[0]
    assert call["level"] == 1 and call["role"] is Role.teacher and call["ckpt"] == "ckptT"
    assert call["config"].reasoning_effort == 0.99 and call["config"].max_tokens == 8192
    assert call["messages"] is None and call["prompt"] == TASK.prompt
    assert r.winner is r.attempts[0] and r.winner.text == GOOD and r.winner.level == 1
    assert r.total_tokens == 100 and r.wall_s >= 0
    assert r.verdicts[0].passed and r.verdicts[0].attempt_id == r.winner.attempt_id


async def test_escalates_in_order_until_exhausted():
    client, _, r = await run(lambda i, call: f"bad {i}")
    assert [c["level"] for c in client.calls] == [1] + [2] * 16 + [3] * 3
    assert not r.solved and r.winner is None and r.stop_reason == "exhausted" and r.final_level == 3
    assert [a.level for a in r.attempts] == [1] + [2] * 16 + [3] * 3
    assert r.total_tokens == 2000 == sum(a.out_tokens for a in r.attempts)
    assert len(r.verdicts) == 20 and not any(v.passed for v in r.verdicts)
    assert [v.attempt_id for v in r.verdicts] == [a.attempt_id for a in r.attempts]
    assert len({c["seed"] for c in client.calls}) == 20 and len({a.attempt_id for a in r.attempts}) == 20
    # only the revision rounds carry a conversation
    assert all(c["messages"] is None for c in client.calls[:17])
    assert all(c["messages"] is not None for c in client.calls[17:])


@pytest.mark.parametrize("n, calls, level", [(2, 5, 2), (4, 5, 2), (5, 9, 2), (9, 17, 2), (17, 18, 3), (19, 20, 3)])
async def test_stops_at_first_verified_success(n, calls, level):
    client, _, r = await run(succeed_at(n))
    assert r.solved and r.stop_reason == "solved" and r.final_level == level
    assert len(client.calls) == calls                 # the k-sample batch in flight finishes, nothing after it
    assert r.winner.text == GOOD and r.winner.level == level
    assert sum(v.passed for v in r.verdicts) == 1


async def test_first_passing_sample_of_a_batch_wins():
    client, _, r = await run(lambda i, call: GOOD if i in (2, 3) else "bad")
    assert r.winner is r.attempts[2] and len(client.calls) == 5


async def test_start_level_and_max_level():
    client, _, r = await run(lambda i, c: "bad", policy=LadderPolicy(start_level=2, max_level=2, k_schedule=(2, 3)))
    assert [c["level"] for c in client.calls] == [2, 2, 2] and r.start_level == 2 and r.final_level == 2
    client, _, r = await run(succeed_at(0), policy=LadderPolicy(start_level=3))
    assert [c["level"] for c in client.calls] == [3] and r.solved and client.calls[0]["messages"] is None


async def test_cost_policy_chooses_the_start_level():
    pol = CostPolicy(seed=0)
    for _ in range(50):
        pol.update("code", 0.5, 2, solved=True, tokens=10)       # L2 looks far better than the rest
        pol.update("code", 0.5, 1, solved=False, tokens=10_000)
        pol.update("code", 0.5, 3, solved=False, tokens=10_000)
    client, _, r = await run(succeed_at(0), policy=pol)
    assert r.start_level == 2 and client.calls[0]["level"] == 2
    pol.update_from_result(TASK, r)
    assert pol.stats("code", 0.5)[2].n == 51


async def test_l4_runs_after_l3_and_policy_is_validated():
    # level 4 (rsi.teacher.search, tested in test_teacher_search.py) is reached when levels 1-3 fail
    pol = LadderPolicy(max_level=4, k_schedule=(1,), max_revisions=1, search_children=1, search_expansions=2)
    client, _, r = await run(lambda i, c: "bad", policy=pol)
    assert not r.solved and r.final_level == 4 and r.stop_reason == "exhausted" and r.search_expansions == 2
    assert [c["level"] for c in client.calls] == [1, 2, 3, 4, 4]
    assert LadderPolicy().max_level == 3                           # not part of the default ladder
    with pytest.raises(ValueError):
        LadderPolicy(start_level=3, max_level=2)
    with pytest.raises(ValueError):
        LadderPolicy(max_level=5)
    with pytest.raises(ValueError):
        LadderPolicy(k_schedule=(8, 4))
    with pytest.raises(ValueError):
        LadderPolicy(search_children=0)


async def test_revision_links_are_recorded_and_can_be_inferred_for_old_records():
    pol = LadderPolicy(start_level=2, max_level=3, k_schedule=(2,), max_revisions=2)
    plain = Verifier()

    def verify(task, text):
        v = plain(task, text)
        return v if text != "bad 0" else v.model_copy(update={"flags": ("parse_error",)})

    client = FakeClient(lambda i, call: f"bad {i}")
    r = await solve(client, TASK, verify, ckpt="ckptT", seed=3, policy=pol, budget_tokens=10**9)
    ids = [a.attempt_id for a in r.attempts]
    # the first revision answers the better starting point (a wrong answer, not the unparsable one)
    assert r.revision_of == (None, None, ids[1], ids[2])
    assert ladder.infer_revision_of(r.attempts, r.verdicts, r.start_level) == r.revision_of
    # a ladder that started at level 3: its first sample is not a revision
    client = FakeClient(lambda i, call: f"bad {i}")
    r = await solve(client, TASK, verify, ckpt="ckptT", seed=3, policy=LadderPolicy(start_level=3, max_revisions=2),
                    budget_tokens=10**9)
    ids = [a.attempt_id for a in r.attempts]
    assert r.revision_of == (None, ids[0], ids[1])
    assert ladder.infer_revision_of(r.attempts, r.verdicts, 3) == r.revision_of


# --- revision ----------------------------------------------------------------

async def test_revision_feeds_back_previous_answer_and_evidence():
    pol = LadderPolicy(k_schedule=(2,), max_revisions=3)
    client, _, r = await run(succeed_at(5), policy=pol, verifier=Verifier(("runtime_error", "forbidden_import:os")))
    assert [c["level"] for c in client.calls] == [1, 2, 2, 3, 3, 3] and r.solved and r.winner.level == 3
    m1, m2, m3 = (c["messages"] for c in client.calls[3:])
    assert [m["role"] for m in m1] == ["user", "assistant", "user"]
    assert m1[0]["content"] == TASK.prompt
    assert m1[1]["content"] == "bad 0"                 # equal-rank failures: the earliest attempt is revised
    assert m2[1]["content"] == "bad 3" and m3[1]["content"] == "bad 4"     # then each round revises the last
    fb = m1[2]["content"]
    assert "raised an exception" in fb and "not allowed: os" in fb and "did not pass" in fb


async def test_revision_prefers_a_wrong_answer_over_a_format_failure():
    def verify(task, text):
        flags = {"bad 0": ("parse_error",), "bad 1": ("timeout",), "bad 2": ("wrong_answer",)}.get(text, ("x",))
        return Verdict(attempt_id="", passed=False, verifier_id="fake", verifier_version="1", evidence_hash="e",
                       flags=flags)

    client, _, _ = await run(lambda i, c: f"bad {i}", verifier=verify,
                             policy=LadderPolicy(k_schedule=(2,), max_revisions=1))
    assert client.calls[3]["messages"][1]["content"] == "bad 2"


async def test_async_verifier_and_attempt_id_binding():
    async def verify(task, text):
        return Verdict(attempt_id="someone-else", passed=text == GOOD, verifier_id="fake", verifier_version="1",
                       evidence_hash="e")

    _, _, r = await run(succeed_at(1), verifier=verify)
    assert r.solved and [v.attempt_id for v in r.verdicts] == [a.attempt_id for a in r.attempts]


# --- budget ------------------------------------------------------------------

async def test_token_budget_is_never_exceeded():
    pol = LadderPolicy(max_tokens=400, min_call_tokens=100)
    client, _, r = await run(lambda i, c: ("bad", 10**6), policy=pol, budget=1000)
    assert [c["config"].max_tokens for c in client.calls] == [400, 400, 200]      # last one capped to the remainder
    assert r.total_tokens == 1000 and not r.solved and r.stop_reason == "budget" and r.final_level == 2
    used = 0
    for call, att in zip(client.calls, r.attempts):
        assert call["config"].max_tokens <= 1000 - used
        used += att.out_tokens


@pytest.mark.parametrize("budget", [150, 700, 1234, 2500, 4000])
async def test_budget_bounds_parallel_batches(budget):
    pol = LadderPolicy(max_tokens=300, min_call_tokens=64)
    client, _, r = await run(lambda i, c: ("bad", 250), policy=pol, budget=budget)
    assert r.total_tokens <= budget and r.total_tokens == sum(a.out_tokens for a in r.attempts)
    assert r.stop_reason == "budget"
    assert budget - r.total_tokens < 300              # stopped because the budget ran out, not early


async def test_too_small_budget_makes_no_request():
    client, _, r = await run(succeed_at(0), policy=LadderPolicy(min_call_tokens=256), budget=100)
    assert client.calls == [] and not r.solved and r.stop_reason == "budget" and r.total_tokens == 0
    with pytest.raises(ValueError):
        await run(succeed_at(0), budget=0)


async def test_truncated_answer_fails_without_verification():
    pol = LadderPolicy(max_tokens=500, max_level=1)
    client, verifier, r = await run(lambda i, c: (GOOD, 500), policy=pol)
    assert not r.solved and verifier.seen == [] and r.verdicts[0].flags == ("truncated",)
    assert r.verdicts[0].verifier_id == ladder.LADDER_ID


async def test_failed_requests_are_counted_and_skipped():
    script = lambda i, c: RuntimeError("boom") if i in (0, 2) else (GOOD if i == 4 else "bad")
    client, _, r = await run(script)
    assert r.solved and r.n_errors == 2 and len(r.attempts) == 3 and len(client.calls) == 5


async def test_verifier_errors_propagate():
    def verify(task, text):
        raise RuntimeError("sandbox down")

    with pytest.raises(RuntimeError, match="sandbox down"):
        await run(succeed_at(0), verifier=verify)


# --- no leakage of hidden expected values ------------------------------------

def test_failure_feedback_uses_only_whitelisted_flag_text():
    def fb(*flags):
        return failure_feedback(Verdict(attempt_id="a", passed=False, verifier_id="v", verifier_version="1",
                                        evidence_hash="deadbeef12345678", flags=flags))

    leaky = fb("wrong_answer", "expected=734159", "wrong_answer:734159", "forbidden_import:x;734159",
               "got 1 want 734159", "hidden_734159")
    assert "734159" not in leaky and "deadbeef" not in leaky and "is wrong" in leaky
    assert "check failed: mutation_score_low" in fb("mutation_score_low")
    assert "not allowed: subprocess" in fb("forbidden_import:subprocess")
    assert "time limit" in fb("timeout") and "cut off" in fb("truncated")
    assert "rejected the answer" in fb() and "rejected the answer" in fb("Expected 5")


async def test_revision_prompts_never_contain_hidden_expected_values():
    program = "def f(x):\n    return 7919 * x + 13\n"
    chk = az.validate_program(program, [(1,), (2,), (3,), (10,), (100,)], description="Linear in x.", limits=FAST)
    task = az.induction_task(chk.program, n_hidden=2, gen=0, proposer_ckpt="c0", seed=0)
    hidden = ["79203", "791913"]                       # f(10), f(100)
    assert all(h in str(task.verifier_spec) for h in hidden) and not any(h in task.prompt for h in hidden)

    memorised = "```python\ndef f(x):\n    return {1: 7932, 2: 15851, 3: 23770}[x]\n```"      # KeyError on hidden
    wrong = "```python\ndef f(x):\n    return 7919 * x\n```"
    right = "```python\ndef f(x):\n    return 7919 * x + 13\n```"
    client = FakeClient([memorised, "no code at all", wrong, wrong, right])
    result = await solve(client, task, lambda t, text: az.verify(t, text, limits=FAST), ckpt="c0", seed=1,
                         policy=LadderPolicy(k_schedule=(2,)), budget_tokens=10**6)

    assert result.solved and result.winner.text == right and result.winner.level == 3
    assert [a.level for a in result.attempts] == [1, 2, 2, 3, 3]
    assert [v.flags for v in result.verdicts] == [("runtime_error",), ("no_code",), ("wrong_answer",),
                                                  ("wrong_answer",), ()]
    revisions = [c["messages"] for c in client.calls if c["messages"]]
    assert len(revisions) == 2
    assert revisions[0][1]["content"] == wrong and "is wrong" in revisions[0][2]["content"]
    sent = client.sent_text()
    assert not any(h in sent for h in hidden)
    assert "f(10)" not in sent and "f(100)" not in sent and "hidden" not in sent.replace("A hidden Python", "")
