"""rsi.teacher.loopcd: the turn parser and the completion client over a scripted runner (no torch)."""
import asyncio
import threading
import time

import pytest

from rsi.serve.client import attempt_id_for
from rsi.serve.loop_runner import DecodeConfig, Generation
from rsi.store.schemas import InferenceConfig, Role, Task
from rsi.teacher import ladder
from rsi.teacher.loopcd import LoopCDClient, Turn, parse_turn
from rsi.train.data import render_prompt, render_target

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=200)
DECODE = DecodeConfig(mode="loopcd", passes=3, first_passes=1, omega=1.0)


def test_parse_turn_inverts_the_training_renderer():
    assert parse_turn(render_target("42", "17 + 25")) == Turn("42", "17 + 25", True)
    assert parse_turn(render_target("42")) == Turn("42", "", True)
    # cut off inside the answer, and inside the reasoning
    assert parse_turn(render_target("4", "think", complete=False)) == Turn("4", "think", False)
    assert parse_turn(render_target("", "thinking abo", complete=False)) == Turn("", "thinking abo", False)
    assert parse_turn("") == Turn("", "", False)


def test_parse_turn_edge_cases():
    m, t, th, e, s = ("<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>",
                      "<|content_model_end_sampling|>")
    # several blocks of a kind are joined; unknown block kinds are dropped; text after the end is ignored
    text = f"{m}{th}a{e}{m}{t}one{e}{m}<|content_other|>x{e}{m}{th}b{e}{m}{t}two{e}{s}{m}{t}after{e}"
    assert parse_turn(text) == Turn("one\ntwo", "a\nb", True)
    assert parse_turn(f"plain text{s}") == Turn("plain text", "", True)


class FakeRunner:
    """Scripted `LoopRunner`: a prompt is tokenised to one id per character, and the "generated"
    text is given by `reply(request)`. Records the batches and the thread that ran them."""

    def __init__(self, reply=lambda req: render_target("ok", "hm"), batch_rows=4, delay=0.0, fail=None):
        self.reply, self.batch_rows, self.delay, self.fail = reply, batch_rows, delay, fail
        self.batches, self.threads, self.prompts = [], set(), []

    def encode(self, messages, effort):
        text = render_prompt(messages, effort)
        self.prompts.append(text)
        return [ord(c) for c in text]

    def decode(self, token_ids):
        return "".join(chr(t) for t in token_ids)

    def generate(self, requests, cfg):
        self.threads.add(threading.current_thread().name)
        self.batches.append([(len(r.prompt_ids), r.seed, r.max_new_tokens) for r in requests])
        time.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        out = []
        for r in requests:
            text = self.reply(r)
            cut = len(text) > r.max_new_tokens
            out.append(Generation(token_ids=tuple(ord(c) for c in text[:r.max_new_tokens]),
                                  finish_reason="length" if cut else "stop", n_prompt_tokens=len(r.prompt_ids),
                                  wall_s=2.0, batch_rows=len(requests), omega_mean=1.0))
        return out


def test_complete_builds_the_attempt_the_ladder_expects():
    runner = FakeRunner(reply=lambda r: render_target("x" * 9, "because"), batch_rows=4)
    client = LoopCDClient(runner, DECODE, batch_wait_s=0.0)

    async def main():
        cfg3 = CFG.model_copy(update={"loop_num_passes": 3})
        full = await client.complete_full(task_id="t1", prompt="What is 6 * 7?", config=cfg3, seed=11,
                                          role=Role.teacher, level=5, ckpt="g0")
        att = await client.complete(task_id="t1", prompt="What is 6 * 7?", config=cfg3, seed=11,
                                    role=Role.teacher, level=5, ckpt="g0")
        await client.aclose()
        return full, att

    full, att = asyncio.run(main())
    a = full.attempt
    assert a == att  # same request, same record
    assert a.attempt_id == attempt_id_for(task_id="t1", ckpt="g0", role=Role.teacher,
                                          config=CFG.model_copy(update={"loop_num_passes": 3}), level=5, seed=11)
    assert (a.text, full.reasoning, full.finish_reason) == ("x" * 9, "because", "stop")
    assert a.role == Role.teacher and a.level == 5 and a.ckpt == "g0" and a.seed == 11 and a.n_api_calls == 1
    assert a.out_tokens == len(render_target("x" * 9, "because")) and a.wall_s == 2.0 and a.gpu_s == 2.0
    assert full.usage["decode"] == "loopcd" and full.usage["passes"] == [1, 3] and full.usage["omega_mean"] == 1.0
    # the prompt is the one the server would build: effort 0.7 is "medium"
    assert runner.prompts[0] == render_prompt([{"role": "user", "content": "What is 6 * 7?"}], "medium")
    assert runner.batches[0] == [(len(runner.prompts[0]), 11, 200)]
    assert all(name.startswith("loopcd") for name in runner.threads)


def test_token_cap_and_messages():
    runner = FakeRunner(reply=lambda r: render_target("y" * 500, None))
    client = LoopCDClient(runner, DecodeConfig(mode="passes", passes=5), batch_wait_s=0.0)
    msgs = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "wrong"},
            {"role": "user", "content": "try again"}]

    async def main():
        return await client.complete_full(task_id="t", prompt="ignored", config=CFG, seed=1, messages=msgs)

    full = asyncio.run(main())
    assert full.finish_reason == "length" and full.attempt.out_tokens == CFG.max_tokens  # the ladder sees "truncated"
    assert full.attempt.text.startswith("yyy")
    assert runner.prompts == [render_prompt(msgs, "medium")]


def test_concurrent_requests_share_batches_by_prompt_length():
    runner = FakeRunner(batch_rows=3)
    client = LoopCDClient(runner, DECODE, batch_wait_s=0.01)
    prompts = ["aa", "bbbb", "cc", "dd", "ee", "ffff", "gg"]  # five of one length, two of another

    async def main():
        return await asyncio.gather(*[
            client.complete(task_id=f"t{i}", prompt=p, config=CFG, seed=i) for i, p in enumerate(prompts)])

    atts = asyncio.run(main())
    assert [a.task_id for a in atts] == [f"t{i}" for i in range(7)] and [a.seed for a in atts] == list(range(7))
    # the most frequent length first, in batches of at most 3 rows; one length per batch
    assert [[seed for _, seed, _ in b] for b in runner.batches] == [[0, 2, 3], [1, 5], [4, 6]]
    assert all(len({n for n, _, _ in b}) == 1 for b in runner.batches)
    assert client.n_batches == 3 and client.n_requests == 7


def test_generation_does_not_block_the_event_loop():
    runner = FakeRunner(delay=0.3)
    client = LoopCDClient(runner, DECODE, batch_wait_s=0.0)

    async def main():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        t = asyncio.ensure_future(ticker())
        await client.complete(task_id="t", prompt="p", config=CFG, seed=0)
        t.cancel()
        return ticks

    assert asyncio.run(main()) >= 10


def test_errors_and_unsupported_requests():
    client = LoopCDClient(FakeRunner(fail=RuntimeError("CUDA out of memory")), DECODE, batch_wait_s=0.0)

    async def both():
        return await asyncio.gather(*[client.complete(task_id=f"t{i}", prompt="p", config=CFG, seed=i)
                                      for i in range(2)], return_exceptions=True)

    got = asyncio.run(both())
    assert [type(g) for g in got] == [RuntimeError, RuntimeError]

    ok = LoopCDClient(FakeRunner(), DECODE, batch_wait_s=0.0)
    with pytest.raises(NotImplementedError, match="tool"):
        asyncio.run(ok.complete(task_id="t", prompt="p", config=CFG, seed=0, tools=[{"type": "function"}]))
    with pytest.raises(NotImplementedError, match="extra_body"):
        asyncio.run(ok.complete_full(task_id="t", prompt="p", config=CFG, seed=0, extra_body={"temperature": 0}))
    with pytest.raises(ValueError, match="5 passes"):
        asyncio.run(ok.complete(task_id="t", prompt="p", seed=0,
                                config=CFG.model_copy(update={"loop_num_passes": 5})))
    with pytest.raises(ValueError):
        LoopCDClient(FakeRunner(), DECODE, batch_wait_s=-1)


def test_plugs_into_the_ladder_as_its_client():
    """`ladder.solve` with the in-process client: wrong first, right on a later sample."""
    answers = iter(["41", "41", "42", "41"])
    runner = FakeRunner(reply=lambda r: render_target(next(answers), "let me see"), batch_rows=2)
    client = LoopCDClient(runner, DECODE, batch_wait_s=0.0)
    task = Task(task_id="mul", gen=0, domain="math", kind="exact", prompt="6 * 7?", verifier_spec={},
                proposer_ckpt="g0", seed=0)

    def verify(task, text):
        from rsi.store.schemas import Verdict
        return Verdict(attempt_id="", passed=text == "42", verifier_id="t", verifier_version="1",
                       evidence_hash="e", flags=() if text == "42" else ("wrong_answer",))

    res = asyncio.run(ladder.solve(
        client, task, verify, ckpt="g0", seed=3, budget_tokens=10_000,
        policy=ladder.LadderPolicy(start_level=2, max_level=2, k_schedule=(2, 4), reasoning_effort=0.7,
                                   max_tokens=200, max_parallel=2)))
    assert res.solved and res.winner.text == "42" and res.winner.role == Role.teacher and res.winner.level == 2
    assert len(res.attempts) == 4 and res.total_tokens == sum(a.out_tokens for a in res.attempts)
