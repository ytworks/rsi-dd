"""In-process teacher for Track B: LoopCD, or plain decoding at more passes, behind the
completion interface the teacher ladder uses.

`LoopCDClient` wraps a `rsi.serve.loop_runner.LoopRunner` (Transformers, the training image)
and offers `async complete(...) -> Attempt` / `complete_full(...) -> Completion` with the
signature of `rsi.serve.client.Client`, so it can stand wherever a server client stands: as
the client of `rsi.teacher.ladder.solve`, or as a step of ladder level 5
(`rsi.pipeline.trackb.more_passes`). What it decodes is fixed by its `DecodeConfig`:

    DecodeConfig(mode="loopcd", passes=3, first_passes=1, omega=1.0)    z' = z_3 + ω (z_3 - z_1)
    DecodeConfig(mode="loopcd", ..., adaptive=True)                     ω = ω_max [1 - (p_top1 - p_top2)]
    DecodeConfig(mode="passes", passes=5)                               a "more passes" teacher without a server

A request's `config.reasoning_effort` and `config.max_tokens` are honoured, `seed` seeds
that request's sampling, and `config.loop_num_passes`, when set, must equal the pass count
the client decodes. Tool definitions are not rendered (`tools` raises NotImplementedError).

Generation blocks for seconds to minutes, so it runs in ONE worker thread (the model's pass
count is shared state; the runner also takes a lock) and the event loop stays free.
Requests that arrive together are decoded together: the dispatcher always takes the prompt
length with the most waiting requests, up to the runner's `batch_rows` (a batch holds one
prompt length).

The attempt id is the usual one (task, ckpt, role, config, level, seed). It does not name
the decoder, so a caller that mixes this client with a server at the same pass count and
level must use different seeds for the two (`rsi.pipeline.trackb.more_passes` derives a
seed per step).

Never executed on the real model.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.serve.client import Completion, attempt_id_for
from rsi.serve.loop_runner import DecodeConfig, Generation, GenRequest
from rsi.store.schemas import Attempt, InferenceConfig, Role
from rsi.train.data import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
    served_effort_name,
)


@dataclass(frozen=True)
class Turn:
    answer: str
    reasoning: str
    complete: bool  # the turn reached <|content_model_end_sampling|>


def parse_turn(text: str) -> Turn:
    """Split the model's turn as it emits it,

        <|message_model|><|content_thinking|>R<|end_message|><|message_model|><|content_text|>A<|end_message|>
        <|content_model_end_sampling|>

    into reasoning and answer, as the server's reasoning parser does. A turn cut off by the
    token limit ends inside a block; what was written of that block is kept. Several blocks
    of a kind are joined with a newline; blocks of any other kind are dropped.
    """
    complete = END_SAMPLING in text
    body = text.split(END_SAMPLING, 1)[0]
    head, *blocks = body.split(MESSAGE_MODEL)
    answer, reasoning = ([head] if head.strip() else []), []  # text before the first marker: an answer
    for block in blocks:
        content = block.split(END_MESSAGE, 1)[0]
        if content.startswith(CONTENT_THINKING):
            reasoning.append(content[len(CONTENT_THINKING):])
        elif content.startswith(CONTENT_TEXT):
            answer.append(content[len(CONTENT_TEXT):])
    return Turn(answer="\n".join(answer), reasoning="\n".join(reasoning), complete=complete)


class LoopCDClient:
    """A `LoopRunner` behind `complete` / `complete_full`. One decoder setting per client."""

    def __init__(self, runner: Any, decode: DecodeConfig, *, batch_wait_s: float = 0.05):
        """`batch_wait_s`: how long the dispatcher waits before it takes a batch, so that
        requests issued together (a ladder wave, several tasks) share it."""
        if batch_wait_s < 0:
            raise ValueError("batch_wait_s must be >= 0")
        self.runner, self.decode, self.batch_wait_s = runner, decode, batch_wait_s
        self._pending: list[tuple[GenRequest, asyncio.Future]] = []
        self._dispatcher: asyncio.Task | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loopcd")
        self.n_batches = 0
        self.n_requests = 0

    @classmethod
    def load(cls, base: str, decode: DecodeConfig, *, adapter: str | Path | None = None,
             max_seq_len: int = 8192, batch_rows: int = 16, batch_wait_s: float = 0.05) -> LoopCDClient:
        """Load the checkpoint in this process (training image, one GPU) and wrap it."""
        from rsi.serve.loop_runner import LoopRunner

        if decode.use_adapter and adapter is None:
            raise ValueError("the decode config asks for the adapter, but none was given")
        runner = LoopRunner.load(base, adapter=adapter, max_seq_len=max_seq_len, batch_rows=batch_rows)
        runner.check(decode)
        return cls(runner, decode, batch_wait_s=batch_wait_s)

    async def aclose(self) -> None:
        self._executor.shutdown(wait=False)

    async def complete(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                       role: Role = Role.student, level: int = 0, ckpt: str = "",
                       messages: list[dict] | None = None, tools: list[dict] | None = None) -> Attempt:
        full = await self.complete_full(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role,
                                        level=level, ckpt=ckpt, messages=messages, tools=tools)
        return full.attempt

    async def complete_full(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                            role: Role = Role.student, level: int = 0, ckpt: str = "",
                            messages: list[dict] | None = None, tools: list[dict] | None = None,
                            extra_body: dict[str, Any] | None = None) -> Completion:
        """One sample. `extra_body` (server sampling options) is not supported and must be empty."""
        if tools:
            raise NotImplementedError("LoopCDClient does not render tool definitions; use a server for tool tasks")
        if extra_body:
            raise NotImplementedError("LoopCDClient takes its sampling options from its DecodeConfig, not extra_body")
        if config.loop_num_passes is not None and config.loop_num_passes != self.decode.passes:
            raise ValueError(f"the request asks for {config.loop_num_passes} passes, this client decodes at "
                             f"{self.decode.passes}")
        msgs = messages if messages is not None else [{"role": "user", "content": prompt}]
        ids = self.runner.encode(msgs, served_effort_name(config.reasoning_effort))
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending.append((GenRequest(tuple(ids), seed=seed, max_new_tokens=config.max_tokens), fut))
        self.n_requests += 1
        if self._dispatcher is None or self._dispatcher.done():
            self._dispatcher = asyncio.ensure_future(self._drain())
        gen: Generation = await fut
        turn = parse_turn(self.runner.decode(gen.token_ids))
        attempt = Attempt(
            attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=turn.answer, n_api_calls=1,
            out_tokens=len(gen.token_ids), wall_s=gen.wall_s,
            gpu_s=gen.wall_s / gen.batch_rows,  # the GPU is shared evenly by the rows of the batch
            seed=seed)
        usage = {"prompt_tokens": gen.n_prompt_tokens, "completion_tokens": len(gen.token_ids),
                 "decode": self.decode.mode, "passes": list(self.decode.pass_counts),
                 "omega_mean": gen.omega_mean, "batch_rows": gen.batch_rows}
        return Completion(attempt=attempt, reasoning=turn.reasoning, finish_reason=gen.finish_reason,
                          usage=usage, replica="in-process")

    # ------------------------------------------------------------------ internals

    def _take(self) -> list[tuple[GenRequest, asyncio.Future]]:
        """Remove and return one batch: the prompt length with the most waiting requests (the
        one waiting longest on a tie), oldest first, at most `runner.batch_rows` of them."""
        count: dict[int, int] = {}
        for req, _ in self._pending:
            count[len(req.prompt_ids)] = count.get(len(req.prompt_ids), 0) + 1
        best = max(count, key=lambda n: count[n])  # max keeps the first of equal counts: the oldest length
        rows = int(getattr(self.runner, "batch_rows", 16))
        batch = [p for p in self._pending if len(p[0].prompt_ids) == best][:rows]
        taken = {id(p) for p in batch}
        self._pending = [p for p in self._pending if id(p) not in taken]
        return batch

    async def _drain(self) -> None:
        loop = asyncio.get_running_loop()
        while self._pending:
            if self.batch_wait_s:
                await asyncio.sleep(self.batch_wait_s)
            batch = self._take()
            self.n_batches += 1
            try:
                gens = await loop.run_in_executor(self._executor, self.runner.generate,
                                                  [req for req, _ in batch], self.decode)
            except BaseException as e:  # an error goes to every caller of the batch; a cancellation cancels them
                for _, fut in batch:
                    if fut.done():
                        continue
                    if isinstance(e, Exception):
                        fut.set_exception(e)
                    else:
                        fut.cancel()
                if not isinstance(e, Exception):
                    raise
                continue
            for (_, fut), gen in zip(batch, gens):
                if not fut.done():
                    fut.set_result(gen)
