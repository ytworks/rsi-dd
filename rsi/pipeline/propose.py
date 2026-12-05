"""PROPOSE: the current checkpoint writes programs; validated ones become tasks.

The reference buffer a call sees is a pure function of what is already recorded: the
hand-written starters, plus the buffer left by the last PROPOSE of the closest earlier
generation, plus the references accepted in earlier rounds of this generation. Each
task-set artifact carries the buffer *after* its own batch (`buffer_ref`), so nothing
mutable is shared and a rerun of an interrupted PROPOSE sees the same buffer.

MVP limits, stated plainly: every accepted program enters the buffer (not only those that
survive the frontier filter), and the difficulty is the strategy's value as passed in
(`rsi.curriculum.frontier.DifficultyController` is not wired).
"""
from __future__ import annotations

import asyncio
from typing import Any

from rsi.curriculum.azr_tasks import KINDS, render, render_call
from rsi.curriculum.proposer import (
    ProposerConfig,
    Reference,
    TripleBuffer,
    program_hash,
    propose,
)
from rsi.orchestrator.stages import (
    ProposeInput,
    ProposeOutput,
    StageContext,
    StageFailure,
    State,
)
from rsi.pipeline.runtime import RecordingClient, Runtime
from rsi.store.schemas import InferenceConfig

# (program, calls, description, difficulty). Hand-written and trusted: the examples shown to the
# model are computed by running them in-process (model-written code only ever runs in the sandbox).
_STARTERS: tuple[tuple[str, tuple[tuple, ...], str, float], ...] = (
    ("def f(s):\n"
     "    out = []\n"
     "    i = 0\n"
     "    while i < len(s):\n"
     "        j = i\n"
     "        while j < len(s) and s[j] == s[i]:\n"
     "            j += 1\n"
     "        out.append((s[i], j - i))\n"
     "        i = j\n"
     "    return out\n",
     (("aaabcc",), ("",), ("abab",)), "Run-length encodes a string into (character, count) pairs.", 0.3),
    ("def f(n):\n"
     "    steps = 0\n"
     "    while n != 1:\n"
     "        n = n // 2 if n % 2 == 0 else 3 * n + 1\n"
     "        steps += 1\n"
     "    return steps\n",
     ((6,), (1,), (27,)), "Counts the Collatz steps needed to reach 1.", 0.4),
    ("def f(words):\n"
     "    groups = {}\n"
     "    for w in words:\n"
     "        groups.setdefault(len(w), []).append(w)\n"
     "    return {k: sorted(v) for k, v in sorted(groups.items())}\n",
     ((["pear", "fig", "kiwi", "plum", "yam"],), ([],), (["a", "bb", "a"],)),
     "Groups words by length, with the groups and their members sorted.", 0.3),
    ("def f(n, b):\n"
     "    digits = []\n"
     "    while n > 0:\n"
     "        digits.append(n % b)\n"
     "        n //= b\n"
     "    return sum(d * d for d in digits), digits[::-1]\n",
     ((255, 16), (10, 2), (0, 7)), "Returns the sum of squared base-b digits of n and the digits themselves.", 0.5),
    ("def f(xs):\n"
     "    best = cur = 0\n"
     "    start = 0\n"
     "    span = (0, 0)\n"
     "    for i, x in enumerate(xs):\n"
     "        if cur <= 0:\n"
     "            cur, start = x, i\n"
     "        else:\n"
     "            cur += x\n"
     "        if cur > best:\n"
     "            best, span = cur, (start, i + 1)\n"
     "    return best, span\n",
     (([2, -3, 4, -1, 2, -5, 3],), ([-1, -2],), ([1, 2, 3],)),
     "Finds the largest sum of a contiguous run and the half-open index range where it occurs.", 0.6),
)


def starter_references() -> tuple[Reference, ...]:
    refs = []
    for program, calls, description, difficulty in _STARTERS:
        ns: dict[str, Any] = {}
        exec(program, ns)
        examples = tuple((render_call(args), render(ns["f"](*args))) for args in calls)
        refs.append(Reference(program_hash(program), program, examples, description, difficulty))
    return tuple(refs)


def _last_propose_buffer(rt: Runtime, gen: int) -> str | None:
    """`buffer_ref` left by the last completed PROPOSE of the closest earlier generation."""
    from rsi.orchestrator.state_machine import read_envelope

    for g in range(gen - 1, -1, -1):
        refs = [ref for state, _, ref in rt.registry.done_states(g) if state == State.PROPOSE.value]
        if refs:
            out = read_envelope(rt.artifacts, refs[-1])["output"]
            return rt.get_json(out["task_set_ref"])["buffer_ref"]
    return None


def load_buffer(rt: Runtime, gen: int, prior_task_set_refs: tuple[str, ...]) -> TripleBuffer:
    ref = (rt.get_json(prior_task_set_refs[-1])["buffer_ref"] if prior_task_set_refs
           else _last_propose_buffer(rt, gen))
    if ref is None:
        return TripleBuffer(starter_references())
    return TripleBuffer.from_json(rt.artifacts.get_bytes(ref).decode())


class Propose:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: ProposeInput) -> ProposeOutput:
        rt = self.rt
        p = rt.strategy(ctx).curriculum.params
        std = rt.standard
        profile = rt.get_json(inp.profile_ref)
        buffer = load_buffer(rt, ctx.gen, inp.prior_task_set_refs)
        rt.ensure_served([ctx.parent_ckpt])
        n = int(p.get("n_proposals", inp.n_tasks))  # one model call per proposal; each gives up to 3 tasks
        cfg = ProposerConfig(
            inference=InferenceConfig(reasoning_effort=float(p.get("reasoning_effort", std.reasoning_effort)),
                                      max_tokens=int(p.get("max_tokens", std.max_tokens))),
            n_refs=int(p.get("n_refs", 3)), capability_hint=profile.get("hint", ""),
            kinds=tuple(p.get("kinds", KINDS)), n_inputs=int(p.get("n_inputs", 6)),
            max_similarity=float(p.get("max_similarity", 0.85)), validate_concurrency=rt.verify_concurrency,
        )

        async def main():
            client = RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ctx.parent_ckpt)))
            try:
                batch = await propose(client, n, gen=ctx.gen, ckpt=ctx.parent_ckpt, seed=ctx.seed, buffer=buffer,
                                      difficulty=inp.difficulty, config=cfg)
            finally:
                await client.aclose()
            client.raise_if_exceeded()
            return batch

        batch = asyncio.run(main())
        failed = batch.rejections.get("request_failed", 0)
        if n and failed > n / 2:
            raise StageFailure(f"{failed} of {n} proposal requests failed; is the server at {rt.urls} up? "
                               "Rerun to retry only the failed requests.")
        for t in batch.tasks:
            rt.put_task(ctx, t)
        after = TripleBuffer(buffer, ngram=buffer.ngram)
        after.extend(batch.references)
        task_set = {
            "gen": ctx.gen, "round": inp.round, "relaxed": inp.relaxed, "difficulty": inp.difficulty,
            "proposer_ckpt": ctx.parent_ckpt, "task_ids": [t.task_id for t in batch.tasks],
            "n_proposed": batch.n_proposed, "n_accepted": batch.n_accepted, "rejections": batch.rejections,
            "records": [{"index": r.index, "status": r.status, "program_hash": r.program_hash,
                         "attempt_id": r.attempt.attempt_id if r.attempt else None,
                         "out_tokens": r.attempt.out_tokens if r.attempt else None,
                         "redundancy": r.redundancy, "task_ids": list(r.task_ids), "flags": list(r.flags)}
                        for r in batch.records],
            "buffer_size": len(after),
            "buffer_ref": rt.put_blob(ctx, "buffer.json", after.to_json().encode()),
        }
        return ProposeOutput(task_set_ref=rt.put_json(ctx, "task_set.json", task_set),
                             n_proposed=batch.n_proposed, n_valid=batch.n_accepted)
