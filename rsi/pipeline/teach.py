"""TEACH: the escalation ladder on every task the student did not solve every time (p_S < 1).

The teacher is the same checkpoint with more compute. Measurements (docs/compat.md) showed
that a higher reasoning effort alone does not raise accuracy, so the default ladder starts
at L2 (several samples, the verifier picks) and ends at L3 (revision with the verifier's
failure flags), at the standard effort. `teacher.params` of the strategy overrides:
start_level, max_level, reasoning_effort, max_tokens, k_schedule, max_revisions,
max_parallel, task_concurrency.

Not wired in this MVP: `rsi.teacher.cost_policy.CostPolicy` (the starting level is fixed),
and re-attempting the unsolved pool of earlier generations (the pool is only recorded).
"""
from __future__ import annotations

import asyncio
import json

from rsi.orchestrator.stages import StageContext, StageFailure, TeachInput, TeachOutput
from rsi.pipeline.runtime import RecordingClient, Runtime, write_json_atomic
from rsi.store.schemas import Task, Verdict
from rsi.teacher.ladder import LadderPolicy, TeacherResult, solve


def ladder_policy(rt: Runtime, params: dict) -> LadderPolicy:
    std = rt.standard
    return LadderPolicy(
        start_level=int(params.get("start_level", 2)), max_level=int(params.get("max_level", 3)),
        reasoning_effort=float(params.get("reasoning_effort", std.reasoning_effort)),
        max_tokens=int(params.get("max_tokens", std.max_tokens)),
        k_schedule=tuple(int(k) for k in params.get("k_schedule", (4, 8, 16))),
        max_revisions=int(params.get("max_revisions", 3)), max_parallel=int(params.get("max_parallel", 16)),
    )


def _summary(res: TeacherResult) -> dict:
    return {"solved": res.solved, "winner": res.winner.attempt_id if res.winner else None,
            "attempts": [a.attempt_id for a in res.attempts], "passed": [v.passed for v in res.verdicts],
            "total_tokens": res.total_tokens, "start_level": res.start_level, "final_level": res.final_level,
            "stop_reason": res.stop_reason, "n_errors": res.n_errors}


class Teach:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: TeachInput) -> TeachOutput:
        rt = self.rt
        params = rt.strategy(ctx).teacher.params
        policy = ladder_policy(rt, params)
        p_s = rt.get_json(inp.student_attempt_set_ref)["p_s"]
        todo = [t for t in rt.tasks(rt.get_json(inp.task_set_ref)["task_ids"])
                if t.task_id in p_s and p_s[t.task_id] < 1.0]
        if todo:
            rt.ensure_served([ctx.parent_ckpt])
        done_dir = ctx.work_dir / "teach"  # one summary per finished task: a rerun skips those
        done_dir.mkdir(parents=True, exist_ok=True)

        def verify_fn(task: Task, text: str) -> Verdict:  # run by the ladder in a worker thread
            return rt.verify(task, text)

        async def main():
            client = RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ctx.parent_ckpt)))
            sem = asyncio.Semaphore(int(params.get("task_concurrency", 32)))

            async def one(task: Task) -> dict:
                cache = done_dir / f"{task.task_id}.json"
                if cache.is_file():
                    return json.loads(cache.read_text())
                async with sem:
                    res = await solve(client, task, verify_fn, ckpt=ctx.parent_ckpt, seed=ctx.seed,
                                      policy=policy, budget_tokens=inp.b_max_tokens)
                for v in res.verdicts:
                    rt.put_verdict(ctx, v)
                s = _summary(res)
                if (res.solved or res.n_errors == 0) and client.exceeded is None and not ctx.replay:
                    write_json_atomic(cache, s)
                return s

            try:
                out = await asyncio.gather(*[one(t) for t in todo])
            finally:
                await client.aclose()
            client.raise_if_exceeded()
            return out

        summaries = asyncio.run(main())
        results = {t.task_id: s for t, s in zip(todo, summaries)}
        broken = [tid for tid, s in results.items() if not s["solved"] and s["n_errors"] and not s["attempts"]]
        if todo and len(broken) > len(todo) / 2:
            raise StageFailure(f"every teacher request failed for {len(broken)} of {len(todo)} tasks; is the "
                               f"server at {rt.urls} up? Rerun to retry them.")
        unsolved = sorted(tid for tid, s in results.items() if not s["solved"])
        out = {
            "gen": ctx.gen, "ckpt": ctx.parent_ckpt, "b_max_tokens": inp.b_max_tokens,
            "policy": {"start_level": policy.start_level, "max_level": policy.max_level,
                       "reasoning_effort": policy.reasoning_effort, "max_tokens": policy.max_tokens,
                       "k_schedule": list(policy.k_schedule), "max_revisions": policy.max_revisions},
            "results": results,
        }
        return TeachOutput(
            attempt_set_ref=rt.put_json(ctx, "teacher_attempts.json", out), n_attempted=len(todo),
            n_solved=len(todo) - len(unsolved),
            unsolved_pool_ref=rt.put_json(ctx, "unsolved_pool.json", {"gen": ctx.gen, "task_ids": unsolved}))
