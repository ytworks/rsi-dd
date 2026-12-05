"""STUDENT: n samples per task at the standard config with the current checkpoint, each verified."""
from __future__ import annotations

import asyncio

from rsi.orchestrator.stages import (
    StageContext,
    StageFailure,
    StudentInput,
    StudentOutput,
)
from rsi.pipeline.runtime import RecordingClient, Runtime
from rsi.store.schemas import Role, Task, derive_seed

MAX_FAILED_FRACTION = 0.1  # of requests; above it the stage fails and a rerun retries only those


class Student:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: StudentInput) -> StudentOutput:
        rt = self.rt
        tasks = rt.tasks(rt.get_json(inp.task_set_ref)["task_ids"])
        known = rt.verdict_index(ctx.gen)
        model = rt.model_name(ctx.parent_ckpt)
        rt.ensure_served([ctx.parent_ckpt])

        async def main():
            client = RecordingClient(rt, ctx, rt.client_factory(model))
            sem = asyncio.Semaphore(rt.verify_concurrency)

            async def one(task: Task, i: int):
                try:
                    att = await client.complete(
                        task_id=task.task_id, prompt=task.prompt, config=inp.inference,
                        seed=derive_seed(ctx.seed, task.task_id, "student", i),
                        role=Role.student, level=0, ckpt=ctx.parent_ckpt)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    return None
                verdict = known.get(att.attempt_id)
                if verdict is None:
                    verdict = await rt.verify_attempt(task, att, sem)
                    rt.put_verdict(ctx, verdict)
                return att, verdict

            try:
                got = await asyncio.gather(*[one(t, i) for t in tasks for i in range(inp.n_attempts)])
            finally:
                await client.aclose()
            client.raise_if_exceeded()
            return got

        got = asyncio.run(main())
        n_failed = sum(g is None for g in got)
        if got and n_failed > MAX_FAILED_FRACTION * len(got):
            raise StageFailure(f"{n_failed} of {len(got)} student requests failed; is the server at {rt.urls} "
                               f"serving {model!r}? Rerun to retry only the failed requests.")
        attempts: dict[str, list[str]] = {}
        passed: dict[str, list[bool]] = {}
        for g in got:  # ordered by task, then sample index
            if g is not None:
                attempts.setdefault(g[0].task_id, []).append(g[0].attempt_id)
                passed.setdefault(g[0].task_id, []).append(g[1].passed)
        out = {
            "gen": ctx.gen, "task_set_ref": inp.task_set_ref, "ckpt": ctx.parent_ckpt, "model": model,
            "n_attempts_per_task": inp.n_attempts, "attempts": attempts, "passed": passed,
            "p_s": {tid: sum(v) / len(v) for tid, v in passed.items()},
            "n_failed_requests": n_failed,
        }
        return StudentOutput(attempt_set_ref=rt.put_json(ctx, "student_attempts.json", out),
                             n_tasks=len(attempts), n_attempts=sum(len(v) for v in attempts.values()))
