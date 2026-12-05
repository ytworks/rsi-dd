"""STUDENT: n samples per task at the standard config, each verified.

The student is `roles.student` of the run config, else the generation's parent checkpoint.
Samples and verdicts go through the task's family (`rsi.pipeline.runtime`). A task of the
`tool_use` family is sampled with a tool-call cap (`rsi.pipeline.runtime.with_tool_calls`):
`tool_use.max_tool_calls` of the run configuration when it is set, whatever the standard config
allows; else the standard config's own `max_tool_calls` when it is above 0; else
`DEFAULT_TOOL_CALLS`. Every other task gets the standard config unchanged.

A sample of a `tool_use` task is one episode of the family's function-calling loop
(`rsi.curriculum.families.tool_use.ToolUseFamily.attempt`). Every model turn is a request of its
own (task id "<task id>/turn<k>"), which `RecordingClient` stores with its reasoning; every later
request declares the tools and sends the earlier turns back with their reasoning, text and calls
as the server returned them, and each trace record carries the digest of its turn as it was sent
back (`turn_sha256`), so training can rebuild exactly what the model saw and leave out an episode
it cannot. The episode itself is stored as one `Attempt` under the sample's own id
(`family_attempt`). The stage's output lists, per task, only those sample ids (`attempts`), never
the requests of the turns: Track B's TRAIN chooses its tasks from them
(`rsi.pipeline.trackb.student_stage_attempts`).
"""
from __future__ import annotations

import asyncio

from rsi.orchestrator.stages import (
    StageContext,
    StageFailure,
    StudentInput,
    StudentOutput,
)
from rsi.pipeline.runtime import (
    RecordingClient,
    Runtime,
    family_attempt,
    verify_answer,
    with_tool_calls,
)
from rsi.store.schemas import Role, Task, derive_seed

MAX_FAILED_FRACTION = 0.1  # of requests; above it the stage fails and a rerun retries only those


class Student:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: StudentInput) -> StudentOutput:
        rt = self.rt
        tasks = rt.tasks(rt.get_json(inp.task_set_ref)["task_ids"])
        known = rt.verdict_index(ctx.gen)
        student = rt.role_ckpt(ctx, "student")
        model = rt.model_name(student)
        rt.ensure_served([student])

        async def main():
            client = RecordingClient(rt, ctx, rt.client_factory(model))
            sem = asyncio.Semaphore(rt.verify_concurrency)

            async def one(task: Task, i: int):
                try:
                    att = await family_attempt(
                        rt, ctx, client, task, config=with_tool_calls(rt, task, inp.inference),
                        seed=derive_seed(ctx.seed, task.task_id, "student", i),
                        ckpt=student, role=Role.student, level=0)
                except (asyncio.CancelledError, StageFailure):
                    raise
                except Exception:
                    return None
                verdict = known.get(att.attempt_id)
                if verdict is None:
                    verdict = await verify_answer(rt, task, att, sem)
                    rt.put_verdict(ctx, verdict)
                return task.task_id, att, verdict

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
                tid, att, verdict = g
                attempts.setdefault(tid, []).append(att.attempt_id)
                passed.setdefault(tid, []).append(verdict.passed)
        out = {
            "gen": ctx.gen, "task_set_ref": inp.task_set_ref, "ckpt": student, "model": model,
            "n_attempts_per_task": inp.n_attempts, "attempts": attempts, "passed": passed,
            "p_s": {tid: sum(v) / len(v) for tid, v in passed.items()},
            "n_failed_requests": n_failed,
        }
        return StudentOutput(attempt_set_ref=rt.put_json(ctx, "student_attempts.json", out),
                             n_tasks=len(attempts), n_attempts=sum(len(v) for v in attempts.values()))
