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

Adaptive sampling (dev instruction 2/2 item 3; `student.params.schedule`, e.g. [2, 4, 8], each at most
`student.n_attempts`): every task first gets the smallest number of samples; after each wave a task gets
more (up to the next size) only while they carry a learning signal - not when every sample so far
passed (nothing to learn), nor when every one of at least `stop_failed_after` (4) failed (the teacher
takes it from there). Sample i has the same seed and id as in a fixed run, so the first samples of both
are the same requests. Without a schedule every task gets `n_attempts` samples, as before. A formal
Pass@k measurement uses a fixed k; the output records per task how many samples it got
(`n_samples`) and the schedule.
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


def sample_schedule(params: dict, n_attempts: int) -> list[int]:
    """The cumulative sample counts of the waves: `student.params.schedule` (sizes at most `n_attempts`,
    increasing), else one wave of `n_attempts`."""
    raw = params.get("schedule")
    if raw is None:
        return [n_attempts]
    if not isinstance(raw, (list, tuple)) or not raw or any(type(x) is not int or x < 1 for x in raw):
        raise StageFailure(f"strategy student.params.schedule must be a list of positive integers, got {raw!r}")
    sizes = sorted({min(int(x), n_attempts) for x in raw})
    return sizes


def keep_sampling(passed: list[bool], stop_failed_after: int) -> bool:
    """Whether a task's samples so far still carry signal: not when every one passed, nor when every one of
    at least `stop_failed_after` failed."""
    if passed and all(passed):
        return False
    if len(passed) >= stop_failed_after and not any(passed):
        return False
    return True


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

            sizes = sample_schedule(rt.strategy(ctx).student.params, inp.n_attempts)
            got: list = []
            active, done = list(tasks), 0
            try:
                for size in sizes:  # waves: more samples only for the tasks whose samples still carry signal
                    wave = await asyncio.gather(*[one(t, i) for t in active for i in range(done, size)])
                    got += wave
                    seen: dict[str, list[bool]] = {}
                    for g in got:
                        if g is not None:
                            seen.setdefault(g[0], []).append(g[2].passed)
                    active = [t for t in active if keep_sampling(seen.get(t.task_id, []), stop_failed)]
                    done = size
                    if not active:
                        break
            finally:
                await client.aclose()
            client.raise_if_exceeded()
            return got

        stop_failed = int(rt.strategy(ctx).student.params.get("stop_failed_after", 4))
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
            "schedule": sample_schedule(rt.strategy(ctx).student.params, inp.n_attempts),
            "n_samples": {tid: len(v) for tid, v in passed.items()},
            "p_s": {tid: sum(v) / len(v) for tid, v in passed.items()},
            "n_failed_requests": n_failed,
        }
        return StudentOutput(attempt_set_ref=rt.put_json(ctx, "student_attempts.json", out),
                             n_tasks=len(attempts), n_attempts=sum(len(v) for v in attempts.values()))
