"""VERIFY: gather the verdicts and build the experience candidates.

Student answers were verified in STUDENT (p_S is needed before TEACH) and teacher answers
inside the ladder. This stage adds an independent second verification of every answer that
is about to become training material: for each task with p_S < 1 the verified answers
(the teacher's winner and the student's own correct samples) are checked again, shortest
first, until one passes again. An answer that passed once and fails the recheck is dropped
and listed under `recheck_failed`.
"""
from __future__ import annotations

import asyncio

from rsi.orchestrator.stages import StageContext, VerifyInput, VerifyOutput
from rsi.pipeline.runtime import Runtime
from rsi.store.schemas import Task


class Verify:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: VerifyInput) -> VerifyOutput:
        rt = self.rt
        student = rt.get_json(inp.student_attempt_set_ref)
        teacher = rt.get_json(inp.teacher_attempt_set_ref)["results"]
        tasks = {t.task_id: t for t in rt.tasks(student["attempts"])}

        verdicts: dict[str, bool] = {}
        for tid, aids in student["attempts"].items():
            verdicts.update(zip(aids, student["passed"][tid]))
        for res in teacher.values():
            verdicts.update(zip(res["attempts"], res["passed"]))

        async def recheck(task: Task, aids: list[str], sem: asyncio.Semaphore):
            """(the shortest answer that passes again, ids that failed the recheck)"""
            failed = []
            for att in sorted(rt.attempts(aids), key=lambda a: (a.out_tokens, a.attempt_id)):
                v = await rt.verify_attempt(task, att, sem)
                if v.passed:
                    return att, failed
                failed.append(att.attempt_id)
            return None, failed

        async def main():
            sem = asyncio.Semaphore(rt.verify_concurrency)
            jobs = []
            for tid, p_s in student["p_s"].items():
                if p_s >= 1.0:
                    continue
                aids = [a for a, ok in zip(student["attempts"][tid], student["passed"][tid]) if ok]
                win = teacher.get(tid, {}).get("winner")
                jobs.append((tid, recheck(tasks[tid], aids + ([win] if win else []), sem)))
            return [t for t, _ in jobs], await asyncio.gather(*[j for _, j in jobs])

        tids, checked = asyncio.run(main())
        candidates, recheck_failed = [], []
        for tid, (best, failed) in zip(tids, checked):
            recheck_failed += failed
            res, task = teacher.get(tid), tasks[tid]
            candidates.append({
                "task_id": tid, "domain": task.domain, "kind": task.kind, "p_s": student["p_s"][tid],
                "teacher_ran": res is not None, "teacher_solved": bool(res and res["solved"]),
                "teacher_cost_tokens": res["total_tokens"] if res else 0,
                "redundancy": round(1.0 - task.novelty, 6) if task.novelty is not None else 0.0,
                "student_attempt_ids": student["attempts"][tid],
                # the shortest answer that passed twice, or None (then the task goes to the unsolved pool)
                "solution": None if best is None else {
                    "attempt_id": best.attempt_id, "role": best.role.value, "level": best.level,
                    "out_tokens": best.out_tokens},
            })
        n_cand = sum(c["solution"] is not None for c in candidates)
        return VerifyOutput(
            verdict_set_ref=rt.put_json(ctx, "verdicts.json", {"gen": ctx.gen, "passed": verdicts}),
            experience_candidates_ref=rt.put_json(ctx, "candidates.json", {
                "gen": ctx.gen, "candidates": candidates, "recheck_failed": sorted(recheck_failed)}),
            n_verdicts=len(verdicts), n_passed=sum(verdicts.values()), n_candidates=n_cand)
