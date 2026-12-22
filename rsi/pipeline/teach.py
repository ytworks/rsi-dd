"""TEACH: the escalation ladder on every task the student did not solve every time (p_S < 1),
and once per generation on the unsolved pool carried over from earlier generations.

The teacher is a checkpoint (`roles.teacher` of the run config, else the generation's parent)
with more compute. Measurements (docs/compat.md) showed that a higher reasoning effort alone
does not raise accuracy, so the default ladder starts at L2 (several samples, the verifier
picks) and ends at L3 (revision with the verifier's failure flags), at the standard effort.
Requests, verification and feedback go through the task's family (`rsi.pipeline.runtime`).

`teacher.params` of the strategy:

    start_level (2), max_level (3)     first and last ladder level; 4 = verifier-guided search
    l2_samples (16) / k_schedule       L2 samples: 4, 8, ... up to l2_samples, or the explicit schedule
    l3_revisions (3) / max_revisions   L3 revision rounds
    search_children (3), search_beam (4), search_expansions (6), search_depth (3), search_history (2)
                                       L4, see rsi.teacher.search
    reasoning_effort, max_tokens       of one sample (default: the standard config)
    adaptive_start (true)              start each task at the level `CostPolicy` draws for its family
                                       and difficulty band, between start_level and max_level
    cost_min_runs (8)                  ladder runs a band needs before that replaces start_level
    retry_pool (true)                  re-attempt the unsolved pool in round 0
    max_parallel (16), task_concurrency (32)
    skip_when_verified (0 = off)       early stop: a task with at least this many student samples that
                                       passed is not given to the teacher (SELECT trains on the student's
                                       own verified answer); counted in `early_stop`
    hard_budget_factor (1.0)           a task no student sample solved gets this times `b_max_tokens`

The output's `level_yield` gives, per ladder level, the attempts, GPU seconds, tokens and the new verified
examples (tasks the student had not solved) - verified examples per added GPU second.

The per-task token budget is the strategy's `teacher.b_max_tokens` (the stage input).

The cost policy and the pool come from the profile of this generation (`profile["state"]`,
written by ANALYZE from the previous generation's results), so they are fixed for the whole
generation: a generation without history starts every task at `start_level` and has no pool.

Track B (`ctx.track`, `rsi.pipeline.trackb`): the ladder above runs on the student-pass replicas;
a task it leaves unsolved goes on to ladder level 5 within the same token budget - the same
weights with more loop passes, on the replica group of that pass count (`track_b.teach.more_passes`)
- and what is still unsolved after that to LoopCD (`track_b.teach.loopcd`, off by default).
LoopCD decodes in-process with torch, so with it enabled the stage works as sub-steps in two
containers (`ctx.steps`, see `rsi.orchestrator.stages`):

    ladder            [dev]    L1-L5 on every task; the summaries are recorded
    loopcd.generate   [train]  LoopCD answers for the unsolved tasks, on the training GPU
    (then, back in the dev image, their verification and the stage's output)

scripts/run_generation.sh follows the hand-overs. Track A does none of this.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import re

from rsi.orchestrator.stages import StageContext, StageFailure, TeachInput, TeachOutput
from rsi.pipeline.runtime import (
    RecordingClient,
    Runtime,
    family_attempt,
    family_for,
    family_name,
    round_generation_state,
    verify_text,
    with_tool_calls,
    write_json_atomic,
)
from rsi.store.schemas import (
    Attempt,
    Role,
    Task,
    Track,
    Verdict,
    content_hash,
    derive_seed,
)
from rsi.teacher import search
from rsi.teacher.cost_policy import CostPolicy
from rsi.teacher.ladder import LadderPolicy, TeacherResult, solve

L2_STEPS = (4, 8, 16, 32)  # cumulative L2 sample counts a strategy's `l2_samples` selects from
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")


def teacher_yield(rt: Runtime, results: dict[str, dict], student_passed: dict[str, list]) -> dict[str, dict]:
    """Per ladder level of the teacher's attempts: how many, their GPU seconds and generated tokens, and the
    new verified examples (tasks solved at that final level that no student sample had solved), with
    `new_verified_per_gpu_s`."""
    out: dict[str, dict] = {}
    for tid, s in results.items():
        for a in (rt.registry.get(Attempt, aid) for aid in s.get("attempts") or ()):
            if a is None:  # a replay stores nothing
                continue
            y = out.setdefault(str(a.level), {"attempts": 0, "gpu_s": 0.0, "tokens": 0, "new_verified": 0})
            y["attempts"] += 1
            y["gpu_s"] += float(a.gpu_s)
            y["tokens"] += int(a.out_tokens)
        if s.get("solved") and not any(student_passed.get(tid, ())):
            y = out.setdefault(str(s["final_level"]), {"attempts": 0, "gpu_s": 0.0, "tokens": 0, "new_verified": 0})
            y["new_verified"] += 1
    for y in out.values():
        y["gpu_s"] = round(y["gpu_s"], 3)
        y["new_verified_per_gpu_s"] = round(y["new_verified"] / y["gpu_s"], 6) if y["gpu_s"] > 0 else None
    return dict(sorted(out.items()))


def ladder_policy(rt: Runtime, params: dict) -> LadderPolicy:
    std = rt.standard
    if "k_schedule" in params:
        ks = tuple(int(k) for k in params["k_schedule"])
    else:
        ks = tuple(k for k in L2_STEPS if k <= int(params.get("l2_samples", 16)))
    defaults = LadderPolicy()
    try:
        return LadderPolicy(
            start_level=int(params.get("start_level", 2)), max_level=int(params.get("max_level", 3)),
            reasoning_effort=float(params.get("reasoning_effort", std.reasoning_effort)),
            max_tokens=int(params.get("max_tokens", std.max_tokens)), k_schedule=ks,
            max_revisions=int(params.get("max_revisions", params.get("l3_revisions", 3))),
            max_parallel=int(params.get("max_parallel", 16)),
            **{k: int(params.get(k, getattr(defaults, k))) for k in (
                "search_children", "search_beam", "search_expansions", "search_depth", "search_history")})
    except ValueError as e:
        raise StageFailure(f"teacher.params of the strategy give no valid ladder: {e}") from e


def cost_policy(policy: LadderPolicy, params: dict, state: dict) -> CostPolicy | None:
    """The carried-over cost policy over this strategy's levels, or None when the start is fixed."""
    stored = state.get("cost_policy")
    if not params.get("adaptive_start", True) or not stored or policy.start_level == policy.max_level:
        return None
    return CostPolicy.from_dict(stored).with_levels(tuple(range(policy.start_level, policy.max_level + 1)))


def _summary(res: TeacherResult, family: str, carried: dict | None) -> dict:
    return {"solved": res.solved, "winner": res.winner.attempt_id if res.winner else None,
            "attempts": [a.attempt_id for a in res.attempts], "passed": [v.passed for v in res.verdicts],
            "total_tokens": res.total_tokens, "start_level": res.start_level, "final_level": res.final_level,
            "stop_reason": res.stop_reason, "n_errors": res.n_errors,
            "family": family, "levels": [a.level for a in res.attempts], "revision_of": list(res.revision_of),
            "search_expansions": res.search_expansions,
            # a task of the unsolved pool: what the generation that proposed it measured
            "carried": None if carried is None else {
                k: carried[k] for k in ("p_s", "student_attempt_ids", "since_gen", "tries")}}


def _cache_name(task_id: str) -> str:
    return task_id if _SAFE_NAME.match(task_id) else content_hash(task_id)


class Teach:
    def __init__(self, rt: Runtime):
        self.rt = rt
        if rt.config.track == Track.b:  # a Track B run without its settings stops here, before any stage has run
            from rsi.pipeline import trackb

            trackb.trackb_config(rt.config)

    def __call__(self, ctx: StageContext, inp: TeachInput) -> TeachOutput:
        rt = self.rt
        params = rt.strategy(ctx).teacher.params
        policy = ladder_policy(rt, params)
        teacher = rt.role_ckpt(ctx, "teacher")
        task_set = rt.get_json(inp.task_set_ref)
        known = task_set.get("task_family", {})
        state = round_generation_state(rt, task_set)
        student_set = rt.get_json(inp.student_attempt_set_ref)
        p_s, s_passed = student_set["p_s"], student_set.get("passed", {})
        todo = [t for t in rt.tasks(task_set["task_ids"]) if t.task_id in p_s and p_s[t.task_id] < 1.0]
        # early stop (dev instruction 2/2 item 3): a task whose student samples already hold enough verified
        # answers needs no teacher (SELECT trains on the student's own); the unsolved get a larger budget
        enough = int(params.get("skip_when_verified", 0))
        skipped = sorted(t.task_id for t in todo if enough > 0 and sum(s_passed.get(t.task_id, ())) >= enough)
        todo = [t for t in todo if t.task_id not in set(skipped)]
        hard = float(params.get("hard_budget_factor", 1.0))
        if hard < 1.0:
            raise StageFailure(f"strategy teacher.params.hard_budget_factor must be >= 1, got {hard}")

        def budget_of(task: Task) -> int:
            """`b_max_tokens`, times `hard_budget_factor` for a task the student never solved."""
            return int(inp.b_max_tokens * (hard if not any(s_passed.get(task.task_id, ())) else 1.0))
        families = {t.task_id: family_name(t, known) for t in todo}
        carried: dict[str, dict] = {}
        if task_set.get("round", 0) == 0 and params.get("retry_pool", True):
            in_set = set(task_set["task_ids"])
            pool = {e["task_id"]: e for e in state["unsolved_pool"] if e["task_id"] not in in_set}
            for task in rt.tasks(pool):
                try:
                    families[task.task_id] = family_name(task)
                except StageFailure:  # its family is not registered any more: the task stays unattempted
                    continue
                carried[task.task_id] = pool[task.task_id]
                todo.append(task)
        cost = cost_policy(policy, params, state)
        min_runs = int(params.get("cost_min_runs", 8))
        score_fn = search.visible_example_score if policy.max_level >= search.LEVEL else None
        l5 = None  # Track B: ladder level 5 (more loop passes) for what L1-L4 leave unsolved
        if ctx.track == Track.b:
            from rsi.pipeline import trackb

            l5 = trackb.MorePasses(trackb.TrackB.open(rt), ctx)
        done_dir = ctx.work_dir / "teach"  # one summary per finished task: a rerun skips those
        done_dir.mkdir(parents=True, exist_ok=True)

        def verify_fn(task: Task, text: str, attempt: Attempt | None = None) -> Verdict:
            # run by the ladder in a worker thread
            return verify_text(rt, task, text, tool_calls=attempt.tool_calls if attempt is not None else None)

        def start_level(task: Task) -> int:
            if cost is None:
                return policy.start_level
            return cost.choose(families[task.task_id], task.est_difficulty,
                               seed=derive_seed(ctx.seed, task.task_id, "start"),
                               default=policy.start_level, min_runs=min_runs)

        async def main():
            client = RecordingClient(rt, ctx, rt.client_factory(rt.model_name(teacher)))
            sem = asyncio.Semaphore(int(params.get("task_concurrency", 32)))

            async def attempt_fn(task: Task, *, config, seed, level, messages):
                # a tool_use task needs tool calls allowed (`tool_use.max_tool_calls`); others are unchanged
                return await family_attempt(rt, ctx, client, task, config=with_tool_calls(rt, task, config),
                                            seed=seed, ckpt=teacher,
                                            role=Role.teacher, level=level, messages=messages)

            async def one(task: Task) -> dict:
                cache = done_dir / f"{_cache_name(task.task_id)}.json"
                if cache.is_file():
                    return json.loads(cache.read_text())
                async with sem:
                    res = await solve(client, task, verify_fn, ckpt=teacher, seed=ctx.seed,
                                      policy=dataclasses.replace(policy, start_level=start_level(task)),
                                      budget_tokens=budget_of(task), attempt_fn=attempt_fn,
                                      feedback_fn=family_for(task).feedback, score_fn=score_fn)
                    if l5 is not None:
                        res = await l5.extend(res, task, verify_fn, seed=ctx.seed, budget_tokens=budget_of(task),
                                              feedback_fn=family_for(task).feedback)
                for v in res.verdicts:
                    rt.put_verdict(ctx, v)
                s = _summary(res, families[task.task_id], carried.get(task.task_id))
                within = client.exceeded is None and (l5 is None or l5.exceeded is None)
                if (res.solved or res.n_errors == 0) and within and not ctx.replay:
                    write_json_atomic(cache, s)
                return s

            try:
                out = await asyncio.gather(*[one(t) for t in todo])
            finally:
                await client.aclose()
                if l5 is not None:
                    await l5.aclose()
            client.raise_if_exceeded()
            if l5 is not None:
                l5.raise_if_exceeded()
            return out

        def run_ladder() -> list[dict]:
            """The ladder on every task of `todo`: one summary each, in that order."""
            if todo:
                rt.ensure_served([teacher])
                if l5 is not None:
                    l5.prepare()
            summaries = asyncio.run(main())
            broken = [s for s in summaries if not s["solved"] and s["n_errors"] and not s["attempts"]]
            if todo and len(broken) > len(todo) / 2:
                raise StageFailure(f"every teacher request failed for {len(broken)} of {len(todo)} tasks; is the "
                                   f"server at {rt.urls} up? Rerun to retry them.")
            return summaries

        if l5 is not None and l5.tb.cfg.teach.loopcd.enabled:
            # LoopCD continues in the training image: the ladder's result is recorded as a sub-step, so the
            # process there (and the one that verifies afterwards) reads it instead of asking the servers.
            step = ctx.steps.run("ladder", lambda: {"task_ids": [t.task_id for t in todo], "summaries": run_ladder()},
                                 container="dev")
            if step["task_ids"] != [t.task_id for t in todo]:
                raise StageFailure("the tasks of this TEACH differ from those its recorded ladder sub-step worked "
                                   "on (the registry or the task families changed between the containers)")
            summaries = step["summaries"]
        else:
            summaries = run_ladder()
        results = {t.task_id: s for t, s in zip(todo, summaries)}
        if l5 is not None:
            results = trackb.loopcd_teach(rt, ctx, todo, results, b_max_tokens=inp.b_max_tokens, tb=l5.tb)
        unsolved = sorted(tid for tid, s in results.items() if not s["solved"])
        level_yield = teacher_yield(rt, results, s_passed)
        starts: dict[str, int] = {}
        for s in results.values():
            starts[str(s["start_level"])] = starts.get(str(s["start_level"]), 0) + 1
        out = {
            "gen": ctx.gen, "ckpt": teacher, "b_max_tokens": inp.b_max_tokens,
            "policy": {"start_level": policy.start_level, "max_level": policy.max_level,
                       "reasoning_effort": policy.reasoning_effort, "max_tokens": policy.max_tokens,
                       "k_schedule": list(policy.k_schedule), "max_revisions": policy.max_revisions,
                       "search": {k: getattr(policy, f"search_{k}") for k in (
                           "children", "beam", "expansions", "depth", "history")},
                       "adaptive_start": cost is not None, "cost_min_runs": min_runs},
            "start_levels": dict(sorted(starts.items())),
            # per ladder level: attempts, GPU seconds, tokens and the verified examples the student had not
            # found (a task solved at that final level), and their ratio (dev instruction 2/2 item 3)
            "level_yield": level_yield,
            "early_stop": {"skip_when_verified": enough, "n_skipped": len(skipped), "hard_budget_factor": hard},
            "n_carried": len(carried), "n_carried_solved": sum(results[t]["solved"] for t in carried),
            "results": results,
        }
        if l5 is not None:
            cfg = l5.tb.cfg
            out["track_b"] = {"student_passes": cfg.student_passes, "teacher_passes": cfg.teacher_passes,
                              "teacher_weights": cfg.teacher_weights,
                              "more_passes": [s.model_dump(mode="json") for s in cfg.steps()],
                              "loopcd": cfg.teach.loopcd.enabled,
                              # what the servers were verified to serve before the ladder ran (rsi.serve.passcheck)
                              "serving": l5.serving,
                              "n_solved_at_level_5": sum(
                                  s["solved"] and s["final_level"] == trackb.MORE_PASSES_LEVEL
                                  for s in results.values())}
        return TeachOutput(
            attempt_set_ref=rt.put_json(ctx, "teacher_attempts.json", out), n_attempted=len(todo),
            n_solved=len(todo) - len(unsolved),
            unsolved_pool_ref=rt.put_json(ctx, "unsolved_pool.json", {"gen": ctx.gen, "task_ids": unsolved}))
