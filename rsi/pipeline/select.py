"""SELECT (MVP): frontier filter, then one training example per kept task.

A task is kept when the student did not solve it every time (p_S < 1) and a verified
answer exists (p_T > 0). The verified answer may be the teacher's or one of the student's
own correct samples (an unstable task): the student's n samples plus the verifier are the
same procedure as ladder level 2. The example's target is the shortest such answer, with
the model's reasoning when it was recorded, rendered at the standard effort.

Output: `selected_set_ref` is the digest of a JSONL file in the format of
`rsi.train.data.SFTExample`, which `rsi.train.sft.train_sft` reads directly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from rsi.curriculum.frontier import TaskStats, partition
from rsi.orchestrator.stages import SelectInput, SelectOutput, StageContext
from rsi.pipeline.runtime import Runtime
from rsi.store.schemas import Experience, content_hash
from rsi.train.data import SFTExample, served_effort_name


@dataclass(frozen=True)
class Candidate:
    task_id: str
    prompt: str
    answer: str
    reasoning: str | None
    out_tokens: int
    frontier_score: float
    p_s: float


class ExperienceScorer(Protocol):
    """Scores candidates for selection; higher is better, <= 0 drops the candidate."""

    def __call__(self, candidates: list[Candidate]) -> list[float]: ...


def identity_scorer(candidates: list[Candidate]) -> list[float]:
    """Keeps every candidate with the same score, i.e. selection is the frontier filter alone.

    TODO(gradient alignment, docs/PLAN.md §4.6): replace with
    S = w_a*align + w_n*novelty + w_b*brevity - w_r*redundancy - w_h*harm, where align is the
    cosine between a candidate's loss gradient and the gradient of verified solutions on
    diagnostic failures. That needs gradients from the training image; nothing here
    approximates it.
    """
    return [1.0] * len(candidates)


class Select:
    def __init__(self, rt: Runtime, scorer: ExperienceScorer = identity_scorer):
        self.rt, self.scorer = rt, scorer

    def __call__(self, ctx: StageContext, inp: SelectInput) -> SelectOutput:
        rt = self.rt
        params = rt.strategy(ctx).select.params
        rows: dict[str, dict] = {}
        for ref in inp.candidate_refs:
            for c in rt.get_json(ref)["candidates"]:
                rows[c["task_id"]] = c
        stats = [TaskStats(task_id=c["task_id"], domain=c["domain"], p_s=c["p_s"],
                           p_t=1.0 if c["solution"] else 0.0, redundancy=min(1.0, max(0.0, c["redundancy"])))
                 for c in rows.values()]
        part = partition(stats)

        solution_ids = [rows[a.stats.task_id]["solution"]["attempt_id"] for a in part.keep]
        attempts = {a.attempt_id: a for a in rt.attempts(solution_ids)}
        extra = rt.extras.load(ctx.gen, solution_ids) if params.get("include_reasoning", True) else {}
        tasks = {t.task_id: t for t in rt.tasks(a.stats.task_id for a in part.keep)}
        cands = []
        for a in part.keep:  # best frontier score first
            att = attempts[rows[a.stats.task_id]["solution"]["attempt_id"]]
            cands.append(Candidate(a.stats.task_id, tasks[a.stats.task_id].prompt, att.text,
                                   extra.get(att.attempt_id, {}).get("reasoning") or None, att.out_tokens,
                                   a.score, a.stats.p_s))
        scores = self.scorer(cands)
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
        limit = int(params["max_examples"]) if "max_examples" in params else None
        rank = {i: r for r, i in enumerate([i for i in order if scores[i] > 0][:limit])}
        effort = served_effort_name(rt.standard.reasoning_effort)

        lines = []
        for i, c in enumerate(cands):
            row = rows[c.task_id]
            exp = Experience(
                exp_id=content_hash([c.task_id, row["solution"]["attempt_id"], ctx.input_hash]),
                task_id=c.task_id, student_attempt_ids=tuple(row["student_attempt_ids"]),
                # the verified answer the example is built from; a student sample when role is "student"
                teacher_attempt_id=row["solution"]["attempt_id"],
                teacher_cost_tokens=row["teacher_cost_tokens"],
                scores={"select": scores[i], "frontier": c.frontier_score, "p_s": c.p_s,
                        "solution_tokens": float(c.out_tokens),
                        "from_student": float(row["solution"]["role"] == "student")},
                selected=i in rank)
            rt.put_record(ctx, exp)
            if i in rank:
                ex = SFTExample(messages=({"role": "user", "content": c.prompt},), answer=c.answer,
                                reasoning=c.reasoning, reasoning_effort=effort, weight=1.0, id=exp.exp_id)
                lines.append((rank[i], json.dumps(ex.to_dict(), ensure_ascii=False, sort_keys=True)))
        data = "".join(line + "\n" for _, line in sorted(lines)).encode()
        summary = {"n_tasks": len(rows), "keep": len(part.keep), "drop": len(part.drop), "hold": len(part.hold),
                   "n_selected": len(lines), "with_reasoning": sum(cands[i].reasoning is not None for i in rank),
                   "unsolved_pool": sorted(a.stats.task_id for a in part.hold)}
        (ctx.work_dir / "select_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
        return SelectOutput(selected_set_ref=rt.put_blob(ctx, "selected.jsonl", data),
                            n_candidates=len(part.keep), n_selected=len(lines))
