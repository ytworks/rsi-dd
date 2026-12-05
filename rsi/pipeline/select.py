"""SELECT: frontier filter, redundancy filter, one training example per kept task - and
everything TRAIN needs next to it.

A task is kept when the student did not solve it every time (p_S < 1) and a verified answer
exists (p_T > 0). The verified answer may be the teacher's or one of the student's own
correct samples (an unstable task): the student's n samples plus the verifier are the same
procedure as ladder level 2. The example's target is the shortest answer that passed
verification twice, with the model's reasoning when it was recorded, rendered at the
standard effort. Steps, in order:

1. Tasks of a family whose verifier failed the false-positive probe of VERIFY are excluded.
   So are answers that were reached through tool calls: the training renderer
   (`rsi.train.data`) has no tool-call turns, and the bare prompt -> answer pair would teach
   the model to answer without the tools. They are counted (`n_tool_trace`), not used.
2. Frontier: tasks are ranked by f = p_T * (1 - p_S) (`rsi.curriculum.frontier`); the scorer
   hook (`ExperienceScorer`) may reorder or drop them.
3. Redundancy: going down the ranking, an example whose token n-grams (prompt and answer)
   overlap an already kept example of the same family and kind by more than `max_similarity`
   (Jaccard) is dropped.
4. Size: the best `fraction` of what is left, at most `max_examples`. When the strategy asks
   for gradient selection (`gradient_mode` other than "none") this step is left to TRAIN,
   which applies both to the gradient-alignment score; they are not applied twice.

`select.params` of the strategy: max_similarity (0.9; 1 turns the filter off), fraction (1.0),
max_examples (none), include_reasoning (true), max_retain (512).
`curriculum.params`: proposer_reward_threshold (0.2), lambda_rep (0.5).

Outputs:

    selected_set_ref           artifact: JSONL of `rsi.train.data.SFTExample`, best first
    `Experience` records       one per ranked task; scores: select, frontier, p_s, solution_tokens,
                               from_student, student_failed, teacher_solved, redundancy, carried
    in the stage's work directory (`ctx.work_dir`):
    experiences.jsonl          every task with a verified answer as an SFT example plus "meta":
                               label student_failed | student_unstable | student_solved, solved_by,
                               p_s, frontier, selected, rank, ... . student_solved are tasks the
                               student solved every time (at most `max_retain`, for retain sets);
                               student_failed with solved_by "teacher" is the reference material.
    proposer_examples.jsonl    SFT examples whose target is a proposal of this generation with a
                               proposer reward above the threshold (`proposal_reward`:
                               validity * mean((1 - p_S) * 1[p_T > 0]) - lambda_rep * redundancy)
    proposals.jsonl            the reward of every proposal call
    select_summary.json        counts, and the artifact digests of the three files above

The gradient-alignment score of PLAN §4.6 (`rsi.select`) needs the training image; it is not
computed here. This stage leaves what it needs: the labels above.
"""
from __future__ import annotations

import json
import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from rsi.curriculum.frontier import (
    DEFAULT_LAMBDA,
    TaskStats,
    partition,
    proposal_reward,
)
from rsi.curriculum.proposer import jaccard, ngram_set
from rsi.orchestrator.stages import SelectInput, SelectOutput, StageContext
from rsi.pipeline.runtime import Runtime
from rsi.store.schemas import Attempt, Experience, content_hash
from rsi.train.data import SFTExample, served_effort_name

PROPOSER_EXAMPLES = "proposer_examples.jsonl"
EXPERIENCES = "experiences.jsonl"
PROPOSALS = "proposals.jsonl"
ACCEPTED = "accepted"


@dataclass(frozen=True)
class Candidate:
    task_id: str
    prompt: str
    answer: str
    reasoning: str | None
    out_tokens: int
    frontier_score: float
    p_s: float
    family: str = ""
    kind: str = ""


class ExperienceScorer(Protocol):
    """Scores candidates for selection; higher is better, <= 0 drops the candidate."""

    def __call__(self, candidates: list[Candidate]) -> list[float]: ...


def identity_scorer(candidates: list[Candidate]) -> list[float]:
    """Keeps every candidate with the same score, i.e. the ranking is the frontier score alone."""
    return [1.0] * len(candidates)


def redundancy_filter(texts: Sequence[str], groups: Sequence[Hashable], threshold: float,
                      ngram: int = 4) -> tuple[list[bool], list[float]]:
    """Greedy near-duplicate filter over items given best first.

    Item i is dropped when the Jaccard similarity of its token n-grams to an earlier kept item
    of the same group exceeds `threshold`. Returns (kept, similarity); `similarity[i]` is the
    highest similarity of i to an earlier kept item of its group (for a dropped item: the
    first one found above the threshold).
    """
    kept: dict[Hashable, list[frozenset]] = {}
    keep, sims = [], []
    for text, group in zip(texts, groups):
        grams = ngram_set(text, ngram)
        best = 0.0
        for other in kept.get(group, ()):
            lo, hi = sorted((len(grams), len(other)))
            if hi == 0 or lo / hi <= best:  # the size ratio bounds the similarity
                continue
            best = max(best, jaccard(grams, other))
            if best > threshold:
                break
        keep.append(best <= threshold)
        sims.append(round(best, 6))
        if keep[-1]:
            kept.setdefault(group, []).append(grams)
    return keep, sims


def _label(p_s: float) -> str:
    return "student_solved" if p_s >= 1.0 else "student_failed" if p_s <= 0.0 else "student_unstable"


def _jsonl(lines: Sequence[dict]) -> bytes:
    return "".join(json.dumps(ln, ensure_ascii=False, sort_keys=True) + "\n" for ln in lines).encode()


class Select:
    def __init__(self, rt: Runtime, scorer: ExperienceScorer = identity_scorer):
        self.rt, self.scorer = rt, scorer

    def __call__(self, ctx: StageContext, inp: SelectInput) -> SelectOutput:
        rt = self.rt
        strategy = rt.strategy(ctx)
        params = strategy.select.params
        rows: dict[str, dict] = {}
        solved: dict[str, dict] = {}
        flagged: set[str] = set()
        rounds = []
        for ref in inp.candidate_refs:
            data = rt.get_json(ref)
            rounds.append(data)
            flagged.update(data.get("flagged_families") or ())
            rows.update({c["task_id"]: c for c in data["candidates"]})
            solved.update({c["task_id"]: c for c in data.get("solved") or ()})
        excluded = sorted(tid for tid, c in rows.items() if c.get("family") in flagged)
        trusted = {tid: c for tid, c in rows.items() if c.get("family") not in flagged}
        stats = [TaskStats(task_id=c["task_id"], domain=c["domain"], p_s=c["p_s"],
                           p_t=1.0 if c["solution"] else 0.0, redundancy=min(1.0, max(0.0, c["redundancy"])))
                 for c in trusted.values()]
        part = partition(stats)

        retain = sorted((c for c in solved.values() if c.get("family") not in flagged and c["solution"]),
                        key=lambda c: content_hash([ctx.seed, c["task_id"]]))[:int(params.get("max_retain", 512))]
        proposals, rewarded, prompts = self._proposals(rounds, rows, flagged, strategy.curriculum.params)
        solution_ids = [trusted[a.stats.task_id]["solution"]["attempt_id"] for a in part.keep]
        wanted = solution_ids + [c["solution"]["attempt_id"] for c in retain]
        attempts = {a.attempt_id: a for a in rt.attempts(wanted)}
        # one pass over the generation's reasoning file for everything that becomes an example
        extra = (rt.extras.load(ctx.gen, wanted + [p["attempt_id"] for p in rewarded])
                 if params.get("include_reasoning", True) else {})
        tasks = {t.task_id: t for t in rt.tasks([a.stats.task_id for a in part.keep] + [c["task_id"] for c in retain])}
        retain = [c for c in retain if not attempts[c["solution"]["attempt_id"]].tool_calls]
        cands = []
        for a in part.keep:  # best frontier score first
            row = trusted[a.stats.task_id]
            att = attempts[row["solution"]["attempt_id"]]
            if att.tool_calls:
                continue
            cands.append(Candidate(a.stats.task_id, tasks[a.stats.task_id].prompt, att.text,
                                   extra.get(att.attempt_id, {}).get("reasoning") or None, att.out_tokens,
                                   a.score, a.stats.p_s, row.get("family", ""), row.get("kind", "")))
        scores = self.scorer(cands)
        order = [i for i in sorted(range(len(cands)), key=lambda i: (-scores[i], i)) if scores[i] > 0]
        keep, sims = redundancy_filter([cands[i].prompt + "\n" + cands[i].answer for i in order],
                                       [(cands[i].family, cands[i].kind) for i in order],
                                       float(params.get("max_similarity", 0.9)))
        similarity = dict(zip(order, sims))
        distinct = [i for i, ok in zip(order, keep) if ok]
        limit = len(distinct)
        if params.get("gradient_mode", "none") == "none":  # else TRAIN cuts, by the gradient score
            limit = math.ceil(float(params.get("fraction", 1.0)) * limit)
            if "max_examples" in params:
                limit = min(limit, int(params["max_examples"]))
        rank = {i: r for r, i in enumerate(distinct[:limit])}
        effort = served_effort_name(rt.standard.reasoning_effort)

        selected, experiences = [], []
        for i, c in enumerate(cands):
            row = trusted[c.task_id]
            from_student = row["solution"]["role"] == "student"
            exp = Experience(
                exp_id=content_hash([c.task_id, row["solution"]["attempt_id"], ctx.input_hash]),
                task_id=c.task_id, student_attempt_ids=tuple(row["student_attempt_ids"]),
                # the verified answer the example is built from; a student sample when role is "student"
                teacher_attempt_id=row["solution"]["attempt_id"],
                teacher_cost_tokens=row["teacher_cost_tokens"],
                scores={"select": scores[i], "frontier": c.frontier_score, "p_s": c.p_s,
                        "solution_tokens": float(c.out_tokens), "from_student": float(from_student),
                        "student_failed": float(c.p_s <= 0.0), "teacher_solved": float(not from_student),
                        "redundancy": similarity.get(i, 0.0), "carried": float(bool(row.get("carried")))},
                selected=i in rank)
            rt.put_record(ctx, exp)
            ex = SFTExample(messages=({"role": "user", "content": c.prompt},), answer=c.answer,
                            reasoning=c.reasoning, reasoning_effort=effort, weight=1.0, id=exp.exp_id)
            if i in rank:
                selected.append((rank[i], ex.to_dict()))
            experiences.append({**ex.to_dict(), "meta": {
                "task_id": c.task_id, "family": c.family, "domain": row["domain"], "kind": c.kind,
                "label": _label(c.p_s), "solved_by": row["solution"]["role"], "level": row["solution"]["level"],
                "p_s": c.p_s, "frontier": c.frontier_score, "shortest_tokens": c.out_tokens,
                "teacher_cost_tokens": row["teacher_cost_tokens"], "carried": bool(row.get("carried")),
                "select": scores[i], "redundancy": similarity.get(i, 0.0), "selected": i in rank,
                "rank": rank.get(i)}})
        for c in retain:  # tasks the student solved every time: not training material, kept for retain sets
            att = attempts[c["solution"]["attempt_id"]]
            text = extra.get(att.attempt_id, {}).get("reasoning") or None
            if not (att.text or text):
                continue
            ex = SFTExample(messages=({"role": "user", "content": tasks[c["task_id"]].prompt},), answer=att.text,
                            reasoning=text, reasoning_effort=effort, weight=1.0, id=f"retain:{c['task_id']}")
            experiences.append({**ex.to_dict(), "meta": {
                "task_id": c["task_id"], "family": c.get("family", ""), "domain": c["domain"], "kind": c["kind"],
                "label": "student_solved", "solved_by": "student", "level": 0, "p_s": c["p_s"], "frontier": 0.0,
                "shortest_tokens": att.out_tokens, "teacher_cost_tokens": 0, "carried": False,
                "select": 0.0, "redundancy": 0.0, "selected": False, "rank": None}})

        proposer = []
        for p in rewarded:
            att = rt.registry.get(Attempt, p["attempt_id"])
            if att is None or not att.text:
                continue
            p["rewarded"] = True
            proposer.append(SFTExample(
                messages=tuple(prompts[p["attempt_id"]]), answer=att.text,
                reasoning=extra.get(att.attempt_id, {}).get("reasoning") or None,
                reasoning_effort=served_effort_name(att.config.reasoning_effort), weight=1.0,
                id=f"proposal:{att.attempt_id}").to_dict())
        data = _jsonl([ex for _, ex in sorted(selected, key=lambda x: x[0])])
        files = {EXPERIENCES: _jsonl(experiences), PROPOSER_EXAMPLES: _jsonl(proposer), PROPOSALS: _jsonl(proposals)}
        for name, blob in files.items():
            (ctx.work_dir / name).write_bytes(blob)
        accepted = [p["reward"] for p in proposals if p["status"] == ACCEPTED]
        summary = {"n_tasks": len(rows), "keep": len(part.keep), "drop": len(part.drop), "hold": len(part.hold),
                   "n_selected": len(selected), "with_reasoning": sum(cands[i].reasoning is not None for i in rank),
                   "unsolved_pool": sorted(a.stats.task_id for a in part.hold),
                   "flagged_families": sorted(flagged), "n_excluded_flagged": len(excluded),
                   "n_tool_trace": len(part.keep) - len(cands),
                   "n_scored_out": len(cands) - len(order), "n_redundant": len(order) - len(distinct),
                   "n_over_limit": len(distinct) - len(rank), "n_retain": len(experiences) - len(cands),
                   "labels": {lab: sum(e["meta"]["label"] == lab for e in experiences)
                              for lab in ("student_failed", "student_unstable", "student_solved")},
                   "n_proposals": len(proposals), "n_proposer_examples": len(proposer),
                   "mean_proposer_reward": round(sum(accepted) / len(accepted), 6) if accepted else None,
                   "files": {name: rt.put_blob(ctx, name, blob) for name, blob in files.items()}}
        (ctx.work_dir / "select_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
        return SelectOutput(selected_set_ref=rt.put_blob(ctx, "selected.jsonl", data),
                            n_candidates=len(part.keep), n_selected=len(selected))

    def _proposals(self, rounds: Sequence[dict], rows: dict[str, dict], flagged: set[str],
                   params: dict) -> tuple[list[dict], list[dict], dict[str, list[dict]]]:
        """(the reward of every proposal call of the rounds, those above the threshold whose prompt
        was recorded, the recorded prompts by attempt id)."""
        rt = self.rt
        lam = float(params.get("lambda_rep", DEFAULT_LAMBDA))
        threshold = float(params.get("proposer_reward_threshold", 0.2))
        proposals: list[dict] = []
        prompts: dict[str, list[dict]] = {}
        seen: set[str] = set()
        for data in rounds:
            ref = data.get("task_set_ref")
            if ref is None or ref in seen:  # candidates written before the task set was recorded with them
                continue
            seen.add(ref)
            ts = rt.get_json(ref)
            if ts.get("prompts_ref"):
                prompts.update(rt.get_json(ts["prompts_ref"]))
            for r in ts["records"]:
                family = r.get("family", "azr")
                if family in flagged:
                    continue
                # a task that is no candidate was solved every time (or never sampled): no frontier value
                terms = [(rows[t]["p_s"], 1.0 if rows[t]["solution"] else 0.0) if t in rows else (1.0, 0.0)
                         for t in r["task_ids"]]
                reward = proposal_reward(r["status"] == ACCEPTED, terms, min(1.0, max(0.0, r["redundancy"])), lam)
                proposals.append({"family": family, "round": ts.get("round", 0), "index": r["index"],
                                  "attempt_id": r["attempt_id"], "status": r["status"],
                                  "task_ids": list(r["task_ids"]), "redundancy": r["redundancy"],
                                  "n_frontier": sum((1.0 - p) * t > 0 for p, t in terms),
                                  "reward": round(reward, 6), "rewarded": False})
        best = [p for p in proposals if p["status"] == ACCEPTED and p["reward"] > threshold
                and p["attempt_id"] in prompts]
        return proposals, best, prompts


def load_experiences(path: Any) -> list[tuple[SFTExample, dict[str, Any]]]:
    """(example, meta) pairs of an `experiences.jsonl` written by SELECT."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                meta = d.pop("meta", None) or {}
                out.append((SFTExample.from_dict(d), meta))
    return out
