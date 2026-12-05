"""ANALYZE: what the previous generation's records say, and what this generation starts with.

Two things are written into the profile (docs/PLAN.md §4.2, §4.3, §4.4):

* the capability profile (`rsi.analyze.capability`): per family / kind / difficulty band pass
  rates, tokens and wall time of the student, what the teacher ladder solved and at what cost,
  self-correction, accuracy against budget, a rule-based failure taxonomy, and the hint texts
  for the proposer. Computed from the registry's attempts and verdicts and from the recorded
  outputs of the previous generation's PROPOSE / TEACH stages; no model is asked anything.
* `profile["state"]`, the state carried from generation to generation:
    difficulty     one knob per task family (`rsi.curriculum.frontier.DifficultyController`), moved
                   so that the mean p_S of newly proposed tasks stays inside the target band
    cost_policy    `rsi.teacher.cost_policy.CostPolicy`: per family and difficulty band, how
                   often a ladder that started at each level solved the task and what it cost
    unsolved_pool  tasks nobody solved, for the next TEACH; a task leaves the pool when it is
                   solved, after `pool_max_tries` generations, or when its family's verifier
                   was flagged by the false-positive probe
  Each is the previous state (the profile of the closest earlier generation) updated with the
  previous generation's results, so the state is a pure function of recorded artifacts.

Strategy settings read here: `curriculum.params` pass_rate_low (0.2), pass_rate_high (0.6),
adaptive_difficulty (true), difficulty_gain (0.5), difficulty_min_step (0.02),
difficulty_min_tasks (4), pool_max (256), pool_max_tries (3); `teacher.params` start_level and
max_level (the levels of the cost policy); `curriculum.difficulty` (where a knob starts).

Not used: the separate diagnostic set of PLAN §4.2 (a procedurally generated split); the
profile describes the model on its own curriculum only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from rsi.analyze import capability as cap
from rsi.analyze.capability import (  # noqa: F401 - names this module has always offered
    N_BANDS,
    PROFILE_VERSION,
    LadderRun,
    Row,
    default_profile,
    difficulty_band,
)
from rsi.analyze.failure_taxonomy import RepetitionConfig, repetition
from rsi.curriculum.frontier import DifficultyController
from rsi.orchestrator.config import StrategySpec
from rsi.orchestrator.stages import (
    AnalyzeInput,
    AnalyzeOutput,
    StageContext,
    StageFailure,
    State,
)
from rsi.pipeline.runtime import (
    GENERATION_STATE_VERSION,
    Runtime,
    family_name,
    previous_generation_state,
    stage_runs,
)
from rsi.pipeline.teach import ladder_policy
from rsi.store.schemas import Attempt, Task, Verdict
from rsi.teacher.cost_policy import CostPolicy
from rsi.teacher.ladder import infer_revision_of

UNKNOWN_FAMILY = "unknown"


@dataclass
class GenRecords:
    """What one generation left behind, as ANALYZE reads it."""
    rows: list[Row] = field(default_factory=list)                  # verified attempts, in the order produced
    ladders: list[LadderRun] = field(default_factory=list)
    tasks: dict[str, Task] = field(default_factory=dict)
    families: dict[str, str] = field(default_factory=dict)         # task id -> family
    proposed: dict[str, list[str]] = field(default_factory=dict)   # family -> tasks proposed in the generation
    p_s: dict[str, float] = field(default_factory=dict)            # student pass rate per task
    candidates: dict[str, dict] = field(default_factory=dict)      # task id -> experience candidate (VERIFY)
    flagged: set[str] = field(default_factory=set)                 # families whose verifier failed the probe


def _reasoning_signals(rt: Runtime, gen: int, wanted: set[str],
                       config: RepetitionConfig) -> dict[str, tuple[str | None, bool]]:
    """attempt id -> (finish reason, the thinking text loops) for the wanted attempts. The file is
    read line by line: the thinking texts of a generation do not fit in memory together."""
    out: dict[str, tuple[str | None, bool]] = {}
    path = rt.extras.path(gen)
    if not wanted or not path.is_file():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            aid = d.get("attempt_id")
            if aid in wanted:
                out[aid] = (d.get("finish_reason"), repetition(d.get("reasoning") or "", config).is_loop)
    return out


def collect(rt: Runtime, gen: int, repetition_config: RepetitionConfig = RepetitionConfig()) -> GenRecords:
    """Read generation `gen` from the registry and from its recorded stage outputs."""
    rec = GenRecords()
    for _, out in stage_runs(rt, gen, State.PROPOSE):
        ts = rt.get_json(out["task_set_ref"])
        rec.families.update(ts.get("task_family") or {})
        for task in rt.tasks(ts["task_ids"]):
            if task.task_id not in rec.tasks:
                rec.tasks[task.task_id] = task
                rec.proposed.setdefault(_family(rec, task), []).append(task.task_id)

    verdicts = rt.verdict_index(gen)
    triples: list[tuple[Task, Attempt, Verdict]] = []
    missing: set[str] = set()
    for att in rt.registry.iter_records(Attempt, gen):
        v = verdicts.get(att.attempt_id)
        if v is None or att.task_id in missing:  # proposal calls, or an attempt that was never verified
            continue
        task = _task(rt, rec, att.task_id)
        if task is None:
            missing.add(att.task_id)
            continue
        triples.append((task, att, v))
    signals = _reasoning_signals(rt, gen, {a.attempt_id for _, a, v in triples if not v.passed},
                                 repetition_config)
    by_id: dict[str, tuple[Attempt, Verdict]] = {}
    passed: dict[str, list[bool]] = {}
    for task, att, v in triples:
        finish, loop = signals.get(att.attempt_id, (None, False))
        row = cap.make_row(task, att, v, _family(rec, task), finish_reason=finish, reasoning_loop=loop,
                           repetition=repetition_config)
        rec.rows.append(row)
        by_id[att.attempt_id] = (att, v)
        if row.role == "student" and row.level == 0:
            passed.setdefault(task.task_id, []).append(v.passed)
    rec.p_s = {tid: sum(v) / len(v) for tid, v in passed.items()}

    for _, out in stage_runs(rt, gen, State.TEACH):
        for tid, s in rt.get_json(out["attempt_set_ref"])["results"].items():
            task = _task(rt, rec, tid)
            if task is None:
                continue
            links = s.get("revision_of")
            if links is None:  # written before the ladder recorded them
                known = [by_id[a] for a in s["attempts"] if a in by_id]
                links = (infer_revision_of([a for a, _ in known], [v for _, v in known], s["start_level"])
                         if len(known) == len(s["attempts"]) else ())
            rec.ladders.append(LadderRun(
                task_id=tid, family=s.get("family") or _family(rec, task), est_difficulty=task.est_difficulty,
                start_level=s["start_level"], final_level=s["final_level"], solved=s["solved"],
                total_tokens=s["total_tokens"], attempts=tuple(s["attempts"]), revision_of=tuple(links)))

    for _, out in stage_runs(rt, gen, State.VERIFY):
        c = rt.get_json(out["experience_candidates_ref"])
        rec.flagged.update(c.get("flagged_families") or [])
        rec.candidates.update({row["task_id"]: row for row in c["candidates"]})
    return rec


def _task(rt: Runtime, rec: GenRecords, task_id: str) -> Task | None:
    if task_id not in rec.tasks:
        task = rt.registry.get(Task, task_id)
        if task is None:
            return None
        rec.tasks[task_id] = task
    return rec.tasks[task_id]


def _family(rec: GenRecords, task: Task) -> str:
    if task.task_id not in rec.families:
        try:
            rec.families[task.task_id] = family_name(task)
        except StageFailure:  # a kind no registered family owns any more
            rec.families[task.task_id] = UNKNOWN_FAMILY
    return rec.families[task.task_id]


# ------------------------------------------------------------------------ state

def difficulty_controller(strategy: StrategySpec, knobs: dict[str, float] | None = None) -> DifficultyController:
    cur, p = strategy.curriculum, strategy.curriculum.params
    try:
        return DifficultyController(
            (float(p.get("pass_rate_low", 0.2)), float(p.get("pass_rate_high", 0.6))),
            initial=min(1.0, max(0.0, float(cur.difficulty))), gain=float(p.get("difficulty_gain", 0.5)),
            min_step=float(p.get("difficulty_min_step", 0.02)), min_tasks=int(p.get("difficulty_min_tasks", 4)),
            knobs=knobs)
    except ValueError as e:
        raise StageFailure(f"curriculum.params of the strategy give no valid target band: {e}") from e


def next_difficulty(strategy: StrategySpec, prev: dict, rec: GenRecords | None) -> dict[str, Any]:
    ctrl = difficulty_controller(strategy, prev.get("knobs"))
    updated: dict[str, dict] = {}
    if rec is not None and strategy.curriculum.params.get("adaptive_difficulty", True):
        for family, tids in sorted(rec.proposed.items()):
            seen = [t for t in tids if t in rec.p_s]
            used = [rec.tasks[t].est_difficulty for t in seen if rec.tasks[t].est_difficulty is not None]
            before = sum(used) / len(used) if used else ctrl.difficulty(family)
            after = ctrl.observe(family, [rec.p_s[t] for t in seen], at=sum(used) / len(used) if used else None)
            if after is not None:
                updated[family] = {"n_tasks": len(seen), "from": round(before, 6), "to": round(after, 6),
                                   "mean_p_s": round(sum(rec.p_s[t] for t in seen) / len(seen), 6)}
    return {**json.loads(ctrl.to_json()), "updated": updated}


def next_cost_policy(rt: Runtime, strategy: StrategySpec, prev: dict | None, rec: GenRecords | None) -> dict:
    ladder = ladder_policy(rt, strategy.teacher.params)
    levels = tuple(range(ladder.start_level, ladder.max_level + 1))
    policy = CostPolicy.from_dict(prev).with_levels(levels) if prev else CostPolicy(levels)
    for run in rec.ladders if rec is not None else ():
        if run.start_level in policy.levels and run.family != UNKNOWN_FAMILY:
            policy.update(run.family, run.est_difficulty, run.start_level, solved=run.solved,
                          tokens=run.total_tokens)
    return policy.to_dict()


def next_pool(strategy: StrategySpec, gen: int, prev: list[dict], rec: GenRecords | None,
              source_gen: int | None) -> list[dict]:
    p = strategy.curriculum.params
    max_size, max_tries = int(p.get("pool_max", 256)), int(p.get("pool_max_tries", 3))
    pool = {e["task_id"]: dict(e) for e in prev}
    for tid, c in (rec.candidates if rec is not None else {}).items():
        family = c.get("family") or rec.families.get(tid) or UNKNOWN_FAMILY
        if c["solution"] is not None or family in rec.flagged or family == UNKNOWN_FAMILY:
            pool.pop(tid, None)
        elif tid in pool:
            pool[tid]["tries"] += 1
        else:
            pool[tid] = {"task_id": tid, "family": family, "p_s": c["p_s"],
                         "student_attempt_ids": list(c["student_attempt_ids"]), "since_gen": source_gen, "tries": 1}
    if rec is not None:
        pool = {tid: e for tid, e in pool.items() if e["family"] not in rec.flagged}
    keep = [e for e in pool.values() if e["tries"] < max_tries and gen - e["since_gen"] <= max_tries]
    keep.sort(key=lambda e: (-e["since_gen"], e["tries"], e["task_id"]))
    return keep[:max_size]


def next_state(rt: Runtime, gen: int, strategy: StrategySpec, rec: GenRecords | None,
               source_gen: int | None) -> dict[str, Any]:
    prev = previous_generation_state(rt, gen)
    return {"v": GENERATION_STATE_VERSION, "gen": gen, "source_gen": source_gen,
            "difficulty": next_difficulty(strategy, prev.get("difficulty") or {}, rec),
            "cost_policy": next_cost_policy(rt, strategy, prev.get("cost_policy"), rec),
            "unsolved_pool": next_pool(strategy, gen, prev.get("unsolved_pool") or [], rec, source_gen)}


def build_profile(rt: Runtime, gen: int, prev_gen: int | None, strategy: StrategySpec | None = None) -> dict:
    """The profile of generation `gen`; with a strategy also the state it starts with."""
    rec = collect(rt, prev_gen) if prev_gen is not None else None
    profile = (cap.build_profile(rec.rows, rec.ladders, gen=gen, source_gen=prev_gen) if rec is not None
               else default_profile(gen))
    if strategy is not None:
        profile["state"] = next_state(rt, gen, strategy, rec, prev_gen)
    return profile


class Analyze:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: AnalyzeInput) -> AnalyzeOutput:
        profile = build_profile(self.rt, ctx.gen, inp.prev_gen, self.rt.strategy(ctx))
        return AnalyzeOutput(profile_ref=self.rt.put_json(ctx, "profile.json", profile))
