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

Target domain (`domain:` of the run configuration, docs/DOMAINS.md): `profile["domain_skills"]`
holds, per skill of the profile, what the previous generation did with it (tasks proposed and
accepted, the student's mean pass rate, examples selected), and `profile["skill_quotas"]` (family
-> skill -> minimum proposal calls) tells PROPOSE which skills to serve first: a skill is
*unlearned* when the student's mean pass rate is below `curriculum.params.pass_rate_low`, *rare*
when fewer examples than its `min_train_items` were selected, *new* when it has no record yet;
such a skill gets enough calls to reach its `min_train_items` at the accept rate it showed (0.5
when unknown), the whole quota is capped at `curriculum.params.skill_quota_fraction` (0.6) of the
round's calls and shared among the domain families by weight. All of it from recorded artifacts:
no model is asked.

Two measurements of the CURRENT checkpoint (the student role's) join the profile when the run
configuration asks for them; without either, ANALYZE asks no model anything, as before.

* The owner's benchmarks (`benchmarks`, docs/BENCHMARKS.md): a sample of each one's STEER role
  (`benchmark_eval.steer`: items per benchmark, a stable sample drawn anew every generation;
  inference seeds; a request budget per generation that thins the samples) is evaluated with
  `rsi.eval.benchmarks.runner.run_bench`, and `target.capability_profile` of the results is
  merged in (`target.merge_profile`): `profile["target"]`, and its hint appended to `hint` and to
  every per-family hint, so the proposer of every family hears where the solver is weak on the
  owner's benchmark - labels and rates only, never an item. Gate and sealed items are never
  asked here (`target.steer_items`; `capability_profile` refuses any other role).
* The diagnostic set (`diagnostic`, PLAN §4.2; off by default): `items_per_template` problems of
  every template of the generator's `diag` split, with a seed of this generation, evaluated the
  same way; `rsi.analyze.diagnostic` makes `profile["diagnostic"]` and appends its hint.

These requests go through a client that does not write attempts into the registry (they are
not training material and the next ANALYZE must not count them as the student's rows); the
per-item results are kept in the stage's work directory so that a rerun asks nothing again.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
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
from rsi.curriculum.families.domain_common import largest_remainder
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
    RecordingClient,
    Runtime,
    family_name,
    previous_generation_state,
    stage_runs,
)
from rsi.pipeline.teach import ladder_policy
from rsi.store.schemas import Attempt, Experience, Task, Verdict, derive_seed
from rsi.teacher.cost_policy import CostPolicy
from rsi.teacher.ladder import infer_revision_of

UNKNOWN_FAMILY = "unknown"
STEER_SALT = "analyze-steer"
MAX_FAILED_FRACTION = 0.1  # of the measurement requests; above it the stage fails and a rerun retries them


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
        dom = rt.domain()
        if dom is not None:
            check_evaluable(rt, dom[1])
            check_evidence(rt, dom[1], profile)
            skills = domain_skill_table(rt, dom[0], rec, prev_gen)
            profile["domain_skills"] = skills
            profile["skill_quotas"] = skill_quotas(dom[0], skills, strategy)
    return profile


def check_evaluable(rt: Runtime, manifest: Any) -> None:
    """Before anything of a generation is spent: without the eval box, EVAL reads the target domain's
    evaluation package from the local copy of the run's data version (`rsi domain import ID --local`). When
    that data version was imported into the box only, there is none here and the gate would run without its
    designated target; the generation does not start and says what to do."""
    from rsi.domain import bench
    from rsi.pipeline.evaluate import isolation_enabled

    if isolation_enabled(rt.config):
        return
    if (manifest.data["roles"]["steer"]["where"] == "eval_package"
            and manifest.data["counts"]["steer"]["by_kind"].get("benchmark")):
        raise StageFailure("protect_steer requires an eval box for private measurement "
                           "(eval.isolation.enabled: true and domain import --to-box)")
    d = Path(bench.local_package_dir(rt.config.domain_root(), manifest.profile_id, manifest.data_version))
    if not (d / "domain.json").is_file():
        raise StageFailure(
            f"domain {manifest.profile_id} (data {manifest.data_version}): its evaluation package is not here ({d}), "
            "so EVAL could not judge the target. It was imported into the eval box: evaluate there "
            f"(eval.isolation.enabled: true), or import a local copy as well (`rsi domain import {manifest.profile_id} "
            "--local`; the same data gives the same data version)")


def check_evidence(rt: Runtime, manifest: Any, profile: dict) -> None:
    """Before anything of a generation is spent: a domain whose imported gate cannot meet its required
    evidence (`evidence_shortfalls` of the manifest: skills below `min_eval_items` or their groups, all
    items below `required.min_clusters` groups) can only end as insufficient_evidence. By default
    (`benchmark_eval.gate.insufficient: continue`) the shortfall goes into the profile (`evidence_shortfalls`),
    the generation trains as usual, its verdict is insufficient_evidence and the lineage goes on from its
    candidate: too little evaluation data limits what can be claimed, not whether training can go on (owner's
    policy, review of 2026-12-07). `stop` refuses to start the generation instead (an operator's choice)."""
    short = manifest.data.get("evidence_shortfalls") or {}
    if not short:
        return
    if rt.config.benchmark_eval.gate.insufficient == "stop":
        listed = "; ".join(f"{k}: {v}" for k, v in sorted(short.items()))
        raise StageFailure(
            f"domain {manifest.profile_id} (data {manifest.data_version}): the gate cannot meet the required "
            f"evidence ({listed}); the generation could only end as insufficient_evidence. Add evaluation items "
            "and import again, or set benchmark_eval.gate.insufficient: continue to run it anyway (the shortfall "
            "is recorded and the decision is insufficient_evidence)")
    profile["evidence_shortfalls"] = dict(sorted(short.items()))


# ------------------------------------------------- the target domain's skills

DEFAULT_ACCEPT_RATE = 0.5  # accepted tasks per proposal call of a skill never proposed before


def domain_skill_table(rt: Runtime, profile: Any, rec: GenRecords | None, prev_gen: int | None) -> dict[str, dict]:
    """Per skill of the domain profile, from the previous generation: proposal calls and accepted tasks
    (its PROPOSE's `skill_stats`), tasks and the student's mean pass rate (the tasks' `verifier_spec.skill`),
    examples SELECT kept. Skills without any record have zeros and `p_s` None."""
    table = {sk.id: {"requested": 0, "accepted": 0, "tasks": 0, "p_s": None, "selected": 0}
             for sk in profile.skills}
    if rec is None or prev_gen is None:
        return table
    for _, out in stage_runs(rt, prev_gen, State.PROPOSE):
        fams = rt.get_json(out["task_set_ref"]).get("families") or {}
        for stats in fams.values():
            for skill, st in (stats.get("skill_stats") or {}).items():
                if skill in table:
                    table[skill]["requested"] += int(st.get("requested") or 0)
                    table[skill]["accepted"] += int(st.get("accepted") or 0)
    p_s: dict[str, list[float]] = {}
    task_skill: dict[str, str] = {}
    for tid, task in rec.tasks.items():
        skill = (task.verifier_spec or {}).get("skill") if task.domain == profile.id else None
        if skill in table:
            task_skill[tid] = skill
            table[skill]["tasks"] += 1
            if tid in rec.p_s:
                p_s.setdefault(skill, []).append(rec.p_s[tid])
    for skill, values in p_s.items():
        table[skill]["p_s"] = round(sum(values) / len(values), 6)
    for exp in rt.registry.iter_records(Experience, prev_gen):  # what SELECT kept for training
        if exp.selected and exp.task_id in task_skill:
            table[task_skill[exp.task_id]]["selected"] += 1
    return table


def skill_quotas(profile: Any, table: dict[str, dict], strategy: StrategySpec) -> dict[str, dict[str, int]]:
    """family -> skill -> minimum proposal calls for the next PROPOSE (see the module docstring)."""
    p = strategy.curriculum.params
    low = float(p.get("pass_rate_low", 0.2))
    fraction = float(p.get("skill_quota_fraction", 0.6))
    if not 0.0 <= fraction <= 1.0:
        raise StageFailure(f"curriculum.params.skill_quota_fraction must be in [0, 1], got {fraction!r}")
    n_calls = int(p.get("n_proposals", strategy.curriculum.n_tasks))
    need: dict[str, int] = {}
    for sk in profile.skills:
        row = table.get(sk.id) or {}
        unlearned = row.get("p_s") is not None and row["p_s"] < low
        weak_steer = row.get("steer_p_s") is not None and row["steer_p_s"] < low
        rare = int(row.get("selected") or 0) < sk.min_train_items
        new = not row.get("tasks")
        if not (unlearned or rare or new or weak_steer):
            continue
        rate = (row["accepted"] / row["requested"]) if row.get("requested") else DEFAULT_ACCEPT_RATE
        rate = max(rate, 0.05)  # a skill that yielded nothing still gets a bounded number of calls
        want = max(sk.min_train_items - int(row.get("selected") or 0), 1)
        if weak_steer:
            want += max(1, sk.min_train_items // 2)
        need[sk.id] = int(-(-want // rate))  # ceil
    cap = int(n_calls * fraction)
    total = sum(need.values())
    if total > cap > 0:
        need = {k: max(1, v * cap // total) for k, v in need.items()}
    elif cap == 0:
        need = {}
    weights = {name: w for name, w in profile.families.items() if w > 0}
    order = sorted(weights, key=lambda name: (-weights[name], name))
    out: dict[str, dict[str, int]] = {}
    for skill, v in need.items():  # each skill's calls split among the domain families by weight
        for name, k in largest_remainder(v, weights, order).items():
            if k:
                out.setdefault(name, {})[skill] = k
    return dict(sorted(out.items()))


# ------------------------------------------------- the current checkpoint on held-out problems

@dataclass
class SteerPlan:
    """The steer items one ANALYZE evaluates, per benchmark, and why a configured benchmark has none."""
    items: dict[str, list] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    seeds: tuple[int, ...] = ()

    @property
    def all_items(self) -> list:
        return [it for name in self.items for it in self.items[name]]


def steer_plan(rt: Runtime, gen: int) -> SteerPlan:
    """Per configured benchmark with a steer role: a stable sample of `benchmark_eval.steer.items` steer
    items (a new sample every generation), all samples thinned alike to fit `max_requests`."""
    sc = rt.config.benchmark_eval.steer
    plan = SteerPlan(seeds=tuple(derive_seed(gen, "ANALYZE", "steer", i) for i in range(sc.seeds_per_item)))
    if not rt.benchmark_names or sc.items <= 0:
        return plan
    from rsi.domain import bench
    from rsi.eval.benchmarks import base, plugins, target

    for name in rt.benchmark_names:
        built = bench.registered(name)
        if built and built.protect_steer:
            plan.skipped[name] = "protected steer is measured inside the eval box"
            continue
        if plugins.policy(name).roles is None:
            plan.skipped[name] = "a bundled benchmark has no steer role"
            continue
        try:
            items = target.steer_items(name)
        except PermissionError as e:
            raise NotImplementedError(
                f"benchmark {name!r}: this process cannot read its data ({e}), so its steer role cannot be "
                "evaluated here. Steering from a benchmark installed with --private for another uid would need the "
                "steer evaluation inside the eval box, which is not implemented; install it readable by the dev "
                "container (its gate and sealed roles stay out of training either way)") from e
        except (OSError, plugins.PluginError) as e:
            raise StageFailure(f"benchmark {name!r}: its steer items cannot be loaded: {e}") from e
        sample = base.stable_sample(items, sc.items, salt=f"{STEER_SALT}:{gen}")
        if sample:
            plan.items[name] = sample
        else:
            plan.skipped[name] = "no steer items"
    cost = sum(it.n_attempts for it in plan.all_items) * len(plan.seeds)
    if cost > sc.max_requests:
        share = sc.max_requests / cost
        for name in list(plan.items):
            keep = base.stable_sample(plan.items[name], int(share * len(plan.items[name])),
                                      salt=f"{STEER_SALT}:{gen}:budget")
            if keep:
                plan.items[name] = keep
            else:
                del plan.items[name]
                plan.skipped[name] = "the request budget leaves no item for it"
    return plan


def diagnostic_tasks(rt: Runtime, gen: int) -> list[Task]:
    """This generation's diagnostic problems: `diagnostic.items_per_template` of every `diag` template."""
    dc = rt.config.diagnostic
    if not dc.enabled:
        return []
    from rsi.eval.holdout_gen import generate

    try:
        return generate("diag", derive_seed(gen, "ANALYZE", "diag"), dc.items_per_template)
    except RuntimeError as e:
        raise StageFailure(f"the diagnostic set cannot be drawn: {e}") from e


def _dump_scored(scored: list) -> bytes:
    return "".join(json.dumps({"result": dataclasses.asdict(s.result), "half": s.half, "flags": list(s.flags)},
                              sort_keys=True) + "\n" for s in scored).encode()


def _load_scored(data: bytes) -> list:
    from rsi.eval.benchmarks.runner import Scored
    from rsi.eval.harness import ItemResult

    out = []
    for line in data.decode().splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Scored(ItemResult(**d["result"]), d["half"], tuple(d["flags"])))
    return out


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _check_failed(results: list, what: str) -> None:
    n_failed = sum(r.failed for r in results)
    if results and n_failed > MAX_FAILED_FRACTION * len(results):
        raise StageFailure(f"{n_failed} of {len(results)} {what} requests failed, e.g. "
                           f"{next(r.error for r in results if r.failed)!r}; rerun to retry them")


def _domain_steer(rt: Runtime, ctx: StageContext, profile: dict, plan: SteerPlan, scored: list) -> None:
    """Apply only measurements of this student and data version. Generation zero
    has no preceding box report, so uses the initial quotas for private steer."""
    if "domain_skills" not in profile or not rt.config.benchmark_eval.steer.items:
        return
    from rsi.domain.bench import bench_name
    from rsi.eval.benchmarks import target

    dom, manifest = rt.domain()
    skills = {}
    if dom.protect_steer:
        prev_gen = profile["state"]["source_gen"]
        if prev_gen is None:
            return
        ckpt = rt.role_ckpt(ctx, "student")
        for _, out in stage_runs(rt, prev_gen, State.EVAL):
            report = rt.get_json(out["report_ref"])
            for row in report.get("benchmarks", {}).get("steer", {}).values():
                if row["ckpt"] == ckpt and row["data_version"] == manifest.data_version:
                    skills = row["skills"]
    else:
        items = plan.items.get(bench_name(dom.id), [])
        ids = {it.item_id for it in items}
        skills = target.steer_skills([s for s in scored if s.result.task_id in ids], items)
    if skills:
        table = profile["domain_skills"]
        for sk in dom.skills:
            if sk.id in skills:
                table[sk.id].update(steer_p_s=skills[sk.id]["pass_rate"], steer_tasks=skills[sk.id]["n_tasks"])
        profile["skill_quotas"] = skill_quotas(dom, table, rt.strategy(ctx))


def measure(rt: Runtime, ctx: StageContext, profile: dict) -> dict:
    """`profile` with the configured measurements of the current checkpoint merged in (see the module
    docstring); `profile` itself when the configuration asks for none."""
    plan = steer_plan(rt, ctx.gen)
    diag = diagnostic_tasks(rt, ctx.gen)
    if not rt.benchmark_names and not diag:
        _domain_steer(rt, ctx, profile, plan, [])
        return profile
    ckpt = rt.role_ckpt(ctx, "student")
    cache = ctx.work_dir / "analyze"
    cache.mkdir(parents=True, exist_ok=True)
    steer_file, diag_file = cache / "steer.jsonl", cache / "diag.jsonl"
    want_steer = {(it.item_id, s) for it in plan.all_items for s in plan.seeds}
    dseeds = [derive_seed(ctx.gen, "ANALYZE", "diag", i) for i in range(rt.config.diagnostic.seeds_per_item)]
    want_diag = {(t.task_id, s) for t in diag for s in dseeds}

    def cached(path: Path, want: set, load) -> list | None:
        if not path.is_file():
            return None
        got = load(path.read_bytes())
        keys = {((g.result if hasattr(g, "result") else g).task_id, (g.result if hasattr(g, "result") else g).seed)
                for g in got}
        return got if keys == want and len(got) == len(want) else None

    from rsi.orchestrator.promoter import dump_results, load_results

    scored = cached(steer_file, want_steer, _load_scored) if want_steer else []
    results = cached(diag_file, want_diag, load_results) if want_diag else []
    if scored is None or results is None:
        rt.ensure_served([ckpt])

        async def main():
            from rsi.eval.benchmarks.runner import run_bench
            from rsi.eval.harness import evaluate
            from rsi.verify.sandbox import SandboxUnavailable

            client = RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ckpt)), store=False)
            try:
                s, d = scored, results
                if s is None:
                    try:
                        s = await run_bench(client, plan.all_items, rt.standard, list(plan.seeds), ckpt,
                                            concurrency=min(rt.max_concurrency, 64),
                                            sandbox_workers=rt.verify_concurrency)
                    except SandboxUnavailable as e:
                        raise StageFailure(f"a configured benchmark is scored in the sandbox, which is not "
                                           f"available here: {e}") from e
                if d is None:
                    d = await evaluate(client, diag, rt.standard, dseeds, ckpt, concurrency=rt.max_concurrency)
            finally:
                await client.aclose()
            client.raise_if_exceeded()
            return s, d

        new_scored, new_results = asyncio.run(main())
        if scored is None:
            _check_failed([x.result for x in new_scored], "steer-role")
            _write(steer_file, _dump_scored(new_scored))
        if results is None:
            _check_failed(new_results, "diagnostic")
            _write(diag_file, dump_results(new_results))
        scored, results = new_scored, new_results
    out = profile
    _domain_steer(rt, ctx, out, plan, scored)
    if rt.benchmark_names:
        from rsi.eval.benchmarks import target

        tp = target.capability_profile(scored, plan.all_items, gen=ctx.gen)
        tp["sample"] = {"ckpt": ckpt, "items": {n: len(v) for n, v in plan.items.items()},
                        "seeds_per_item": len(plan.seeds), "skipped": dict(sorted(plan.skipped.items()))}
        out = target.merge_profile(out, tp)
    if diag:
        from rsi.analyze import diagnostic
        from rsi.eval.holdout_gen import GENERATOR_VERSION

        dp = diagnostic.diagnostic_profile(results, diag, gen=ctx.gen, generator=GENERATOR_VERSION)
        dp["ckpt"] = ckpt
        out = diagnostic.merge(out, dp)
    return out


class Analyze:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: AnalyzeInput) -> AnalyzeOutput:
        profile = build_profile(self.rt, ctx.gen, inp.prev_gen, self.rt.strategy(ctx))
        profile = measure(self.rt, ctx, profile)
        return AnalyzeOutput(profile_ref=self.rt.put_json(ctx, "profile.json", profile))
