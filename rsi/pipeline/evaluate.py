"""EVAL: candidate, parent and best ancestor on a fresh procedurally generated gate.

All models answer the same tasks with the same inference seeds at the standard config,
interleaved on the same servers so that they see the same load. The replicas hold at most
`Runtime.max_loras` adapters at once (vLLM --max-loras): candidate and parent are always
evaluated together; if the best ancestor is a third adapter it is evaluated in a second pass
after the parent's adapter has been swapped for it.

Two ways to run, chosen by `eval.isolation.enabled` of the run configuration.

DEFAULT (isolation off). The stage runs in the dev container. The gate seed arrives in
`EvalInput.gate_seed`; the state machine derives it from the served hash of the candidate,
i.e. after the candidate's weights are fixed. Tasks are evaluated in chunks and each finished
(model, chunk) is a JSONL file in the stage's work directory; a rerun only evaluates the
missing ones. Per-item results go to the artifact store and PROMOTE
(`rsi.orchestrator.promoter.DecidePromoter`) decides from them.

ISOLATED (docs/PLAN.md §4.9 "評価への漏洩対策"). The gate runs in the eval box, a container
under its own uid whose store no other container can read (`rsi.eval.isolation`):

    dev   python -m rsi.pipeline.evaluate request --gen N    who is to be evaluated (public facts only)
    box   python -m rsi.pipeline.evaluate box --request F    admit the adapters, draw the gate, evaluate, decide
    dev   python -m rsi.pipeline.evaluate apply --gen N      EVAL and PROMOTE of the state machine from the report

(scripts/eval_isolation.sh run does the three). In the box the candidate enters as one
checked safetensors file (`rsi.eval.adapter_check.admit`), the gate seed is an HMAC of that
file's hash under the box secret (`EvalInput.gate_seed`, which anyone can compute, is not
used), items, model outputs and per-item results are stored in the protected store, and
`rsi.eval.promote.decide` runs there with the wall-time and output-quality checks. What
leaves the box is one aggregate report with the decision and a commitment to the gate seed.
On the dev side `BoxEvaluate` and `BoxPromoter` turn that report into the stage outputs:
the `*_results_ref` of `EvalOutput` then point to small commitment records, not to results.
With isolation on, this stage never generates a gate item outside the box.

Every adapter is the checkpoint it is evaluated as. Candidate, parent and best ancestor are
compared under their checkpoint ids, so each one's served file must still be the one its BUILD
hashed (`Checkpoint.served_hash`): in the box every admitted adapter is checked against the
served hash the request names for it, in the default mode `check_served_files` hashes the
files the replicas load. Either refuses before a gate is drawn or anything is scored, and the
check is repeated after the evaluation.

Public-benchmark veto (`eval.public_veto.enabled`, `rsi.eval.public_veto`): candidate and
best ancestor on the gate halves of the fetched public benchmarks within a request budget;
the resulting bound is `public_bench_ref`. Off by default, and then the veto of the promotion
rule is "not provided".

The owner's benchmarks (`benchmarks` of the run configuration, docs/BENCHMARKS.md), in both
modes - in the box when the evaluation is isolated, so their items, outputs and per-item results
stay in the protected store. Candidate, parent and best ancestor answer the GATE role of every
configured benchmark (same items, seeds `derive_seed(gen, "EVAL", "bench", i)`; a request budget
`benchmark_eval.gate.max_requests` thins every benchmark alike, to the same stable subset every
generation; a bundled benchmark that was never fetched is skipped and named). Then
`rsi.eval.benchmarks.target.promotion_inputs` splits the results by each benchmark's `use`:
`main` results are relabelled (domain `target:<name>`) and appended to the procedural gate
results that the decision reads (candidate, parent and best ancestor alike), so they are main
evidence and get the per-domain guard; `veto` results become a `PublicBenchBound` (candidate vs
best ancestor) that joins the bundled public veto - `public_bench_ref` is the stricter of the
two; `report` results only enter `report["benchmarks"]`. The bundled public veto is then
restricted to bundled benchmarks with `use: veto` that are not configured (those are evaluated
here). Without configured benchmarks none of this runs and every output is what it was.

The designated target (a specialised model): the `use: main` benchmarks, grouped into required suites
(`benchmark_eval.gate.required`, or a domain profile's suites through the same fields; every other
main benchmark is a suite of its own). The request budget first reserves the minimum items and clusters
of every required suite and skill (`rsi.eval.benchmarks.target.reserve`, at least the promotion
config's evidence floors); a minimum the data or the budget cannot meet evaluates no benchmark item and
the decision is `insufficient_evidence` (not promoted; the current checkpoint stays). The decision reads
the plan's `TargetSpec` (`rsi.eval.promote.decide`: branches on the target alone, general retention,
ancestor and required-skill guards; default mode: `benchmarks.target_spec` of the report, read by
`DecidePromoter`). The base model M0 answers the target items too when it is neither the parent nor the
best ancestor (`benchmark_eval.gate.base_reference`): `benchmarks.target` of the report sets candidate,
parent, ancestor and M0 side by side (solve rate, API calls, tokens, seconds, timeouts) and reports
Level 1 (candidate vs M0) apart from the decision. Benchmark results are stored with the digest of the
data and scorer they were scored under (`DigestedResults`); after a change every model is scored again
under the new one, so one comparison never mixes two answer keys.

Gate uniqueness. Gates drawn with different seeds overlap (a few percent of their problems).
Every generation's gate leaves out the problems (by prompt hash) of every earlier gate of the
lineage and is topped up with fresh problems of the same template and difficulty level, so its
size stays as configured (`fresh_gate`). The ledger of earlier gates is kept where the gate data
lives: <data root>/pipeline/gate_ledger/ in the default mode, the gate directories in the
protected store when the evaluation is isolated. Where a template has no fresh problem left at a
level, the earlier problem stays and is counted in `gate_overlap.kept` of the report.

Track B (`ctx.track`, default mode only; isolation refuses Track B with the guard on): the
candidate's non-inferiority at the teacher pass count is evaluated on the same gate tasks
(`rsi.pipeline.trackb.eval_teacher_passes`) and PROMOTE's guard reads what it leaves.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.eval.harness import ItemResult, evaluate
from rsi.eval.holdout_gen import DOMAINS, GENERATOR_VERSION, generate, templates_for
from rsi.orchestrator.promoter import dump_results, load_results
from rsi.orchestrator.stages import (
    EvalInput,
    EvalOutput,
    PromoteInput,
    PromoteOutput,
    StageContext,
    StageFailure,
    State,
)
from rsi.pipeline.runtime import RecordingClient, Runtime, stage_runs, write_json_atomic
from rsi.store.schemas import Task, Track, content_hash, derive_seed

SPLIT = "gate"
CHUNK_TASKS = 200
MAX_FAILED_FRACTION = 0.02  # of one model's requests in a chunk; above it the chunk is not kept
REQUEST_VERSION = 1
BOX_HINT = "run scripts/eval_isolation.sh run --gen {gen} --run <run> (it evaluates in the eval box and applies the result)"
MAX_TRIES_PER_TASK = 400  # as rsi.eval.holdout_gen.generate
DEAD_AFTER = 3  # draws in a row without a fresh problem at a difficulty level: the level is exhausted
BENCH_SALT = "benchmark-gate"
WHO = {"cand": "candidate", "parent": "parent", "ancestor": "best ancestor"}
SERVED_FILE = "adapter_model.safetensors"  # what the replicas load; its sha256 is a checkpoint's served_hash


def check_served_files(rt: Runtime, models: Sequence[tuple[str, str]]) -> None:
    """Default mode: the file each non-base checkpoint of `models` ((label, ckpt id) pairs) is served
    from must have the sha256 its checkpoint record names (`served_hash`, from its BUILD), else
    `StageFailure` - before anything is scored, so that a file replaced after its BUILD is never
    evaluated (and compared) under that checkpoint's id. A replica that loaded the adapter before
    the file was replaced keeps what it loaded; what is checked is the file the replicas load."""
    for label, ckpt in models:
        ck = rt.lineage.checkpoint(ckpt)
        if ck.adapter_hash is None:
            continue
        path = rt.adapter_dir(ck.adapter_hash) / "vllm" / SERVED_FILE
        try:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                while block := f.read(1 << 20):
                    h.update(block)
            got = h.hexdigest()
        except OSError as e:
            raise StageFailure(f"the {WHO.get(label, label)}'s adapter ({ckpt}) cannot be read at {path}: {e}") from e
        if got != ck.served_hash:
            raise StageFailure(f"the {WHO.get(label, label)}'s served adapter file ({ckpt}, {path}) has sha256 "
                               f"{got[:16]}…, its checkpoint record names {ck.served_hash[:16]}…: the file changed "
                               "after its BUILD; it is not evaluated under that checkpoint's id")


def gate_tasks(seed: int, items_per_domain: int) -> list[Task]:
    """At least `items_per_domain` tasks per domain: the same number from each of its templates."""
    tasks: list[Task] = []
    for d in DOMAINS:
        n_tpl = len(templates_for(SPLIT, [d]))
        if n_tpl:
            tasks += generate(SPLIT, seed, math.ceil(items_per_domain / n_tpl), [d])
    return tasks


def summarize(results: list[ItemResult]) -> dict:
    by: dict[str, list[ItemResult]] = defaultdict(list)
    for r in results:
        by[r.domain].append(r)
    n = max(len(results), 1)
    return {
        "n": len(results), "accuracy": round(sum(r.correct for r in results) / n, 6),
        "accuracy_by_domain": {d: round(sum(r.correct for r in v) / len(v), 6) for d, v in sorted(by.items())},
        "mean_tokens": round(sum(r.out_tokens for r in results) / n, 2),
        # the other two of the four performance objectives of the original request (API calls and time
        # until the answer; accuracy and tokens are above)
        "mean_api_calls": round(sum(getattr(r, "n_api_calls", 1) for r in results) / n, 4),
        "mean_wall_s": round(sum(r.wall_s for r in results) / n, 3),
        "truncated": sum(r.truncated for r in results), "failed": sum(r.failed for r in results),
        "format_violation": sum(r.format_violation for r in results),
    }


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _eval_cfg(config: Any) -> Any:
    """The `eval` section of the run configuration, or None in a configuration without one."""
    return getattr(config, "eval", None)


def isolation_enabled(config: Any) -> bool:
    ecfg = _eval_cfg(config)
    return ecfg is not None and ecfg.isolation.enabled


# ================================================================ gate uniqueness

def prompt_hash(prompt: str) -> str:
    """Key of a gate problem in the ledger of earlier gates."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:32]


def _template_stream(template: Any, seed: int) -> Iterator[tuple[int, Task | None]]:
    """(difficulty, task) of one gate template in exactly the order `holdout_gen.generate(SPLIT, seed, n)`
    draws them, without an end. Where `generate` would raise (no new problem in `MAX_TRIES_PER_TASK`
    draws) this yields (difficulty, None) and goes on with the next index."""
    from rsi.eval.holdout_gen import N_DIFFICULTIES, instantiate, split_of

    rng = random.Random(derive_seed(GENERATOR_VERSION, SPLIT, seed, template.id))
    seen: set[str] = set()
    i = 0
    while True:
        difficulty = i % N_DIFFICULTIES
        i += 1
        for _ in range(MAX_TRIES_PER_TASK):
            params, prompt = instantiate(template, rng, difficulty)
            if prompt not in seen and split_of(prompt) == SPLIT:
                break
        else:
            yield difficulty, None
            continue
        seen.add(prompt)
        yield difficulty, Task(
            task_id=f"{SPLIT}-{content_hash([GENERATOR_VERSION, template.id, prompt])}", gen=0, domain=template.domain,
            kind=template.id, prompt=prompt,
            verifier_spec={"type": "exact", "answer": template.answer(params), "template": template.id,
                           "difficulty": difficulty},
            proposer_ckpt=GENERATOR_VERSION, seed=seed)


def fresh_gate(seed: int, items_per_domain: int, exclude: set[str] | frozenset[str] = frozenset()
               ) -> tuple[list[Task], dict]:
    """`gate_tasks(seed, items_per_domain)` without the problems whose prompt hash is in `exclude`
    (those of earlier gates of the lineage), each replaced by the next fresh problem of the same
    template and difficulty level that the generator draws after the gate's own, in place. The
    gate keeps its size and its mix of templates and levels; with nothing to exclude it is
    exactly `gate_tasks(seed, items_per_domain)`. Returns (tasks, counts: excluded / replaced /
    kept, where `kept` earlier problems stay because their template has no fresh one left)."""
    tasks = gate_tasks(seed, items_per_domain)
    hit = {i for i, t in enumerate(tasks) if prompt_hash(t.prompt) in exclude}
    info = {"n_tasks": len(tasks), "excluded": len(hit), "replaced": 0, "kept": 0}
    if not hit:
        return tasks, info
    from rsi.eval.holdout_gen import TEMPLATES

    positions: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        positions[t.kind].append(i)
    out = list(tasks)
    for kind in sorted({tasks[i].kind for i in hit}):
        pos = positions[kind]
        stream = _template_stream(TEMPLATES[kind], seed)
        prefix = [next(stream)[1] for _ in pos]
        if [None if t is None else t.task_id for t in prefix] != [tasks[i].task_id for i in pos]:
            raise RuntimeError(f"template {kind}: the gate generator does not reproduce its own gate; "
                               "rsi.eval.holdout_gen.generate and this module disagree")
        need = Counter(tasks[i].verifier_spec["difficulty"] for i in pos if i in hit)
        spare: dict[int, list[Task]] = defaultdict(list)
        misses: Counter = Counter()
        while any(len(spare[d]) < n and misses[d] < DEAD_AFTER for d, n in need.items()):
            d, t = next(stream)
            if d not in need or len(spare[d]) >= need[d]:
                continue
            if t is None:
                misses[d] += 1
                continue
            misses[d] = 0
            if prompt_hash(t.prompt) not in exclude:
                spare[d].append(t)
        for i in pos:
            if i in hit:
                d = tasks[i].verifier_spec["difficulty"]
                if spare[d]:
                    out[i] = spare[d].pop(0)
                    info["replaced"] += 1
                else:
                    info["kept"] += 1
    return out, info


def gate_ledger_dir(root: Path) -> Path:
    """Default mode: one file per generation with the prompt hashes of the gates it drew."""
    return Path(root) / "pipeline" / "gate_ledger"


def _ledger_file(root: Path, gen: int) -> Path:
    return gate_ledger_dir(root) / f"gen_{gen:04d}.json"


def _read_ledger(root: Path, gen: int) -> list[dict]:
    path = _ledger_file(root, gen)
    return json.loads(path.read_text(encoding="utf-8"))["gates"] if path.is_file() else []


def record_gate(root: Path, gen: int, seed: int, items_per_domain: int, tasks: Sequence[Task]) -> None:
    """Enter a gate in the default-mode ledger (once per gate seed of a generation)."""
    gates = [g for g in _read_ledger(root, gen) if g["gate_seed"] != seed]
    gates.append({"gate_seed": seed, "items_per_domain": items_per_domain, "generator": GENERATOR_VERSION,
                  "prompt_hashes": sorted({prompt_hash(t.prompt) for t in tasks})})
    write_json_atomic(_ledger_file(root, gen), {"gen": gen, "gates": gates})


def earlier_gate_prompts(rt: Runtime, gen: int, *, write: bool = True) -> set[str]:
    """Default mode: prompt hashes of every gate of generations before `gen` in this run. A generation
    evaluated before the ledger existed has no entry: its gate is redrawn from the seed its EVAL
    recorded (without exclusions, as it was drawn then) and entered."""
    out: set[str] = set()
    for g in range(gen):
        gates = _read_ledger(rt.root, g)
        if not gates:
            for inp, _ in stage_runs(rt, g, State.EVAL):
                tasks = gate_tasks(int(inp["gate_seed"]), int(inp["items_per_domain"]))
                if write:
                    record_gate(rt.root, g, int(inp["gate_seed"]), int(inp["items_per_domain"]), tasks)
                gates.append({"prompt_hashes": [prompt_hash(t.prompt) for t in tasks]})
        for entry in gates:
            out.update(entry["prompt_hashes"])
    return out


def box_earlier_gate_prompts(store: Any, lineage: str, gen: int) -> set[str]:
    """Isolated mode: prompt hashes of the gates of the lineage's generations before `gen`, read from
    the gate directories in the protected store (`gen_NNNN-<sha16>/items.jsonl`): the ledger is the
    gate data itself."""
    out: set[str] = set()
    top = store.root / "gates" / lineage
    for d in sorted(top.glob("gen_*")) if top.is_dir() else ():
        m = re.match(r"gen_(\d+)-", d.name)
        if m is None or int(m.group(1)) >= gen or not (d / "items.jsonl").is_file():
            continue
        out.update(prompt_hash(json.loads(line)["prompt"])
                   for line in (d / "items.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    return out


# ============================================================ configured benchmarks

class BenchGateError(RuntimeError):
    """A configured benchmark's gate role cannot be evaluated (data missing, no sandbox)."""


BASE_LABEL = "base"  # the base model M0 on the target items: Level 1, reported and never decided on


def _canon(x: Any) -> str:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = dataclasses.asdict(x)
    return json.dumps(x, sort_keys=True, ensure_ascii=False, default=repr)


def items_digest(items: Sequence[Any]) -> str:
    """sha256 of what scoring the items depends on: ids, roles, clusters, attempts, prompts and the
    scorer's payload (answers, tests)."""
    h = hashlib.sha256()
    for it in sorted(items, key=lambda it: it.item_id):
        h.update(_canon([it.item_id, it.benchmark, it.cluster, it.role, it.n_attempts, it.prompt,
                         _canon(it.payload)]).encode())
        h.update(b"\n")
    return h.hexdigest()


@dataclass
class BenchGatePlan:
    """The gate-role items of the configured benchmarks that candidate, parent and ancestor answer.

    `required`: the required suites (the designated target; `rsi.eval.benchmarks.target.required_suites`),
    whose minimum is reserved before the request budget is shared out; `insufficient`: the minimums that
    cannot be met (no benchmark item is evaluated then, and the decision is insufficient_evidence).
    `with_base`: the base model M0 also answers the target items. `digest`: the data and scorer the
    results are scored under; a stored result set is reused only under the same digest."""
    items: dict[str, list] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    seeds: list[int] = field(default_factory=list)
    available_requests: int = 0
    required: tuple = ()
    reserved: dict[str, Any] = field(default_factory=dict)
    insufficient: list[str] = field(default_factory=list)
    skill_of: dict[str, str] = field(default_factory=dict)
    with_base: bool = False
    base_note: str = ""
    digest: str = ""
    data_digests: dict[str, str] = field(default_factory=dict)
    retain: dict[str, float] = field(default_factory=dict)
    episodes: dict[str, list[Task]] = field(default_factory=dict)
    max_tool_calls: int = 0
    steer: list[Any] = field(default_factory=list)
    steer_seeds: list[int] = field(default_factory=list)
    steer_version: str = ""

    def cells(self, label: str) -> set[tuple[str, int]]:
        ids = [it.item_id for it in self.items_for(label)]
        if label != BASE_LABEL:
            ids.extend(t.task_id for tasks in self.episodes.values() for t in tasks)
        cells = {(i, s) for i in ids for s in self.seeds}
        if label in ("cand", "parent"):
            cells.update((it.item_id, s) for it in self.steer for s in self.steer_seeds)
        return cells

    @property
    def all_items(self) -> list:
        return [it for name in self.items for it in self.items[name]]

    @property
    def target_names(self) -> list[str]:
        return [b for s in self.required for b in s.benchmarks]

    def items_for(self, label: str) -> list:
        """What one model answers: everything, except the base model M0, which answers the target only."""
        if label != BASE_LABEL:
            return self.all_items
        names = set(self.target_names)
        return [it for it in self.all_items if it.benchmark in names] if self.with_base else []

    def n_requests(self, labels: Sequence[str]) -> int:
        steer = sum(it.n_attempts for it in self.steer) * len(self.steer_seeds) * sum(
            x in ("cand", "parent") for x in labels)
        episodes = sum(map(len, self.episodes.values())) * sum(x != BASE_LABEL for x in labels)
        return steer + (episodes + sum(it.n_attempts for label in labels for it in self.items_for(label))) * len(self.seeds)

    def target_spec(self) -> Any:
        """The `rsi.eval.promote.TargetSpec` of this plan, or None without a designated target."""
        if not self.required:
            return None
        from rsi.eval.promote import TargetSpec

        ids = {it.item_id for it in self.all_items}
        return TargetSpec(tuple(self.required), {k: v for k, v in self.skill_of.items() if k in ids},
                          tuple(self.insufficient), self.retain)


def bench_gate_plan(names: Sequence[str], *, gen: int, seeds_per_item: int, max_requests: int, n_models: int,
                    root: str | None = None, sandbox_ok: bool | None = None, required: Sequence[Any] = (),
                    floors: tuple[int, int] = (1, 1), base_reference: bool = False,
                    code: Mapping[str, str] | None = None) -> BenchGatePlan:
    """The gate items of `names` (all configured benchmarks) within `max_requests` (all models together;
    the same stable subset every generation). A bundled benchmark that was never fetched, or needs the
    sandbox where there is none, is skipped and named; for a user benchmark that is an error
    (`BenchGateError`).

    Budget. First the minimum of every required suite and skill (`required`: configuration entries
    or `SuiteRequirement`s; every other `use: main` benchmark is a suite with the floors `floors` =
    (items, clusters)) is reserved (`target.reserve`), at `n_models` requests per item and seed. A
    minimum the data or the budget cannot meet goes to `insufficient` and no benchmark item is kept:
    the decision is then insufficient_evidence and evaluating them would change nothing. The rest
    of the budget thins the remaining items of every benchmark alike. `base_reference`: M0 also
    answers the target items (one more model on them) when that fits after the minimum; else it is
    left out and `base_note` says why. `code`: digests of the benchmark code (`benchmark_code`),
    pinned with the data's into `digest`."""
    from rsi.domain import bench as domains
    from rsi.eval.benchmarks import base, plugins, target

    plan = BenchGatePlan(seeds=[derive_seed(gen, "EVAL", "bench", i) for i in range(seeds_per_item)])
    for name in names:
        if built := domains.registered(name):
            plan.retain.update(built.retain)
    retained = [s.removeprefix("benchmark:") for s in plan.retain if s.startswith("benchmark:")]
    names = list(dict.fromkeys([*names, *retained]))
    for name in names:
        user = plugins.is_user(name)
        if plugins.get(name).uses_sandbox:
            if sandbox_ok is None:
                from rsi.verify.sandbox import sandbox_available

                sandbox_ok = sandbox_available()
            if not sandbox_ok:
                if user:
                    raise BenchGateError(f"benchmark {name!r} is scored in the sandbox, which is not available here")
                plan.skipped[name] = "the sandbox is not available here"
                continue
        try:
            items = target.gate_items(name, root)
        except PermissionError as e:
            raise BenchGateError(
                f"benchmark {name!r}: the evaluating process cannot read its data ({e}). A benchmark installed "
                "with --private is readable by its owner only: the owner imports it into the eval box once, "
                f"`tar -C <bench root>/user/{name} -cf - items.jsonl spec.json manifest.json | <evalbox> python -m "
                f"rsi.eval.isolation import-private --name {name}` (docs/DOMAINS.md), and the box reads it from its "
                "own copy") from e
        except FileNotFoundError as e:
            if user:
                raise BenchGateError(f"benchmark {name!r}: its data is missing ({e})") from e
            plan.skipped[name] = "not fetched"
            continue
        except plugins.PluginError as e:
            raise BenchGateError(str(e)) from e
        if items:
            plan.items[name] = items
        else:
            plan.skipped[name] = "no items in the gate role"
    try:
        plan.required = target.required_suites(required, list(names))
    except ValueError as e:
        raise BenchGateError(f"the required suites cannot be evaluated: {e}") from e
    plan.data_digests = {name: items_digest(v) for name, v in sorted(plan.items.items())}
    plan.digest = content_hash({"data": plan.data_digests, "code": dict(sorted((code or {}).items())),
                                "v": 1})
    from rsi.eval.promote import SuiteRequirement
    retained_suites = [SuiteRequirement(f"retain:{name}", (name,), 2, 2) for name in retained]
    res = target.reserve(plan.items, (*plan.required, *retained_suites), floor_items=floors[0], floor_clusters=floors[1],
                         salt=BENCH_SALT)
    plan.reserved, plan.skill_of = res.counts, res.skill_of
    plan.insufficient = list(res.insufficient)
    targets = set(plan.target_names)
    plan.with_base = bool(base_reference and targets)

    def cost(items: Sequence[Any], with_base: bool) -> int:
        return sum(it.n_attempts * (n_models + (with_base and it.benchmark in targets)) for it in items) \
            * len(plan.seeds)

    plan.available_requests = cost(plan.all_items, plan.with_base)
    kept = [it for it in plan.all_items if it.item_id in res.item_ids]
    if cost(kept, False) > max_requests:
        plan.insufficient.append(
            f"the request budget (benchmark_eval.gate.max_requests = {max_requests}) does not cover the minimum "
            f"of the required suites: {cost(kept, False)} requests for {len(kept)} item(s) x {len(plan.seeds)} "
            f"seed(s) x {n_models} model(s)")
    if plan.with_base and cost(kept, True) > max_requests:
        plan.with_base, plan.base_note = False, "the request budget covers only the decision's minimum"
    if plan.insufficient:  # nothing evaluated on the benchmarks can change an insufficient_evidence decision
        for name in plan.items:
            plan.skipped[name] = "not evaluated: the required minimum is not met (insufficient evidence)"
        plan.items = {}
        plan.with_base = False
        return plan
    rest = [it for it in plan.all_items if it.item_id not in res.item_ids]
    left = max_requests - cost(kept, plan.with_base)
    if cost(rest, plan.with_base) > left:
        share = left / cost(rest, plan.with_base)
        keep = set(res.item_ids)
        for name in list(plan.items):
            mine = [it for it in plan.items[name] if it.item_id not in res.item_ids]
            keep |= {it.item_id for it in base.stable_sample(mine, int(share * len(mine)), salt=BENCH_SALT)}
        for name in list(plan.items):
            plan.items[name] = [it for it in plan.items[name] if it.item_id in keep]
            if not plan.items[name]:
                del plan.items[name]
                plan.skipped[name] = "the request budget leaves no item for it"
    return plan


def _covers(results: list[ItemResult] | None, want: set[tuple[str, int]], ckpt: str) -> bool:
    return (results is not None and len(results) == len(want)
            and {(r.task_id, r.seed) for r in results} == want and all(r.ckpt == ckpt for r in results))


async def bench_gate_run(solvers: dict[str, Any], ckpts: dict[str, str], plan: BenchGatePlan, config: Any, *,
                         load: Callable[[str], list[ItemResult] | None],
                         save: Callable[[str, list[ItemResult]], None], concurrency: int = 64,
                         sandbox_workers: int = 8) -> dict[str, list[ItemResult]]:
    """Every model of `solvers` on its items of the plan (`BenchGatePlan.items_for`) with the plan's seeds,
    interleaved. A stored result set is reused when it covers exactly the planned items and seeds for
    the same checkpoint (`load` must return only a set scored under the plan's digest); a model with
    too many failed requests raises `BenchGateError` and nothing is kept for it."""
    from rsi.eval.benchmarks import runner

    async def side(label: str) -> list[ItemResult]:
        items = plan.items_for(label)
        want = plan.cells(label)
        if not want:
            return []
        done = load(label)
        if _covers(done, want, ckpts[label]):
            return done
        res = await runner.evaluate_bench(solvers[label], items, config, plan.seeds, ckpts[label],
                                          concurrency=concurrency, sandbox_workers=sandbox_workers)
        if label != BASE_LABEL:
            from rsi.eval.multiturn import evaluate_suite

            for suite, tasks in plan.episodes.items():
                rows = await evaluate_suite(solvers[label], suite, tasks, config, plan.seeds, ckpts[label],
                                            concurrency=concurrency, max_tool_calls=plan.max_tool_calls)
                res += [dataclasses.replace(r, domain=f"retain:multiturn:{suite}") for r in rows]
        if plan.steer and label in ("cand", "parent"):
            # Private store only. Keep steering separate even when mandatory
            # gate evidence is insufficient or a gate call failed.
            measured = await runner.evaluate_bench(solvers[label], plan.steer, config, plan.steer_seeds,
                                                    ckpts[label], concurrency=concurrency,
                                                    sandbox_workers=sandbox_workers)
            if sum(r.failed for r in measured) > MAX_FAILED_FRACTION * len(measured):
                raise BenchGateError(f"too many protected steer requests failed for {label}")
        else:
            measured = []
        n_failed = sum(r.failed for r in res)
        if n_failed > MAX_FAILED_FRACTION * len(res):
            raise BenchGateError(f"{n_failed} of {len(res)} benchmark gate requests of the {label} model failed, "
                                 f"e.g. {next(r.error for r in res if r.failed)!r}; rerun to repeat them")
        res += measured
        save(label, res)
        return res

    got = await asyncio.gather(*[side(label) for label in solvers])
    return dict(zip(solvers, got))


def bench_done(plan: BenchGatePlan, label: str, ckpt: str, load: Callable[[str], list[ItemResult] | None]) -> bool:
    """Whether `label`'s stored results cover its planned items (a finished model needs no server)."""
    want = plan.cells(label)
    return not want or _covers(load(label), want, ckpt)


class DigestedResults:
    """Benchmark result sets of one gate, each stored with the digest of the data and scorer it was scored
    under (`BenchGatePlan.digest`, in `<dir>/manifest.json`). `load` returns a set only under the current
    digest, so a benchmark changed between two models' scoring (or across a resume) makes every model
    be scored again under the same new manifest; nothing scored under another answer key is reused."""

    def __init__(self, directory: Path, digest: str, *, read: Callable[[Path], bytes] | None = None,
                 write: Callable[[Path, bytes], None] | None = None, name: Callable[[str], str] = lambda x: x,
                 manifest: str = "manifest.json"):
        self.dir, self.digest, self.name, self.manifest = Path(directory), digest, name, manifest
        self.read = read or (lambda p: p.read_bytes())
        self.write = write or _write

    def _manifest(self) -> dict:
        path = self.dir / self.manifest
        return json.loads(self.read(path)) if path.is_file() else {}

    def load(self, label: str) -> list[ItemResult] | None:
        path = self.dir / f"{self.name(label)}.jsonl"
        if not path.is_file() or self._manifest().get("labels", {}).get(label) != self.digest:
            return None
        return load_results(self.read(path))

    def save(self, label: str, results: list[ItemResult]) -> None:
        manifest = self._manifest()
        labels = {k: v for k, v in manifest.get("labels", {}).items() if v == self.digest}
        self.write(self.dir / f"{self.name(label)}.jsonl", dump_results(results))
        labels[label] = self.digest
        self.write(self.dir / self.manifest, json.dumps({"digest": self.digest, "labels": dict(sorted(
            labels.items()))}, sort_keys=True).encode())


def bench_bound_json(bound: Any) -> dict | None:
    return None if bound is None else {"estimate": bound.estimate, "upper": bound.upper}


def bench_decision_inputs(results: dict[str, list[ItemResult]], bench: dict[str, list[ItemResult]],
                          plan: BenchGatePlan, promo: Any, *, main_by: str, bundled_bound: Any = None,
                          base_ckpt: str | None = None) -> tuple[dict[str, list[ItemResult]], Any, dict, Any]:
    """(what `promote.decide` reads per model: the procedural gate results plus the `use: main` evidence,
    the veto bound: the stricter of the configured benchmarks' and the bundled one, the aggregates for
    the report, and the `TargetSpec` of the decision (None without a designated target)). `results` /
    `bench` are keyed by "cand", "parent" and, when the best ancestor is another checkpoint, "ancestor";
    `bench` may hold "base" (M0 on the target items), and `base_ckpt` names M0 when it is the parent or
    the best ancestor (its results there are the Level 1 reference)."""
    from rsi.eval.benchmarks import target

    labels = [x for x in bench if x != BASE_LABEL]
    steer = {}
    if plan.steer:
        steer_ids = {it.item_id for it in plan.steer}
        for label in ("cand", "parent"):
            measured = [r for r in bench[label] if r.task_id in steer_ids]
            if measured:
                steer[label] = {"ckpt": measured[0].ckpt, "data_version": plan.steer_version,
                                "skills": target.steer_skills(measured, plan.steer)}
        bench = {x: [r for r in rows if r.task_id not in steer_ids] for x, rows in bench.items()}
    extra = {x: [r for r in bench[x] if r.domain.startswith("retain:")] for x in labels}
    bench = {x: [r for r in rows if not r.domain.startswith("retain:")] for x, rows in bench.items()}
    for x in labels:
        extra[x].extend(dataclasses.replace(r, domain=f"retain:benchmark:{r.domain}",
                                            task_id=f"retain:{r.task_id}") for r in bench[x]
                        if f"benchmark:{r.domain}" in plan.retain)
    pi = target.promotion_inputs(bench["cand"], bench["parent"], plan.all_items,
                                 best_ancestor=bench.get("ancestor"), alpha=promo.alpha, n_boot=promo.n_boot,
                                 seed=promo.boot_seed, by=main_by)
    main = {"cand": pi.main_cand, "parent": pi.main_parent}
    if "ancestor" in results:
        main["ancestor"] = pi.main_ancestor or []
    merged = {label: list(results[label]) + list(main.get(label, [])) + extra[label] for label in results}
    bound = target.strictest(pi.public_bench, bundled_bound)
    ev = pi.main
    report = {
        "items": {name: len(v) for name, v in sorted(plan.items.items())},
        "skipped": dict(sorted(plan.skipped.items())), "seeds_per_item": len(plan.seeds),
        "n_requests": plan.n_requests(list(bench)),
        "available_requests": plan.available_requests,
        "use": {u: target.names_for(u, list(plan.items)) for u in ("main", "veto", "report")},
        "main": None if ev is None else {
            "estimate": ev.estimate, "lower": ev.lower, "alpha": ev.alpha, "n_items": ev.n_items,
            "n_clusters": ev.n_clusters, "by": main_by,
            "per_domain": {d: {"estimate": b.estimate, "lower": b.lower} for d, b in sorted(ev.per_domain.items())}},
        "veto": bench_bound_json(pi.public_bench), "public_bench": bench_bound_json(bound),
        "aggregates": pi.report,
        "retention": {"margins_pp": plan.retain, "episodes": {k: len(v) for k, v in plan.episodes.items()}},
        "digest": plan.digest, "data_digests": dict(plan.data_digests),
    }
    spec = plan.target_spec()
    if steer:
        report["steer"] = steer
    if spec is not None:
        targets = set(plan.target_names)
        tmain = {label: [r for r in rs if r.task_id.split("/", 1)[0] in targets] for label, rs in main.items()}
        if bench.get(BASE_LABEL):
            tmain[BASE_LABEL] = target.as_main_results(
                [r for r in bench[BASE_LABEL] if r.task_id.split("/", 1)[0] in targets], plan.all_items, by=main_by)
        elif base_ckpt is not None:  # M0 is the parent or the best ancestor: its results are the reference
            same = [x for x in labels if bench[x] and bench[x][0].ckpt == base_ckpt]
            if same:
                tmain[BASE_LABEL] = tmain[same[0]]
        trep = target.target_report(tmain, alpha=promo.alpha, n_boot=promo.n_boot, seed=promo.boot_seed) \
            if not plan.insufficient else {"models": {}}
        trep["level1"] = {"base_ckpt": base_ckpt,
                          "evaluated": BASE_LABEL in tmain,
                          "note": "" if BASE_LABEL in tmain else (
                              plan.base_note or ("the required minimum is not met" if plan.insufficient
                                                 else "no base model in this lineage" if base_ckpt is None
                                                 else "benchmark_eval.gate.base_reference is off"))}
        report["required"] = {"suites": plan.reserved, "insufficient": list(plan.insufficient),
                              "floors": {"items": promo.min_target_items, "clusters": promo.min_target_clusters}}
        report["target"] = trep
    return merged, bound, report, spec


def bundled_veto_names(configured: Sequence[str], names: Sequence[str] | None) -> list[str] | None:
    """The benchmarks of the bundled public veto (`eval.public_veto`). Without configured benchmarks:
    `eval.public_veto.benchmarks` as before (None: every fetched one). With them: the bundled ones
    among those (None: all bundled) whose `use` is veto and that are not configured - a configured
    benchmark is evaluated with the others on its gate role."""
    if not configured:
        return None if names is None else list(names)
    from rsi.eval.benchmarks import BUNDLED, target

    pool = [n for n in (sorted(BUNDLED) if names is None else names) if n in BUNDLED and n not in configured]
    return target.names_for("veto", pool)


# what turns a domain's evaluation items into tasks and scores them (pinned like a plug-in's module)
DOMAIN_BENCH_MODULES = ("rsi.domain.bench", "rsi.domain.scorers", "rsi.domain.schema_check", "rsi.eval.multiturn",
                        "rsi.curriculum.families.domain_common",
                        "rsi.curriculum.families.doc_qa", "rsi.curriculum.families.struct_transform",
                        "rsi.verify.toolsim")


def benchmark_code(names: Sequence[str], plugin_refs: Sequence[str] = ()) -> dict[str, str]:
    """sha256 of what the configured user benchmarks are made of, where this process reads them: the
    manifest of an installed one (it holds the data's hash, checked on every load), the spec file
    and data file of one read in place, the module of a Python plug-in. The eval box pins it beside
    its evaluator code, so a changed benchmark needs an operator's --accept-code."""
    import importlib.util

    from rsi.eval.benchmarks import plugins
    from rsi.eval.benchmarks.base import sha256_file

    def module_file(ref: str) -> str | None:
        if os.path.isfile(ref):
            return ref
        try:
            found = importlib.util.find_spec(ref)
        except (ImportError, ValueError):
            return None
        return found.origin if found is not None and found.origin and os.path.isfile(found.origin) else None

    def digest(path: str | None) -> str:  # a missing file is reported by whoever reads it, not here
        return sha256_file(path) if path is not None and os.path.isfile(path) else f"missing:{path}"

    out: dict[str, str] = {}
    for ref in plugin_refs:
        out[f"plugin:{ref}"] = digest(module_file(ref))
    for name in names:
        if not plugins.is_user(name):
            continue
        reg = plugins.registered(name)
        if reg.fingerprint.startswith("domain:"):  # a domain's evaluation package (rsi.domain.bench)
            out[f"{name}:package"] = reg.fingerprint
            for mod in DOMAIN_BENCH_MODULES:
                out[f"{name}:code:{mod}"] = digest(module_file(mod))
        elif reg.spec is not None and reg.frozen_roles:
            out[f"{name}:manifest"] = digest(os.path.join(reg.source, plugins.MANIFEST))
        elif reg.spec is not None:
            out[f"{name}:spec"] = digest(reg.source)
            out[f"{name}:data"] = digest(plugins.data_path(reg.spec, reg.source))
        else:
            out[f"{name}:module"] = digest(module_file(reg.source))
    return dict(sorted(out.items()))


def lineage_base(rt: Runtime, ckpt_id: str) -> str | None:
    """The base model M0 of `ckpt_id`'s lineage: the root of its chain when that has no adapter, else None."""
    root = ([ckpt_id, *rt.lineage.ancestors(ckpt_id)])[-1]
    return root if rt.lineage.checkpoint(root).adapter_hash is None else None


def gate_bench_plan(cfg: Any, names: Sequence[str], *, gen: int, n_models: int, base_extra: bool,
                    root: str | None = None, sandbox_ok: bool | None = None,
                    gate_seed: int | None = None, in_box: bool = False) -> BenchGatePlan:
    """`bench_gate_plan` as the run configuration `cfg` sets it: seeds, budget, required suites (with a
    domain profile's), the promotion config's evidence floors, M0 on the target (`base_extra`: M0 is
    neither the parent nor the best ancestor, so it would be one more model) and the code digests."""
    from rsi.domain import bench as domains
    from rsi.eval import multiturn
    from rsi.eval.benchmarks import base, target
    from rsi.pipeline.runtime import tool_call_cap

    bg = cfg.benchmark_eval.gate
    promo = cfg.promotion.resolve()
    n_seeds = bg.seeds_per_item or cfg.gate.seeds_per_item
    seed = derive_seed(gate_seed, gen, "retention")
    count = min(10, cfg.gate.items_per_domain)
    required = {s for b in domains.registered_all() if b.name in names for s in b.retain}
    episodes = {}
    cap = tool_call_cap(cfg) if "multiturn:tool_use" in required else 0
    if "multiturn:revision" in required:
        episodes["revision"] = gate_tasks(seed, count)
    if "multiturn:tool_use" in required:
        episodes["tool_use"] = multiturn.tool_tasks("gate", seed, count)
    reserved = n_models * n_seeds * sum(len(tasks) * (cap + 1 if s == "tool_use" else multiturn.DEFAULT_REVISION_TURNS)
                                       for s, tasks in episodes.items())
    plan = bench_gate_plan(names, gen=gen, seeds_per_item=n_seeds,
                           max_requests=max(0, bg.max_requests - reserved), n_models=n_models, root=root,
                           sandbox_ok=sandbox_ok,
                           required=target.configured_suites(cfg),
                           floors=(promo.min_target_items, promo.min_target_clusters),
                           base_reference=bool(getattr(bg, "base_reference", True)) and base_extra,
                           code=benchmark_code(names, cfg.benchmark_plugins))
    if episodes and not plan.insufficient:
        plan.episodes = episodes
        plan.max_tool_calls = cap
        plan.available_requests += reserved
        plan.digest = content_hash([plan.digest, plan.retain, cap, {s: [t.digest() for t in tasks]
                                                                   for s, tasks in episodes.items()}])
    if in_box:
        # The next generation may train from either checkpoint. Measure both
        # before releasing the servers, and export just the per-skill summary.
        sc = cfg.benchmark_eval.steer
        for built in domains.registered_all():
            if built.name not in names or not built.protect_steer:
                continue
            n = min(sc.items, sc.max_requests // (2 * sc.seeds_per_item))
            plan.steer = base.stable_sample(target.steer_items(built.name, root), n, salt=f"analyze-steer:{gen+1}")
            if plan.steer:
                plan.steer_seeds = [derive_seed(gen + 1, "ANALYZE", "steer", i) for i in range(sc.seeds_per_item)]
                plan.steer_version = built.data_version
                plan.digest = content_hash([plan.digest, items_digest(plan.steer), plan.steer_seeds])
            break
    return plan


class Evaluate:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: EvalInput) -> EvalOutput:
        rt = self.rt
        if isolation_enabled(rt.config):
            return BoxEvaluate(rt)(ctx, inp)
        models = [("cand", inp.ckpt_id), ("parent", inp.parent_ckpt)]
        if inp.best_ancestor_ckpt is not None:
            models.append(("ancestor", inp.best_ancestor_ckpt))
        if rt.lineage.checkpoint(inp.ckpt_id).served_hash != inp.served_hash:
            raise StageFailure(f"EVAL asks for served hash {inp.served_hash[:16]}… of {inp.ckpt_id}, its checkpoint "
                               f"record names {rt.lineage.checkpoint(inp.ckpt_id).served_hash[:16]}…")
        # before a gate is drawn or anything is scored (and again before the results are used)
        check_served_files(rt, models)
        try:
            exclude = earlier_gate_prompts(rt, ctx.gen, write=not ctx.replay)
            tasks, overlap = fresh_gate(inp.gate_seed, inp.items_per_domain, exclude)
        except RuntimeError as e:
            raise StageFailure(f"gate generation failed: {e}") from e
        if not ctx.replay:  # entered before anything is evaluated: a gate that was drawn is used
            record_gate(rt.root, ctx.gen, inp.gate_seed, inp.items_per_domain, tasks)
        seeds = list(inp.inference_seeds)
        chunks = [tasks[i:i + CHUNK_TASKS] for i in range(0, len(tasks), CHUNK_TASKS)]
        cache = ctx.work_dir / "eval"
        cache.mkdir(parents=True, exist_ok=True)
        bplan, bstore = None, None
        m0 = lineage_base(rt, inp.parent_ckpt)
        base_extra = m0 is not None and m0 not in (inp.parent_ckpt, inp.best_ancestor_ckpt)
        if rt.benchmark_names:
            try:
                bplan = gate_bench_plan(rt.config, rt.benchmark_names, gen=ctx.gen, n_models=len(models),
                                        base_extra=base_extra, gate_seed=inp.gate_seed)
            except BenchGateError as e:
                raise StageFailure(f"the configured benchmarks cannot be evaluated: {e}") from e
            bstore = DigestedResults(cache, bplan.digest, name=lambda label: f"bench-{label}",
                                     manifest="bench-manifest.json")

        async def bench_main(group: list[tuple[str, str]]) -> dict[str, list[ItemResult]]:
            clients = {label: RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ckpt)), store=False)
                       for label, ckpt in group}
            try:
                return await bench_gate_run(
                    clients, dict(group), bplan, inp.inference, load=bstore.load, save=bstore.save,
                    concurrency=min(rt.max_concurrency, 64), sandbox_workers=rt.verify_concurrency)
            except BenchGateError as e:
                for c in clients.values():
                    c.raise_if_exceeded()
                raise StageFailure(str(e)) from e
            finally:
                for c in clients.values():
                    await c.aclose()

        # Passes: every model at once when their adapters fit on a replica together.
        adapters = {rt.lineage.checkpoint(ckpt).adapter_hash for _, ckpt in models} - {None}
        passes = [models] if len(adapters) <= rt.max_loras else [models[:2], models[2:]]
        if bplan is not None and bplan.with_base:  # M0 needs no adapter slot: it rides with the first pass
            passes = [passes[0] + [(BASE_LABEL, m0)], *passes[1:]]

        async def main(models: list[tuple[str, str]]) -> dict[str, list[ItemResult]]:
            clients = {label: RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ckpt)), store=False)
                       for label, ckpt in models}
            out: dict[str, list[ItemResult]] = {label: [] for label, _ in models}

            async def one(label: str, ckpt: str, k: int, chunk: list[Task]) -> list[ItemResult]:
                path = cache / f"{label}-{k:05d}.jsonl"
                if path.is_file():
                    return load_results(path.read_bytes())
                res = await evaluate(clients[label], chunk, inp.inference, seeds, ckpt,
                                     concurrency=rt.max_concurrency)
                clients[label].raise_if_exceeded()
                n_failed = sum(r.failed for r in res)
                if n_failed > MAX_FAILED_FRACTION * len(res):
                    raise StageFailure(
                        f"{n_failed} of {len(res)} gate requests for {label} ({rt.model_name(ckpt)!r}) failed, "
                        f"e.g. {next(r.error for r in res if r.failed)!r}; rerun to continue from this chunk")
                _write(path, dump_results(res))
                return res

            try:
                for k, chunk in enumerate(chunks):
                    got = await asyncio.gather(*[one(label, ckpt, k, chunk) for label, ckpt in models])
                    for (label, _), res in zip(models, got):
                        out[label] += res
            finally:
                for c in clients.values():
                    await c.aclose()
            return out

        results: dict[str, list[ItemResult]] = {}
        bench: dict[str, list[ItemResult]] = {}
        for group in passes:
            gate_group = [(label, ckpt) for label, ckpt in group if label != BASE_LABEL]

            def missing(label: str) -> bool:
                return any(not (cache / f"{label}-{k:05d}.jsonl").is_file() for k in range(len(chunks)))

            # a finished pass needs no server
            if any(missing(label) for label, _ in gate_group) or (bplan is not None and not all(
                    bench_done(bplan, label, ckpt, bstore.load) for label, ckpt in group)):
                rt.ensure_served([ckpt for _, ckpt in group])
            results |= asyncio.run(main(gate_group))
            if bplan is not None:
                bench |= asyncio.run(bench_main(group))
        public, public_ref, bundled = None, None, None
        ecfg = _eval_cfg(rt.config)
        if ecfg is not None and ecfg.public_veto.enabled:
            public, bundled = self._public_veto(ctx, inp, cache, ecfg.public_veto)
            if bplan is None and bundled is not None:
                public_ref = rt.put_json(ctx, "public_bench.json", bundled)
        check_served_files(rt, models)  # what was served is still what was checked
        merged, bench_report, tspec = results, None, None
        if bplan is not None:
            from rsi.eval.promote import PublicBenchBound
            from rsi.orchestrator.config import PromotionPointer

            promo = PromotionPointer(config=rt.config.promotion.config).resolve()
            merged, bound, bench_report, tspec = bench_decision_inputs(
                results, bench, bplan, promo, main_by=rt.config.benchmark_eval.gate.main_by,
                bundled_bound=None if bundled is None else PublicBenchBound(**bundled), base_ckpt=m0)
            if bound is not None:
                public_ref = rt.put_json(ctx, "public_bench.json", bench_bound_json(bound))
        refs = {label: rt.put_blob(ctx, f"results-{label}.jsonl", dump_results(res))
                for label, res in merged.items()}
        report = {
            "gen": ctx.gen, "split": SPLIT, "gate_seed": inp.gate_seed, "inference_seeds": seeds,
            "inference": inp.inference.model_dump(mode="json"), "n_tasks": len(tasks),
            "served_hash": inp.served_hash, "served_path": inp.served_path,
            "models": {label: {"ckpt": ckpt, "model": rt.model_name(ckpt), "results_ref": refs[label],
                               **summarize(results[label])} for label, ckpt in models},
            "public_bench": public,
        }
        if tspec is not None:  # what PROMOTE (DecidePromoter) decides the designated target by
            bench_report["target_spec"] = tspec.to_json()
        if bench_report is not None:
            report["benchmarks"] = bench_report
        if overlap["excluded"]:
            report["gate_overlap"] = {k: overlap[k] for k in ("excluded", "replaced", "kept")}
        if ctx.track == Track.b:  # imported here: Track A never touches it
            from rsi.pipeline import trackb

            report["track_b"] = trackb.eval_teacher_passes(rt, ctx, inp, tasks, cand_results_ref=refs["cand"])
        return EvalOutput(report_ref=rt.put_json(ctx, "report.json", report), cand_results_ref=refs["cand"],
                          parent_results_ref=refs["parent"], ancestor_results_ref=refs.get("ancestor"),
                          public_bench_ref=public_ref, n_items=len(tasks))

    def _public_veto(self, ctx: StageContext, inp: EvalInput, cache: Path, pv: Any) -> tuple[dict, dict | None]:
        """Candidate and best ancestor on the public gate halves (default mode: in this container).
        Returns (aggregates for the report, the bound's JSON or None)."""
        from rsi.eval import public_veto
        from rsi.orchestrator.config import PromotionPointer

        rt = self.rt
        anc_ckpt = inp.best_ancestor_ckpt or inp.parent_ckpt
        names = bundled_veto_names(rt.benchmark_names, pv.benchmarks)
        if names is not None and not names:
            return {"bound": None, "reason": "no bundled benchmark is left for the public veto: the configured "
                    "benchmarks are evaluated on their gate roles", "items": {}, "skipped": {}}, None
        try:
            plan = public_veto.plan(None, names=names, seeds_per_item=pv.seeds_per_item,
                                    max_requests=pv.max_requests)
        except ImportError as e:
            raise StageFailure(f"the public veto is enabled but the benchmark adapters cannot be imported: {e}") \
                from e
        promo = PromotionPointer(config=rt.config.promotion.config).resolve()
        seeds = [derive_seed(ctx.gen, "EVAL", "public", i) for i in range(pv.seeds_per_item)]

        def load(label: str) -> list[ItemResult] | None:
            path = cache / f"public-{label}.jsonl"
            return load_results(path.read_bytes()) if path.is_file() else None

        async def main():
            clients = {label: RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ckpt)), store=False)
                       for label, ckpt in (("cand", inp.ckpt_id), ("ancestor", anc_ckpt))}
            try:
                return await public_veto.run(
                    clients["cand"], clients["ancestor"], plan, config=inp.inference, seeds=seeds,
                    cand_ckpt=inp.ckpt_id, ancestor_ckpt=anc_ckpt, alpha=promo.alpha, n_boot=promo.n_boot,
                    boot_seed=promo.boot_seed, concurrency=min(rt.max_concurrency, 64),
                    sandbox_workers=rt.verify_concurrency, load=load,
                    save=lambda label, res: _write(cache / f"public-{label}.jsonl", dump_results(res)))
            except public_veto.VetoIncomplete as e:
                for c in clients.values():
                    c.raise_if_exceeded()
                raise StageFailure(str(e)) from e
            finally:
                for c in clients.values():
                    await c.aclose()

        if plan.all_items and not all((cache / f"public-{label}.jsonl").is_file() for label in ("cand", "ancestor")):
            rt.ensure_served([inp.ckpt_id, anc_ckpt])
        outcome = asyncio.run(main())
        return outcome.public(), outcome.bound_json()


# ============================================================== isolated mode

def lineage_id(root: Path) -> str:
    """Name of a run's lineage in the eval box: the name of the run's data directory, i.e. the run name
    of scripts/run_generation.sh and the `--lineage` of the sealed evaluation (scripts/run_lineage.sh).
    Gate ledger, sealed-use counter and the pinned configuration are kept per lineage."""
    return Path(root).resolve().name


def request_path(root: Path, gen: int) -> Path:
    return Path(root) / "evalbox" / "requests" / f"gen_{gen:04d}.json"


def report_name(lineage: str, gen: int) -> str:
    return f"{lineage}/gen_{gen:04d}.json"


# ------------------------------------------------------------ dev side: request

def build_request(rt: Runtime, gen: int) -> dict:
    """Who the box is to evaluate for generation `gen`. Public facts only: checkpoint ids, where the
    served adapter files are, and the configuration as the dev side has it (the box compares it with
    its own pinned copy and uses that)."""
    from rsi.eval.isolation import result_config
    from rsi.orchestrator.generation import LineageEventKind
    from rsi.orchestrator.state_machine import read_envelope, read_manifest

    m = read_manifest(rt.root, gen)
    if m is None:
        raise StageFailure(f"generation {gen} was never started")
    builds = [env["output"] for env in (read_envelope(rt.artifacts, ref) for state, _, ref in
                                        rt.registry.done_states(gen) if state == State.BUILD.value)
              if env["status"] == "ok"]
    if not builds:
        raise StageFailure(f"generation {gen} has no completed BUILD; there is no candidate to evaluate")
    cands = [e.ckpt_id for e in rt.lineage.events(m.track)
             if e.kind == LineageEventKind.registered and e.ckpt_id.startswith(f"g{gen:04d}-")
             and rt.lineage.checkpoint(e.ckpt_id).parent_id == m.parent_ckpt
             and rt.lineage.checkpoint(e.ckpt_id).served_hash == builds[-1]["served_hash"]]
    if not cands:
        raise StageFailure(f"generation {gen}: no registered candidate matches the last BUILD")

    def entry(ckpt_id: str) -> dict:
        ck = rt.lineage.checkpoint(ckpt_id)
        if ck.adapter_hash is None:
            return {"ckpt": ckpt_id, "adapter_hash": None, "path": None, "served_hash": None}
        return {"ckpt": ckpt_id, "adapter_hash": ck.adapter_hash, "served_hash": ck.served_hash,
                "path": str((rt.adapter_dir(ck.adapter_hash) / "vllm").resolve())}

    stage = rt.config.budgets.stages.get(State.EVAL)
    ecfg = rt.config.eval
    out = {
        "v": REQUEST_VERSION, "lineage": lineage_id(rt.root), "gen": gen,
        "candidate": entry(cands[-1]), "parent": entry(m.parent_ckpt),
        "ancestor": None if m.best_ancestor_ckpt == m.parent_ckpt else entry(m.best_ancestor_ckpt),
        "config": result_config(rt.config),
        "budget": {"tokens": stage.tokens if stage else None, "gpu_s": stage.gpu_s if stage else None},
        "replica_urls": list(ecfg.isolation.replica_urls or rt.urls),
    }
    m0 = lineage_base(rt, m.parent_ckpt)
    if m0 is not None and m0 not in (m.parent_ckpt, m.best_ancestor_ckpt):  # M0 on the target items (Level 1)
        out["base"] = entry(m0)
    if rt.config.domain is not None:  # which of the box's domain packages is the target (id, hash, data version)
        try:
            out["domain"] = rt.config.domain_pin()
        except Exception as e:  # noqa: BLE001 - ConfigError, named for the operator
            raise StageFailure(f"the target domain cannot be pinned for the eval box: {e}") from e
        if out["domain"].get("data_version") is None:
            raise StageFailure(f"domain {out['domain']['id']} has no imported data; run `rsi domain import "
                               f"{out['domain']['id']} --to-box | <evalbox> python -m rsi.eval.isolation import-domain`")
    return out


def write_request(rt: Runtime, gen: int) -> Path:
    path = request_path(rt.root, gen)
    write_json_atomic(path, build_request(rt, gen))
    return path


# ------------------------------------------------------------- box side: run

def adapter_binding_problems(adapter_path: Path, request: dict, base_model: str) -> list[str]:
    """Why an adapter the request names does not belong to the request's domain and base model
    (`rsi.serve.binding`, read beside the adapter directory); [] when it does."""
    from rsi.serve import binding

    return binding.problems(binding.read(adapter_path), {"domain": request.get("domain"), "base_model": base_model})


def box_domain_benchmark(store: Any, request: dict, cfg: Any, load: Callable[..., str | None]) -> str:
    """Register the target domain's evaluation package from the box's copy (`domains/<id>/<version>/`,
    put there by `import-domain`) for the data version and profile hash the request names."""
    from rsi.domain.bench import profile_from_package
    from rsi.eval import isolation as iso

    pin = request.get("domain")
    if not isinstance(pin, dict) or not pin.get("id") or not pin.get("data_version"):
        raise iso.IsolationError("the run has a target domain but the request names no domain data version")
    pid, dv = iso.check_name(str(pin["id"]), "domain id"), iso.check_name(str(pin["data_version"]), "version")
    pdir = iso.domain_package_dir(store, pid, dv)
    if pdir is None:
        raise iso.IsolationError(f"domain {pid} data version {dv} is not in the eval box: `rsi domain import {pid} "
                                 "--to-box | <evalbox> python -m rsi.eval.isolation import-domain` (docs/DOMAINS.md)")
    profile = profile_from_package(pdir)
    if profile.get("profile_hash") != pin.get("profile_hash"):
        raise iso.IsolationError(f"the box's package of domain {pid} {dv} was made from profile "
                                 f"{str(profile.get('profile_hash'))[:12]}…, the request names "
                                 f"{str(pin.get('profile_hash'))[:12]}…")
    name = load(cfg, pdir, profile)
    if name is None:
        raise iso.IsolationError(f"domain {pid}: its evaluation package could not be registered")
    return name


def box_run(store: Any, request: dict, *, serving: Any, client_factory: Callable[[str], Any],
            spec: Any = None, allow_new_candidate: bool = False, accept_config: bool = False,
            accept_code: bool = False, concurrency: int = 256, bench_root: str | None = None,
            sandbox_ok: bool | None = None) -> dict:
    """Evaluate a generation's candidate inside the eval box and export the aggregate report.

    `store` is the `ProtectedStore`, `serving` a `BoxServing`, `client_factory(model name)` a
    completion client. `spec` overrides the adapter layout (tests); the default is Inkling 2
    Mini's with the rank of the pinned configuration. Rerunning continues: finished chunks,
    the gate seed and the admitted adapters are reused, and the same report comes out.
    """
    from rsi.eval import ability, public_veto
    from rsi.eval import isolation as iso
    from rsi.eval.adapter_check import AdapterSpec, verify
    from rsi.eval.promote import decide

    if request.get("v") != REQUEST_VERSION:
        raise iso.IsolationError(f"unsupported request version {request.get('v')!r}")
    lineage, gen = iso.check_name(request["lineage"], "lineage"), int(request["gen"])
    store.ingest_drop()
    pinned = store.pin(f"config/{lineage}", request["config"], accept_change=accept_config)
    code = store.pin("evaluator_code", iso.evaluator_code(), accept_change=accept_code)
    cfg = iso.config_from_pin(pinned)
    base_model = cfg.base_model
    broot = bench_root or iso.bench_root_for_box(store)
    bench_names: tuple[str, ...] = ()
    if cfg.benchmarks or cfg.benchmark_plugins or cfg.domain is not None:
        # registered from the PINNED configuration, read where the box reads; the target domain from the
        # box's own copy of its evaluation package (the data version the request names)
        from rsi.orchestrator.config import ConfigError
        from rsi.pipeline.runtime import load_benchmarks, load_domain_benchmark

        try:
            bench_names = load_benchmarks(cfg, broot, domain=False)
            if cfg.domain is not None:
                bench_names += (box_domain_benchmark(store, request, cfg, load_domain_benchmark),)
        except ConfigError as e:
            raise iso.IsolationError(str(e)) from e
        store.pin(f"benchmark_code/{lineage}", benchmark_code(bench_names, cfg.benchmark_plugins),
                  accept_change=accept_code)
    if spec is None:
        ad = cfg.eval.adapter
        spec = AdapterSpec(rank=ad.rank, lora_alpha=ad.lora_alpha, max_bytes=ad.max_bytes)
    promo = cfg.promotion.resolve()
    inference = cfg.inference.standard.to_inference_config()
    seeds = [derive_seed(gen, "EVAL", "infer", i) for i in range(cfg.gate.seeds_per_item)]

    entries = [("cand", request["candidate"]), ("parent", request["parent"])]
    if request.get("ancestor") is not None:
        entries.append(("ancestor", request["ancestor"]))
    home = store.home.resolve()
    admitted: dict[str, Any] = {}
    for label, e in entries:
        if e["path"] is None:
            continue
        src = Path(e["path"]).resolve()
        if home == src or home in src.parents:
            raise iso.IsolationError("an adapter path inside the eval home is not a candidate")
        bad = adapter_binding_problems(src, request, base_model)
        if bad:  # rsi.serve.binding: an adapter of another domain (or base) is never evaluated for this one
            raise iso.IsolationError(f"the {WHO[label]}'s adapter ({e.get('ckpt')}): {'; '.join(bad)}")
        admitted[label] = serving.admit(src, spec, base_model)
        # every adapter, not only the candidate's: a parent or ancestor file replaced after its BUILD would
        # be compared under its checkpoint id with weights that are not that checkpoint's
        claimed = e.get("served_hash")
        if claimed is None:
            raise iso.IsolationError(f"the request names no served hash for the {WHO[label]}'s adapter "
                                     f"({e.get('ckpt')}); every adapter is checked against the hash recorded at "
                                     "its BUILD before anything is evaluated")
        if claimed != admitted[label].sha256:
            raise iso.IsolationError(f"the {WHO[label]}'s adapter file ({e.get('ckpt')}) has sha256 "
                                     f"{admitted[label].sha256[:16]}…, the request names {str(claimed)[:16]}…: the "
                                     "adapter changed after BUILD")
    if "cand" not in admitted:
        raise iso.IsolationError("the candidate has no adapter; the base model is not a candidate")
    cand = admitted["cand"]

    gate = iso.claim_gate(store, lineage=lineage, gen=gen, adapter=cand, allow_new_candidate=allow_new_candidate)
    gdir = store.dir("gates", lineage, f"gen_{gen:04d}-{cand.sha256[:16]}")
    items_file, overlap_file = gdir / "items.jsonl", gdir / "gate_overlap.json"
    if items_file.is_file():  # a resumed gate: exactly the items it was drawn with
        tasks = [Task.model_validate_json(line) for line in items_file.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        overlap = json.loads(overlap_file.read_text()) if overlap_file.is_file() else {"excluded": 0}
    else:
        try:
            tasks, overlap = fresh_gate(gate.seed, cfg.gate.items_per_domain,
                                        box_earlier_gate_prompts(store, lineage, gen))
        except RuntimeError as e:
            raise iso.IsolationError(f"gate generation failed: {e}") from e
        if overlap["excluded"]:
            store.write_json(overlap_file, overlap)
        store.write_bytes(items_file, "".join(t.model_dump_json() + "\n" for t in tasks).encode())
    # what earlier (interrupted) runs of this gate spent counts against the budget and is in the report
    budget = iso.BoxBudget.resume(store, gdir / "usage.json", tokens=request.get("budget", {}).get("tokens"),
                                  gpu_s=request.get("budget", {}).get("gpu_s"))

    def save_usage() -> None:
        budget.save(store, gdir / "usage.json")
    names = {label: base_model if label not in admitted else iso.box_adapter_name(admitted[label].sha256)
             for label, _ in entries}
    ckpts = {label: e["ckpt"] for label, e in entries}

    def serve(labels: list[str]) -> None:
        serving.ensure(list({admitted[x].sha256: admitted[x] for x in labels if x in admitted}.values()),
                       base_model if any(x not in admitted for x in labels) else None)

    async def gate_pass(labels: list[str]) -> dict[str, list[ItemResult]]:
        solvers = {label: iso.RecordingSolver(client_factory(names[label]), budget) for label in labels}
        try:
            return await iso.run_chunks(store, gdir, solvers, ckpts, tasks, inference, seeds,
                                        chunk_tasks=CHUNK_TASKS, max_failed_fraction=MAX_FAILED_FRACTION,
                                        concurrency=concurrency, after_chunk=save_usage)
        finally:
            for s in solvers.values():
                await s.aclose()

    labels = [label for label, _ in entries]
    n_adapters = len({a.sha256 for a in admitted.values()})
    passes = [labels] if n_adapters <= serving.max_loras else [labels[:2], labels[2:]]
    base_entry = request.get("base")
    if base_entry is not None:  # M0 answers the target items only; it needs no adapter (the base model)
        if base_entry.get("path") is not None:
            raise iso.IsolationError("the request's base model has an adapter; M0 is the base model itself")
        names[BASE_LABEL], ckpts[BASE_LABEL] = base_model, base_entry["ckpt"]
    bplan, bstore = None, None
    if bench_names:  # the configured benchmarks' gate roles: items, outputs and results stay in the store
        try:
            bplan = gate_bench_plan(cfg, bench_names, gen=gen, n_models=len(labels),
                                    base_extra=base_entry is not None, root=broot, sandbox_ok=sandbox_ok,
                                    gate_seed=gate.seed, in_box=True)
        except BenchGateError as e:
            raise iso.IsolationError(f"the configured benchmarks cannot be evaluated: {e}") from e
        bdir = store.dir("gates", lineage, gdir.name, "benchmarks")
        bstore = DigestedResults(bdir, bplan.digest, write=store.write_bytes)
        if bplan.with_base:
            passes = [passes[0] + [BASE_LABEL], *passes[1:]]

    async def bench_pass(group: list[str]) -> dict[str, list[ItemResult]]:
        solvers = {label: iso.RecordingSolver(client_factory(names[label]), budget) for label in group}

        def save(label: str, res: list[ItemResult]) -> None:
            store.write_bytes(bdir / f"attempts-{label}.jsonl",
                              "".join(json.dumps(a, sort_keys=True, ensure_ascii=False) + "\n"
                                      for a in solvers[label].drain()).encode())
            bstore.save(label, res)

        try:
            return await bench_gate_run(solvers, {x: ckpts[x] for x in group}, bplan, inference, load=bstore.load,
                                        save=save, concurrency=min(concurrency, 64))
        except BenchGateError as e:
            for s in solvers.values():
                s.raise_if_exceeded()
            raise iso.GateIncomplete(str(e)) from e
        finally:
            save_usage()
            for s in solvers.values():
                await s.aclose()

    results: dict[str, list[ItemResult]] = {}
    bench: dict[str, list[ItemResult]] = {}
    veto, public_note = None, None
    try:
        for group in passes:
            gate_group = [x for x in group if x != BASE_LABEL]
            # a finished pass needs no server
            if not iso.chunks_done(gdir, gate_group, len(tasks), CHUNK_TASKS) or (
                    bplan is not None and not all(bench_done(bplan, x, ckpts[x], bstore.load) for x in group)):
                serve(group)
            results |= asyncio.run(gate_pass(gate_group))
            if bplan is not None:
                bench |= asyncio.run(bench_pass(group))

        pv = cfg.eval.public_veto
        veto_names = bundled_veto_names(bench_names, pv.benchmarks)
        if pv.enabled and veto_names is not None and not veto_names:
            public_note = {"bound": None, "reason": "no bundled benchmark is left for the public veto: the configured "
                           "benchmarks are evaluated on their gate roles", "items": {}, "skipped": {}}
        elif pv.enabled:
            anc_label = "ancestor" if "ancestor" in ckpts else "parent"
            plan = public_veto.plan(broot, names=veto_names,
                                    seeds_per_item=pv.seeds_per_item, max_requests=pv.max_requests,
                                    sandbox_ok=sandbox_ok)
            pdir = store.dir("gates", lineage, gdir.name, "public")

            def load(label: str) -> list[ItemResult] | None:
                path = pdir / f"{label}.jsonl"
                return iso.load_results(path.read_bytes()) if path.is_file() else None

            async def veto_run():
                solvers = {"cand": iso.RecordingSolver(client_factory(names["cand"]), budget),
                           "ancestor": iso.RecordingSolver(client_factory(names[anc_label]), budget)}
                try:
                    return await public_veto.run(
                        solvers["cand"], solvers["ancestor"], plan, config=inference,
                        seeds=[derive_seed(gen, "EVAL", "public", i) for i in range(pv.seeds_per_item)],
                        cand_ckpt=ckpts["cand"], ancestor_ckpt=ckpts[anc_label], alpha=promo.alpha,
                        n_boot=promo.n_boot, boot_seed=promo.boot_seed, concurrency=min(concurrency, 64),
                        load=load,
                        save=lambda label, res: store.write_bytes(pdir / f"{label}.jsonl", iso.dump_results(res)))
                except public_veto.VetoIncomplete as e:
                    for s in solvers.values():
                        s.raise_if_exceeded()
                    raise iso.GateIncomplete(str(e)) from e
                finally:
                    for s in solvers.values():
                        await s.aclose()

            if plan.all_items and not all((pdir / f"{x}.jsonl").is_file() for x in ("cand", "ancestor")):
                serve(["cand", anc_label])
            veto = asyncio.run(veto_run())
    finally:
        save_usage()
        serving.release()
    for a in admitted.values():  # what was served is still what was checked
        verify(a.dir, a.sha256, spec, base_model)

    merged, bound, bench_report, tspec = results, None if veto is None else veto.bound, None, None
    if bplan is not None:
        base_ckpt = ckpts.get(BASE_LABEL) or next((ckpts[x] for x, e in entries if e["path"] is None), None)
        merged, bound, bench_report, tspec = bench_decision_inputs(results, bench, bplan, promo,
                                                                   main_by=cfg.benchmark_eval.gate.main_by,
                                                                   bundled_bound=bound, base_ckpt=base_ckpt)
    decision = decide(merged["cand"], merged["parent"], best_ancestor=merged.get("ancestor"),
                      public_bench=bound, config=promo, target=tspec)

    # Ability scale (PLAN L1 / L2a): difficulties are fitted once, on the base model's gate results.
    table_file = store.path("ability", lineage, "gate-difficulty.json")
    if not table_file.is_file() and "parent" not in admitted:
        store.write_json(table_file, ability.fit_difficulty(results["parent"]).to_json())
    scale = None
    if table_file.is_file():
        table = ability.DifficultyTable.from_json(json.loads(table_file.read_text()))
        try:
            per = {label: ability.estimate_ability(res, table, n_boot=500) for label, res in results.items()}
            gain = ability.ability_gain(results["cand"], results["parent"], table, n_boot=500)
            scale = {"origin": f"the base model ({table.base_ckpt}) on its gate", "scale": table.version,
                     "models": {label: {"theta": round(a.theta, 4), "lower": round(a.lower, 4),
                                        "upper": round(a.upper, 4), "n_unscaled": a.n_unscaled,
                                        "clamped": a.clamped} for label, a in per.items()},
                     "gain_over_parent": {"estimate": round(gain.estimate, 4), "lower": round(gain.lower, 4),
                                          "upper": round(gain.upper, 4), "conf": gain.conf}}
        except ValueError as e:  # e.g. no gate template overlaps the fitted cells
            scale = {"error": str(e)}

    def digest(label: str) -> str:  # of what the decision read
        return hashlib.sha256(iso.dump_results(merged[label])).hexdigest()

    report = {
        "v": 1, "kind": "gate", "lineage": lineage, "gen": gen, "split": SPLIT, "generator": GENERATOR_VERSION,
        "gate_commitment": gate.commitment, "items_per_domain": cfg.gate.items_per_domain, "n_tasks": len(tasks),
        "inference_seeds": seeds, "inference": inference.model_dump(mode="json"),
        "candidate_sha256": cand.sha256,
        "models": {label: {"ckpt": ckpts[label], "model": names[label],
                           "adapter_sha256": admitted[label].sha256 if label in admitted else None,
                           "results_sha256": digest(label), **iso.rates(results[label])} for label in labels},
        "public_bench": public_note if veto is None else veto.public(),
        "ability": scale,
        "promotion_config": pinned["promotion"]["config"],
        "decision": json.loads(json.dumps(dataclasses.asdict(decision))),
        "usage": budget.usage(),
        "pins": {"config": hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest(),
                 "evaluator_code": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()},
    }
    if bench_report is not None:  # aggregates only; per-item results stay in <gate>/benchmarks/
        report["benchmarks"] = bench_report
    if overlap.get("excluded"):
        report["gate_overlap"] = {k: overlap[k] for k in ("excluded", "replaced", "kept")}
    store.write_json(gdir / "record.json", {"report": report, "request": request})
    store.export(report_name(lineage, gen), report)
    return report


# ----------------------------------------------- dev side: stages from a report

def _pointer(report: dict, label: str) -> dict:
    """What a `*_results_ref` holds in isolated mode: where the results are and their digest, not the results."""
    m = report["models"][label]
    return {"sealed_in": "evalbox", "lineage": report["lineage"], "gen": report["gen"], "label": label,
            "ckpt": m["ckpt"], "n_results": m["n"], "results_sha256": m["results_sha256"],
            "gate_commitment": report["gate_commitment"]}


def _blob(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()


def load_report(rt: Runtime, gen: int) -> dict:
    """The box's report for generation `gen`, or `StageFailure` telling how to get one."""
    from rsi.eval import isolation as iso
    from rsi.orchestrator.state_machine import read_manifest

    home = iso.eval_home(rt.config.eval.isolation.home)
    m = read_manifest(rt.root, gen)
    if home is None or m is None:
        raise StageFailure("evaluation isolation is on but there is no eval home (eval.isolation.home / "
                           f"$RSI_EVAL_HOME); {BOX_HINT.format(gen=gen)}")
    lineage = lineage_id(rt.root)
    try:
        rep = iso.read_outbox(home, report_name(lineage, gen))
        if not isinstance(rep, dict) or (rep.get("v"), rep.get("kind"), rep.get("lineage"), rep.get("gen")) != (
                1, "gate", lineage, gen):
            raise ValueError("it is not the gate report of this generation")
        missing = {"models", "decision", "candidate_sha256", "items_per_domain", "inference_seeds", "inference",
                   "n_tasks", "usage", "gate_commitment", "promotion_config"} - set(rep)
        if missing or not {"cand", "parent"} <= set(rep["models"]):
            raise ValueError(f"it is incomplete ({sorted(missing) or 'models'})")
        return rep
    except FileNotFoundError:
        raise StageFailure(f"evaluation isolation is on and the eval box has not reported generation {gen}: "
                           f"{BOX_HINT.format(gen=gen)}. The gate is never drawn in this container.") from None
    except (iso.IsolationError, ValueError) as e:
        raise StageFailure(f"the eval box report of generation {gen} cannot be used: {e}") from e


class BoxEvaluate:
    """EVAL in isolated mode: checks that the box evaluated what the state machine asks for and
    returns references to the aggregate report and to commitment records."""

    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: EvalInput) -> EvalOutput:
        rt = self.rt
        rep = load_report(rt, ctx.gen)
        models = rep["models"]
        got = {"candidate": models["cand"]["ckpt"], "parent": models["parent"]["ckpt"],
               "best ancestor": models["ancestor"]["ckpt"] if "ancestor" in models else None,
               "served hash": rep["candidate_sha256"], "items per domain": rep["items_per_domain"],
               "inference seeds": list(rep["inference_seeds"]), "inference": rep["inference"]}
        want = {"candidate": inp.ckpt_id, "parent": inp.parent_ckpt, "best ancestor": inp.best_ancestor_ckpt,
                "served hash": inp.served_hash, "items per domain": inp.items_per_domain,
                "inference seeds": list(inp.inference_seeds), "inference": inp.inference.model_dump(mode="json")}
        diff = [f"{k}: box {got[k]!r}, state machine {want[k]!r}" for k in want if got[k] != want[k]]
        if diff:
            raise StageFailure("the eval box evaluated something else than this EVAL asks for ("
                               + "; ".join(diff) + "). If the configuration changed, the box keeps its pinned "
                               "copy until an operator accepts the new one (scripts/eval_isolation.sh).")
        # spent already, in the box: entered once per gate whatever the limits say, then refused if over
        usage = {"tokens": int(rep["usage"]["tokens"]), "gpu_s": float(rep["usage"]["gpu_s"])}
        if hasattr(ctx.budget, "settle"):
            ctx.budget.settle(f"evalbox:{rep['lineage']}:{rep['gen']}:{rep['gate_commitment']}", **usage)
        else:
            ctx.budget.charge(**usage)
        refs = {label: rt.put_blob(ctx, f"sealed-{label}.json", _blob(_pointer(rep, label))) for label in models}
        if "benchmarks" in rep:  # the veto the box's decision read: configured benchmarks and bundled, the stricter
            bound = rep["benchmarks"].get("public_bench")
        else:
            bound = (rep.get("public_bench") or {}).get("bound")
        return EvalOutput(
            report_ref=rt.put_blob(ctx, "report.json", _blob(rep)), cand_results_ref=refs["cand"],
            parent_results_ref=refs["parent"], ancestor_results_ref=refs.get("ancestor"),
            public_bench_ref=None if bound is None else rt.put_blob(ctx, "public_bench.json", _blob(bound)),
            n_items=int(rep["n_tasks"]))


class BoxPromoter:
    """PROMOTE in isolated mode: the decision was taken in the box by `rsi.eval.promote.decide`
    on the per-item results; this returns it. The report is the one EVAL imported (read back
    from the artifact store through EVAL's completion record), so PROMOTE cannot see another."""

    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: PromoteInput) -> PromoteOutput:
        from rsi.orchestrator.state_machine import read_envelope

        rt = self.rt
        rep = None
        for state, _, ref in rt.registry.done_states(ctx.gen):
            if state != State.EVAL.value:
                continue
            out = read_envelope(rt.artifacts, ref).get("output") or {}
            if out.get("cand_results_ref") == inp.cand_results_ref and out.get("parent_results_ref") == \
                    inp.parent_results_ref:
                rep = rt.get_json(out["report_ref"])
        if rep is None or rep.get("kind") != "gate" or "decision" not in rep:
            raise StageFailure("PROMOTE in isolated mode needs the report of an EVAL that came from the eval box; "
                               "none matches these result references")
        ok = (hashlib.sha256(_blob(_pointer(rep, "cand"))).hexdigest() == inp.cand_results_ref
              and rep["models"]["cand"]["ckpt"] == inp.ckpt_id and rep["models"]["parent"]["ckpt"] == inp.parent_ckpt
              and rep["promotion_config"] == inp.promotion_config)
        if not ok:
            raise StageFailure("the eval box report does not belong to this PROMOTE (checkpoints, result "
                               "commitment or promotion configuration differ)")
        d = rep["decision"]
        blob = json.dumps(d, sort_keys=True).encode()
        if ctx.replay:
            (ctx.work_dir / "decision.json").write_bytes(blob)
            ref = hashlib.sha256(blob).hexdigest()
        else:
            ref = rt.artifacts.put_bytes(blob)
        return PromoteOutput(promote=bool(d["promote"]), branch=str(d["branch"]), reasons=tuple(d["reasons"]),
                             decision_ref=ref)


def designates_target(rt: Runtime) -> bool:
    """Whether the run's promotion rests on a designated target: a `use: main` benchmark, a required
    suite, or a target domain (its evaluation package is the target, `rsi.domain.bench`)."""
    from rsi.eval.benchmarks import target

    if rt.config.domain is not None:
        return True
    if not rt.benchmark_names:
        return False
    return bool(target.names_for("main", list(rt.benchmark_names)) or target.configured_suites(rt.config))


def promoter_for(rt: Runtime):
    """The PROMOTE stage that fits the configuration: the box's decision when the evaluation is isolated,
    else `DecidePromoter` on the per-item results and, with a designated target, EVAL's plan of it."""
    from rsi.orchestrator.promoter import DecidePromoter

    if isolation_enabled(rt.config):
        return BoxPromoter(rt)
    return DecidePromoter(rt.artifacts, registry=rt.registry, require_target=designates_target(rt))


def box_stages(rt: Runtime):
    """A stage set that can do exactly two things: EVAL and PROMOTE from the eval box's report."""
    from rsi.orchestrator.stages import Stages

    def not_here(ctx: StageContext, inp):
        raise StageFailure(f"{ctx.state.value} is not done; applying the eval box's report only runs EVAL and "
                           "PROMOTE (run the earlier states with scripts/run_generation.sh first)")

    other = {f.name: not_here for f in dataclasses.fields(Stages) if f.name not in ("eval", "promote")}
    return Stages(eval=BoxEvaluate(rt), promote=BoxPromoter(rt), **other)


def apply(rt: Runtime, strategy: Any, gen: int, *, allow_drift: bool = False, version: str | None = None):
    """Run EVAL and PROMOTE of generation `gen` in the state machine from the box's report (dev side).

    Everything before EVAL must be done already; the state machine marks both stages done and
    applies the decision to the lineage, so a later `rsi run --gen N` continues with META.
    """
    from rsi.orchestrator.state_machine import GenerationRunner

    runner = GenerationRunner(config=rt.config, strategy=strategy, stages=box_stages(rt), registry=rt.registry,
                              artifacts=rt.artifacts, version=version)
    return runner.run(gen, until=State.PROMOTE, allow_drift=allow_drift)


# ------------------------------------------------------------------------ CLI

def _services(config: str, data_root: str | None):
    from rsi.orchestrator.config import StrategyStore, load_config
    from rsi.orchestrator.factories import Services
    from rsi.orchestrator.generation import Lineage
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry

    cfg, strategy = load_config(config, data_root)
    reg = Registry(cfg.root())
    return Services(cfg, reg, ArtifactStore(cfg.root()), StrategyStore(cfg.root()), Lineage(reg)), strategy


def _box_main(a) -> int:
    from rsi.eval import isolation as iso
    from rsi.eval.adapter_check import AdapterRejected
    from rsi.serve.client import Client

    request = json.loads(Path(a.request).read_text(encoding="utf-8"))
    env = os.environ
    urls = tuple(u.strip() for u in (env.get("RSI_EVAL_REPLICA_URLS") or "").split(",") if u.strip()) \
        or tuple(request["replica_urls"])
    conc = int(env.get("RSI_MAX_CONCURRENCY") or 256)
    old_umask = os.umask(0o077)
    try:
        store = iso.ProtectedStore.open(a.home)
        serve_dir = Path(env.get("RSI_EVAL_SERVE_DIR") or store.home / "serve")
        serving = iso.BoxServing(urls, serve_dir, (env.get("RSI_EVAL_SERVE_PREFIX") or str(serve_dir)).rstrip("/"),
                                 max_loras=int(env.get("RSI_MAX_LORAS") or 2))
        report = box_run(store, request, serving=serving,
                         client_factory=lambda model: Client(list(urls), max_concurrency=conc, model=model),
                         allow_new_candidate=a.allow_new_candidate, accept_config=a.accept_config,
                         accept_code=a.accept_code, concurrency=conc)
    except (iso.IsolationError, AdapterRejected) as e:
        print(f"eval box: {e}", file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)
    d = report["decision"]
    print(f"eval box: generation {report['gen']} of {report['lineage']}: "
          f"{'PROMOTE' if d['promote'] else 'REJECT'} (branch {d['branch']}); "
          f"report {store.outbox / report_name(report['lineage'], report['gen'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.pipeline.evaluate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    ap.add_argument("--data-root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("enabled", help="exit 0 iff eval.isolation.enabled is set in the configuration")
    sp = sub.add_parser("request", help="dev side: write the box request of a generation and print its path")
    sp.add_argument("--gen", type=int, required=True)
    sp = sub.add_parser("box", help="eval side: evaluate a request and export the aggregate report")
    sp.add_argument("--request", required=True)
    sp.add_argument("--home", default=None)
    sp.add_argument("--allow-new-candidate", action="store_true",
                    help="operator override: draw a second gate for a generation that already drew one")
    sp.add_argument("--accept-config", action="store_true", help="replace the evaluator's pinned configuration")
    sp.add_argument("--accept-code", action="store_true", help="replace the pinned evaluator code hashes")
    sp = sub.add_parser("apply", help="dev side: EVAL and PROMOTE of the state machine from the box's report")
    sp.add_argument("--gen", type=int, required=True)
    sp.add_argument("--allow-drift", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "box":
        return _box_main(a)
    from rsi.orchestrator.config import ConfigError, load_config

    try:
        if a.cmd == "enabled":
            return 0 if isolation_enabled(load_config(a.config, a.data_root)[0]) else 1
        sv, strategy = _services(a.config, a.data_root)
    except ConfigError as e:
        print(f"evaluate: {e}", file=sys.stderr)
        return 1
    try:
        if not isolation_enabled(sv.config):
            print("evaluate: eval.isolation.enabled is off in this configuration", file=sys.stderr)
            return 1
        rt = Runtime.from_services(sv)
        if a.cmd == "request":
            print(write_request(rt, a.gen))
            return 0
        from rsi.orchestrator.state_machine import OK_STATUSES

        res = apply(rt, strategy, a.gen, allow_drift=a.allow_drift)
        print(f"generation {res.gen}: {res.status.value}\n  {res.detail}")
        return 0 if res.status in OK_STATUSES else 2
    except StageFailure as e:
        print(f"evaluate: {e}", file=sys.stderr)
        return 2
    finally:
        sv.registry.close()


if __name__ == "__main__":
    sys.exit(main())
