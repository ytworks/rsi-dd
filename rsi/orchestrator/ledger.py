"""The GPU ledger of an experiment, and roll-ups of GPU time (review 4810811490; instruction 2/2 item 1).

What is minimised is the total GPU time to one model that meets the quality targets - generation,
verification, selection, training, rejected candidates, META, the final evaluation, retries. An
experiment file states that total as `budget_gpu_hours`; this module makes it a limit over all of
the experiment's commands (every arm and seed, controls, Level-2 runs, the common evaluation).

ENTRIES. `plan_entries` lists what an experiment runs, one entry per command of `rsi experiment`:
`<arm>/s<seed>` for a generation, host or dev arm and seed, `<arm>` for a lineage arm,
`common_eval` for the common evaluation. Each entry has a RESERVATION, fixed when the experiment is
opened and before anything starts: the common evaluation's is `common_eval.reserve_gpu_hours`, or an
estimate (every model x the suites' requests x `EST_OUTPUT_TOKENS` / `EST_TOK_PER_S`); an arm's is its
`reserve_gpu_hours` per seed, or an equal share of what is left of the budget (a lineage arm weighs as
many shares as it runs generations). So no arm can use what is set aside for a control arm, a
Level-2 run or the final evaluation; a plan whose fixed reservations exceed the budget is refused.

SPENDING of an entry, read from where the work recorded it whenever the ledger is asked (so a crash
of the driver loses nothing and a rerun sees what earlier runs used):
* generation / lineage arms: the budget ledgers of the arm's run (`<data root>/pipeline/<run>`,
  every generation: failed and rejected ones, META included) and of its META trial sub-runs
  (`<run>.meta-g*`), less the part of the trials META charged to the generation (`charged.json`) -
  the trials' own ledgers hold what they really used, also past their cap and when META never decided;
* the common evaluation: its spend log (`rsi.eval.compare`: every chunk's requests, kept or not;
  in the eval box the exported report carries it);
* host and dev arms (E0, E10, the Level-2 scripts): the time windows of their commands - every request
  logged on the replicas' meters (`rsi.serve.meter`) in the windows, plus the training-GPU jobs
  (`d.kind` train / select / loopcd) that any run's ledger settled in them. The driver runs one command
  at a time; traffic of other users of the same replicas in a window is counted too (an upper bound).

BEFORE EACH COMMAND (`ExperimentLedger.begin`): free = limit - spent by all entries - what the other
unfinished entries still have reserved; the entry may use min(its reservation - its spending, free).
Nothing left: the command is refused (exit 4: an error, the experiment stops unless --keep-going), or,
for an entry that has run to its end before, skipped (exit 5). A generation arm then runs with its
generation budget capped at what it may use (`--set budgets.generation.gpu_s=...`), a lineage arm with
that spread over the generations it has left, so a run cannot cross the experiment's limit by more than
the requests in flight at its stop. The command's end and status are recorded (`end`).

ROLL-UPS. `collect_lines` reads every ledger line of the runs under a data root with its run,
generation, experiment and UTC day; `rollup` sums them by day, experiment, run, generation and stage,
and `check_rollup` checks that each of those sums equals the total. `efficiency` gives the improvement
in percentage points per GPU-hour, the GPU-hours until a quality target was reached, and the verified
training tokens per GPU-hour.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import shlex
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rsi.orchestrator.budget import BudgetLedger

LEDGER_FILE = "ledger.jsonl"
# Measured values (docs/OPERATIONS.md §10.2, compat.md "ベースライン", "4枚の実測"): the mean output of the
# E0 baseline, and one replica's throughput on long outputs as the pipeline runs them - a served adapter,
# 64 requests per replica (256 in flight over 4), 8,192-token outputs: 1,424-1,620 tok/s (2026-12-06; the
# base model at ~200 concurrent with natural lengths gave 1,900 in E0). Used only where an experiment
# file gives no reservation.
EST_OUTPUT_TOKENS = 6554
EST_TOK_PER_S = 1500.0
TRAIN_KINDS = ("train", "select", "loopcd")  # ledger lines of jobs on the training GPU
EXIT_REFUSED, EXIT_SKIP = 4, 5
_EPS = 1e-6
_NO_CANDIDATE = ("insufficient_experiences", "train_diverged", "stopped")


class LedgerError(RuntimeError):
    pass


# ================================================================ plan

@dataclass
class PlanEntry:
    name: str
    kind: str  # generation | lineage | host | dev | common_eval
    arm: str | None = None
    seed: int | None = None
    run: str | None = None  # generation / lineage: the run whose ledgers hold the spending
    control: bool = False
    gens: int = 1
    reserve_gpu_s: float = 0.0
    explicit: bool = False  # the reservation is the experiment file's


def _gens(args: Sequence[str]) -> int:
    args = list(args)
    if "--gens" in args:
        with contextlib.suppress(IndexError, ValueError):
            return max(1, int(str(args[args.index("--gens") + 1]).split()[0]))
    return 1


EST_TOOL_CALLS = 6  # tool calls of a tool-use episode (the family's reference programs need 2-5)


def common_eval_estimate(spec: Any, n_models: int, seeds: int | None = None) -> float:
    """GPU seconds of the common evaluation of `n_models` models: every suite's requests (standard items x
    inference seeds, sized by `common_eval.power` when given; self-revision episodes x their later turns -
    the first turn is the standard request, answered once (`rsi.eval.compare.SharedResponses`); tool
    episodes x (min(tool calls, EST_TOOL_CALLS) + 1)) x min(standard max_tokens, EST_OUTPUT_TOKENS) /
    EST_TOK_PER_S."""
    from rsi.eval import compare
    from rsi.eval.holdout_gen import DOMAINS
    from rsi.eval.multiturn import TOOL_TEMPLATES
    from rsi.orchestrator.config import load_config
    from rsi.pipeline.runconfig import derive

    import tempfile

    ce = compare._common_eval_settings(spec)
    with tempfile.TemporaryDirectory() as tmp:
        cfg, _ = load_config(derive(compare._experiment_base_config(spec), Path(tmp), list(spec.overrides)))
    sizes = compare._sizes(ce, cfg, {})
    n_seeds = sizes.inference_seeds
    req = 0
    if "standard" in sizes.suites:
        req += len(DOMAINS) * sizes.items_per_domain * n_seeds
    if "revision" in sizes.suites:
        first = 0 if "standard" in sizes.suites else 1  # with the standard suite the first turn is reused
        req += (len(DOMAINS) * min(sizes.revision_items_per_domain, sizes.items_per_domain) * n_seeds
                * (sizes.revision_turns - 1 + first))
    if "tool_use" in sizes.suites:
        req += len(TOOL_TEMPLATES) * sizes.tool_per_template * n_seeds * (min(sizes.max_tool_calls, EST_TOOL_CALLS) + 1)
    if getattr(sizes, "retention", False):
        req += int(getattr(sizes, "retention_max_requests", 0))
    tokens = min(cfg.inference.standard.to_inference_config().max_tokens, EST_OUTPUT_TOKENS)
    return n_models * req * tokens / EST_TOK_PER_S


EST_TASKS_PER_CALL = 1.0  # tasks one proposal call leaves (accepted proposals of every family, measured ~0.6-1.5)
EST_TEACH_SHARE = 0.5  # of the tasks the student does not solve every time
EST_SELECTED_SHARE = 0.4  # of the tasks that become training examples


def generation_estimate(cfg: Any, strategy: Any, *, n_models_eval: int = 3) -> dict[str, float]:
    """GPU seconds of one generation of a run with configuration `cfg` and strategy `strategy`, per stage,
    before anything runs: proposal calls, student samples (every sample at the output cap's mean, the
    schedule's largest size), the teacher's budget on the share it is given, training (the trainers' cost
    model, `rsi.pipeline.train.estimate_train_gpu_s`), the gate (domains x items x seeds x candidate, parent
    and ancestor; with a target domain its items too) and META's share. Upper-end planning figures; the
    measured throughput (`EST_TOK_PER_S`) is that of long outputs."""
    from rsi.eval.holdout_gen import DOMAINS
    from rsi.pipeline.train import TrainSettings, estimate_train_gpu_s

    out_tok = min(cfg.inference.standard.max_tokens, EST_OUTPUT_TOKENS)
    p = strategy.curriculum.params
    calls = int(p.get("n_proposals", strategy.curriculum.n_tasks))
    tasks = calls * EST_TASKS_PER_CALL
    samples = max(strategy.student.params.get("schedule") or [strategy.student.n_attempts])
    samples = min(int(samples), strategy.student.n_attempts)
    est: dict[str, float] = {}
    est["PROPOSE"] = calls * min(int(p.get("max_tokens", cfg.inference.standard.max_tokens)), EST_OUTPUT_TOKENS) \
        / EST_TOK_PER_S
    est["STUDENT"] = tasks * samples * out_tok / EST_TOK_PER_S
    est["TEACH"] = tasks * EST_TEACH_SHARE * strategy.teacher.b_max_tokens / EST_TOK_PER_S
    n_examples = int(tasks * EST_SELECTED_SHARE)
    if "max_examples" in strategy.select.params:
        n_examples = min(n_examples, int(strategy.select.params["max_examples"]))
    try:
        est["TRAIN"] = estimate_train_gpu_s(TrainSettings.from_spec(strategy), dict(strategy.train.params),
                                            [float(out_tok)] * max(1, n_examples))
    except Exception:  # noqa: BLE001 - a strategy the trainers would refuse: no estimate
        est["TRAIN"] = 0.0
    gate_req = len(DOMAINS) * cfg.gate.items_per_domain * cfg.gate.seeds_per_item * n_models_eval
    est["EVAL"] = gate_req * out_tok / EST_TOK_PER_S
    if strategy.meta.enabled and cfg.budgets.generation.gpu_s is not None:
        est["META"] = strategy.meta.budget_fraction * cfg.budgets.generation.gpu_s
    est["total"] = sum(est.values())
    return {k: round(v, 1) for k, v in est.items()}


def experiment_estimate(spec: Any, seeds: int | None = None) -> dict[str, Any]:
    """The whole experiment before it runs: per generation arm and seed the estimate of `generation_estimate`
    under the arm's derived configuration (a fork of an earlier arm's identical pre-training stages counts
    only TRAIN onwards), the common evaluation with its sizing design, and the total against the budget."""
    import tempfile

    from rsi.cli import experiment_commands
    from rsi.orchestrator.config import load_config
    from rsi.pipeline.runconfig import derive

    repo = Path(__file__).resolve().parents[2]
    cmds = experiment_commands(spec, None, seeds) if not spec.formal else _formal_free_commands(spec, seeds)
    rows: list[dict[str, Any]] = []
    for cmd in cmds:
        if cmd[:2] != ["host", "scripts/run_generation.sh"]:
            continue
        sets = [cmd[i + 1] for i, w in enumerate(cmd) if w == "--set"]
        run = cmd[cmd.index("--run") + 1]
        with tempfile.TemporaryDirectory() as tmp:
            cfg, strategy = load_config(derive(repo / "configs" / "base.yaml", Path(tmp), sets))
        est = generation_estimate(cfg, strategy)
        forked = "--fork-from" in cmd
        if forked:
            est = {**est, **{k: 0.0 for k in ("PROPOSE", "STUDENT", "TEACH")}}
            est["total"] = round(sum(v for k, v in est.items() if k != "total"), 1)
        rows.append({"run": run, "forked_from": cmd[cmd.index("--fork-from") + 1] if forked else None, **est})
    out: dict[str, Any] = {"experiment": spec.id, "budget_gpu_h": spec.budget_gpu_hours, "runs": rows}
    total = sum(r["total"] for r in rows)
    if getattr(spec, "common_eval", None) is not None:
        from rsi.eval import compare

        ce = spec.common_eval
        n_models = len(rows) + 1
        gpu = (ce.reserve_gpu_hours * 3600.0) if ce.reserve_gpu_hours is not None else common_eval_estimate(spec, n_models,
                                                                                                         seeds)
        info: dict[str, Any] = {"models": n_models, "gpu_s": round(gpu, 1)}
        if ce.power is not None:
            from rsi.eval import sizing
            from rsi.eval.holdout_gen import DOMAINS

            with tempfile.TemporaryDirectory() as tmp:
                cfg, _ = load_config(derive(compare._experiment_base_config(spec), Path(tmp), list(spec.overrides)))
            info["design"] = sizing.plan(ce.power, groups=list(DOMAINS),
                                         seeds=ce.inference_seeds or cfg.gate.seeds_per_item)
        out["common_eval"] = info
        total += gpu
    out["total_gpu_h"] = round(total / 3600.0, 1)
    out["fits"] = total <= spec.budget_gpu_hours * 3600.0
    return out


def _formal_free_commands(spec: Any, seeds: int | None) -> list[list[str]]:
    """The generation commands of a formal experiment without its preflight checks (they need the eval box)."""
    from rsi.cli import experiment_commands

    plain = spec.model_copy(update={"formal": False})
    return [c for c in experiment_commands(plain, None, seeds)]


def plan_entries(spec: Any, *, seeds: int | None = None, arm: str | None = None,
                 limit_gpu_s: float | None = None, estimate: Any = common_eval_estimate) -> list[PlanEntry]:
    """The entries of the experiment as `rsi experiment` runs it, with their reservations (module docstring).
    Raises LedgerError when the fixed reservations exceed the budget."""
    limit = spec.budget_gpu_hours * 3600.0 if limit_gpu_s is None else limit_gpu_s
    arms = spec.all_arms()
    chosen = [arm] if arm is not None else [n for n, a in arms.items() if not a.needs]
    out: list[PlanEntry] = []
    for name in chosen:
        a = arms[name]
        driver = a.driver or spec.driver
        explicit = getattr(a, "reserve_gpu_hours", None)
        if driver == "lineage":
            out.append(PlanEntry(name, "lineage", name, None, f"{spec.id}-{name}", a.control,
                                 _gens([*spec.args, *a.args]),
                                 explicit * 3600.0 if explicit is not None else 0.0, explicit is not None))
            continue
        for s in range(seeds or a.seeds or spec.seeds):
            out.append(PlanEntry(f"{name}/s{s}", driver, name, s,
                                 f"{spec.id}-{name}-s{s}" if driver == "generation" else None, a.control, 1,
                                 explicit * 3600.0 if explicit is not None else 0.0, explicit is not None))
    if arm is None and getattr(spec, "common_eval", None) is not None:
        ce = spec.common_eval
        explicit = getattr(ce, "reserve_gpu_hours", None)
        if explicit is not None:
            r = explicit * 3600.0
        else:
            from rsi.eval import compare

            arms_in = set(compare.experiment_arms(spec, ce.arms))
            n = sum(1 for e in out if e.kind in ("generation", "lineage") and e.arm in arms_in) + 1  # + base model
            r = estimate(spec, n, seeds)
        out.append(PlanEntry("common_eval", "common_eval", reserve_gpu_s=r, explicit=True))
    fixed = sum(e.reserve_gpu_s for e in out if e.explicit)
    if fixed > limit + _EPS:
        raise LedgerError(
            f"experiment {spec.id}: the fixed reservations ({_h(fixed)} GPU-h: "
            + ", ".join(f"{e.name} {_h(e.reserve_gpu_s)}" for e in out if e.explicit and e.reserve_gpu_s)
            + f") exceed its budget of {_h(limit)} GPU-h; raise budget_gpu_hours, make the common evaluation "
            "smaller (common_eval.items_per_domain / suites) or state common_eval.reserve_gpu_hours")
    shares = [e for e in out if not e.explicit]
    weight = sum(e.gens for e in shares)
    for e in shares:
        e.reserve_gpu_s = (limit - fixed) * e.gens / weight
    return out


def _h(gpu_s: float) -> str:
    return f"{gpu_s / 3600:.1f}"


# ================================================================ spending

def _ledger_files(root: Path) -> list[Path]:
    return sorted((root / "orchestrator").glob("gen_*/budget.jsonl")) if (root / "orchestrator").is_dir() else []


def _meta_charged(root: Path) -> float:
    total = 0.0
    for p in sorted((root / "meta").glob("gen_*/charged.json")) if (root / "meta").is_dir() else ():
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            total += float(json.loads(p.read_text(encoding="utf-8"))["charged"]["gpu_s"])
    return total


@dataclass
class Spent:
    gpu_s: float = 0.0
    tokens: int = 0
    by_kind: dict[str, float] = field(default_factory=dict)
    source: str = ""
    # computed once in another run and taken over by `rsi fork` (rsi/orchestrator/fork.py): part of this run's
    # logical cost, not of the GPU time it used (`gpu_s` counts physical time once, in the run that computed it)
    shared_gpu_s: float = 0.0

    def add(self, gpu_s: float, tokens: int = 0, kind: str = "other") -> None:
        self.gpu_s += gpu_s
        self.tokens += tokens
        self.by_kind[kind] = self.by_kind.get(kind, 0.0) + gpu_s

    @property
    def logical_gpu_s(self) -> float:
        return self.gpu_s + self.shared_gpu_s


def _line_kind(line: Mapping[str, Any]) -> str:
    d = line.get("d") or {}
    if d.get("outcome") in ("failed", "interrupted", "error", "overrun"):
        return f"{d.get('kind') or 'request'}:{d['outcome']}"
    if d.get("kind"):
        return str(d["kind"])
    return "request" if line.get("key") else "other"


def run_spent(data_root: Path, run: str) -> Spent:
    """What a generation or lineage run used, its META trials' sub-runs included (module docstring)."""
    base = Path(data_root) / "pipeline"
    roots = [base / run, *sorted(base.glob(f"{run}.meta-g*"))]
    out = Spent(source="run ledgers")
    for root in roots:
        for f in _ledger_files(root):
            for line in BudgetLedger(f).entries():
                if line.get("shared_from"):  # computed (and counted) in the run it was forked from
                    out.shared_gpu_s += float(line["gpu_s"])
                    continue
                out.add(float(line["gpu_s"]), int(line["tokens"]), _line_kind(line))
        charged = _meta_charged(root)
        if charged:
            out.add(-charged, 0, "meta-charge (counted in the trials' ledgers)")
    return out


def _all_run_ledgers(data_root: Path) -> list[Path]:
    base = Path(data_root) / "pipeline"
    return [f for root in sorted(base.iterdir()) if root.is_dir() for f in _ledger_files(root)] \
        if base.is_dir() else []


def window_spent(data_root: Path, windows: Sequence[tuple[float, float]], meter_dir: Path | None = None) -> Spent:
    """Requests logged on the replicas' meters and training-GPU jobs settled in any run's ledger, in the
    given time windows (host and dev arms; module docstring)."""
    from rsi.serve.meter import read_intervals

    out = Spent(source="time windows: replica meters + training-GPU jobs")

    def inside(t: float) -> bool:
        return any(a <= t <= b for a, b in windows)

    mdir = Path(meter_dir) if meter_dir is not None else Path(data_root) / "meter" / "replicas"
    if mdir.is_dir():
        for x in read_intervals(mdir):
            if inside(float(x["t1"])):
                out.add(float(x["gpu_s"]), 0, "request" if x.get("status") == "ok" else f"request:{x.get('status')}")
    for f in _all_run_ledgers(data_root):
        for line in BudgetLedger(f).entries():
            if (line.get("d") or {}).get("kind") in TRAIN_KINDS and inside(float(line["ts"])):
                out.add(float(line["gpu_s"]), int(line["tokens"]), _line_kind(line))
    return out


SPEND_LOG = "spend.jsonl"  # rsi.eval.compare: one line per evaluated chunk (dev side)
BOX_SPEND = "spend_box.json"  # the eval box's total per result directory, from its report (`fetch`)


def common_eval_spent(data_root: Path, experiment: str) -> Spent:
    top = Path(data_root) / "experiments" / experiment / "common_eval"
    out = Spent(source="common evaluation spend logs")
    for p in sorted(top.rglob(SPEND_LOG)) if top.is_dir() else ():
        for line in p.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError, KeyError):
                x = json.loads(line)
                out.add(float(x["gpu_s"]), int(x.get("tokens") or 0), "kept" if x.get("kept", True) else "discarded")
    for box in sorted(top.rglob(BOX_SPEND)) if top.is_dir() else ():
        with contextlib.suppress(ValueError, KeyError):
            x = json.loads(box.read_text(encoding="utf-8"))
            out.add(float(x["gpu_s"]), int(x.get("tokens") or 0), "eval box")
    return out


# ================================================================ the ledger

class ExperimentLedger:
    """<data root>/experiments/<ID>/ledger.jsonl: open, begin and end records of the experiment's
    entries (append-only, under a lock). The spending itself is read from its sources (module docstring)."""

    def __init__(self, data_root: Path, experiment: str, *, meter_dir: Path | None = None):
        self.root, self.experiment = Path(data_root), experiment
        self.dir = self.root / "experiments" / experiment
        self.path = self.dir / LEDGER_FILE
        self.meter_dir = meter_dir

    @contextlib.contextmanager
    def _lock(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.dir / ".ledger.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def records(self) -> list[dict]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError):
                out.append(json.loads(line))
        return out

    def _append(self, rec: dict) -> dict:
        rec = {"ts": time.time(), **rec}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return rec

    def windows(self, entry: str, recs: Sequence[dict] | None = None, now: float | None = None) -> list[tuple[float, float]]:
        """The time windows of the entry's commands: begin to end (or to now while one has not ended)."""
        out, start = [], None
        for r in recs if recs is not None else self.records():
            if r.get("entry") != entry:
                continue
            if r["kind"] == "begin":
                if start is not None:  # the driver stopped without an end: the window lasted until this begin
                    out.append((start, r["ts"]))
                start = r["ts"]
            elif r["kind"] == "end" and start is not None:
                out.append((start, r["ts"]))
                start = None
        if start is not None:
            out.append((start, time.time() if now is None else now))
        return out

    def spent(self, e: PlanEntry, recs: Sequence[dict] | None = None) -> Spent:
        if e.kind in ("generation", "lineage"):
            return run_spent(self.root, e.run)
        if e.kind == "common_eval":
            return common_eval_spent(self.root, self.experiment)
        return window_spent(self.root, self.windows(e.name, recs), self.meter_dir)

    @staticmethod
    def ended(entry: str, recs: Sequence[dict]) -> bool:
        last = [r for r in recs if r.get("entry") == entry and r["kind"] in ("begin", "end")]
        return bool(last) and last[-1]["kind"] == "end"

    @staticmethod
    def ever_ended(entry: str, recs: Sequence[dict]) -> bool:
        return any(r.get("entry") == entry and r["kind"] == "end" for r in recs)

    def state(self, plan: Sequence[PlanEntry], limit_gpu_s: float, recs: Sequence[dict] | None = None) -> dict:
        recs = self.records() if recs is None else recs
        rows = {}
        for e in plan:
            s = self.spent(e, recs)
            rows[e.name] = {"entry": asdict(e), "spent_gpu_s": s.gpu_s, "tokens": s.tokens, "by_kind": s.by_kind,
                            "source": s.source, "ended": self.ended(e.name, recs),
                            "outstanding_gpu_s": 0.0 if self.ended(e.name, recs) else max(e.reserve_gpu_s - s.gpu_s, 0.0)}
        spent = math.fsum(r["spent_gpu_s"] for r in rows.values())
        reserved = math.fsum(r["outstanding_gpu_s"] for r in rows.values())
        return {"experiment": self.experiment, "limit_gpu_s": limit_gpu_s, "spent_gpu_s": spent,
                "outstanding_gpu_s": reserved, "free_gpu_s": limit_gpu_s - spent - reserved, "entries": rows}

    def open(self, plan: Sequence[PlanEntry], limit_gpu_s: float) -> dict:
        with self._lock():
            st = self.state(plan, limit_gpu_s)
            self._append({"kind": "open", "limit_gpu_s": limit_gpu_s,
                          "plan": [{"name": e.name, "reserve_gpu_s": e.reserve_gpu_s} for e in plan],
                          "spent_gpu_s": st["spent_gpu_s"]})
        return st

    def begin(self, plan: Sequence[PlanEntry], limit_gpu_s: float, entry: str) -> dict:
        """Whether `entry` may start, and how much it may use (module docstring). Returns
        {"allowed_gpu_s", "status": "ok" | "refused" | "skip", "reason", ...}; records a begin when ok."""
        by_name = {e.name: e for e in plan}
        if entry not in by_name:
            raise LedgerError(f"experiment {self.experiment} has no entry {entry!r}; entries: {', '.join(by_name)}")
        e = by_name[entry]
        with self._lock():
            recs = self.records()
            st = self.state(plan, limit_gpu_s, recs)
            mine = st["entries"][entry]
            others = math.fsum(r["outstanding_gpu_s"] for n, r in st["entries"].items() if n != entry)
            free = limit_gpu_s - st["spent_gpu_s"] - others
            own = e.reserve_gpu_s - mine["spent_gpu_s"]
            allowed = min(own, free)
            out = {"entry": entry, "reserve_gpu_s": e.reserve_gpu_s, "spent_gpu_s": mine["spent_gpu_s"],
                   "free_gpu_s": free, "allowed_gpu_s": max(allowed, 0.0), "limit_gpu_s": limit_gpu_s,
                   "total_spent_gpu_s": st["spent_gpu_s"]}
            if allowed <= _EPS:
                why = (f"its reservation of {_h(e.reserve_gpu_s)} GPU-h is used ({_h(mine['spent_gpu_s'])} spent)"
                       if own <= _EPS else
                       f"the experiment has {_h(max(free, 0))} GPU-h free of {_h(limit_gpu_s)} "
                       f"({_h(st['spent_gpu_s'])} spent, {_h(others)} reserved for the other entries)")
                status = "skip" if own <= _EPS and self.ever_ended(entry, recs) else "refused"
                self._append({"kind": "refused", "entry": entry, "status": status, "reason": why, **out})
                return {**out, "status": status, "reason": why}
            self._append({"kind": "begin", "entry": entry, **out})
            return {**out, "status": "ok", "reason": ""}

    def end(self, entry: str, status: int, plan: Sequence[PlanEntry] | None = None) -> dict:
        with self._lock():
            rec: dict[str, Any] = {"kind": "end", "entry": entry, "status": status}
            if plan is not None and entry in {e.name for e in plan}:
                e = next(x for x in plan if x.name == entry)
                s = self.spent(e, [*self.records(), {"kind": "end", "entry": entry, "ts": time.time()}])
                rec |= {"spent_gpu_s": s.gpu_s, "by_kind": s.by_kind}
            return self._append(rec)


# ================================================================ caps for the commands

def _run_root(data_root: Path, run: str) -> Path:
    return Path(data_root) / "pipeline" / run


def _gen_spent(root: Path, gen: int) -> float:
    f = root / "orchestrator" / f"gen_{gen:04d}" / "budget.jsonl"
    return BudgetLedger(f).total().gpu_s if f.is_file() else 0.0


def _finished(root: Path, gen: int) -> bool:
    p = root / "orchestrator" / f"gen_{gen:04d}" / "run_log.jsonl"
    if not p.is_file():
        return False
    last_end = None
    for line in p.read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(ValueError):
            r = json.loads(line)
            if r.get("event") in ("done", "skip") and r.get("state") == "META":
                return True
            if r.get("event") == "generation_end":
                last_end = r.get("status")
    return last_end in _NO_CANDIDATE


def _config_generation_limit(spec: Any, arm: str) -> float | None:
    """budgets.generation.gpu_s of the configuration the arm runs with (None: unlimited)."""
    import tempfile

    from rsi.orchestrator.config import load_config
    from rsi.pipeline.runconfig import derive

    repo = Path(__file__).resolve().parents[2]
    args = [*spec.args, *spec.all_arms()[arm].args]
    base = repo / args[args.index("--config") + 1] if "--config" in args else repo / "configs" / "base.yaml"
    with tempfile.TemporaryDirectory() as tmp:
        cfg, _ = load_config(derive(base, Path(tmp), list(spec.arm_overrides(arm))))
    return cfg.budgets.generation.gpu_s


def cap_overrides(spec: Any, data_root: Path, e: PlanEntry, allowed_gpu_s: float,
                  config_limit: float | None = None) -> list[str]:
    """`--set` words that keep a generation or lineage arm within what it may use (module docstring)."""
    if e.kind not in ("generation", "lineage"):
        return []
    root = _run_root(data_root, e.run)
    if e.kind == "generation":
        cap = _gen_spent(root, e.seed) + allowed_gpu_s
    else:
        started = sorted(int(p.name[4:]) for p in (root / "orchestrator").glob("gen_[0-9]*")) \
            if (root / "orchestrator").is_dir() else []
        finished = [g for g in started if _finished(root, g)]
        partial = [g for g in started if g not in finished]
        left = max(1, e.gens - len(finished))
        cap = (allowed_gpu_s + sum(_gen_spent(root, g) for g in partial)) / left
    if config_limit is not None:
        cap = min(cap, config_limit)
    return ["--set", f"budgets.generation.gpu_s={cap:.3f}"]


# ================================================================ roll-ups

def collect_lines(data_root: Path, runs: Iterable[str] | None = None, *, include_shared: bool = False) -> list[dict]:
    """Every budget-ledger line of the runs under <data root>/pipeline (all, or `runs` and their
    sub-runs), with `run`, `gen`, `experiment` (the run name up to its first '-') and `day` (UTC).
    Lines a run took over from another by `rsi fork` (`shared_from`) are left out unless `include_shared`:
    the GPU time they record was used once, in the run that computed it."""
    base = Path(data_root) / "pipeline"
    if not base.is_dir():
        return []
    wanted = None if runs is None else list(runs)
    out = []
    for root in sorted(p for p in base.iterdir() if p.is_dir()):
        if wanted is not None and not any(root.name == r or root.name.startswith(r + ".") for r in wanted):
            continue
        for f in _ledger_files(root):
            gen = int(f.parent.name[4:])
            for line in BudgetLedger(f).entries():
                if line.get("shared_from") and not include_shared:
                    continue
                out.append({**line, "run": root.name, "gen": gen, "experiment": root.name.split("-", 1)[0],
                            "day": datetime.fromtimestamp(float(line["ts"]), tz=timezone.utc).strftime("%Y-%m-%d")})
    return out


ROLLUP_KEYS = {"day": ("day",), "experiment": ("experiment",), "run": ("run",), "generation": ("run", "gen"),
               "stage": ("state",)}


def rollup(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """GPU seconds and tokens by day, experiment, run, generation (run, gen) and stage, and the total."""
    out: dict[str, Any] = {"total": {"gpu_s": math.fsum(float(x["gpu_s"]) for x in lines),
                                     "tokens": sum(int(x["tokens"]) for x in lines), "lines": len(lines)}}
    for dim, keys in ROLLUP_KEYS.items():
        acc: dict[str, list[float]] = {}
        tok: dict[str, int] = {}
        for x in lines:
            k = "/".join(str(x[key]) for key in keys)
            acc.setdefault(k, []).append(float(x["gpu_s"]))
            tok[k] = tok.get(k, 0) + int(x["tokens"])
        out[dim] = {k: {"gpu_s": math.fsum(v), "tokens": tok[k]} for k, v in sorted(acc.items())}
    return out


def check_rollup(r: Mapping[str, Any], rel: float = 1e-9) -> list[str]:
    """Where a dimension's sums do not add up to the total ([] when every one does)."""
    total = r["total"]
    bad = []
    for dim in ROLLUP_KEYS:
        g = math.fsum(v["gpu_s"] for v in r[dim].values())
        t = sum(v["tokens"] for v in r[dim].values())
        if not math.isclose(g, total["gpu_s"], rel_tol=rel, abs_tol=1e-6) or t != total["tokens"]:
            bad.append(f"{dim}: {g} GPU-s / {t} tokens, total {total['gpu_s']} / {total['tokens']}")
    return bad


def replica_rollup(meter_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Per replica and UTC day (of the request's end): the GPU seconds of the requests its meter logged
    (`rsi.serve.meter`), the part of failed or cancelled tries, the part of requests of dead processes
    (`orphan`), and the number of tries."""
    from rsi.serve.meter import read_intervals

    out: dict[str, dict[str, dict[str, float]]] = {}
    for x in read_intervals(Path(meter_dir)) if Path(meter_dir).is_dir() else []:
        day = datetime.fromtimestamp(float(x["t1"]), tz=timezone.utc).strftime("%Y-%m-%d")
        r = out.setdefault(x["replica"], {}).setdefault(day, {"gpu_s": 0.0, "failed_gpu_s": 0.0, "orphan_s": 0.0,
                                                              "n_tries": 0})
        g = float(x["gpu_s"])
        r["gpu_s"] += g
        r["n_tries"] += 1
        if x.get("status") == "orphan":
            r["orphan_s"] += g
        elif x.get("status") != "ok":
            r["failed_gpu_s"] += g
    return out


def efficiency(*, gpu_s: float, gain_pp: float | None = None, verified_tokens: float | None = None,
               curve: Sequence[tuple[float, float]] = (), target: float | None = None) -> dict[str, Any]:
    """The cost measures of instruction 2/2: improvement on the target in percentage points per GPU-hour,
    the GPU-hours until the quality target was first reached (`curve`: (cumulative GPU seconds, accuracy)
    points in order; None when it was not reached), verified training tokens per GPU-hour."""
    h = gpu_s / 3600.0
    out: dict[str, Any] = {"gpu_h": h}
    if gain_pp is not None:
        out["gain_pp"] = gain_pp
        out["gain_pp_per_gpu_h"] = gain_pp / h if h > 0 else None
    if verified_tokens is not None:
        out["verified_train_tokens"] = verified_tokens
        out["verified_train_tokens_per_gpu_h"] = verified_tokens / h if h > 0 else None
    if target is not None:
        out["target"] = target
        out["gpu_h_to_target"] = next((g / 3600.0 for g, acc in curve if acc >= target), None)
    return out


def verified_train_tokens(data_root: Path, run: str) -> int:
    """Tokens that entered the training loss (the trainers' `label_tokens` / `tokens`), from the ledger
    lines of the run's training jobs: every settled trainer call (`rsi.pipeline.metered`, kind sft / srt /
    opsd / grpo / dapt / ...) that carries `train_tokens`."""
    total = 0
    base = Path(data_root) / "pipeline"
    for root in [base / run, *sorted(base.glob(f"{run}.meta-g*"))]:
        for f in _ledger_files(root):
            for line in BudgetLedger(f).entries():
                d = line.get("d") or {}
                if "train_tokens" in d and d.get("outcome") in ("ok", "overrun"):
                    total += int(d.get("train_tokens") or 0)
    return total


def _common_eval_accuracy(data_root: Path, experiment: str) -> dict[str, float]:
    p = Path(data_root) / "experiments" / experiment / "common_eval" / "latest.json"
    with contextlib.suppress(OSError, ValueError, KeyError):
        rep = json.loads((Path(json.loads(p.read_text())["dir"]) / "report.json").read_text())
        return {label: m["accuracy"] for label, m in rep["suites"]["standard"]["measures"].items()}
    return {}


def report(spec: Any, data_root: Path, plan: Sequence[PlanEntry], limit_gpu_s: float, *,
           target: float | None = None) -> dict[str, Any]:
    """The experiment's ledger state, the roll-ups of its runs, and the cost measures of every arm run."""
    led = ExperimentLedger(data_root, spec.id)
    st = led.state(plan, limit_gpu_s)
    runs = [e.run for e in plan if e.run]
    r = rollup(collect_lines(data_root, runs))
    acc = _common_eval_accuracy(data_root, spec.id)
    base = acc.get("base")
    measures = {}
    for e in plan:
        if not e.run:
            continue
        spent = st["entries"][e.name]["spent_gpu_s"]
        gain = None if base is None or e.run not in acc else (acc[e.run] - base) * 100.0
        curve = _gate_curve(data_root, e.run) if target is not None else ()
        measures[e.name] = efficiency(gpu_s=spent, gain_pp=gain, verified_tokens=verified_train_tokens(data_root, e.run),
                                      curve=curve, target=target)
    return {"ledger": st, "rollup": r, "rollup_problems": check_rollup(r), "measures": measures,
            "replicas": replica_rollup(Path(data_root) / "meter" / "replicas")}


def _gate_curve(data_root: Path, run: str) -> list[tuple[float, float]]:
    """(cumulative GPU seconds of the run at the end of generation g, the candidate's gate accuracy)."""
    from rsi.orchestrator.state_machine import read_envelope
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry

    root = _run_root(data_root, run)
    if not (root / "index.sqlite").is_file():
        return []
    reg, art = Registry(root), ArtifactStore(root)
    out, cum = [], 0.0
    try:
        gens = sorted(int(p.name[4:]) for p in (root / "orchestrator").glob("gen_[0-9]*"))
        for g in gens:
            cum += _gen_spent(root, g)
            last = {s: ref for s, _, ref in reg.done_states(g)}
            with contextlib.suppress(KeyError, TypeError, ValueError, OSError):
                rep = json.loads(art.get_bytes(read_envelope(art, last["EVAL"])["output"]["report_ref"]))
                out.append((cum, float(rep["models"]["cand"]["accuracy"])))
    finally:
        reg.close()
    return out


# ================================================================ command line

def _limit(spec: Any, override: float | None) -> float:
    return (override if override is not None else spec.budget_gpu_hours) * 3600.0


def main(argv: Sequence[str] | None = None) -> int:
    """`rsi experiment-ledger ID {open,begin,end,report}` (scripts/run_experiment.sh calls it)."""
    p = argparse.ArgumentParser(prog="rsi experiment-ledger", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("id")
    p.add_argument("action", choices=("open", "begin", "end", "report"))
    p.add_argument("entry", nargs="?")
    p.add_argument("--data-root", default=None)
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--arm", default=None, help="accepted for the driver; the reservations always cover every arm")
    p.add_argument("--status", type=int, default=0, help="end: the command's exit status")
    p.add_argument("--dry-run", action="store_true", help="open: show the reservations, refuse nothing")
    p.add_argument("--target", type=float, default=None, help="report: the quality target (gate accuracy)")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    from rsi.orchestrator.config import load_experiment
    from rsi.store.artifacts import data_root as default_root

    spec = load_experiment(a.id)
    root = Path(a.data_root) if a.data_root else default_root()
    limit = _limit(spec, None)
    try:
        # the whole experiment, also when one arm is run (--arm): its other arms, controls and the common
        # evaluation keep their reservations
        plan = plan_entries(spec, seeds=a.seeds, limit_gpu_s=limit)
    except LedgerError as e:
        if a.action == "open" and a.dry_run:
            print(f"rsi experiment-ledger: WOULD REFUSE: {e}", file=sys.stderr)
            return 0
        print(f"rsi experiment-ledger: {e}", file=sys.stderr)
        return EXIT_REFUSED
    led = ExperimentLedger(root, spec.id)
    if a.action == "open":
        st = led.state(plan, limit) if a.dry_run else led.open(plan, limit)
        print(f"experiment {spec.id}: budget {_h(limit)} GPU-h, spent {_h(st['spent_gpu_s'])}, "
              f"reserved for unfinished entries {_h(st['outstanding_gpu_s'])}, free {_h(st['free_gpu_s'])}",
              file=sys.stderr)
        for name, row in st["entries"].items():
            e = row["entry"]
            print(f"  {name:<24} reserve {_h(e['reserve_gpu_s']):>8} GPU-h{' (set)' if e['explicit'] else ''}"
                  f"  spent {_h(row['spent_gpu_s']):>8}{'  ended' if row['ended'] else ''}", file=sys.stderr)
        if st["free_gpu_s"] < -_EPS and not a.dry_run:
            print("rsi experiment-ledger: the experiment is past its budget", file=sys.stderr)
            return EXIT_REFUSED
        return 0
    if a.action == "report":
        out = report(spec, root, plan, limit, target=a.target)
        print(json.dumps(out, indent=1, default=str) if a.json else json.dumps(
            {"ledger": {k: v for k, v in out["ledger"].items() if k != "entries"}, "measures": out["measures"],
             "rollup_total": out["rollup"]["total"], "rollup_problems": out["rollup_problems"]}, indent=1))
        return 0 if not out["rollup_problems"] else 1
    if not a.entry:
        p.error(f"{a.action} needs an entry")
    if a.action == "end":
        led.end(a.entry, a.status, plan)
        return 0
    res = led.begin(plan, limit, a.entry)
    if res["status"] != "ok":
        print(f"rsi experiment-ledger: {spec.id} {a.entry} not started: {res['reason']}", file=sys.stderr)
        return EXIT_SKIP if res["status"] == "skip" else EXIT_REFUSED
    e = next(x for x in plan if x.name == a.entry)
    words = cap_overrides(spec, root, e, res["allowed_gpu_s"],
                          _config_generation_limit(spec, e.arm) if e.kind in ("generation", "lineage") else None)
    print(f"rsi experiment-ledger: {spec.id} {a.entry}: may use {_h(res['allowed_gpu_s'])} GPU-h "
          f"(reserved {_h(e.reserve_gpu_s)}, spent {_h(res['spent_gpu_s'])}, free {_h(res['free_gpu_s'])})",
          file=sys.stderr)
    print(shlex.join(words))
    return 0


if __name__ == "__main__":
    sys.exit(main())
