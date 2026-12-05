"""Command line of the orchestrator.

    rsi run --gen N [--until STATE]     run a generation (continues it if it was started)
    rsi resume --gen N                  continue a generation that was started
    rsi status [--gen N] [--json]       lineage and per-state completion
    rsi replay --gen N --state STATE    recompute a completed state into scratch and compare
    rsi rollback --reason TEXT          return to the previously promoted checkpoint
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from rsi.orchestrator.budget import BudgetLedger
from rsi.orchestrator.config import ConfigError, StrategyStore, load_config
from rsi.orchestrator.factories import Services, build_stages
from rsi.orchestrator.generation import Lineage, LineageError
from rsi.orchestrator.stages import State
from rsi.orchestrator.state_machine import (
    OK_STATUSES, BusyError, DriftError, GenerationRunner, gen_dir, read_manifest, state_table,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry

EXIT_OK, EXIT_ERROR, EXIT_NOT_OK = 0, 1, 2  # 2: the generation ended in a state that needs attention


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rsi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    p.add_argument("--data-root", default=None, help="overrides data_root of the config")
    p.add_argument("--stages", default=None, help="stage set (overrides stage_set of the config)")
    sub = p.add_subparsers(dest="cmd", required=True)
    states = [s.value for s in State]

    for name in ("run", "resume"):
        sp = sub.add_parser(name)
        sp.add_argument("--gen", type=int, required=True)
        sp.add_argument("--until", choices=states, default=None, help="stop after this state")
        sp.add_argument("--allow-drift", action="store_true",
                        help="continue although code or configuration changed since the generation started")
    sp = sub.add_parser("status")
    sp.add_argument("--gen", type=int, default=None)
    sp.add_argument("--json", action="store_true")
    sp = sub.add_parser("replay")
    sp.add_argument("--gen", type=int, required=True)
    sp.add_argument("--state", choices=states, required=True)
    sp.add_argument("--scratch", default=None, help="directory for the recomputed outputs (default: a temp dir)")
    sp = sub.add_parser("rollback")
    sp.add_argument("--reason", required=True)
    return p


class _App:
    def __init__(self, args):
        self.config, self.strategy = load_config(args.config, args.data_root, args.stages)
        self.root = self.config.root()
        self.registry = Registry(self.root)
        self.artifacts = ArtifactStore(self.root)
        self.lineage = Lineage(self.registry)

    def runner(self) -> GenerationRunner:
        sv = Services(self.config, self.registry, self.artifacts, StrategyStore(self.root), self.lineage)
        return GenerationRunner(config=self.config, strategy=self.strategy,
                                stages=build_stages(self.config.stage_set, sv),
                                registry=self.registry, artifacts=self.artifacts)


def _run(app: _App, args) -> int:
    if args.gen < 0:
        raise ConfigError("--gen must be >= 0")
    if args.cmd == "resume" and read_manifest(app.root, args.gen) is None:
        print(f"generation {args.gen} was never started; use `rsi run --gen {args.gen}`", file=sys.stderr)
        return EXIT_ERROR
    runner = app.runner()
    runner.bootstrap_base()
    res = runner.run(args.gen, until=State(args.until) if args.until else None, allow_drift=args.allow_drift)
    ran = [e.label for e in res.executions if e.ran]
    print(f"generation {res.gen}: {res.status.value}")
    print(f"  {res.detail}")
    print(f"  parent {res.parent_ckpt}  candidate {res.candidate_ckpt or '-'}  current {res.current_ckpt}")
    print(f"  executed {len(ran)} ({', '.join(ran) or 'none'}), skipped {len(res.executions) - len(ran)}")
    print(f"  log {gen_dir(app.root, res.gen) / 'run_log.jsonl'}")
    return EXIT_OK if res.status in OK_STATUSES else EXIT_NOT_OK


def _last_end(root: Path, gen: int) -> dict | None:
    p = gen_dir(root, gen) / "run_log.jsonl"
    last = None
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("event") == "generation_end":
                last = rec
    return last


def collect_status(app: _App, gen: int | None = None) -> dict:
    track = app.config.track
    lin = app.lineage
    gens = sorted(int(p.name[4:]) for p in (app.root / "orchestrator").glob("gen_[0-9]*"))
    if gen is not None:
        gens = [g for g in gens if g == gen]
    out = {
        "data_root": str(app.root), "track": track.value, "current": lin.current(track),
        "promoted_history": lin.promoted_history(track),
        "consecutive_rejections": lin.consecutive_rejections(track),
        "lineage": [{"seq": e.seq, "gen": e.gen, "kind": e.kind.value, "ckpt": e.ckpt_id,
                     "current_after": e.current_after, "reason": e.reason} for e in lin.events(track)],
        "generations": [],
    }
    for g in gens:
        m = read_manifest(app.root, g)
        end = _last_end(app.root, g)
        spent = BudgetLedger(gen_dir(app.root, g) / "budget.jsonl").total()
        out["generations"].append({
            "gen": g, "manifest": m.model_dump(mode="json") if m else None,
            "last_run": {k: end[k] for k in ("ts", "status", "detail") if k in end} if end else None,
            "spent": {"gpu_s": spent.gpu_s, "tokens": spent.tokens},
            "states": state_table(app.registry, app.artifacts, g),
        })
    return out


def _status(app: _App, args) -> int:
    st = collect_status(app, args.gen)
    if args.json:
        print(json.dumps(st, indent=1))
        return EXIT_OK
    print(f"data root {st['data_root']}   track {st['track']}")
    print(f"current checkpoint: {st['current'] or '(none)'}   "
          f"consecutive rejected generations: {st['consecutive_rejections']}")
    print("lineage:")
    for e in st["lineage"]:
        print(f"  {e['seq']:>3}  gen {e['gen']:<3} {e['kind']:<11} {e['ckpt']:<24} -> current {e['current_after']}"
              f"   {e['reason'][:80]}")
    if not st["lineage"]:
        print("  (empty)")
    for g in st["generations"]:
        m, end = g["manifest"], g["last_run"]
        print(f"generation {g['gen']}: " + (f"{end['status']} ({end['ts']})" if end else "no finished run"))
        if m:
            print(f"  parent {m['parent_ckpt']}  strategy {m['strategy_id']}  code {m['code_version'][:12]}")
        print(f"  spent {g['spent']['gpu_s']:.1f} GPU-s, {g['spent']['tokens']} tokens")
        print(f"  {'state':<8} {'done':>4}  executions")
        for row in g["states"]:
            mark = str(row["done"]) if row["done"] else "-"
            print(f"  {row['state']:<8} {mark:>4}  {', '.join(row['executions'])}")
    return EXIT_OK


def _replay(app: _App, args) -> int:
    scratch = Path(args.scratch) if args.scratch else Path(tempfile.mkdtemp(prefix="rsi-replay-"))
    try:
        reports = app.runner().replay(args.gen, State(args.state), scratch)
    except LookupError as e:
        print(str(e.args[0]), file=sys.stderr)
        return EXIT_ERROR
    for r in reports:
        print(f"{r['label']} (input {r['input_hash']}): {'MATCH' if r['match'] else 'MISMATCH'}")
        for d in r["differences"]:
            print(f"  {d}")
    print(f"recomputed outputs under {scratch}")
    return EXIT_OK if all(r["match"] for r in reports) else EXIT_NOT_OK


def _rollback(app: _App, args) -> int:
    track = app.config.track
    before = app.lineage.current(track)
    now = app.lineage.rollback(track, args.reason)
    print(f"track {track.value}: rolled back {before} -> current {now}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        app = _App(args)
        try:
            handler = {"run": _run, "resume": _run, "status": _status, "replay": _replay, "rollback": _rollback}
            return handler[args.cmd](app, args)
        finally:
            app.registry.close()
    except (ConfigError, DriftError, BusyError, LineageError, NotImplementedError) as e:
        print(f"rsi: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
