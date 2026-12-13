"""Command line of the orchestrator.

    rsi run --gen N [--until STATE]     run a generation (continues it if it was started)
    rsi resume --gen N                  continue a generation that was started
    rsi status [--gen N] [--json]       lineage and per-state completion
    rsi replay --gen N --state STATE    recompute a completed state into scratch and compare
    rsi rollback --reason TEXT          return to the previously promoted checkpoint
    rsi next [--json]                   what the lineage needs next (scripts/run_lineage.sh asks this)
    rsi experiment ID [--arm NAME]      the commands that launch an experiment of configs/experiments
    rsi experiment-ledger ID ACTION     the experiment's GPU ledger: open, begin / end ENTRY, report
    rsi domain check|show|import ID     a domain profile: check it, show it, import its data (docs/DOMAINS.md)

Exit status of run / resume: 0 the generation is promoted, rejected or paused; 2 it needs
attention; 3 its META planned strategy trials that must be run on the host first
(scripts/run_meta_trials.sh), then the generation is run again; 1 an error.

`rsi next` prints `<action> <generation> <generations over>`: `run G` (start or continue G),
`meta-trials G` or `attention G` (a stage failed, the budget ran out, or too many generations in a
row produced no candidate; the reason goes to stderr). A generation the gate did not confirm better
does not stop the lineage: the next one trains from its candidate.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from rsi.orchestrator.budget import BudgetLedger
from rsi.orchestrator.config import ConfigError, ExperimentSpec, StrategyStore, load_config, load_experiment
from rsi.orchestrator.factories import Services, build_stages
from rsi.orchestrator.generation import Lineage, LineageError
from rsi.orchestrator.stages import State
from rsi.orchestrator.state_machine import (
    OK_STATUSES, BusyError, DriftError, GenerationRunner, GenStatus, gen_dir, read_envelope, read_manifest,
    state_table,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry

EXIT_OK, EXIT_ERROR, EXIT_NOT_OK = 0, 1, 2  # 2: the generation ended in a state that needs attention
EXIT_META_PENDING = 3  # META planned strategy trials; run them on the host, then run the generation again
NO_CANDIDATE = (GenStatus.insufficient_experiences.value, GenStatus.train_diverged.value)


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
    sp = sub.add_parser("rollback", help="withdraw the training tip; the previous one is the tip again")
    sp.add_argument("--reason", required=True)
    sp = sub.add_parser("adopt", help="make a registered checkpoint the training tip (e.g. the last built candidate "
                                      "of a run a former rule stopped)")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--reason", required=True)
    sp = sub.add_parser("fork", help="start generation G from a sibling run's completed SELECT of the same conditions "
                                     "(rsi/orchestrator/fork.py)")
    sp.add_argument("--from", dest="src", required=True, help="the source run's data root, e.g. /data/pipeline/E3-sft-s0")
    sp.add_argument("--gen", type=int, required=True)
    sp = sub.add_parser("next")
    sp.add_argument("--json", action="store_true")
    sp = sub.add_parser("experiment")
    sp.add_argument("id", help="experiment id (E0..E10, ablation) or the path of an experiment file")
    sp.add_argument("--arm", default=None, help="one arm (default: every arm today's pipeline can run)")
    sp.add_argument("--seeds", type=int, default=None, help="training seeds per arm (default: the experiment's)")
    sp.add_argument("--list", action="store_true", help="describe the experiment and its arms instead")
    sp.add_argument("--estimate", action="store_true",
                    help="the whole experiment's estimated GPU time before it runs: every generation's stages per arm "
                         "and seed, the common evaluation with its sizing design, the total against the budget")
    sp.add_argument("--entries", action="store_true",
                    help="prefix every command with its entry of the experiment's GPU ledger (rsi.orchestrator.ledger; "
                         "'-' for a check), as scripts/run_experiment.sh reads the plan")
    sp.add_argument("--common-eval", action="store_true",
                    help="only the command of the common evaluation of the arms (rsi.eval.compare)")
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


EXIT_FORK_REFUSED = 6  # `rsi fork`: the conditions differ; the run computes the stages itself


def _fork(app: _App, args) -> int:
    from rsi.orchestrator.fork import ForkRefused, fork_pretrain

    src = Path(args.src)
    if src.resolve() == app.root.resolve():
        raise ConfigError("rsi fork: the source is this run")
    if app.config.domain is not None:
        from rsi.domain.data import DomainError, pin_generation

        try:
            pin_generation(gen_dir(app.root, args.gen), app.config.domain_pin())
        except DomainError as e:
            raise ConfigError(str(e)) from e
    runner = app.runner()
    runner.bootstrap_base()
    manifest = runner.start(args.gen)
    try:
        counts = fork_pretrain(src, app.root, args.gen, manifest, src_run=src.name)
    except ForkRefused as e:
        print(f"rsi fork: {e}; this run computes ANALYZE..SELECT itself", file=sys.stderr)
        return EXIT_FORK_REFUSED
    print(json.dumps({"forked_from": str(src), "gen": args.gen, **counts}, sort_keys=True))
    return 0


def _run(app: _App, args) -> int:
    if args.gen < 0:
        raise ConfigError("--gen must be >= 0")
    if args.cmd == "resume" and read_manifest(app.root, args.gen) is None:
        print(f"generation {args.gen} was never started; use `rsi run --gen {args.gen}`", file=sys.stderr)
        return EXIT_ERROR
    if app.config.domain is not None:  # before anything runs: the domain's data is imported, and a resume uses
        from rsi.domain.data import DomainError, pin_generation, require_data  # the data version it started with

        try:
            require_data(app.config.domain_profile(), app.config.domain_root())
            pin_generation(gen_dir(app.root, args.gen), app.config.domain_pin(), allow_change=args.allow_drift)
        except DomainError as e:
            raise ConfigError(str(e)) from e
    runner = app.runner()
    runner.bootstrap_base()
    res = runner.run(args.gen, until=State(args.until) if args.until else None, allow_drift=args.allow_drift)
    ran = [e.label for e in res.executions if e.ran]
    print(f"generation {res.gen}: {res.status.value}")
    print(f"  {res.detail}")
    print(f"  parent {res.parent_ckpt}  candidate {res.candidate_ckpt or '-'}  current {res.current_ckpt}")
    print(f"  executed {len(ran)} ({', '.join(ran) or 'none'}), skipped {len(res.executions) - len(ran)}")
    print(f"  log {gen_dir(app.root, res.gen) / 'run_log.jsonl'}")
    if res.status == GenStatus.failed and _meta(app.root, res.gen)["state"] == "pending":
        return EXIT_META_PENDING
    return EXIT_OK if res.status in OK_STATUSES else EXIT_NOT_OK


def _meta(root: Path, gen: int) -> dict:
    from rsi.pipeline.meta import meta_state  # imported here: the orchestrator does not depend on the stages

    return meta_state(root, gen)


def _started(root: Path) -> list[int]:
    gens = (int(p.name[4:]) for p in (root / "orchestrator").glob("gen_[0-9]*"))
    return sorted(g for g in gens if read_manifest(root, g) is not None)


def lineage_next(app: _App) -> dict:
    """What the multi-generation loop has to do next (see the module docstring). `completed` is
    the number of generations that are over: decided by the gate, or ended without a candidate."""
    gens = _started(app.root)
    if not gens:
        return {"action": "run", "gen": 0, "completed": 0, "detail": "the lineage has not started"}
    g = gens[-1]
    if any(state == State.META.value for state, _, _ in app.registry.done_states(g)):
        return {"action": "run", "gen": g + 1, "completed": g + 1, "detail": f"generation {g} is finished"}
    end = _last_end(app.root, g)
    status, detail = (end["status"], end.get("detail", "")) if end else (None, "no run of it has finished")
    if status == GenStatus.stopped.value:  # a former rule stopped it (consecutive rejections): it goes on now
        return {"action": "run", "gen": g, "completed": g,
                "detail": f"generation {g} was stopped by the former rule of consecutive rejections ({detail}); "
                          "running it again finishes it and the lineage goes on from its candidate"}
    if status in NO_CANDIDATE:
        streak = 0
        for h in reversed(gens):
            e = _last_end(app.root, h)
            if e is None or e["status"] not in NO_CANDIDATE:
                break
            streak += 1
        if streak >= app.config.lineage.max_no_candidate:
            return {"action": "attention", "gen": g, "completed": g + 1,
                    "detail": f"{streak} generations in a row ended without a candidate; the last: {detail}"}
        return {"action": "run", "gen": g + 1, "completed": g + 1,
                "detail": f"generation {g} ended without a candidate ({status}); the training tip stays where it was"}
    if status == GenStatus.failed.value:
        meta = _meta(app.root, g)["state"]
        if meta == "pending":
            return {"action": "meta-trials", "gen": g, "completed": g, "detail": detail}
        if meta != "ready":
            return {"action": "attention", "gen": g, "completed": g, "detail": detail}
    if status == GenStatus.budget_exceeded.value:
        return {"action": "attention", "gen": g, "completed": g, "detail": detail}
    return {"action": "run", "gen": g, "completed": g, "detail": f"generation {g} is not finished ({status}): {detail}"}


def _next(app: _App, args) -> int:
    nxt = lineage_next(app)
    if args.json:
        print(json.dumps(nxt))
    else:
        print(f"{nxt['action']} {nxt['gen']} {nxt['completed']}")
        print(nxt["detail"], file=sys.stderr)
    return EXIT_OK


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


def _decisions(app: _App, gen: int) -> dict:
    """What a generation decided, from its recorded outputs: the gate (accuracies of candidate
    and parent, their macro-averaged difference = this generation's self-gain), PROMOTE and META."""
    out: dict = {"gate": None, "promote": None, "meta": None}
    last = {state: ref for state, _, ref in app.registry.done_states(gen)}
    if State.EVAL.value in last:
        try:  # the report of rsi.pipeline.evaluate; another EVAL implementation may not have these numbers
            models = json.loads(app.artifacts.get_bytes(
                read_envelope(app.artifacts, last[State.EVAL.value])["output"]["report_ref"]))["models"]
            cand, parent = models["cand"]["accuracy_by_domain"], models["parent"]["accuracy_by_domain"]
            out["gate"] = {"candidate": models["cand"]["accuracy"], "parent": models["parent"]["accuracy"],
                           "gain": round(sum(cand[d] - parent[d] for d in cand) / len(cand), 6)}
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass
    if State.PROMOTE.value in last:
        o = read_envelope(app.artifacts, last[State.PROMOTE.value])["output"]
        out["promote"] = {"promote": o["promote"], "branch": o["branch"], "reasons": o["reasons"]}
    meta = _meta(app.root, gen)
    if meta["state"] != "none" or State.META.value in last:
        o = read_envelope(app.artifacts, last[State.META.value])["output"] if State.META.value in last else None
        d = meta.get("decision") or {}
        out["meta"] = {"state": "decided" if o else meta["state"], "next_strategy_id": o and o["next_strategy_id"],
                       "n_candidates_tried": o and o["n_candidates_tried"],
                       "trials": {s: sum(t["status"] == s for t in meta["trials"])
                                  for s in ("pending", "ok", "failed")},
                       **{k: d.get(k) for k in ("adopted", "adopted_source", "reason", "changes")}}
    return out


def lineage_verdict(lin: Lineage, track) -> dict:
    """What the gate said over the lineage's generations, as one line of the final report: an improvement
    confirmed (in which generations), none confirmed, or not judged (insufficient evidence every time).
    A record only: it never decides where training goes on."""
    from rsi.orchestrator.generation import LineageEventKind

    decided = [e for e in lin.events(track) if e.kind in (LineageEventKind.promoted, LineageEventKind.rejected)
               and lin.checkpoint(e.ckpt_id).parent_id is not None]  # a root's bootstrap is no verdict
    confirmed = sorted({e.gen for e in decided if e.kind == LineageEventKind.promoted})
    insufficient = [e for e in decided if e.kind == LineageEventKind.rejected
                    and e.detail.get("branch") == "insufficient_evidence"]
    if not decided:
        status, detail = "no_generation", "no generation was decided yet"
    elif confirmed:
        status, detail = "improvement_confirmed", f"an improvement was confirmed in generation(s) {confirmed}"
    elif len(insufficient) == len(decided):
        status, detail = "undecidable", "not judged: the evidence was insufficient in every generation"
    else:
        status, detail = "no_improvement_confirmed", (f"no improvement confirmed in {len(decided)} generation(s)"
                                                      + (f" ({len(insufficient)} with insufficient evidence)"
                                                         if insufficient else ""))
    return {"status": status, "confirmed_generations": confirmed, "n_decided": len(decided), "detail": detail}


def collect_status(app: _App, gen: int | None = None) -> dict:
    track = app.config.track
    lin = app.lineage
    gens = sorted(int(p.name[4:]) for p in (app.root / "orchestrator").glob("gen_[0-9]*"))
    if gen is not None:
        gens = [g for g in gens if g == gen]
    l2 = app.root / "l2" / "summary.json"
    out = {
        "data_root": str(app.root), "track": track.value, "current": lin.current(track),
        "tip_history": lin.tip_history(track),
        "confirmed": lin.confirmed(track), "promoted_history": lin.promoted_history(track),
        "consecutive_rejections": lin.consecutive_rejections(track),
        "verdict": lineage_verdict(lin, track),
        "lineage": [{"seq": e.seq, "gen": e.gen, "kind": e.kind.value, "ckpt": e.ckpt_id,
                     "current_after": e.current_after, "reason": e.reason} for e in lin.events(track)],
        "next": lineage_next(app),
        # Level 2 measures (PLAN §4.9) computed so far by `python -m rsi.eval.l2 report`
        "l2": json.loads(l2.read_text(encoding="utf-8")) if l2.is_file() else None,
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
            "decisions": _decisions(app, g),
        })
    return out


def _l2_lines(l2: dict) -> list[str]:
    def est(e: dict) -> str:
        return f"{e['estimate']:+.4f} (lower {e['lower']:+.4f})"

    lines = []
    for key, label in (("l2a_gate", "L2a self-gain on each generation's gate"),
                       ("l2a", "L2a self-gain at fixed budget")):
        if key in l2:
            a = l2[key]
            lines.append(f"  {label}: " + ", ".join(f"g{g} {est(e)}" for g, e in a["gains"].items())
                         + (f"; slope {a['slope']:+.4f} (lower {a['slope_lower']:+.4f})" if "slope" in a else ""))
    for g, row in (l2.get("l2b") or {}).items():
        lines.append(f"  L2b improver ability I({g}): {est(row['improver'])}"
                     + (f"; beyond matched data {est(row['residual'])}" if row.get("residual") else ""))
    if "l2c" in l2:
        c = l2["l2c"]
        planned = len((c.get("plan") or {}).get("gens") or c["vs_gen0"])
        depth = int(c.get("depth", 1))
        when = f" after {depth} generations from M_g" if depth > 1 else ""
        if c.get("pooled_vs_gen0"):
            lines.append(f"  L2c evolved strategy vs generation-0 strategy{when}: {est(c['pooled_vs_gen0'])}, positive "
                         f"at {c['n_positive_vs_gen0']} of {planned} branch points; vs random search: "
                         f"{est(c['pooled_vs_random'])}")
        imm = c.get("immediate") or {}
        if depth > 1 and imm.get("pooled_vs_gen0"):
            lines.append(f"  L2c immediate effect (one generation from M_g, reported apart): {est(imm['pooled_vs_gen0'])}"
                         f", positive at {imm['n_positive_vs_gen0']} of {planned} branch points; vs random search: "
                         f"{est(imm['pooled_vs_random'])}")
        if "status" in c:
            lines.append(f"  L2c branch-point judgement{f' at depth {depth}' if depth > 1 else ''}: {c['status']}"
                         + (f"; missing: {', '.join(c['missing'])}" if c.get("missing") else ""))
    if domain := l2.get("domain"):
        lines.append(f"  Domain {domain['benchmark']} ({domain['n_items']} holdout items)")
        lines.extend(f"  {line}" for line in _l2_lines(domain))
        for m, failure in domain.get("failures", {}).items():
            lines.append(f"    {m}: incomplete ({', '.join(failure['missing'])})")
    return lines


def _status(app: _App, args) -> int:
    st = collect_status(app, args.gen)
    if args.json:
        print(json.dumps(st, indent=1))
        return EXIT_OK
    print(f"data root {st['data_root']}   track {st['track']}")
    print(f"training tip (the next generation trains from it): {st['current'] or '(none)'}")
    print(f"last confirmed improvement: {st['confirmed'] or '(none)'}   "
          f"generations since without a confirmed improvement: {st['consecutive_rejections']}")
    print(f"verdict over the lineage: {st['verdict']['detail']}")
    print("lineage:")
    for e in st["lineage"]:
        print(f"  {e['seq']:>3}  gen {e['gen']:<3} {e['kind']:<11} {e['ckpt']:<24} -> tip {e['current_after']}"
              f"   {e['reason'][:80]}")
    if not st["lineage"]:
        print("  (empty)")
    print(f"next: {st['next']['action']} generation {st['next']['gen']} - {st['next']['detail']}")
    if st["l2"]:
        print("level 2 measures (python -m rsi.eval.l2 report):")
        for line in _l2_lines(st["l2"]):
            print(line)
    for g in st["generations"]:
        m, end = g["manifest"], g["last_run"]
        print(f"generation {g['gen']}: " + (f"{end['status']} ({end['ts']})" if end else "no finished run"))
        if m:
            print(f"  parent {m['parent_ckpt']}  strategy {m['strategy_id']}  code {m['code_version'][:12]}")
        print(f"  spent {g['spent']['gpu_s']:.1f} GPU-s, {g['spent']['tokens']} tokens")
        d = g["decisions"]
        if d["gate"]:
            print(f"  gate: candidate {d['gate']['candidate']:.4f}, parent {d['gate']['parent']:.4f}, "
                  f"self-gain {d['gate']['gain']:+.4f}")
        if d["promote"]:
            print(f"  decision: {'PROMOTED' if d['promote']['promote'] else 'REJECTED'} ({d['promote']['branch']}): "
                  f"{'; '.join(d['promote']['reasons'])[:160]}")
        if d["meta"]:
            m, t = d["meta"], d["meta"]["trials"]
            what = (f"adopted a {m['adopted_source']} proposal {json.dumps(m['changes'], sort_keys=True)}"
                    if m["adopted"] else "strategy kept")
            print(f"  META {m['state']}: {what if m['state'] == 'decided' else 'strategy trials'}"
                  f" (trials ok {t['ok']}, failed {t['failed']}, pending {t['pending']})"
                  + (f": {m['reason']}" if m["reason"] else ""))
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
    print(f"track {track.value}: rolled back {before} -> training tip {now}")
    return EXIT_OK


def _adopt(app: _App, args) -> int:
    track = app.config.track
    before = app.lineage.current(track)
    app.lineage.adopt(args.ckpt, args.reason)
    print(f"track {track.value}: training tip {before} -> {app.lineage.current(track)} (adopted)")
    return EXIT_OK


DEV_SCRIPTS = "scripts/"  # a `host` arm may only run a script of the repository

# Formal experiments (ExperimentSpec.formal). The evaluation replicas are servers of the host, so they
# come from the operator's environment (or the base config), not from the experiment file.
EVAL_REPLICAS_ENV = "RSI_EVAL_REPLICA_URLS"
FORMAL_PREFLIGHT = ["preflight", "scripts/eval_isolation.sh", "probe"]  # the store is locked to the eval uid
# the evaluation replicas are other server instances than the training side's, by what the servers report
REPLICA_PREFLIGHT = ["preflight", "scripts/eval_isolation.sh", "replicas"]


def _urls(text: str | None) -> list[str]:
    return [u.strip() for u in (text or "").split(",") if u.strip()]


def formal_overrides(env: Mapping[str, str] | None = None) -> list[str]:
    """What a formal experiment adds to every arm that runs generations: the evaluation replicas
    of $RSI_EVAL_REPLICA_URLS (comma-separated), when given, as eval.isolation.replica_urls."""
    urls = _urls((os.environ if env is None else env).get(EVAL_REPLICAS_ENV))
    return [f"eval.isolation.replica_urls={json.dumps(urls)}"] if urls else []


def formal_problems(spec: ExperimentSpec, chosen: Sequence[str], env: Mapping[str, str] | None = None,
                    replicas: dict[str, list[str]] | None = None) -> list[str]:
    """Why the arms `chosen` of a formal experiment may not start ([]: they may). Every arm that
    runs generations (driver generation or lineage) must, in the configuration it will run with
    (its --config or configs/base.yaml, the experiment's and the arm's overrides, then
    `formal_overrides`), evaluate in the eval box: eval.isolation.enabled true, and evaluation
    replicas of their own - eval.isolation.replica_urls set and sharing no server with the replicas
    that generate and train ($RSI_REPLICA_URLS, else replicas.urls). PLAN §4.9: the evaluation runs
    on inference processes that share no server, log or cache with the training side.

    Servers are compared as the inference client reaches them (`rsi.serve.identity.same_server`: the
    client's URL normalisation, host and port, every loopback name one host), not as strings. Which
    server INSTANCE answers is asked at start-up by the plan's `REPLICA_PREFLIGHT` (aliases that the
    URLs cannot show). `replicas`, when given, receives the evaluation and training URLs of the arms."""
    from rsi.pipeline.runconfig import derive
    from rsi.serve.identity import same_server

    env = os.environ if env is None else env
    if replicas is not None:
        replicas.setdefault("eval", [])
        replicas.setdefault("train", [])
    repo = Path(__file__).resolve().parents[1]
    arms = spec.all_arms()
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in chosen:
            a = arms[name]
            if (a.driver or spec.driver) not in ("generation", "lineage"):
                continue
            args = [*spec.args, *a.args]
            base = repo / args[args.index("--config") + 1] if "--config" in args else repo / "configs" / "base.yaml"
            try:
                cfg, _ = load_config(derive(base, Path(tmp) / name, [*spec.arm_overrides(name), *formal_overrides(env)]))
            except (ConfigError, SystemExit, OSError) as e:
                problems.append(f"arm {name}: its configuration does not load ({e})")
                continue
            iso = cfg.eval.isolation
            train = _urls(env.get("RSI_REPLICA_URLS")) or list(cfg.replicas.urls)
            if not iso.enabled:
                problems.append(f"arm {name}: eval.isolation.enabled is false")
            if not iso.replica_urls:
                problems.append(f"arm {name}: no evaluation replicas (eval.isolation.replica_urls is not set)")
                continue
            shared, bad = [], []
            for e in iso.replica_urls:
                try:
                    if any(same_server(e, t) for t in train):
                        shared.append(e)
                except ValueError as err:
                    bad.append(str(err))
            if bad:
                problems.append(f"arm {name}: {'; '.join(sorted(set(bad)))}")
            if shared:
                problems.append(f"arm {name}: the evaluation replicas {', '.join(sorted(shared))} also generate and train")
            if replicas is not None:
                replicas["eval"] = list(dict.fromkeys([*replicas["eval"], *iso.replica_urls]))
                replicas["train"] = list(dict.fromkeys([*replicas["train"], *train]))
    return problems


def common_eval_command(spec: ExperimentSpec, seeds: int | None = None, ref: str | None = None) -> list[str]:
    """The step after the arms of an experiment with `common_eval`: every arm's candidate and the base
    model on one common problem set at the experiment's standard inference config (rsi/eval/compare.py;
    in the eval box when the experiment's evaluation is isolated, e.g. a formal one). `ref` names the
    experiment file when it is not under configs/experiments."""
    return ["host", "scripts/experiments/common_eval.sh", ref or spec.id, *(["--seeds", str(seeds)] if seeds else [])]


# Track B arms (E1, E5): vLLM fixes the loop pass count when a replica starts, so before an arm computes
# anything its replica groups are switched to the arm's pass counts where needed and verified on the
# servers (scripts/serve_trackb.sh ensure: start arguments and a probe, rsi.serve.passcheck); a mismatch
# stops the experiment there. The stages verify again before they compute (rsi.pipeline.trackb).
TRACKB_ENSURE = ["preflight", "scripts/serve_trackb.sh", "ensure"]


def trackb_arm(spec: ExperimentSpec, name: str, env: Mapping[str, str] | None = None):
    """(Track B settings, pass count -> replica URLs the arm's runs compute on) of a Track B arm that
    runs generations - its configuration as `formal_problems` derives it, URLs as the run will
    resolve them ($RSI_REPLICA_URLS, $RSI_TRACKB_TEACHER_URLS) - else None. Only an arm whose base
    configuration has a `track_b` section (or `track: B`) is loaded."""
    import yaml

    from rsi.pipeline import trackb
    from rsi.pipeline.runconfig import derive
    from rsi.store.schemas import Track

    a = spec.all_arms()[name]
    if (a.driver or spec.driver) not in ("generation", "lineage"):
        return None
    repo = Path(__file__).resolve().parents[1]
    args = [*spec.args, *a.args]
    base = repo / args[args.index("--config") + 1] if "--config" in args else repo / "configs" / "base.yaml"
    raw = yaml.safe_load(base.read_text(encoding="utf-8")) or {}
    if raw.get("track_b") is None and str(raw.get("track", "A")) != "B":
        return None
    with tempfile.TemporaryDirectory() as tmp:
        cfg, _ = load_config(derive(base, Path(tmp) / name, list(spec.arm_overrides(name))))
    if cfg.track != Track.b:
        return None
    tb = trackb.trackb_config(cfg)
    return tb, trackb.serving_groups(cfg, tb, env)


def trackb_ensure_command(tb, groups: Mapping[int, Sequence[str]]) -> list[str]:
    return [*TRACKB_ENSURE, "--student-passes", str(tb.student_passes), "--teacher-passes", str(tb.teacher_passes),
            *[w for p, urls in sorted(groups.items()) for w in ("--expect", f"{p}={','.join(urls)}")]]


def common_eval_commands(spec: ExperimentSpec, seeds: int | None = None, ref: str | None = None) -> list[list[str]]:
    """The common evaluation as plan lines: `common_eval_command`. For a Track B experiment, per teacher
    pass count among the arms - the count the last arm left served first, so that the groups switch
    once less - the groups switched to it and verified (`trackb_ensure_command`), then the arms of that
    count with the base model at that count on the common items and inference seeds: each teacher
    condition's non-inferiority (`python -m rsi.eval.compare experiment ID --teacher-passes N`); the
    comparison at the STUDENT pass count (`common_eval_command`: every arm's 1-pass student and the
    base model on one set, H1-H3 of E5) runs after the first verification."""
    ce = spec.common_eval
    arms = list(ce.arms) if ce is not None and ce.arms else [n for n, a in spec.all_arms().items() if not a.needs]
    phases: dict[int, list[str]] = {}
    for name in reversed(arms):
        got = trackb_arm(spec, name)
        if got is not None and got[0].teacher_passes not in phases:
            phases[got[0].teacher_passes] = trackb_ensure_command(*got)
    if not phases:
        return [common_eval_command(spec, seeds, ref)]
    out: list[list[str]] = []
    for i, (n, ensure) in enumerate(phases.items()):
        out.append(ensure)
        if i == 0:
            out.append(common_eval_command(spec, seeds, ref))
        out.append(["dev", "python", "-m", "rsi.eval.compare", "experiment", ref or spec.id, "--teacher-passes", str(n),
                    *(["--seeds", str(seeds)] if seeds else [])])
    return out


def experiment_commands(spec: ExperimentSpec, arm: str | None = None, seeds: int | None = None,
                        ref: str | None = None) -> list[list[str]]:
    """The commands that launch an experiment: one list of words per command, the first word
    `host` (run on the host, in the repository), `dev` (run in the dev container) or `preflight`
    (a host script that must succeed before any other command is run; formal experiments, and before
    every Track B arm the switch and verification of its replica groups, `trackb_ensure_command`).

    generation  scripts/run_generation.sh, one fresh run per seed. A run has no seed of its own:
                seeds derive from the generation number, so seed s is generation s of run <id>-<arm>-s<s>.
    lineage     scripts/run_lineage.sh on run <id>-<arm> (one lineage; `seeds` does not apply).
    host / dev  the arm's `args` with {id}, {arm}, {seed}, {run} and {urls} (the replicas:
                $RSI_REPLICA_URLS, else those of configs/base.yaml) filled in, once per seed;
                overrides are appended as --set. A host command must be a script of the repository.
    An arm with `needs` cannot be realised by today's pipeline: asking for it raises
    NotImplementedError; without `arm` such arms are left out (and it is an error if none is left).
    A formal experiment (`ExperimentSpec.formal`) raises ConfigError, launching nothing, unless
    `formal_problems` finds none; its plan starts with the eval box's lock check (`FORMAL_PREFLIGHT`)
    and, when an arm runs generations, the check that its evaluation replicas are other server
    instances than the training side's (`REPLICA_PREFLIGHT`, rsi.serve.identity), and its generation
    and lineage arms carry `formal_overrides`."""
    arms = spec.all_arms()
    if arm is not None:
        if arm not in arms:
            raise ConfigError(f"experiment {spec.id} has no arm {arm!r}; arms: {', '.join(arms)}")
        if arms[arm].needs:
            raise NotImplementedError(f"experiment {spec.id}, arm {arm} cannot be run yet; it needs: "
                                      + "; ".join(arms[arm].needs))
    chosen = [arm] if arm is not None else [n for n, a in arms.items() if not a.needs]
    if not chosen:
        raise NotImplementedError(f"no arm of experiment {spec.id} can be run yet; "
                                  f"see `rsi experiment {spec.id} --list`")
    out: list[list[str]] = []
    if spec.formal:
        reps: dict[str, list[str]] = {}
        if problems := formal_problems(spec, chosen, replicas=reps):
            raise ConfigError(
                f"experiment {spec.id} is formal (its conclusion rests on the independent evaluation, PLAN §4.9) "
                f"and cannot start: {'; '.join(problems)}. Set up the eval box once (scripts/eval_isolation.sh init), "
                f"start evaluation replicas of their own and name them in {EVAL_REPLICAS_ENV}=URL,... (or "
                "eval.isolation.replica_urls of the config); the arms set eval.isolation.enabled=true themselves")
        out.append(list(FORMAL_PREFLIGHT))
        if reps["eval"]:  # arms that run generations: their evaluation servers are other instances
            out.append([*REPLICA_PREFLIGHT, "--eval", ",".join(reps["eval"]), "--train", ",".join(reps["train"])])
    urls = os.environ.get("RSI_REPLICA_URLS") or ",".join(
        load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")[0].replicas.urls)
    first_with: dict[tuple[str, int], str] = {}  # (pre-training signature, seed) -> the first run computing it
    for name in chosen:
        a = arms[name]
        driver = a.driver or spec.driver
        formal = formal_overrides() if spec.formal and driver in ("generation", "lineage") else []
        sets = [w for kv in (*spec.arm_overrides(name), *formal) for w in ("--set", kv)]
        args = [*spec.args, *a.args]
        if (tb_arm := trackb_arm(spec, name)) is not None:  # Track B: the arm's pass counts, switched and verified
            out.append(trackb_ensure_command(*tb_arm))
        if driver == "lineage":
            out.append(["host", "scripts/run_lineage.sh", "--run", f"{spec.id}-{name}", *args, *sets])
            continue
        key = pretrain_signature(spec, name, args) if driver == "generation" and tb_arm is None \
            and a.share_pretrain else None
        for s in range(seeds or a.seeds or spec.seeds):
            run = f"{spec.id}-{name}-s{s}"
            if driver == "generation":
                # an earlier arm of this seed with the same pre-training conditions: its ANALYZE..SELECT is taken
                # over (rsi/orchestrator/fork.py; the fork checks the started manifests again and refuses otherwise)
                src = first_with.setdefault((key, s), run) if key is not None else run
                fork = ["--fork-from", src] if src != run else []
                out.append(["host", "scripts/run_generation.sh", "--gen", str(s), "--run", run, *fork, *args, *sets])
            else:
                words = [w.format(id=spec.id, arm=name, seed=s, run=run, urls=urls) for w in args]
                if not words or (driver == "host" and not words[0].startswith(DEV_SCRIPTS)):
                    raise ConfigError(f"experiment {spec.id}, arm {name}: a {driver} arm needs `args`, a command"
                                      + (" that starts with a script under scripts/" if driver == "host" else ""))
                out.append([driver, *words, *sets])
    if arm is None and spec.common_eval is not None:  # last: it needs every arm's candidate
        out.extend(common_eval_commands(spec, seeds, ref))  # `ref`: the file when it is not under configs/experiments
    return out


def pretrain_signature(spec: ExperimentSpec, arm: str, args: Sequence[str] = ()) -> str | None:
    """What decides an arm's ANALYZE..SELECT besides the generation: its derived run configuration's result
    hash and track and its strategy's pre-training sections (`rsi.orchestrator.state_machine.pretrain_key`).
    Arms with the same signature compute the same stages for the same seed (dev instruction 2/2 item 2).
    None when it cannot be derived here (the arm is then planned without a fork)."""
    import tempfile

    from rsi.orchestrator.state_machine import pretrain_key
    from rsi.pipeline.runconfig import derive

    repo = Path(__file__).resolve().parents[1]
    base = repo / (args[list(args).index("--config") + 1] if "--config" in args else "configs/base.yaml")
    formal = formal_overrides() if spec.formal else []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            conf = derive(base, Path(tmp), [*spec.arm_overrides(arm), *formal])
            cfg, strategy = load_config(conf)
            return f"{cfg.track.value}:{cfg.result_hash()}:{pretrain_key(strategy)}"
    except (ConfigError, OSError, ValueError, SystemExit):
        return None


def experiment_entries(spec: ExperimentSpec, cmds: Sequence[Sequence[str]], seeds: int | None = None) -> list[str]:
    """The entry of the experiment's GPU ledger (`rsi.orchestrator.ledger.plan_entries`) each command of
    the plan belongs to, read off the command: a check (`preflight`) has none ('-'); a generation or
    lineage arm's command names its run; the common evaluation is `common_eval`; a host or dev arm's
    command is matched against the arm's own plan (its commands in seed order)."""
    from rsi.orchestrator.ledger import plan_entries

    by_run = {e.run: e.name for e in plan_entries(spec, seeds=seeds, limit_gpu_s=float("inf"),
                                                  estimate=lambda *a: 0.0) if e.run}
    arms = spec.all_arms()
    own: dict[tuple[str, ...], str] = {}
    for name, a in arms.items():
        if a.needs or (a.driver or spec.driver) not in ("host", "dev"):
            continue
        k = 0
        for cmd in experiment_commands(spec, name, seeds):
            if cmd[0] != "preflight":
                own.setdefault(tuple(cmd), f"{name}/s{k}")
                k += 1
    out = []
    for cmd in cmds:
        words = list(cmd)
        if words[0] == "preflight":
            out.append("-")
        elif (len(words) > 1 and words[1] == common_eval_command(spec)[1]) or \
                ("rsi.eval.compare" in words and "experiment" in words):
            out.append("common_eval")
        elif "--run" in words and words[words.index("--run") + 1] in by_run \
                and words[1] in ("scripts/run_generation.sh", "scripts/run_lineage.sh"):
            out.append(by_run[words[words.index("--run") + 1]])
        else:
            out.append(own.get(tuple(words), "-"))
    return out


def _experiment(args) -> int:
    spec = load_experiment(args.id)
    arms = spec.all_arms()
    if args.list:
        print(f"{spec.id}: {spec.title} (phase {spec.phase}, {spec.budget_gpu_hours:g} GPU-hours, {spec.seeds} seeds)")
        print(f"  hypothesis: {spec.hypothesis}\n  control: {spec.control}\n  success: {spec.success}")
        print("  stop: " + "; ".join(spec.stop))
        if spec.formal:
            print(f"  formal: the arms that run generations evaluate in the eval box (checked before anything starts; "
                  f"evaluation replicas from {EVAL_REPLICAS_ENV} or eval.isolation.replica_urls)")
        for v in spec.independent_variables:
            print(f"  variable {v.name}: {', '.join(str(x) for x in v.values)}" + (f"  [{v.key}]" if v.key else ""))
        for name, a in arms.items():
            print(f"  arm {name}{' (control)' if a.control else ''}: {a.description}")
            for kv in spec.arm_overrides(name):
                print(f"      --set {kv}")
            for need in a.needs:
                print(f"      NOT RUNNABLE YET, needs: {need}")
        if spec.common_eval is not None:
            print("  then: every arm's candidate and the base model on one common problem set "
                  f"({', '.join(spec.common_eval.suites)}): {shlex.join(common_eval_command(spec)[1:])}")
        return EXIT_OK
    if args.estimate:
        from rsi.orchestrator.ledger import experiment_estimate

        est = experiment_estimate(spec, args.seeds)
        print(json.dumps(est, indent=1, sort_keys=True))
        if est["unestimated"]:
            print(f"rsi: experiment {spec.id} has unestimated entries: {', '.join(est['unestimated'])}. "
                  "The reported total excludes these entries.", file=sys.stderr)
        elif not est["fits"]:
            print(f"rsi: experiment {spec.id} is estimated at {est['total_gpu_h']} GPU-h, over its budget of "
                  f"{spec.budget_gpu_hours:g}: raise budget_gpu_hours, accept a larger detectable difference "
                  "(common_eval.power.mde_pp) or fewer seeds - the decision is the owner's", file=sys.stderr)
        return EXIT_OK
    if args.common_eval:
        cmds = common_eval_commands(spec, args.seeds, args.id)
        entries = experiment_entries(spec, cmds, args.seeds) if args.entries else None
        for i, cmd in enumerate(cmds):
            print(shlex.join([entries[i], *cmd] if entries else cmd))
        return EXIT_OK
    cmds = experiment_commands(spec, args.arm, args.seeds, args.id)
    entries = experiment_entries(spec, cmds, args.seeds) if args.entries else None
    for i, cmd in enumerate(cmds):
        print(shlex.join([entries[i], *cmd] if entries else cmd))
    if args.arm is None:
        for name, a in arms.items():
            if a.needs:
                print(f"rsi: arm {name} is left out, it needs: {'; '.join(a.needs)}", file=sys.stderr)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["experiment-ledger"]:  # the experiment's GPU ledger: its own arguments
        from rsi.orchestrator import ledger

        try:
            return ledger.main(argv[1:])
        except (ConfigError, ledger.LedgerError) as e:
            print(f"rsi: {e}", file=sys.stderr)
            return EXIT_ERROR
    if argv[:1] == ["domain"]:  # domain profiles and their data (rsi/domain/cli.py): its own arguments
        from rsi.domain.cli import main as domain_main

        return domain_main(argv[1:])
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "experiment":  # needs no run: neither the config nor the data root is opened
            return _experiment(args)
        app = _App(args)
        try:
            handler = {"run": _run, "resume": _run, "status": _status, "replay": _replay, "rollback": _rollback, "adopt": _adopt,
                       "fork": _fork,
                       "next": _next}
            return handler[args.cmd](app, args)
        finally:
            app.registry.close()
    except (ConfigError, DriftError, BusyError, LineageError, NotImplementedError) as e:
        print(f"rsi: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
