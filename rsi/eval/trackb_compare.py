"""The common evaluation of a Track B experiment (E5; `python -m rsi.eval.compare experiment ID
[--teacher-passes N]`, planned by `rsi experiment` after every arm - rsi.cli.common_eval_commands).

The arms of E5 differ in their teacher (pass count, rounds, rebuilt or fixed); what they produce is a
1-pass student. Their runs' gates are drawn per candidate, so they pair an arm only with its parent.
This puts every arm on ONE common problem set (`rsi.eval.compare`: drawn once every candidate is
fixed, the problems of every arm run's gates left out, the same inference seeds) in two steps:

  student step   (no --teacher-passes) every arm's candidate per training seed and the base model at
                 the STUDENT pass count, on the student-pass replicas: H1 (each arm vs base), H2 and H3
                 (each arm vs the control arm, paired by training seed) - `comparisons` of the report.
  teacher step   (--teacher-passes N) the candidates of the arms whose teacher had N passes, and the
                 base model, at N passes on the replicas serving N, on the SAME standard items and
                 inference seeds: each teacher condition's non-inferiority, separately per condition
                 (report `non_inferiority`: the arm against the base model at N, lower bound above the
                 promotion config's `efficiency_acc_margin`, pooled over training seeds and per seed -
                 the rule PROMOTE's teacher-pass guard applies on a run's own gate).

vLLM fixes a replica's pass count at start, so before either step computes anything the replicas it
uses are verified to serve the step's count (`rsi.serve.passcheck.check_serving`: the host's
attestation from the servers' start arguments and a fresh probe); a mismatch refuses the step, and the
record goes into the report (`serving`). The plan switches the groups between teacher steps
(scripts/serve_trackb.sh ensure). Not in the eval box: the box does not verify pass counts.

Results: <data root>/experiments/<ID>/common_eval/<commitment[:16]>/ (student step; `latest.json`
points to it) and .../<commitment[:16]>/passes<N>/ (teacher step; `latest-passes<N>.json`).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rsi.eval import compare as cmp


def _run_trackb(root: Path, run: str):
    """The Track B settings a run was configured with (its stored run configuration), or None."""
    from rsi.orchestrator.config import ConfigError, load_config
    from rsi.pipeline import trackb

    conf = root / "pipeline" / run / "config" / "base.yaml"
    if not conf.is_file():
        return None
    try:
        cfg, _ = load_config(conf, str(root / "pipeline" / run))
        return trackb.trackb_config(cfg)
    except (ConfigError, OSError):
        return None


def _arm_trackb(spec: Any, name: str):
    """The Track B settings an arm's runs are configured with: the experiment's base configuration
    with the experiment's and the arm's overrides."""
    from rsi.orchestrator.config import load_config
    from rsi.pipeline import trackb
    from rsi.pipeline.runconfig import derive

    with tempfile.TemporaryDirectory() as tmp:
        cfg, _ = load_config(derive(cmp._experiment_base_config(spec), Path(tmp) / name,
                                    list(spec.arm_overrides(name))))
    return trackb.trackb_config(cfg)


def non_inferiority(report: Mapping[str, Any], arms: Sequence[str], passes: int, threshold: float) -> dict:
    """Per arm: its candidates against the base model at `passes` on the standard items - the paired
    accuracy difference, its one-sided lower bound, and whether that bound is above `threshold`
    (pooled over training seeds, and per seed)."""
    rows = ((report.get("suites") or {}).get("standard") or {}).get("comparisons") or {}
    out: dict[str, Any] = {}
    for arm in arms:
        c = rows.get(f"{arm} vs {cmp.BASE_LABEL}") or {}
        acc = c.get("accuracy")
        if acc is None:
            out[arm] = {"passes": passes, "passed": False, "note": c.get("note", "no comparison with the base model")}
            continue
        per = {s: {"estimate": r["accuracy"]["estimate"], "lower": r["accuracy"]["lower"],
                   "passed": r["accuracy"]["lower"] > threshold}
               for s, r in (c.get("per_train_seed") or {}).items()}
        out[arm] = {"passes": passes, "reference": f"base model at {passes} passes, same items and seeds",
                    "estimate": acc["estimate"], "lower": acc["lower"], "threshold": threshold,
                    "rule": "lower > threshold", "passed": acc["lower"] > threshold, "per_train_seed": per}
    return out


def _log_serving(out_dir: Path, serving: Mapping[str, Any]) -> list:
    path = out_dir / "serving.json"
    history = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    history.append(dict(serving))
    cmp._write(path, json.dumps(history, indent=1, sort_keys=True).encode())
    return history


def trackb_experiment(a: argparse.Namespace, spec: Any, ce: Any, cfg: Any, conf: Path, root: Path, top: Path, *,
                      check: Any = None, serving_factory: Any = None, client_factory: Any = None) -> int:
    """`python -m rsi.eval.compare experiment ID` for an experiment whose configuration is Track B (see
    the module docstring). `check(groups)` replaces the verification on the servers, `serving_factory(urls)`
    the adapter loading and `client_factory(urls)` the clients (tests)."""
    from rsi.pipeline import trackb
    from rsi.pipeline.evaluate import isolation_enabled
    from rsi.serve import passcheck

    tb = trackb.trackb_config(cfg)
    runs, exclude = cmp.experiment_plan(spec, root, seeds=a.seeds, arms=tuple(ce.arms))
    if getattr(spec, "formal", False) or isolation_enabled(cfg) or any(r.isolated for r in runs):
        print(f"rsi.eval.compare: experiment {spec.id} is Track B and evaluates in the eval box; the box does not "
              "verify the loop pass counts its replicas serve, so the Track B comparison is not available there",
              file=sys.stderr)
        return 1
    missing = [r for r in runs if r.status == "missing"]
    for r in runs:
        print(f"  {r.run}: {r.status}" + (f" {r.ckpt}" if r.ckpt else "") + (f" - {r.detail}" if r.detail else ""),
              file=sys.stderr)
    if missing and not a.allow_incomplete:
        print(f"rsi.eval.compare: {len(missing)} of {len(runs)} arm runs are not finished; the common set is drawn "
              "once every candidate is fixed (--allow-incomplete evaluates the finished ones)", file=sys.stderr)
        return 2
    runs = [r for r in runs if r.status != "missing"]
    if not runs:
        print("rsi.eval.compare: no arm run to evaluate", file=sys.stderr)
        return 2
    wrong = sorted({r.run for r in runs if r.base_model not in (None, cfg.base_model)})
    if wrong:
        print(f"rsi.eval.compare: runs {wrong} trained another base model than {cfg.base_model}", file=sys.stderr)
        return 1
    standard = cfg.inference.standard.to_inference_config()
    sizes = cmp._sizes(ce, cfg, {"items_per_domain": a.items_per_domain, "inference_seeds": a.inference_seeds,
                                 "suites": tuple(a.suites.split(",")) if a.suites else None})
    other = sorted({r.arm for r in runs if r.inference is not None and r.inference != standard.model_dump(mode="json")})
    # the seed names every candidate of the experiment, so both steps draw the same items
    hashes = sorted({r.served_hash for r in runs if r.status == "candidate" and r.served_hash})
    seed = cmp.common_seed({"experiment": spec.id, "base_model": cfg.base_model, "served": hashes})
    base_dir = top / seed.commitment[:16]
    per_run = {r.run: _run_trackb(root, r.run) for r in runs}
    per_arm: dict[str, Any] = {}

    def run_tb(r):
        if per_run.get(r.run) is not None:
            return per_run[r.run]
        if r.arm not in per_arm:
            per_arm[r.arm] = _arm_trackb(spec, r.arm)
        return per_arm[r.arm]

    student_urls = cmp._urls(a, cfg)
    passes = getattr(a, "teacher_passes", None)
    step = "student" if passes is None else "teacher"
    if passes is None:  # the student step
        passes, chosen, out_dir, pointer = tb.student_passes, runs, base_dir, top / "latest.json"
        urls, config, step_sizes = student_urls, standard, sizes
        arms = {n: {"control": spec.all_arms()[n].control} for n in dict.fromkeys(r.arm for r in runs)}
    else:  # the teacher step of one pass count
        chosen = [r for r in runs if run_tb(r).teacher_passes == passes]
        if not chosen:
            counts = sorted({run_tb(r).teacher_passes for r in runs})
            print(f"rsi.eval.compare: no arm of {spec.id} trains with a {passes}-pass teacher (the arms' teacher "
                  f"passes: {counts})", file=sys.stderr)
            return 1
        rtb = run_tb(chosen[0])
        raw = a.urls or ""
        urls = tuple(u.strip() for u in raw.split(",") if u.strip()) or trackb.group_urls_of(rtb, passes, student_urls)
        out_dir, pointer = base_dir / f"passes{passes}", top / f"latest-passes{passes}.json"
        config = trackb.inference_at(standard, passes)
        step_sizes = dataclasses.replace(sizes, suites=("standard",),  # the standard items only
                                         **({"retention": False} if hasattr(sizes, "retention") else {}))
        arms = {n: {"control": False, "teacher_passes": passes} for n in dict.fromkeys(r.arm for r in chosen)}
    models = cmp.experiment_models(chosen, cfg.base_model, root, a.serve_root)
    manifest = {"kind": "experiment", "experiment": spec.id, "seed_kind": "public", "seed": seed.seed,
                "complete": not missing, "missing": [r.run for r in missing], "arms": arms,
                "arms_trained_at_another_inference": other, "run_config": str(conf), "track": "B",
                "passes": passes, "step": step}
    if a.dry_run:
        print(json.dumps({"out_dir": str(out_dir), "commitment": seed.commitment, "passes": passes, "urls": list(urls),
                          "sizes": dataclasses.asdict(step_sizes), "inference": config.model_dump(mode="json"),
                          "n_excluded_prompts": len(exclude),
                          "models": [{"label": m.label, "name": m.name, **m.info} for m in models]}, indent=1))
        return 0
    def on_servers(groups):
        return passcheck.check_serving(groups, model=cfg.base_model,
                                       attestation=passcheck.load_attestation(passcheck.serving_dir(root)),
                                       probe=passcheck.http_probe)

    try:
        serving_rec = (check or on_servers)({passes: tuple(urls)})
    except passcheck.PassMismatch as e:
        print(f"rsi.eval.compare: the replicas {list(urls)} do not verifiably serve {passes} passes - {e}. Switch "
              "them with scripts/serve_trackb.sh ensure (the plan of `rsi experiment` does)", file=sys.stderr)
        return 1
    if (serving_rec.get(str(passes)) or {}).get("verified_passes") != passes:
        print(f"rsi.eval.compare: the replicas {list(urls)} were not verified at {passes} passes", file=sys.stderr)
        return 1
    history = _log_serving(out_dir, serving_rec)
    concurrency = int(os.environ.get("RSI_MAX_CONCURRENCY") or 256)
    max_loras = int(os.environ.get("RSI_MAX_LORAS") or 2)
    serving = serving_factory(urls) if serving_factory is not None else cmp.Serving(tuple(urls), cfg.base_model,
                                                                                   max_loras=max_loras)
    factory = client_factory(urls) if client_factory is not None else cmp._client_factory(tuple(urls), concurrency)
    results = cmp.run_common(models, seed=seed, exclude=exclude, sizes=step_sizes, standard=config, out_dir=out_dir,
                             serving=serving, client_factory=factory, manifest=manifest, concurrency=concurrency)
    report = cmp.build_report(json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")), results,
                              alpha=a.alpha, n_boot=a.n_boot)
    report["serving"] = history
    if step == "teacher":
        report["non_inferiority"] = non_inferiority(report, list(arms), passes,
                                                    float(cfg.promotion.resolve().efficiency_acc_margin))
    cmp._write(out_dir / "report.json", json.dumps(report, indent=1, sort_keys=True).encode())
    cmp._write(pointer, json.dumps({"dir": str(out_dir), "commitment": seed.commitment, "passes": passes,
                                    "complete": not missing}, indent=1).encode())
    head = cmp._headline(report)
    if "non_inferiority" in report:
        head["non_inferiority"] = {arm: {k: v.get(k) for k in ("passes", "estimate", "lower", "threshold", "passed")}
                                   for arm, v in report["non_inferiority"].items()}
    print(json.dumps(head, indent=1))
    return 0
