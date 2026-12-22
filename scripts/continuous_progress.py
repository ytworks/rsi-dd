"""Read-only host status for the continuous MedChem services. Standard library only."""

import argparse
import json
import math
import shutil
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import continuous_audit
    import continuous_telemetry as telemetry
else:
    from scripts import continuous_audit
    from scripts import continuous_telemetry as telemetry

from rsi.continuous.experiments import has_strategy_evidence
from rsi.continuous.serving import export_ready
from scripts.continuous_reader import ledger_reader


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _score(root, g, key):
    """Only attribute a completed assessment to the exact committed model."""
    report = root / "reports" / "continuous" / f"gate-{g:09d}.json"
    done = _read(report)
    pending = _read(report.with_suffix(".progress"))
    if done and done.get("key") == key:
        details = _read(root / "reports/diagnostics" / report.name)
        if details and all(
            details.get(k) == done.get(k)
            for k in ("key", "generation", "suite_id", "model_id")
        ):
            done["diagnostics"] = details["summary"]
        return {"status": "scored", **done}
    if done or pending.get("key", key) != key:
        return {"status": "mismatch"}
    if pending:
        return pending
    return {"status": "pending"}


def _forecasts(root, gates):
    """Supplemental forecasts do not contribute to best model or gate lag."""
    directory = root / "reports" / "forecast-v1"
    if (
        not directory.is_dir()
        and not (root.parent.parent / "private/forecast-v1").is_dir()
    ):
        return {}
    reports = []
    status = _read(directory / "status.json")
    for path in sorted(directory.glob("[0-9]*.json")):
        report = _read(path)
        g = report.get("generation")
        if (
            type(g) is not int
            or not 0 <= g < len(gates)
            or path.name != f"{g:09d}.json"
            or report.get("role") != "forecast-v1"
            or report.get("key") != gates[g]["training"].get("key")
            or not report.get("suite_id")
            or (g and (not reports or report["suite_id"] != reports[0]["suite_id"]))
        ):
            status = {"status": "mismatch"}
            continue
        reports.append(report)
    done = {r["generation"] for r in reports}
    partial = {}
    if type(status.get("generation")) is int:
        gen = status["generation"]
        if gen in done:
            status = {}
        elif not 0 <= gen < len(gates) or status.get("key") != gates[gen][
            "training"
        ].get("key"):
            status = {"status": "mismatch"}
    for path in (directory / "progress").glob("*.json"):
        job = _read(path)
        g = job.get("generation")
        if type(g) is not int or g in done:
            continue
        if (
            not 0 <= g < len(gates)
            or path.name != f"{g:09d}.json"
            or job.get("role") != "forecast-v1"
            or job.get("key") != gates[g]["training"].get("key")
            or not job.get("model_id")
            or not job.get("suite_id")
            or (reports and reports[0]["suite_id"] != job["suite_id"])
            or not 0 <= job.get("completed", -1) <= job.get("total", 0)
        ):
            status = {"status": "mismatch"}
            continue
        if status.get("generation") == g:
            status = {**job, **status}
        else:
            partial[str(g)] = job
    missing = {}
    for gate in gates:
        g = gate["generation"]
        if g in done or g == status.get("generation") or str(g) in partial:
            continue
        key = gate["training"].get("key")
        if gate["evaluation"]["status"] != "scored":
            reason = "gate_pending"
        elif key and export_ready(root / "ckpt/.forecast-cache" / key):
            reason = "staged"
        elif not g or (key and export_ready(root / "ckpt" / key)):
            reason = "pending"
        elif (root / "archive-lora" / f"G{g:09d}" / "manifest.json").is_file():
            reason = "restore_pending"
        else:
            reason = "missing"
        missing[str(g)] = reason
    return {
        "reports": reports,
        "progress": status,
        "missing": missing,
        "partial": partial,
    }


def _replicas(root):
    replicas = []
    for path in sorted((root / "incoming").glob("[0-4]")):
        counter = _read(path / "counter.json")
        batch = _read(path / "progress.json")
        latest = _read(path / "last.json")
        if not (counter or latest or batch):
            continue
        replicas.append(
            {
                "gpu": int(path.name),
                "queued": sum(1 for _ in (path / "ready").glob("*.json")),
                "counter": counter,
                "batch": batch,
                "latest": latest,
            }
        )
    return replicas


def _routing(root, current, replicas):
    """Join model fingerprints to committed step numbers; never read answers."""
    directory = root / "incoming/champions"
    registry = _read(directory / "registry.json")
    educators = _read(directory / "educators.json")
    inflight = _read(directory / "selection-progress.json")
    parallel = _read(directory / "parallel.pins.json")
    registry.pop("scores", None)
    registry.pop("confirm_scores", None)
    registry.pop("forms", None)
    registry.pop("probe_history", None)
    general = registry.get("general", "M0")
    if registry or educators:
        registry["general"] = general
        for name in ("teaching", "curriculum"):
            registry[name] = educators.get(
                name, "M0" if "family_teachers" in registry else general
            )
    keys = {
        general,
        registry.get("candidate"),
        inflight.get("key"),
        registry.get("queued"),
        *registry.get("specialists", {}).values(),
        *registry.get("family_teachers", {}).values(),
        *(x["key"] for x in registry.get("review_bank", {}).values()),
        registry.get("teaching"),
        registry.get("curriculum"),
    }
    for replica in replicas:
        pool = replica["batch"].get("pool", {})
        keys.add(pool.get("last_key"))
        keys.add(pool.get("student"))
        keys.update(pool.get("active", {}))
    end = current.get("step", 0)
    steps = {"M0": 0}
    if current.get("latest"):
        steps[current["latest"]] = end
    ledger = root / "state/ledger.db"
    pending = keys - set(steps) - {None}
    if pending and ledger.is_file():
        try:
            placeholders = ",".join("?" for _ in pending)
            with ledger_reader(ledger, timeout=0.05) as db:
                rows = db.execute(
                    f"SELECT key, step FROM steps WHERE key IN ({placeholders}) AND step <= ?",
                    (*pending, end),
                ).fetchall()
            steps.update(rows)
        except (sqlite3.Error, OSError):
            pass  # A missing admission record is not the current model.
    for replica in replicas:
        pool = replica["batch"].get("pool")
        if pool is None:
            continue
        active = [steps.get(k) for k, n in pool.get("active", {}).items() if n]
        oldest = min(active) if active and None not in active else None
        last = steps.get(pool.get("last_key"))
        replica["admission"] = {
            "last_step": last,
            "last_lag": end - last if last is not None else None,
            "oldest_step": oldest,
            "oldest_lag": end - oldest if oldest is not None else None,
            "requests": sum(pool.get("active", {}).values()),
            "waiting": pool.get("waiting", 0),
        }
        if pool.get("student"):
            student = steps.get(pool["student"])
            replica["admission"].update(
                student_step=student,
                student_lag=end - student if student is not None else None,
            )
    work = root / "incoming/work"
    outstanding = (
        {
            kind: sum(1 for _ in (work / kind).glob("*.json"))
            for kind in ("question", "rescue", "blind", "review", "historical")
        }
        if work.is_dir()
        else None
    )
    return {
        "steps": steps,
        "champions": registry,
        "inflight": inflight,
        "parallel": {
            k: parallel[k] for k in ("step", "ready", "started", "key") if k in parallel
        },
        "parallel_cells": len(_read(directory / "parallel-cells.json"))
        if parallel
        else 0,
        "outstanding": outstanding,
    }


def _add_mix(totals, step, metrics):
    """Only per-step metrics are increments. Ledger counts already span a generation."""
    mix = metrics["mix"]
    if not totals["mix_updates"]:
        totals["mix_start"] = step
    totals["mix_updates"] += 1
    totals["transfer"] += len(mix["transfer_topics"])
    weight = metrics["trace_weight"]
    if not 0 <= weight <= 1:
        raise ValueError("invalid trace weight")
    totals["trace_weight"] += weight
    for field in (
        "historical_reviews",
        "historical_blind",
        "blind_examples",
        "blind_references",
    ):
        count = mix.get(field, 0)
        if type(count) is not int or count < 0:
            raise ValueError("invalid example count")
        totals[field] += count
        if count:
            totals["last_" + field] = step
    if mix.get("historical_blind", 0) > min(
        mix.get("historical_reviews", 0), mix.get("blind_examples", 0)
    ):
        raise ValueError("invalid historical overlap")


def _mix_history(state, current):
    """Stream the announced prefix without retaining any samples or writing a cache."""
    ledger = state / "ledger.db"
    end = current.get("step", 0)
    if not end or not ledger.is_file():
        return None
    total = Counter()
    dedicated = Counter()
    last, latest = 0, "M0"
    try:
        with ledger_reader(ledger, timeout=0.05) as db:
            rows = db.execute(
                "SELECT step, key, body FROM steps WHERE step <= ? ORDER BY step",
                (end,),
            )
            for step, key, body in rows:
                if step != last + 1:
                    return None
                record = json.loads(body)
                metrics = record["metrics"]
                if (
                    record.get("key", key) != key
                    or record.get("parent", latest) != latest
                    or record.get("step", step) != step
                    or metrics.get("step", step) != step
                ):
                    return None
                last, latest = step, key
                if not metrics.get("mix"):
                    continue  # Older updates, including restored batches.
                _add_mix(total, step, metrics)
                if metrics["mix"].get("dedicated_queues") is True:
                    _add_mix(dedicated, step, metrics)
        if last != end or latest != current["latest"] or not total:
            return None
        return {"all": dict(total), "dedicated": dict(dedicated)}
    except (sqlite3.Error, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


_STRUCTURED = (
    ("structured_forecast_examples", "予測", "例"),
    ("structured_thinking_examples", "うち思考付き", "例"),
    ("structured_thinking_tokens", "思考（終了記号を除く）", "トークン"),
    ("structured_partial_examples", "部分教材", "例"),
)
_NARRATIVE = (
    ("narrative_distilled", "適用", "例"),
    ("narrative_teacher_positions", "KL計算", "位置"),
    ("narrative_context_fallback", "教師の入力長超過で蒸留を省略", "例"),
    ("narrative_oom_fallback", "メモリ不足で蒸留を省略", "例"),
    ("narrative_unmapped", "トークンの対応が不明で回答のみ", "例"),
    ("narrative_prompt_too_long", "入力長超過で回答のみ", "例"),
)
_NATIVE = (
    ("pair_examples", "結果比較", "例"),
    ("pair_tokens", "比較した推論", "トークン"),
    ("kd_examples", "同一入力の蒸留", "例"),
    ("kd_tokens", "蒸留した推論", "トークン"),
    ("kd_same_weights", "同じ重みで除外", "例"),
    ("kd_unavailable", "教師未取得", "例"),
    ("pair_oom_fallback", "比較のメモリ不足", "例"),
    ("kd_oom_fallback", "蒸留のメモリ不足", "例"),
)
_TRACE_PARTS = (
    ("prose", "説明文"),
    ("step", "検証済みの事実"),
    ("protocol", "書式・終了記号"),
)
_TRACE_COUNTS = tuple(k for k, _, _ in _STRUCTURED + _NARRATIVE + _NATIVE) + tuple(
    f"trace_{part}_tokens" for part, _ in _TRACE_PARTS
)
_TRACE_CONTRIBUTIONS = tuple(
    f"trace_{part}_{key}" for part, _ in _TRACE_PARTS for key in ("weight", "loss")
) + ("pair_weight", "kd_weight", "pair_loss", "kd_loss")


def _trace_metrics(metrics):
    """Use reported increments only. Per-example details repeat these values."""
    measured = {}
    for key in _TRACE_COUNTS:
        value = metrics.get(key)
        if type(value) is int and value >= 0:
            measured[key] = value
    for key in _TRACE_CONTRIBUTIONS:
        value = metrics.get(key)
        if type(value) in (int, float) and math.isfinite(value):
            measured[key] = value
    return measured


def _generation_reasoning(state, current):
    """Sum actual training targets through the last announced checkpoint only."""
    ledger = state / "ledger.db"
    fields = (
        "thinking_examples",
        "base_thinking_examples",
        "thinking_tokens",
        "answer_tokens",
        "discarded_turns",
        "branch_examples",
    )
    try:
        end = current.get("step", 0)
        if not end or not ledger.is_file():
            return None
        within = current.get("within", 0)
        generation = current["completed"] + int(within > 0)
        # At a boundary the next generation has no examples yet. Show the
        # completed generation and use its predecessor for the indexed lower bound.
        start = end - within if within else 0
        if not within and generation > 1:
            start = _read(state / "generations" / f"{generation - 1:09d}.json")["step"]
        with ledger_reader(ledger, timeout=0.05) as db:
            rows = db.execute(
                "SELECT step, key, body FROM steps "
                "WHERE generation = ? AND step > ? AND step <= ? ORDER BY step",
                (generation, start, end),
            ).fetchall()
        if not rows or len(rows) != end - start or rows[-1][1] != current["latest"]:
            return None
        totals = Counter()
        trace_updates = Counter()
        first = None
        for step, key, body in rows:
            record = json.loads(body)
            metrics = record["metrics"]
            if (
                record.get("key", key) != key
                or record.get("step", step) != step
                or metrics.get("step", step) != step
            ):
                return None
            if not metrics.get("loss_profile"):
                continue
            if any(type(metrics[k]) is not int or metrics[k] < 0 for k in fields):
                return None
            if metrics["base_thinking_examples"] > metrics["thinking_examples"]:
                return None
            first = first or step
            totals["updates"] += 1
            totals.update({k: metrics[k] for k in fields})
            measured = _trace_metrics(metrics)
            totals.update(measured)
            trace_updates.update(measured.keys())
            if metrics.get("mix"):
                _add_mix(totals, step, metrics)
        if first is None:
            return None
        return {
            "generation": generation,
            "first_step": first,
            "last_step": end,
            "other_thinking_examples": totals["thinking_examples"]
            - totals["base_thinking_examples"],
            **({"trace_metric_updates": dict(trace_updates)} if trace_updates else {}),
            **totals,
        }
    except (
        sqlite3.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
    ):
        # The read-only report must remain usable while the writer is busy.
        return None


def _storage(root, retention, requested, now):
    directory = root / "ckpt"
    try:
        free = shutil.disk_usage(directory if directory.exists() else root).free
    except OSError:
        free = None
    # Compare the whole directory after reclamation, never the amount written
    # per update. A restart may leave a long gap with no training.
    start = max(requested, now - 86400)
    samples = {
        item["time"]: item["retained_bytes"] + item.get("archive_bytes", 0)
        for item in retention.get("history", [])
        if start <= item.get("time", -1) <= now and item.get("retained_bytes", -1) >= 0
    }
    elapsed = max(samples) - min(samples) if samples else 0
    # The cleaner reports every minute. Do not project current free space
    # from measurements that have missed three reporting intervals.
    stale = bool(samples) and now - max(samples) > 180
    rate = days = None
    if elapsed >= 3600 and not stale:
        growth = samples[max(samples)] - samples[min(samples)]
        rate = growth * 86400 / elapsed / 2**30
        if rate > 0 and free is not None:
            days = free / 2**30 / rate
    pressure = "unknown"
    if free is not None:
        pressure = "normal"
        if free < 10 * 2**30 or (days is not None and days < 1):
            pressure = "critical"
        elif free < 50 * 2**30 or (days is not None and days < 3):
            pressure = "warning"
    return {
        "free_gib": round(free / 2**30, 1) if free is not None else None,
        "sample_count": len(samples),
        "elapsed_s": elapsed,
        "stale": stale,
        "gib_per_day": rate,
        "days_remaining": days,
        "pressure": pressure,
    }


def _trial_budget(root, current, rollout):
    """Mirror trial_request's accounting without scheduling a job."""
    policy = _read(root / "state/policy.json").get("meta", {})
    fraction = policy.get("fraction", 0)
    if not 0 < fraction < 1 or "min_gpu_hours" not in policy:
        return {}
    regular = current.get("gpu_seconds", 0) + rollout.get("gpu_seconds", 0)
    spent = _read(root / "meta/cost.json").get("spent", 0)
    available = regular * fraction / (1 - fraction) - spent
    result = {
        "available_gpu_hours": available / 3600,
        "min_gpu_hours": policy["min_gpu_hours"],
    }
    if current.get("recipe", {}).get("enhanced"):
        roles = ("teaching", "curriculum", "strategy")
        last = _read(root / "meta/cost.json").get("last_role", "strategy")
        role = roles[(roles.index(last) + 1) % 3] if last in roles else "strategy"
        decision = _read(root / "meta/decision.json")
        if current.get("strategy_origin") or (
            current["recipe"].get("learning_v3")
            and decision.get("status") == "shortlisted"
        ):
            role = "strategy"
        plan = telemetry.trial_plan(current, decision, role, policy)
        result.update(
            min_gpu_hours=plan["hours"],
            estimate_hours=plan.get("estimate_hours"),
            steps=plan["steps"],
            role=role,
        )
    drain = _read(root / "meta/drain.json")
    if _read(root / "meta/active.json"):
        result["status"] = "active"
    elif drain:
        result["status"] = "drain"
        result["acknowledged"] = sum(
            _read(root / f"incoming/{i}/drained.json") == drain for i in (3, 4)
        )
    elif paused := _read(root / "meta/paused.json"):
        result.update(
            status="paused",
            role=paused.get("role", "strategy"),
            steps=paused.get("steps", result.get("steps")),
            estimate_hours=paused.get("estimate_hours"),
            parent=paused.get("key"),
            min_gpu_hours=policy["min_gpu_hours"],
        )
    else:
        result["status"] = "idle"
    if result["status"] in ("active", "drain"):
        request = _read(root / "meta/request.json")
        if request.get("trial_id"):
            result.update(
                role=request.get("role", "strategy"),
                steps=request.get("steps", result.get("steps")),
                estimate_hours=request.get("estimate_hours"),
            )
    return result


def snapshot(root, now=None):
    root = Path(root)
    now = time.time() if now is None else now
    state = root / "state"
    command = _read(state / "command.json")
    current = _read(state / "current.json")
    branch = _read(state / "branch.json")
    served = _read(root / "serve" / "latest.json")
    status = _read(state / "status.json")
    supervisor = _read(root / "supervisor.json")
    if supervisor.get("epoch") != command.get("epoch"):
        supervisor = {}
    pulse = _read(state / "heartbeat.json").get("time")
    age = round(now - pulse) if pulse else None
    target = current.get("target")
    completed = current.get("completed", 0)
    stage = status.get("stage", "starting")
    stopped = (state / "stop").exists()
    if status.get("time", 0) < command.get("requested", 0) and not stopped:
        # Prior process may still have a fresh heartbeat during manual restart.
        health = "starting"
        stage = "starting"
    elif stage == "stopped":
        health = "stopped" if stopped or status.get("manual") else "finished"
        if (
            health == "finished"
            and branch.get("arm") == "E10"
            and branch.get("updates") == 2
        ):
            tip = {"step": current.get("step"), "key": current.get("latest")}
            if not supervisor.get("stopped"):
                health = "exporting"
                stage = "exporting"
            elif (
                "export_error" in supervisor
                or supervisor.get("exported") != tip
                or any(served.get(k) != v for k, v in tip.items())
            ):
                health = "export_failed"
    elif stopped and supervisor.get("stopped"):
        health = "stopped"
    elif stopped:
        health = "stopping" if age is not None and age <= 60 else "stop_requested"
    elif stage == "recovering":
        health = "recovering"
    elif age is None:
        health = "starting" if command else "unknown"
    elif age > 60:
        health = "stale"
    else:
        health = "running"
    gates = []
    contiguous = 0
    best = None
    suite = None
    for g in range(completed + 1):
        record = (
            _read(state / "generations" / f"{g:09d}.json")
            if g
            else {"key": "M0", "step": 0}
        )
        score = _score(root, g, record.get("key"))
        steer = _read(root / "reports" / "steer" / f"steer-{g:09d}.json")
        gates.append(
            {
                "generation": g,
                "training": record,
                "evaluation": score,
                "steer": steer.get("stats")
                if steer.get("key") == record.get("key")
                else None,
            }
        )
        if score["status"] == "scored":
            if g == contiguous + 1:
                contiguous = g
            if suite is None:
                suite = score.get("suite_id")
            if score.get("suite_id") == suite:
                credit = score["stats"]["credit"]
                if best is None or credit > best["credit"]:
                    best = {"generation": g, "credit": credit, "key": score["key"]}
    finals = []
    evaluating = []
    for role in ("steer", "sealed", "l2_holdout"):
        for path in sorted(
            (root / "reports" / "continuous").glob(role + "-*.progress")
        ):
            item = _read(path)
            if item:
                evaluating.append({**item, "role": role})
    for role in ("sealed", "l2_holdout"):
        for path in sorted((root / "reports" / "continuous").glob(role + "-*.json")):
            report = _read(path)
            if report:
                finals.append(report)
    replicas = _replicas(root)
    costs = Counter()
    totals = Counter()
    for replica in replicas:
        counter = replica["counter"]
        for k in ("calls", "tokens", "gpu_seconds"):
            costs[k] += counter.get(k, 0)
        totals.update(counter.get("counts", {}))
    active_gen = completed + 1 if current.get("within") or target != completed else None
    retention = _read(root / "retention.json")
    storage = _storage(root, retention, command.get("requested", 0), now)
    stopped_run = health in {"finished", "stopped", "export_failed"}
    marker = _read(state / "assessing.json")
    assessing = bool(
        marker
        and marker.get("step") == current.get("step")
        and 0 <= now - marker.get("time", 0) < 60
    )
    forecast = {} if branch else _forecasts(root, gates)
    if stopped_run:
        storage = _storage(root, {}, now, now)
        storage["paused"] = True
        stage = "stopped"
        if not assessing:
            for progress in [
                *(g["evaluation"] for g in gates),
                *evaluating,
                forecast.get("progress", {}),
            ]:
                if progress.get("status") == "measuring":
                    progress["status"] = "interrupted"
        if (state / "ledger.db").exists():
            if not __package__:
                sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from scripts.continuous_cache import ERRORS, committed, protected
            from scripts.continuous_restore_check import check

            try:
                last, rows, pins = committed(root.resolve())
                protected(root, pins)
                retention.update(
                    resume_inventory=check(root),
                    through=last["step"],
                    remaining=len(rows),
                    boundaries=sorted(r["generation"] for r in rows if r["ended"]),
                    retained_bytes=sum(
                        p.lstat().st_blocks * 512
                        for p in (root / "ckpt").rglob("*")
                        if p.is_file()
                    ),
                    pinned_steps=sorted(
                        r["step"]
                        for r in rows
                        if r["key"] in pins or r["step"] >= last["step"] - 1
                    ),
                )
            except (*ERRORS, IndexError):
                retention["verification_failed"] = True
    return {
        "time": now,
        "health": health,
        "assessing": assessing,
        "branch": branch,
        "strategy_configured": current.get("strategy_configured"),
        "strategy_applied": current.get("strategy_applied"),
        "curriculum_steps": current.get("trial_cursor", {}).get("curriculum_steps"),
        "stage": stage,
        "heartbeat_age_s": age,
        "stop_requested": stopped,
        "status": status,
        "supervisor": supervisor,
        "step": current.get("step", 0),
        "completed": completed,
        "target": target,
        "generation": active_gen,
        "within": current.get("within", 0),
        "limit": current.get("limit"),
        "latest": current.get("latest", "M0"),
        "updated": current.get("updated"),
        "counts": current.get("counts", {}),
        "totals": current.get("totals", {}),
        "train_gpu_seconds": current.get("gpu_seconds", 0),
        "metrics": current.get("metrics", {}),
        "utilization": telemetry.utilization(root, now),
        "training_audit": continuous_audit.snapshot(root, current)
        if current.get("recipe", {}).get("enhanced")
        else None,
        "generation_reasoning": _generation_reasoning(state, current),
        "mix_history": _mix_history(state, current),
        "recipe": current.get("recipe", {}),
        "last_trial": current.get("last_trial", 0),
        "served": served,
        "serve_error": _read(root / "serve" / "error.json"),
        "routing": _routing(root, current, replicas),
        "replicas": replicas,
        "rollout_cost": dict(costs),
        "rollout_counts": dict(totals),
        "queued": sum(r["queued"] for r in replicas),
        "gates": gates,
        "forecast": forecast,
        "eval_lag": completed - contiguous,
        "best": best,
        "finals": finals,
        "evaluating": evaluating,
        "trial_budget": _trial_budget(root, current, costs),
        "meta": {
            k: _read(root / "meta" / (k + ".json"))
            for k in ("request", "progress", "decision", "role-decision")
        },
        "free_gib": storage["free_gib"],
        "storage": storage,
        "retention": retention,
        "private_hub": _read(root / "private-hub/status.json"),
    }


def _name(g):
    return f"G{g}" if g else "M0"


def _when(stamp):
    if not stamp:
        return "記録なし"
    return datetime.fromtimestamp(stamp, timezone(timedelta(hours=9))).strftime(
        "%m/%d %H:%M:%S JST"
    )


def _credit(credit):
    return f"{credit * 100:.2f}" if credit is not None else "—"


def _percent(rate):
    return f"{rate:.2%}" if rate is not None else "—"


def _storage_lines(storage, retention):
    free = storage["free_gib"]
    rate = storage["gib_per_day"]
    days = storage["days_remaining"]
    label = {
        "normal": "保存先",
        "unknown": "保存先",
        "warning": "容量注意",
        "critical": "容量逼迫",
    }[storage["pressure"]]
    available = f"{free:,.1f} GiB" if free is not None else "未確認"
    if storage.get("paused"):
        pace = "学習停止中のため算出対象外"
    elif storage["stale"]:
        pace = "未確認（回収後の計測が3分以上更新されていません）"
    elif rate is None:
        pace = "計測待ち（1時間以上の記録が必要）"
    else:
        pace = f"{rate:+,.2f} GiB/日（直近 {storage['elapsed_s'] / 3600:.1f} 時間）"
    remaining = f"約 {days:,.2f} 日" if days is not None else "未算出"
    lines = [
        f"{label}  空き {available}  回収後の増減 {pace}  残り {remaining}（チェックポイントと世代末LoRA）"
    ]
    if not retention:
        lines.append("チェックポイント回収  記録なし")
        return lines

    def gib(key):
        return f"{retention[key] / 2**30:,.2f} GiB" if key in retention else "未計測"

    boundaries = "・".join(_name(g) for g in retention.get("boundaries", []))
    if "boundaries" not in retention:
        boundaries = "未確認"
    lines.append(
        f"直近の回収 {retention.get('removed', '—')} 件（{gib('removed_bytes')}）  "
        f"累計 {retention.get('total_removed', '—')} 件（{gib('total_bytes')}）  "
        f"残存 {retention.get('remaining', '—')} 件（{gib('retained_bytes')}）"
    )
    errors = retention.get("errors", 0)
    warning = f"  注意・回収エラー {errors} 件" if errors else ""
    lines.append(
        f"保護中の世代末  {boundaries or 'なし'}  記録 {_when(retention.get('time'))}{warning}"
    )
    if "archive_count" in retention:
        latest = retention.get("archive_latest")
        pending = "・".join(_name(g) for g in retention.get("archive_pending", []))
        lines.append(
            f"永久保存LoRA  {retention['archive_count']} 世代（{gib('archive_bytes')}）"
            f"  最新 {_name(latest) if latest else 'なし'}  保存待ち {pending or 'なし'}"
            f"  保存エラー {retention.get('archive_errors', 0)} 件"
        )
    return lines


def _hub_lines(status, now):
    if not status:
        return []
    state = {
        "waiting_for_login": "本人認証待ち",
        "waiting_for_score": "採点待ち",
        "uploading": "転送中",
        "published": "非公開・照合済み",
        "retry": "再試行待ち",
    }.get(status.get("state"), "未確認")
    detail = ""
    for field, title in (("candidate", "保存済み最高"), ("published", "登録済み")):
        item = status.get(field)
        if item:
            detail += f"  {title} G{item['generation']} {item['score']:.2f} 点"
    if status.get("error"):
        detail += f"  {status['error']}"
    if now - status.get("time", 0) > 300:
        detail += "  監視更新が5分以上途絶"
    return [f"HF非公開登録  {state}{detail}  記録 {_when(status.get('time'))}"]


def _difference(comparison):
    if not comparison:
        return "—"
    return f"{100 * comparison['delta']:+.2f}"


def _counts(c, mix=None):
    text = "  ".join(
        f"{label} {c.get(key, 0)}"
        for key, label in (
            ("reference", "実測正解"),
            ("self", "自己解答"),
            ("proposal", "出題"),
            ("revision", "修正"),
            ("review", "復習"),
        )
    )
    if mix and "historical_reviews" in mix:
        past = mix["historical_reviews"]
        ordinary = c.get("review", 0) - past
        if ordinary >= 0:
            text += f"（通常 {ordinary}・過去教師 {past}）"
    return text


def _mix_line(label, totals):
    def recent(key):
        step = totals.get("last_" + key)
        return f"通算{step}" if step else "なし"

    return (
        f"  {label}  通算{totals['mix_start']}から {totals['mix_updates']} 更新  "
        f"応用 {totals['transfer']}  独立予測の正解 {totals['blind_examples']}  "
        f"予測失敗後の実測値 {totals['blind_references']}  過去教師の復習 {totals['historical_reviews']}  "
        f"うち独立予測と重複 {totals['historical_blind']}  "
        f"平均思考損失配分 {totals['trace_weight'] / totals['mix_updates']:.2%}  "
        f"直近投入  独立予測の正解 {recent('blind_examples')}  "
        f"予測失敗後の実測値 {recent('blind_references')}  過去教師 {recent('historical_reviews')}"
    )


def _inference_stats(stats, *, show_truncated):
    # Token means have different denominators. A server reporting zero
    # reasoning tokens differs from one omitting usage details altogether.
    total = stats.get("tokens")
    reported = stats.get("reasoning_reported")
    reasoning = stats.get("reasoning_tokens") if reported else None
    generated = f"{total:,.1f} トークン" if total is not None else "未測定"
    thought = f"{reasoning:,.1f} トークン" if reasoning is not None else "未測定"
    coverage = reported if reported is not None else "不明"
    line = (
        f"平均総生成 {generated}  平均推論 {thought}（報告 {coverage}/{stats['responses']}）"
        f"  形式不正 {_percent(stats.get('invalid'))}"
    )
    if show_truncated:
        line += f"  打切率 {_percent(stats.get('truncated'))}"
    return line


def _forecast_lines(forecast, brief):
    if not forecast:
        return []
    lines = ["追加の未知値予測（既存の576回答と別集計、各出典1回答）"]
    reports = forecast["reports"]
    for r in reports:
        if brief and r["generation"] and r is not reports[-1]:
            continue
        stats = r["stats"]
        n = stats["responses"]
        delta = r.get("vs_m0")
        comparison = ""
        if delta and "delta" in delta:
            comparison = (
                f"  M0差 {_difference(delta)} 点"
                f"（95%区間 {100 * delta['lower']:+.2f}〜{100 * delta['upper']:+.2f} 点）"
            )
        lines.append(
            f"  {_name(r['generation'])}  {stats['clusters']} 出典  予測点 {_credit(stats['blind_credit'])}  "
            f"完全正解 {round(n * stats['exact'])}/{n}{comparison}"
        )
        if not brief:
            lines.append("    " + _inference_stats(stats, show_truncated=True))
            lines.append(
                "    "
                + "  ".join(
                    f"{label} {_credit(r['topics'][topic]['primary_credit'])}"
                    for topic, label in (
                        ("ordering", "順位"),
                        ("subset", "集合選択"),
                        ("classification", "二値分類"),
                        ("estimation", "数値推定"),
                    )
                )
            )
    labels = {
        "gate_pending": "通常評価待ち",
        "pending": "未実施",
        "staged": "復元済み・待機",
        "restore_pending": "保存LoRAから復元待ち",
        "missing": "復元元未確認",
    }
    for g, reason in forecast.get("missing", {}).items():
        lines.append(f"  {_name(int(g))} 未測定  {labels[reason]}")
    for g, job in sorted(
        forecast.get("partial", {}).items(), key=lambda pair: int(pair[0])
    ):
        lines.append(
            f"  {_name(int(g))} 採点途中・待機  {job['completed']}/{job['total']} 回答"
        )
    p = forecast["progress"]
    if p:
        label = {
            "measuring": "採点中",
            "interrupted": "中断",
            "retry": "再試行待ち",
            "unavailable": "追加出典の準備待ち",
            "mismatch": "重みまたは評価条件の不一致",
        }.get(p.get("status"), "未確認")
        name = _name(p["generation"]) if "generation" in p else ""
        count = f" {p['completed']}/{p['total']} 回答" if "completed" in p else ""
        lines.append(f"  {name} {label}{count}")
    return lines


def _trace_lines(metrics, label):
    """Component positions include end_message. KL covers a subset of prose."""
    measured = _trace_metrics(metrics)
    updates = metrics.get("trace_metric_updates", {})
    if updates:
        label += "（記録分）"
    lines = []

    def counts(title, fields):
        items = [
            f"{name} {measured[key]:,} {unit}"
            for key, name, unit in fields
            if key in measured
        ]
        if items:
            lines.append(f"  {label} {title}  " + "  ".join(items))

    counts("推論の学習内訳（併用あり）", _NATIVE)
    for component, title in (("pair", "結果比較"), ("kd", "同一入力の蒸留")):
        key = component + "_weight"
        if key in measured:
            share = measured[key] / updates.get(key, 1)
            lines.append(f"  {label} {title}の損失配分（記録更新の平均） {share:.2%}")
    counts("構造化した推論の教材", _STRUCTURED)
    parts = []
    for part, name in _TRACE_PARTS:
        prefix = f"trace_{part}_"
        terms = []
        if prefix + "tokens" in measured:
            terms.append(f"{measured[prefix + 'tokens']:,} トークン")
        for field, title, fmt in (
            ("weight", "損失配分", ".2%"),
            ("loss", "損失寄与", ".5g"),
        ):
            key = prefix + field
            if key in measured:
                # These are contributions to a batch objective. Never present
                # a sum of percentages as one update's loss allocation.
                value = measured[key] / updates.get(key, 1)
                terms.append(f"{title} {value:{fmt}}")
        if terms:
            parts.append(name + " " + "・".join(terms))
    if parts:
        note = "終了記号を含む"
        if updates and any(key in measured for key in _TRACE_CONTRIBUTIONS):
            note += "。損失配分と寄与は各指標を記録した更新の平均"
        lines.append(f"  {label} 構造化した思考の内訳（{note}）  " + "  ".join(parts))
    counts("説明文の自己蒸留", _NARRATIVE)
    return lines


def _latest_update(metrics):
    parts = []
    if metrics.get("loss_profile") is not None:
        parts.append(f"損失設定 {metrics['loss_profile']}")
    for key, name in (
        ("thinking_examples", "思考学習"),
        ("branch_examples", "推論開始の学習"),
    ):
        if metrics.get(key) is not None:
            n = metrics.get("examples")
            denominator = f"/{n}" if n is not None else ""
            parts.append(f"{name} {metrics[key]}{denominator} 例")
    for key, name in (("thinking_tokens", "思考"), ("answer_tokens", "回答")):
        if metrics.get(key) is not None:
            parts.append(f"{name} {metrics[key]:,} トークン")
    if metrics.get("lr") is not None:
        parts.append(f"学習率 {metrics['lr']:g}")
    if metrics.get("trace_weight") is not None:
        parts.append(f"思考への損失配分 {metrics['trace_weight']:.2%}")
        for key, name in (("objective", "目的関数"), ("targets", "LoRA")):
            if metrics.get(key) is not None:
                parts.append(f"{name} {metrics[key]}")
    return "  ".join(parts)


def _evaluation(row):
    ev = row["evaluation"]
    g = row["generation"]
    label = _name(g)
    state = ev["status"]
    if state == "scored":
        stats = ev["stats"]
        n = stats["responses"]
        return (
            f"{label:<6} {_credit(stats['credit']):>6}   {_percent(stats['exact']):>7} "
            f"({round(n * stats['exact'])}/{n})  "
            f"{_difference(ev.get('delta') if g else None):>6}  {_difference(ev.get('vs_previous')):>6}  "
            f"{_credit(stats.get('blind_credit')):>6}  {_percent(stats.get('truncated')):>7}"
        )
    name = {
        "pending": "評価待ち",
        "mismatch": "重みID不一致",
        "retry": "再試行待ち",
        "measuring": "評価中",
        "interrupted": "中断",
    }.get(state, state)
    counts = f"  {ev['completed']}/{ev['total']} 回答" if "completed" in ev else ""
    target = (
        " M0の比較基準を測定中"
        if g and state == "measuring" and ev.get("model") == "M0"
        else ""
    )
    failure = (
        f"  {ev.get('reason', '')}  再試行 {ev.get('attempts', 0)} 回"
        if state == "retry"
        else ""
    )
    return f"{label:<6} 未測定  {name}{counts}{target}{failure}"


SKILLS = {
    "structure": "構造",
    "rationale": "根拠",
    "ranking": "順位",
    "prediction": "物性",
}


def _champion_lines(routing):
    registry = routing.get("champions")
    if not registry:
        return []

    def model(key):
        if not key:
            return "なし"
        if key == "M0":
            return key
        step = routing["steps"].get(key)
        return f"通算{step}" if step is not None else f"{key[:10]}（更新番号未確認）"

    general = registry["general"]
    stage = {
        "full": "64問の比較",
        "retest": "追加シードで再比較",
        "probe": "候補診断",
        "idle": "候補待ち",
        "confirm": "形式別の別出典で再確認",
        "ablation": "描画・文字対照試験",
    }.get(registry.get("stage"), "準備")
    lines = [
        f"教師選抜（train_dev、独立評価の対象外）  {stage}  候補 {model(registry.get('candidate'))}  比較待ち {model(registry.get('queued'))}",
        f"  総合 {model(general)}  教材作成 {model(registry['curriculum'])}  解説 {model(registry['teaching'])}",
        "  分野別  "
        + "  ".join(
            f"{label} {model(registry.get('specialists', {}).get(skill, general))}"
            for skill, label in SKILLS.items()
        ),
    ]
    if gaps := registry.get("boundary_gaps"):
        lines.append("  選考への引き渡し待ち  " + "・".join(map(_name, gaps)))
    if parallel := routing.get("parallel"):
        lines.append(
            f"  GPU 2 並行診断  通算{parallel.get('step', '—')}  記録済み{routing['parallel_cells']}/16"
        )
    if (
        registry.get("waiting")
        or registry.get("boundaries")
        or registry.get("controls")
    ):
        lines.append(
            f"  比較待ち {len(registry.get('waiting', []))}  未診断の世代末 {len(registry.get('boundaries', []))}  画像対照待ち {len(registry.get('controls', []))}"
        )
    for role, decision in registry.get("role_decisions", {}).items():
        lines.append(
            f"  {role}  {decision.get('status', '未確定')}  差 {_credit(decision.get('delta'))}"
        )
    specialists = registry.get("family_teachers", {})
    if specialists:
        lines.append(
            f"  形式・題材別の確定教師 {len(specialists)}担当、異なる重み{len(set(specialists.values()))}種  "
            + "  ".join(f"{name} {model(key)}" for name, key in specialists.items())
        )
    family_result = registry.get("last_family_decision", {})
    if family_result:
        wait = family_result.get("wait_seconds")
        lines.append(
            f"  形式別判定 通算{family_result['step']}  交代 {', '.join(family_result.get('promoted', [])) or 'なし'}"
            + (f"  待ち {round(wait)}秒" if wait is not None else "")
        )
        lines.append(
            "  構造診断  "
            + "  ".join(
                f"{name} {data['n']}件 {data['errors']}"
                for name, data in family_result.get("metrics", {})
                .get("structure", {})
                .items()
            )
        )
    if registry.get("review_bank"):
        names = {
            **SKILLS,
            "analogue": "構造照合",
            "evidence": "証拠",
            "tradeoff": "複数条件",
            "physchem": "物性計算",
        }
        bank = registry["review_bank"]
        rolling = any("probe_count" in row for row in bank.values())
        if rolling:
            lines.append(
                "  定常復習の候補（診断回数・異なる出典数）  "
                + "  ".join(
                    f"{names.get(f, f)} {model(row['key'])}（{row.get('probe_count', '—')}回・{row.get('probe_sources', '—')}出典）"
                    for f, row in bank.items()
                )
            )
        lines.append(
            (
                "  復習を強化する形式（診断履歴で低下）  "
                if rolling
                else "  復習元（直近診断で低下）  "
            )
            + (
                "  ".join(
                    f"{names.get(f, f)} {model(row['key'])}"
                    for f, row in bank.items()
                    if row.get("gap", 0) > 0
                )
                or "該当なし"
            )
        )
    running = routing.get("inflight")
    if running:
        phase = {"probe": "候補診断", "full": "本比較", "retest": "再比較"}.get(
            running.get("stage"), "測定"
        )
        status = "再試行待ち " + running["error"] if running.get("error") else "測定中"
        lines.append(
            f"  {phase}  {model(running['key'])}  {running['batch']}問を{status}  開始 {_when(running['started'])}"
        )
    probe = registry.get("last_probe")
    if probe:
        lines.append(
            f"  直近の候補診断  通算{probe['step']}  {probe['n']}問  平均 {_credit(probe['credit'])} 点  完全正解率 {_percent(probe.get('exact'))}"
        )
        lines.append(
            "    "
            + _inference_stats(dict(probe, responses=probe["n"]), show_truncated=True)
        )
    decision = registry.get("last_decision")
    if decision:
        outcome = {
            "screened": "予選終了",
            "adopted": "採用",
            "retained": "現行維持",
        }.get(decision["status"], decision["status"])
        roles = "・".join(SKILLS.get(x, "総合") for x in decision.get("promoted", []))
        lines.append(
            f"  直近の選抜結果  通算{decision['step']}  {outcome}  {roles}".rstrip()
        )
    return lines


def _admission(replica):
    data = replica.get("admission")
    if not data:
        return ""
    role = {
        "planner": "出題",
        "student": "初回解答",
        "teacher": "解説",
        "selection": "教師選抜",
    }.get(replica["batch"].get("role"), "生成")

    def describe(field):
        step = data[field + "_step"]
        if step is None:
            return "未確認"
        if step == 0:
            return "M0"
        return f"通算{step}（本線差 {data[field + '_lag']} 更新）"

    oldest = describe("oldest") if data["requests"] else "なし"
    mixed = ""
    if replica["batch"].get("selecting") and role == "初回解答":
        role = "教師選抜兼初回解答"
    if "教師選抜" in role and "student_step" in data:
        mixed = "  初回解答も実行中 " + describe("student")
    return (
        f"    {role}  最終受付 {describe('last')}  実行中の最古 {oldest}"
        f"  実行中 {data['requests']} 件  受付待ち {data['waiting']} 件{mixed}"
    )


def _meta(meta):
    names = {
        "preparing": "準備",
        "proposal": "戦略の提案",
        "loading_parent": "親の重みを読込",
        "training": "試験学習",
        "screening": "候補選択",
        "confirmation": "再比較",
        "adopted": "採用",
        "unchanged": "現状維持",
        "paused": "途中保存・再開待ち",
        "insufficient": "判定材料不足",
        "shortlisted": "長期比較へ（本線保留）",
        "diagnostic": "診断専用",
        "incomplete": "未完了",
        "incumbent": "現行",
        "proposed": "モデル提案",
        "candidate": "候補",
        "parent_score": "学習前の採点",
        "restoring": "親の重みを復元",
        "material": "比較教材の生成",
        "random": "無作為",
        "proposal_has_no_effect": "訓練例と学習率に差がない",
        "arm_budget_exhausted": "比較条件・シード別の累積予算に到達",
    }
    lines = []
    for k, title in (
        ("request", "依頼"),
        ("progress", "試験"),
        ("decision", "判定"),
        ("role-decision", "判定"),
    ):
        item = meta.get(k)
        if not item:
            continue
        role = item.get("role", "strategy")
        final = meta.get("decision" if role == "strategy" else "role-decision", {})
        if (
            k in ("request", "progress")
            and role == final.get("role", "strategy")
            and item.get("generation", 0) <= final.get("generation", -1)
            and (
                item.get("generation") != final.get("generation")
                or not item.get("trial_id")
                or item["trial_id"] == final.get("trial_id")
            )
        ):
            continue
        label = {"teaching": "解説教師比較", "curriculum": "出題教師比較"}.get(
            role, "戦略比較"
        )
        parts = [f"{label}・{title}", f"G{item.get('generation', '—')}"]
        for key in ("stage", "status", "arm", "reason"):
            value = item.get(key)
            if value:
                parts.append(names.get(value, value))
        if item.get("seed") is not None:
            parts.append(f"シード {item['seed']}")
        if "step" in item:
            parts.append(f"{item['step']} 更新目")
        if "steps" in item:
            parts.append(f"各群各シード{item['steps']}更新")
        if item.get("comparison"):
            parts.append(f"現行との差 {_difference(item['comparison'])} 点")
        if "gpu_seconds" in item:
            parts.append(f"{item['gpu_seconds'] / 3600:.3f} GPU時")
        if item.get("total_gpu_seconds") is not None:
            parts.append(f"試験累計 {item['total_gpu_seconds'] / 3600:.3f} GPU時")
        if "budget" in item:
            parts.append(f"予算 {item['budget'] / 3600:.3f} GPU時")
        if item.get("arm_cost_complete") is False:
            parts.append("中断で条件別の時間が一部欠測、GPU時あたりの改善量は未算出")
        lines.append("  ".join(parts))
        for arm, effect in item.get("teaching_effect", {}).items():
            measures = "  ".join(
                f"{label} {100 * effect[key]:+.2f} 点"
                for key, label in (
                    ("credit_gain", "改善量"),
                    ("gain_per_gpu_hour", "GPU時あたり"),
                    ("gain_per_1k_train_tokens", "学習1,000トークンあたり"),
                )
                if effect.get(key) is not None
            )
            lines.append(f"  {names.get(arm, arm)}  {measures}")
    return lines or ["戦略比較  まだ試験記録なし"]


def render(s, brief=False):
    health = {
        "running": "稼働中",
        "stopped": "手動停止",
        "finished": "指定世代まで完了",
        "exporting": "最終LoRAの配信確認・停止処理中",
        "export_failed": "最終LoRAの配信未確認・停止済み",
        "stopping": "停止処理中",
        "stop_requested": "停止要求あり・稼働未確認",
        "recovering": "障害を記録・復旧待ち",
        "starting": "起動待ち",
        "stale": "生存通知が途絶・稼働未確認",
        "unknown": "実行記録なし",
    }[s["health"]]
    stage = {
        "starting": "起動準備",
        "loading": "モデル読込と最初の教材準備",
        "training": "重み更新",
        "committed": "更新保存済み",
        "exporting": "配信用LoRAの確認",
        "replacing": "不正な教材を交換",
        "recovering": "復旧待ち",
        "stopped": "停止",
    }.get(s["stage"], s["stage"])
    g = s["generation"]
    location = (
        f"G{g}  確定 {s['within']}/{s['limit'] or '—'} 更新"
        if g
        else f"G{s['completed']} 完了"
    )
    target = f"G{s['target']} まで" if s["target"] is not None else "世代上限なし"
    pulse = (
        f"{s['heartbeat_age_s']} 秒前" if s["heartbeat_age_s"] is not None else "未確認"
    )
    lines = [
        f"MedChem-Local-v3  {health}  {target}",
        f"本学習  {location}  完了 {s['completed']} 世代  累積 {s['step']} 更新",
        f"直近の工程  {stage}  最終更新 {_when(s['updated'])}  生存通知 {pulse}",
        *_storage_lines(s["storage"], s["retention"]),
        *_hub_lines(s.get("private_hub"), s["time"]),
    ]
    inactive = s["health"] in {"stopped", "finished", "export_failed"}
    if s.get("branch"):
        branch = s["branch"]
        if s["health"] == "export_failed":
            lines.append(
                s["supervisor"].get(
                    "export_error", "配信記録が確定した更新と一致しません"
                )
            )
        elif s["health"] == "finished":
            health = "指定更新まで完了"
        lines[0] = (
            f"開発比較  {health}  通算{branch['start_step'] + branch['updates']}更新まで"
        )
        lines.append(
            f"開発比較 {branch['arm']}  更新 {s['step'] - branch['start_step']}/{branch['updates']}  独立評価対象外"
        )
        if branch["arm"] == "E8":
            receipt = s.get("strategy_applied")
            configured = s.get("strategy_configured")
            if has_strategy_evidence(receipt, configured):
                first = receipt["first_step"]
                lines.append(
                    f"E8 戦略変更  {receipt['field']}  通算{first}更新から適用  "
                    f"適用後の確定 {s['step'] - first + 1} 更新"
                )
            elif configured and configured["field"] != "teacher":
                lines.append(
                    f"E8 {configured['field']} 設定変更済み  学習への反映は未確認  効果は未測定"
                )
            elif configured:
                lines.append(
                    "E8 教師の再試行設定を変更済み  変更による教材の実投入なし  効果は未測定"
                )
            else:
                lines.append("E8 戦略変更後の確定更新なし  効果は未測定")
    if clocks := s.get("curriculum_steps"):
        lines.append(
            f"段階教材の適用更新数  数値 {clocks.get('numeric_curriculum', 0)}  "
            f"構造 {clocks.get('structure_curriculum', 0)}"
        )
    if s.get("assessing"):
        lines.append("独立評価のみ稼働中")
    if inactive:
        lines.append("自己生成・教師選抜・戦略比較は停止。以下は停止時までの記録")
        if s["retention"].get("verification_failed"):
            lines.append("停止後の復元情報を再確認できません")
        elif "pinned_steps" in s["retention"]:
            lines.append(f"保護中の通算更新 {s['retention']['pinned_steps']}")
    if s["health"] == "running" and s["limit"] and g:
        lines.append(
            f"次の確定  G{g} の {s['within'] + 1} 回目  世代完了まで残り {s['limit'] - s['within']} 更新"
        )
    supervisor = s["supervisor"]
    if (
        not inactive
        and supervisor.get("services")
        and s["time"] - supervisor["time"] < 45
    ):
        names = set(supervisor["services"])
        cards = [i for i in range(7) if f"vllm{i}" in names]
        if "shadow" in names:
            cards.append(4)
        if "train" in names:
            cards.append(7)
        lines.append(
            f"GPU担当コンテナ  起動済み {len(set(cards))}/8 台  監視記録 {_when(supervisor['time'])}"
        )
    if s.get("training_audit"):
        lines.extend(continuous_audit.lines(s["training_audit"]))
    telemetry_window = s.get("utilization", {})
    if telemetry_window and not inactive:
        lines.append(
            f"直近1時間のGPU使用率（{telemetry_window['observations']}回観測） "
            + "  ".join(f"{k} {v}%" for k, v in telemetry_window["roles"].items())
        )
        if (
            telemetry_window.get("error")
            or s["time"] - (telemetry_window.get("last") or 0) > 180
        ):
            lines.append("GPU使用率の記録に遅延またはエラー")
    retention = s["retention"]
    if restored := retention.get("selection_restored"):
        lines.append("教師候補を保管用LoRAから復元  " + "・".join(map(_name, restored)))
    if missing := retention.get("selection_missing"):
        lines.append("教師候補の復元エラー  " + "・".join(map(_name, missing)))
    if failed := retention.get("forecast_failed"):
        lines.append(
            "追加評価の復元・検証エラー  " + "・".join(_name(int(g)) for g in failed)
        )
    if inventory := retention.get("resume_inventory"):
        lines.append(
            "再開用状態の整合性  "
            + "  ".join(
                f"{k} {v.get('step')} {v.get('status')}"
                for k, v in inventory.items()
                if v
            )
        )
    if (retention.get("forecast_pending") and not inactive) or retention.get(
        "forecast_errors"
    ):
        lines.append(
            f"追加評価未完 {retention.get('forecast_pending')}  復元 {retention.get('forecast_replay')}  エラー {retention.get('forecast_errors')}"
        )
    if s["status"].get("error"):
        lines.append(f"障害  {s['status']['error']}  {s['status'].get('message', '')}")
    totals = s.get("generation_reasoning")
    history = s.get("mix_history") or {}
    if s["step"]:
        latest = s["latest"][:10]
        served = s["served"].get("key", "M0")[:10]
        lines.append(
            f"最新の重み {latest}  配信済み {served}  配信差 {s['step'] - s['served'].get('step', 0)} 更新"
        )
        update = _latest_update(s["metrics"])
        if update:
            lines.append(f"直近の確定更新  {update}")
        lines.extend(_trace_lines(s["metrics"], "直近の確定更新"))
        if totals:
            lines.append(
                f"G{totals['generation']} の推論学習累計  世代内の適用開始は通算 {totals['first_step']} 更新目  "
                f"適用 {totals['updates']} 更新  推論開始分布の学習 {totals['branch_examples']:,} 例"
            )
            lines.append(
                f"  思考学習 {totals['thinking_examples']:,} 例（初期 M0 {totals['base_thinking_examples']:,} 例・"
                f"他の自己解答 {totals['other_thinking_examples']:,} 例）  思考部分の除外 {totals['discarded_turns']:,} 例  "
                f"思考 {totals['thinking_tokens']:,} トークン  回答 {totals['answer_tokens']:,} トークン"
            )
            lines.extend(_trace_lines(totals, f"G{totals['generation']} 累計"))
            if totals.get("mix_updates"):
                lines.append(_mix_line("新方式の実投入", totals))
        if history:
            lines.append(_mix_line("新方式の全世代累計", history["all"]))
            if history["dedicated"]:
                lines.append(
                    _mix_line("うち専用枠導入後の実投入", history["dedicated"])
                )
        elif totals and totals.get("mix_updates"):
            lines.append("  新方式の全世代累計  台帳の確認待ち")
    if not brief:
        lines.append("学習教材の累計  " + _counts(s["totals"], history.get("all")))
        if s["within"]:
            lines.append(f"G{g} の教材  " + _counts(s["counts"], totals))
        m = s["metrics"]
        if m.get("loss") is not None:
            lines.append(
                f"直近の損失 {m['loss']:.5f}  対象 {m.get('tokens', 0):,} トークン  ピーク割当 {m.get('peak_vram_gb', 0):.2f} GiB"
            )
        if s["serve_error"].get("time", 0) > s["served"].get("updated", 0):
            lines.append(f"配信の直近エラー  {s['serve_error'].get('reason', '')}")
    lines.append(
        f"自己生成  記録あり {len(s['replicas'])} 台  検証済み待機 {s['queued']} 件"
    )
    outstanding = s.get("routing", {}).get("outstanding")
    if outstanding and not inactive:
        lines.append(
            f"処理中・待機中（検証済み教材とは別）  初回解答 {outstanding['question']} 件  "
            f"再解答 {outstanding['rescue']} 件  独立予測専用 {outstanding.get('blind', 0)} 件  "
            f"推論確認 {outstanding['review']} 件  過去教師の復習 {outstanding['historical']} 件"
        )
    if not brief:
        c = s["rollout_counts"]
        if c:
            lines.append(
                f"学習モデルの処理済み {c.get('tasks', 0)} 問  初回正解 {c.get('first_correct', 0)}  再試行 {c.get('retries', 0)}  修正成功 {c.get('corrected', 0)}  学習モデルの未解決 {c.get('unresolved', 0)}"
            )
            if (
                c.get("teacher_attempted")
                or c.get("reviewed")
                or c.get("review_failed")
            ):
                lines.append(
                    f"教師による別解 {c.get('teacher_attempted', 0)} 問  正解 {c.get('teacher_recovered', 0)}  未解決 {c.get('teacher_unresolved', 0)}  推論の講評 {c.get('reviewed', 0)} 件  講評失敗 {c.get('review_failed', 0)} 件"
                )
            if any(
                k.startswith(("blind_", "historical_", "dedicated_blind_")) for k in c
            ):
                lines.append(
                    f"独立予測の教師  {c.get('blind_attempted', 0)} 問  正解 {c.get('blind_passed', 0)}  "
                    f"うち生徒が外した問題 {c.get('blind_recovered', 0)}  受付累計 {c.get('blind_requested', 0)}  別解依頼見送り {c.get('blind_skipped', 0)}  "
                    f"過去教師の独立予測 {c.get('blind_historical', 0)}  "
                    f"過去教師の他形式の受付 {c.get('historical_requested', 0)}  "
                    f"過去教師の他形式の正解 {c.get('historical_passed', 0)}/{c.get('historical_attempted', 0)}"
                )
            if any(k.startswith("dedicated_blind_") for k in c):
                lines.append(
                    f"独立予測専用の処理累計  新規受付 {c.get('dedicated_blind_requested', 0)}  "
                    f"旧キューから移行 {c.get('dedicated_blind_migrated', 0)}  "
                    f"完了 {c.get('dedicated_blind_attempted', 0)}  "
                    f"新規見送り {c.get('dedicated_blind_skipped', 0)}"
                )
        for r in s["replicas"]:
            b = r["batch"]
            error = "  通信・生成エラーあり" if r["counter"].get("failure") else ""
            lines.append(
                f"  GPU {r['gpu']}  直近の処理 {b.get('completed', 0)}/{b.get('tasks', '—')} 問  初回正解 {b.get('first_correct', 0)}  検証済み {b.get('verified_count', 0)}  公開 {b.get('published', 0)}  {_when(b.get('time'))}{error}"
            )
            if not inactive and (detail := _admission(r)):
                lines.append(detail)
    routing = s.get("routing", {})
    lines.extend(_champion_lines(dict(routing, inflight={}) if inactive else routing))
    for item in s["evaluating"]:
        task = {
            "steer": "出題用の弱点測定",
            "sealed": "最終評価",
            "l2_holdout": "学習戦略の最終比較",
        }[item["role"]]
        name = _name(item["generation"]) if "generation" in item else "—"
        lines.append(
            f"{task}  {name}  {'中断' if item.get('status') == 'interrupted' else '直近'} {item.get('completed', 0)}/{item.get('total', '—')} 回答  {_when(item.get('updated_at'))}"
        )
    diagnostics = [r for r in s["gates"] if r.get("steer")]
    for r in diagnostics[-1:] if brief else diagnostics:
        diag = r["steer"]
        n = diag["responses"]
        lines.append(
            f"出題用の弱点診断（独立評価の対象外）  {_name(r['generation'])}  平均 {_credit(diag['credit'])} 点  完全正解 {round(n * diag['exact'])}/{n} ({_percent(diag['exact'])})"
        )
        lines.append("       " + _inference_stats(diag, show_truncated=True))
    if s.get("branch"):
        lines.extend(_meta(s["meta"]))
        return "\n".join(lines)
    lines.extend(
        [
            "",
            f"独立評価  連続して採点済みの世代からの遅れ {s['eval_lag']} 世代  平均点・予測点は100点満点",
            "総生成は推論を含む1回答あたりの平均。推論の平均は報告分のみ。形式不正には打切りも含む。",
            "世代   平均点   完全正解率（件数）     M0差   前代差   予測点   打切率",
        ]
    )
    scored = [r for r in s["gates"] if r["evaluation"]["status"] == "scored"]
    last = scored[-1]["generation"] if scored else None
    for row in s["gates"]:
        i = row["generation"]
        ev = row["evaluation"]
        if (
            brief
            and i not in {0, last}
            and i < s["completed"] - 1
            and ev["status"] not in {"measuring", "retry"}
        ):
            continue
        lines.append(_evaluation(row))
        if ev["status"] == "scored":
            lines.append(
                "       " + _inference_stats(ev["stats"], show_truncated=False)
            )
        if diag := ev.get("diagnostics"):
            joint = diag["objectives"]
            lines.append(
                "       構造  "
                + "  ".join(
                    f"{label} {_credit(joint['structure_parts'][key])}"
                    for key, label in (
                        ("direct", "直接読取"),
                        ("secondary", "複合問"),
                        ("matching", "照合"),
                    )
                )
            )
            lines.append(
                "       予測  "
                + "  ".join(
                    f"{label} {_credit(joint['forecast_parts'][key])}"
                    for key, label in (
                        ("estimation", "数値"),
                        ("classification", "分類"),
                        ("ordering", "順位"),
                        ("subset", "集合"),
                    )
                )
            )
            numeric = diag["numeric"]
            checked = numeric.get("format_checked")
            invalid = f"{numeric['invalid']}/{checked}" if checked else "未計測"
            mismatch = (
                f"{numeric['unit_mismatch']}/{numeric['unit_checked']}"
                if numeric["unit_checked"]
                else "未計測"
            )
            lines.append(
                f"       数値回答の形式不正 {invalid}  単位不一致 {mismatch}  分類の均衡精度 {_credit(diag['classification']['balanced_accuracy'])}  証拠判定を除く平均 {_credit(diag['excluding_evidence'])}"
            )
            if diag.get("ordering_checked"):
                lines.append(
                    f"       有効な順位回答の同順位率 {_credit(diag['ordering_tie_rate'])}（{diag['ordering_checked']}件）"
                )
        if "stats" in ev and not brief:
            stats = ev["stats"]
            skills = stats.get("components", {})
            lines.append(
                "       技能別点数  "
                + "  ".join(
                    f"{title} {_credit(skills.get(name))}"
                    for name, title in (
                        ("structure", "構造"),
                        ("rationale", "根拠"),
                        ("ranking", "順位"),
                        ("prediction", "物性"),
                    )
                )
            )
            cost = stats.get("total_cost", {})
            if cost:
                lines.append(
                    f"       評価計 {cost['calls']:,} 呼出し  {cost['tokens']:,} 生成トークン  応答時間 中央値 {stats['median_s']:.1f} 秒・95%点 {stats['p95_s']:.1f} 秒"
                )
        if i and not brief:
            rec = row["training"]
            details = row["evaluation"].get("delta")
            if details:
                lines.append(
                    f"       M0差の95%区間 [{100 * details['lower']:+.2f}, {100 * details['upper']:+.2f}] 点"
                )
            if rec:
                lines.append(
                    f"       累積 {rec['step']} 更新  " + _counts(rec.get("counts", {}))
                )
    if s["best"]:
        lines.append(
            f"最高平均点  {_name(s['best']['generation'])}  {_credit(s['best']['credit'])} 点  独立最終判定は別集計"
        )
    lines.extend(_forecast_lines(s.get("forecast"), brief))
    for final in s["finals"]:
        lines.append(
            f"最終判定  {final['role']}  G{final['generation']}  {final['conclusion']}"
        )
    lines.extend(_meta(s["meta"]))
    budget = s.get("trial_budget")
    if budget and budget.get("estimate_hours") is not None:
        lines.append(
            f"比較全体の概算 {budget['estimate_hours']:.2f} GPU時  各条件 {budget['steps']} 更新"
        )
    if budget and budget["status"] == "paused":
        lines.append(
            f"比較一時保存 {budget['role']}  利用可能 {max(0, budget['available_gpu_hours']):.3f} GPU時  再開に必要 {budget['min_gpu_hours']:.3f} GPU時"
        )
    elif budget and budget["status"] == "drain" and not inactive:
        lines.append(
            f"比較準備  生成中の応答の完了待ち  GPU 3・4 の準備完了 {budget['acknowledged']}/2 台"
        )
    elif budget and budget["status"] == "idle":
        lines.append(
            f"比較予算  利用可能 {max(0, budget['available_gpu_hours']):.3f} GPU時  開始に必要な予算 {budget['min_gpu_hours']:.3f} GPU時"
        )
    if not brief:
        costs = s["rollout_cost"]
        lines.append(
            f"記録済み費用  学習 {s['train_gpu_seconds'] / 3600:.3f} GPU時  自己生成 {costs.get('gpu_seconds', 0) / 3600:.3f} GPU時  {costs.get('calls', 0):,} 呼出し  {costs.get('tokens', 0):,} 生成トークン"
        )
    if s["recipe"].get("enhanced"):
        lines = [
            line.replace("予測失敗後の実測値", "独立ペアの参照補完") for line in lines
        ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="MedChemの継続学習状況と世代別評価を表示"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args(argv)
    result = snapshot(args.root)
    print(
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        if args.json
        else render(result, args.brief)
    )


if __name__ == "__main__":
    main()
