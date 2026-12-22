"""Pair on the exact same inputs and seeds. Only aggregates leave the evaluation service."""

from __future__ import annotations

import fcntl
import json
import math
import os
import secrets
import tempfile
import time
import traceback
from pathlib import Path
from statistics import mean, median

from rsi.continuous import holdouts
from rsi.eval.stats import PairedItem, paired_bounds, paired_draws
from rsi.store.schemas import derive_seed

from . import native_io
from .common import SKILLS, VERSION, config, digest, dumps, read, version, write
from .data import load
from .inference import Fleet, validate_key, validate_unassisted, wait_for_servers
from .tasks import MedChemFamily, MedChemScorer, component  # noqa: F401 - public v3 evaluator API


def task_set(records, role, seed):
    family = MedChemFamily()
    # Allocate each source exactly once. Prefer two real observed panels
    # for multi-objective tasks, based on availability only (never values).
    ordered = list(records)
    slots = range(6, len(ordered), 8)
    donors = iter(i for i, c in enumerate(ordered) if i not in slots and c.get("panel"))
    for i in slots:
        if not ordered[i].get("panel"):
            j = next(donors, None)
            if j is None:
                break
            ordered[i], ordered[j] = ordered[j], ordered[i]
    return [
        family.make(
            c,
            SKILLS[i % 4],
            derive_seed(seed, role, i),
            role=role,
            extended=bool((i // 4) % 2),
            difficulty=1 + (i // 16) % 2,
            variant=(i // 8) % 2,
        )
        for i, c in enumerate(ordered)
    ]


def measure(fleet, key, tasks, seeds, check, fresh=False):
    # Replicate labels are shared across the paired arms. Separate RNG streams
    # for distinct tasks avoid correlated draws across unrelated questions.
    tasks = list(tasks)
    for task in tasks:
        validate_unassisted(task)
    labels = [(task, s) for task in tasks for s in seeds]
    queries = [
        (task, derive_seed("medchem-inference", task.task_id, s), "")
        for task, s in labels
    ]
    if len({(task.task_id, s) for task, s, _ in queries}) != len(queries):
        raise ValueError("duplicate evaluation cell")
    check()
    got = fleet.ask(key, queries, check, fresh=fresh)
    check()
    return [
        score_reply(task, seed, reply)
        for (task, seed), reply in zip(labels, got, strict=True)
    ]


def score_reply(task, seed, reply):
    """Shared v3 scoring for legacy batches and durable, one-cell-at-a-time evaluation."""
    spec = task.verifier_spec
    v = native_io.score(spec, reply)
    components = dict(v.component_scores)
    return dict(
        t=task.task_id,
        group=task.group_id,
        seed=seed,
        score=v.credit,
        family=spec["family"],
        topic=spec["topic"],
        proximity=spec["max_public_similarity"],
        primary=components[spec["skills"][0]],
        components=components,
        passed=v.exact,
        invalid="parse_error" in v.error_categories,
        reasoning_tokens=reply.get("reasoning_tokens"),
        **{
            k: reply[k]
            for k in ("tokens", "seconds", "calls", "truncated", "gpu_seconds")
        },
    )


def breakdown(rows, field, *, minimum=1):
    # A seed is a repeated draw. Never count it as another article.
    result = {}
    for value in sorted({r[field] for r in rows if r.get(field) is not None}):
        selected = [r for r in rows if r[field] == value]
        n = len({r["group"] for r in selected})
        result[value] = {
            "sources": n,
            "primary_credit": mean(r["primary"] for r in selected)
            if n >= minimum
            else None,
        }
    return result


def final_diagnostics(tasks, rows):
    """Post hoc diagnostics for the frozen cohort. No influence on selection."""
    naive = []
    pairs = []
    for task in tasks:
        s = task.verifier_spec
        if s["family"] == "prediction":
            shown = [v for k, v in s["values"].items() if k not in s["labels"]]
            if s["topic"] == "estimation":
                ans = {"value": median(shown), "unit": s["expected"]["unit"]}
            else:
                ans = {"above": median(shown) >= s["threshold"]}
            naive.append(component("prediction", ans, s))
        if s["topic"] == "local_pairs":
            pairs.append(not s["expected"]["partners"])
    out = {
        "median_prediction_credit": mean(naive) if naive else None,
        "prediction_sources": len(naive),
        "local_pair_sources": len(pairs),
        "empty_partner_fraction": mean(pairs) if pairs else None,
        "by_model": {},
    }
    for name, records in rows.items():
        bins = [
            dict(
                r,
                band="below_0.5"
                if r["proximity"] < 0.5
                else "0.5_to_below_0.8"
                if r["proximity"] < 0.8
                else "at_least_0.8",
            )
            for r in records
            if r["proximity"] is not None
        ]
        out["by_model"][name] = {
            "topic": breakdown(records, "topic", minimum=3),
            "similarity": breakdown(bins, "band", minimum=8),
        }
    return out


def forecast_comparison(rows, candidate, baseline, required):
    """An independent reading of the blind questions, unaffected by transcription credit."""

    def blind(key):
        return [
            dict(row, score=row["primary"])
            for row in rows[key]
            if row["family"] in {"prediction", "ranking"}
        ]

    a, b = blind(candidate), blind(baseline)
    n = len({r["group"] for r in a})
    result = {
        "candidate": candidate,
        "baseline": baseline,
        "sources": n,
        "descriptive_only": True,
    }
    if n >= 2:
        result.update(paired(a, b, two_sided=True, alpha=0.05))
        result["below_min_clusters"] = n < required
    return result


_COSTS = ("tokens", "calls", "seconds", "gpu_seconds")


def _cell_index(rows):
    """The design is rectangular. Do not drop missing/failed seeds or count copies twice."""
    cells, groups = {}, {}
    for r in rows:
        t, seed = r["t"], r["seed"]
        if groups.setdefault(t, r["group"]) != r["group"]:
            raise ValueError("incomplete comparison: inconsistent source group")
        samples = cells.setdefault((t, r["group"]), {})
        if seed in samples:
            raise ValueError("duplicate cell")
        if (
            samples
            and next(iter(samples.values())).get("components", {}).keys()
            != r.get("components", {}).keys()
        ):
            raise ValueError("incomplete comparison: inconsistent components")
        samples[seed] = r
    seeds = next(iter(cells.values()), {}).keys()
    if any(v.keys() != seeds for v in cells.values()):
        raise ValueError("incomplete evaluation grid")
    return cells


def _cost_curve(cells):
    """Exact averages over uniformly ordered k-subsets of the fixed replicates.

    pass@k follows Chen et al. (https://arxiv.org/abs/2107.03374, §2.1).
    With an oracle stop, a j-th failure
    is paid iff the first j samples all failed. Failed and successful attempts
    may have different costs. Charge failures even on never-solved items.
    The expected best partial credit is an oracle ceiling, never a gate score.
    Seconds are summed request latencies. Concurrent requests may overlap.
    """
    n = len(next(iter(cells.values())))
    totals = {
        k: sum(r[k] for item in cells.values() for r in item.values()) for k in _COSTS
    }
    if any(
        not math.isfinite(r[k]) or r[k] < 0
        for item in cells.values()
        for r in item.values()
        for k in _COSTS
    ):
        raise ValueError("invalid evaluation cost")
    ways = [math.comb(n, k) for k in range(1, n + 1)]
    solved = [0] * n  # number of winning subsets, kept integer until the final division
    best = [0.0] * n
    stop = [{k: 0.0 for k in _COSTS} for _ in range(n)]
    for _, item in sorted(cells.items()):
        outcomes = sorted(row["score"] for row in item.values())
        failures = [row for row in item.values() if not row["passed"]]
        successes = [row for row in item.values() if row["passed"]]
        bad = {k: sum(r[k] for r in failures) / max(1, len(failures)) for k in _COSTS}
        good = {
            k: sum(r[k] for r in successes) / max(1, len(successes)) for k in _COSTS
        }
        expected_failures = 0.0
        for i, subsets in enumerate(ways):
            missed = math.comb(len(failures), i + 1)
            expected_failures += missed / subsets
            solved[i] += subsets - missed
            # If the maximum has sorted index j, the other i draws have smaller indices.
            best[i] += sum(outcomes[j] * math.comb(j, i) for j in range(i, n)) / subsets
            for k in _COSTS:
                stop[i][k] += (
                    expected_failures * bad[k] + (subsets - missed) / subsets * good[k]
                )

    def per_solved(cost, count):
        return {k: v / count if count else None for k, v in cost.items()}

    curve = {}
    for i, wins in enumerate(solved):
        count = wins / ways[i]
        cost = {k: v * (i + 1) / n for k, v in totals.items()}
        curve[str(i + 1)] = {
            "oracle_best_credit": best[i] / len(cells),
            "cost_per_item": {k: v / len(cells) for k, v in cost.items()},
            "cost_per_solved": per_solved(cost, count),
            "oracle_stop_cost_per_solved": per_solved(stop[i], count),
        }
    return {
        "pass_at_k": {
            str(i + 1): wins / (ways[i] * len(cells)) for i, wins in enumerate(solved)
        },
        "solved_items": solved[-1],
        "total_cost": totals,
        "cost_per_solved": curve["1"]["cost_per_solved"],
        "quality_vs_cost": curve,
    }


def summary(rows):
    """Compute primary one-answer means and descriptive multi-attempt curves.

    The top-level cost_per_solved refers to k=1. For each k the denominator
    is the expected number of distinct tasks solved from k samples per task.
    A zero denominator is reported as null. Only totals cross the trust boundary.
    """
    if not rows:
        raise ValueError("empty evaluation")
    cells = _cell_index(rows)
    reported = [r for r in rows if r.get("reasoning_tokens") is not None]
    parts = {}
    for skill in SKILLS:
        xs = [r["components"][skill] for r in rows if skill in r["components"]]
        if xs:
            parts[skill] = mean(xs)
    return {
        "credit": mean(r["score"] for r in rows),
        "components": parts,
        "families": breakdown(rows, "family"),
        "items": len({r["t"] for r in rows}),
        "clusters": len({r["group"] for r in rows}),
        "responses": len(rows),
        "exact": mean(r["passed"] for r in rows),
        "invalid": mean(r["invalid"] for r in rows),
        "truncated": mean(r["truncated"] for r in rows),
        "reasoning_reported": len(reported),
        "reasoning_tokens": mean(r["reasoning_tokens"] for r in reported)
        if reported
        else None,
        "outputs_over_4096": sum(r["tokens"] > 4096 for r in rows),
        "correct_over_4096": sum(r["tokens"] > 4096 and r["passed"] for r in rows),
        "tokens": mean(r["tokens"] for r in rows),
        "calls": mean(r["calls"] for r in rows),
        "median_s": median(r["seconds"] for r in rows),
        "gpu_seconds": sum(r["gpu_seconds"] for r in rows),
        **_cost_curve(cells),
    }


def paired(a, b, *, alpha=0.05, skill=None, two_sided=False):
    def index(rows):
        return {
            key: {
                s: r["score"] if not skill else r["components"][skill]
                for s, r in item.items()
            }
            for key, item in _cell_index(rows).items()
            if not skill or skill in next(iter(item.values()))["components"]
        }

    x, y = index(a), index(b)
    if not x or x.keys() != y.keys() or any(x[k].keys() != y[k].keys() for k in x):
        raise ValueError("incomplete paired comparison")
    items = [
        PairedItem(
            "medchem",
            k[1],
            tuple(x[k][s] for s in sorted(x[k])),
            tuple(y[k][s] for s in sorted(x[k])),
        )
        for k in sorted(x)
    ]
    if two_sided:
        if not 0 < alpha < 1:
            raise ValueError("invalid confidence level")
        draws = sorted(paired_draws(items, n_boot=4000)[0])
        tail = int(len(draws) * alpha / 2)
        return {
            "delta": mean(mean(item.cand) - mean(item.parent) for item in items),
            "lower": draws[tail],
            "upper": draws[-1 - tail],
            "alpha": alpha,
        }
    bound = paired_bounds(items, alpha, n_boot=4000)[0]
    return {"delta": bound.estimate, "lower": bound.lower, "alpha": alpha}


def evaluate(fleet, records, role, models, cfg, check):
    tasks = task_set(records, role, cfg["seed"])
    n = (
        cfg["final_seeds"]
        if role in {"sealed", "l2_holdout"}
        else cfg["gate_seeds"]
        if role == "gate"
        else 1
    )
    seeds = [derive_seed(cfg["seed"], role, i) for i in range(n)]
    all_rows = {}
    for key in dict.fromkeys(models.values()):
        all_rows[key] = measure(fleet, key, tasks, seeds, check)
    rows = {k: all_rows[v] for k, v in models.items()}
    stats = {k: summary(v) for k, v in rows.items()}
    result = {"suite": VERSION, "role": role, "models": models, "stats": stats}
    if role == "steer":
        return result

    def compare(candidate, baseline, **kwargs):
        check()
        return paired(rows[candidate], rows[baseline], **kwargs)

    ref = "best" if role == "gate" else "M0"
    alpha = 0.05 / cfg["generations"] if role == "gate" else 0.05
    result["vs_" + ref] = {k: compare(k, ref, alpha=alpha) for k in rows if k != ref}
    support = {
        s: len({r["group"] for r in rows[ref] if s in r["components"]}) for s in SKILLS
    }
    # Repeated seeds do not enlarge the number of independent sources.
    # Keep the promotion rule unchanged. Final conclusions also require
    # each skill to have the coverage of a balanced minimum set.
    required = cfg["min_clusters"]
    floor = 1 if role == "gate" else max(2, math.ceil(required / len(SKILLS)))
    enough = stats[ref]["clusters"] >= required and min(support.values()) >= floor
    result["evidence"] = {
        "min_clusters": required,
        "min_per_skill": floor,
        "clusters_per_skill": support,
        "sufficient": enough,
    }
    if role == "gate":
        a, b = stats["candidate"], stats["best"]
        result["skill_deltas"] = {
            s: compare("candidate", "best", skill=s) for s in SKILLS if support[s]
        }
        result["regression_bound"] = compare("best", "candidate", alpha=alpha)
        result["regression"] = enough and result["regression_bound"]["lower"] > 0.05
        result["decision"] = (
            "insufficient_evidence"
            if not enough
            else (
                "promote"
                if result["vs_best"]["candidate"]["lower"] > 0
                and min(v["lower"] for v in result["skill_deltas"].values()) > -0.05
                and a["invalid"] <= b["invalid"] + 0.01
                and a["truncated"] <= b["truncated"] + 0.01
                else "retain"
            )
        )
    if role == "l2_holdout":
        result["evolved_vs_fixed"] = compare("evolved", "fixed")
    if role in {"sealed", "l2_holdout"}:
        result["diagnostics"] = final_diagnostics(tasks, rows)
        candidate, baseline = ("G6", "M0") if role == "sealed" else ("evolved", "fixed")
        result["diagnostics"]["blind_forecast"] = forecast_comparison(
            rows, candidate, baseline, required
        )
        # Four predeclared contrasts, Bonferroni-adjusted two-sided paired
        # bootstrap intervals. No skill result selects a checkpoint here.
        result["skill_comparison"] = {
            "candidate": candidate,
            "baseline": baseline,
            "family_alpha": 0.05,
        }
        result["skill_deltas"] = {
            s: {
                **compare(
                    candidate,
                    baseline,
                    alpha=0.05 / len(SKILLS),
                    skill=s,
                    two_sided=True,
                ),
                "clusters": support[s],
                "descriptive_only": support[s] < required,
            }
            for s in SKILLS
            if support[s]
        }
        if not enough:
            result["conclusion"] = "insufficient_evidence"
            return result
        result["conclusion"] = (
            "improvement_confirmed"
            if (
                result["vs_M0"]["G6"]
                if role == "sealed"
                else result["evolved_vs_fixed"]
            )["lower"]
            > 0
            else "not_confirmed"
        )
    return result


class RemoteEvaluation:
    """The only worker publishes one request, locked until it gets the aggregate reply."""

    def __init__(self, run, manifest, requests, reports):
        self.run, self.manifest = run, manifest
        self.requests, self.reports = Path(requests), Path(reports)

    def __call__(self, role, models, gen, check):
        job = {
            "run": self.run,
            "role": role,
            "models": models,
            "gen": gen,
            "data": self.manifest,
            "code": version(),
        }
        deadline = check()
        _check_deadline(deadline)
        request = {"job": job, "deadline": deadline, "attempt": secrets.token_hex(16)}
        job_id = digest(request)
        output = self.reports / (job_id + ".json")
        self.requests.mkdir(parents=True, exist_ok=True)
        # Bind mounts share the same local inode. A hard-killed client releases its
        # lock automatically. Publish only after the complete request is locked.
        with tempfile.NamedTemporaryFile(
            mode="w", dir=self.requests, delete=False
        ) as slot:
            try:
                fcntl.flock(slot, fcntl.LOCK_EX)
                slot.write(dumps(request))
                slot.flush()
                os.replace(slot.name, self.requests / "active.json")
                while not output.is_file():
                    check()
                    _check_deadline(deadline)
                    if not os.path.samestat(
                        os.fstat(slot.fileno()), (self.requests / "active.json").stat()
                    ):
                        raise RuntimeError("evaluation request superseded")
                    time.sleep(min(0.5, max(0, deadline - time.time())))
                check()
                _check_deadline(deadline)
                resp = read(output)
            finally:
                Path(slot.name).unlink(missing_ok=True)
        if resp.get("request") != job_id or "result" not in resp:
            raise RuntimeError(
                f"evaluation failed for {job_id}, see private evaluator log"
            )
        return resp["result"]


def _check_deadline(deadline):
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("expected a finite evaluation deadline")
    if time.time() >= deadline:
        raise TimeoutError("evaluation deadline")


def _owned(slot, path):
    """An unlocked slot is stale, including a crash before the deadline."""
    try:
        fcntl.flock(slot, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        try:
            return os.path.samestat(os.fstat(slot.fileno()), path.stat())
        except FileNotFoundError:
            return False
    fcntl.flock(slot, fcntl.LOCK_UN)
    return False


def _validate_cohort(job, manifest, cfg):
    if (
        job["code"] != version()
        or job["data"] != manifest
        or job["run"] not in ("main", "control", "verify")
    ):
        raise ValueError("evaluation identity mismatch")
    role, models, g = job["role"], job["models"], job["gen"]
    if type(g) is not int or not 0 <= g <= cfg["generations"]:
        raise ValueError("invalid generation")
    if job["run"] == "verify" and (role != "steer" or g != 0):
        raise ValueError("hardware verification is restricted to G0 steering")
    allowed = {
        "gate": {"best", "candidate", "M0"},
        "steer": {"current"},
        "sealed": {"M0", "G6", "best"},
        "l2_holdout": {"M0", "evolved", "fixed"},
    }
    if (
        role not in allowed
        or set(models) != allowed[role]
        or models.get("M0", "M0") != "M0"
    ):
        raise ValueError("invalid cohort")
    for key in models.values():
        validate_key(key)
    if role in ("sealed", "l2_holdout") and (
        g != cfg["generations"] or (role == "sealed") != (job["run"] == "main")
    ):
        raise ValueError(
            "report-only evaluation requires the final generation of the matching run"
        )


def process_request(fleet, cfg, manifest, *, requests, reports, state, private):
    """Process only the current live attempt. A rejected job cannot stop the service."""
    path = requests / "active.json"
    try:
        active = path.open()
    except FileNotFoundError:
        return
    with active as slot:
        if not _owned(slot, path):
            return
        try:
            request = json.load(slot)
            job_id = digest(request)
        except (ValueError, RecursionError):
            return  # malformed requests cannot address an output
        report = reports / (job_id + ".json")
        if report.is_file():
            return

        def check():
            _check_deadline(request["deadline"])
            if not _owned(slot, path):
                raise TimeoutError("evaluation request cancelled or superseded")
            return request["deadline"]

        try:
            check()
            job = request["job"]
            _validate_cohort(job, manifest, cfg)
            role = job["role"]
            claim = None
            if role in ("sealed", "l2_holdout"):
                # The immutable cohort excludes attempt and expiry: a timeout
                # permits resuming this exact comparison, never changing arms.
                claim = state / (role + ".json")
                if claim.exists() and read(claim) != job:
                    raise ValueError("holdout cohort is locked")
                holdouts.acquire(private, state, job, continuous=False)
            records = load(private, role, cfg)
            check()
            if claim is not None and not claim.exists():
                write(claim, job)
            result = evaluate(fleet, records, role, job["models"], cfg, check)
            check()
            response = {"request": job_id, "result": result}
        except Exception:  # noqa: BLE001 - isolate individual job failures, including transport exceptions
            # Tracebacks may contain private source material or individual responses.
            write(
                state / "errors" / (job_id + ".json"),
                {"traceback": traceback.format_exc()},
            )
            response = {"request": job_id, "error": "evaluation failed"}
        write(report, response)


def serve():
    cfg = config()
    private, state = Path("/private"), Path("/evalstate")
    manifest = digest(read(private / "manifest.json"))
    fleet = Fleet(cfg, "/ckpt", state / "cache", evaluation=True)
    wait_for_servers(fleet)
    while True:
        process_request(
            fleet,
            cfg,
            manifest,
            requests=Path("/requests"),
            reports=Path("/reports"),
            state=state,
            private=private,
        )
        time.sleep(0.5)
