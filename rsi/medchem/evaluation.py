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

from rsi.eval.stats import PairedItem, paired_bounds
from rsi.store.schemas import derive_seed

from .common import SKILLS, VERSION, config, digest, dumps, read, version, write
from .data import load
from .inference import Fleet, validate_key, wait_for_servers
from .tasks import MedChemFamily, MedChemScorer


def task_set(records, role, seed):
    family = MedChemFamily()
    return [
        family.make(
            c,
            SKILLS[i % 4],
            derive_seed(seed, role, i),
            role=role,
            difficulty=1 + (i // 8) % 2,
            variant=(i // 4) % 2,
        )
        for i, c in enumerate(records)
    ]


def measure(fleet, key, tasks, seeds, check, fresh=False):
    queries = [(task, s, "") for task in tasks for s in seeds]
    check()
    got = fleet.ask(key, queries, check, fresh=fresh)
    check()
    scorer = MedChemScorer()
    rows = []
    for (task, seed, _), reply in zip(queries, got, strict=True):
        v = scorer.score(task.verifier_spec, reply["answer"])
        rows.append(
            dict(
                t=task.task_id,
                group=task.group_id,
                seed=seed,
                score=v.credit,
                components=v.component_scores,
                passed=v.passed,
                invalid="parse_error" in v.flags,
                **{
                    k: reply[k]
                    for k in ("tokens", "seconds", "calls", "truncated", "gpu_seconds")
                },
            )
        )
    return rows


def summary(rows):
    if not rows:
        raise ValueError("empty evaluation")
    parts = {}
    for skill in SKILLS:
        xs = [r["components"][skill] for r in rows if skill in r["components"]]
        if xs:
            parts[skill] = mean(xs)
    return {
        "credit": mean(r["score"] for r in rows),
        "components": parts,
        "items": len({r["t"] for r in rows}),
        "clusters": len({r["group"] for r in rows}),
        "responses": len(rows),
        "exact": mean(r["passed"] for r in rows),
        "invalid": mean(r["invalid"] for r in rows),
        "truncated": mean(r["truncated"] for r in rows),
        "tokens": mean(r["tokens"] for r in rows),
        "calls": mean(r["calls"] for r in rows),
        "median_s": median(r["seconds"] for r in rows),
        "gpu_seconds": sum(r["gpu_seconds"] for r in rows),
    }


def paired(a, b, *, alpha=0.05, skill=None):
    def index(rows):
        d = {}
        for r in rows:
            if skill and skill not in r["components"]:
                continue
            item = d.setdefault((r["t"], r["group"]), {})
            if r["seed"] in item:
                raise ValueError("duplicate cell")
            item[r["seed"]] = r["score"] if not skill else r["components"][skill]
        return d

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
    if role == "gate":
        a, b = stats["candidate"], stats["best"]
        result["skill_deltas"] = {
            s: compare("candidate", "best", skill=s) for s in SKILLS
        }
        result["decision"] = (
            "insufficient_evidence"
            if a["clusters"] < cfg["min_clusters"]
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
        or job["run"] not in ("main", "control")
    ):
        raise ValueError("evaluation identity mismatch")
    role, models, g = job["role"], job["models"], job["gen"]
    if type(g) is not int or not 0 <= g <= cfg["generations"]:
        raise ValueError("invalid generation")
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
