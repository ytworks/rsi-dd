"""Asynchronous MedChem assessment. Only fixed aggregate reports leave the evaluator.

The protected database binds scored cells to their original responses. A cell
commits as soon as its HTTP call succeeds. Restarting reissues only absent cells.
No callback, transport error or score can change the training parent.
"""

from __future__ import annotations

import fcntl
import json
import math
import re
import signal
import sqlite3
import time
import traceback
import zlib
from contextlib import closing
from pathlib import Path
from statistics import mean

from rsi.continuous import holdouts
from rsi.store.schemas import derive_seed

from . import evaluation_protocol, native_io
from .common import (
    MODEL_REV,
    ROOT,
    SKILLS,
    VERSION,
    config,
    digest,
    dumps,
    read,
    sha,
    write,
)
from .data import load
from .evaluation import (
    final_diagnostics,
    forecast_comparison,
    paired,
    score_reply,
    summary,
    task_set,
)
from .inference import Fleet, validate_key, wait_for_servers

FINAL = {"sealed", "l2_holdout"}
NAME = re.compile(r"(gate|steer|sealed|l2_holdout)-([0-9]{9,})\.json")


def _protocol_hash():
    """Trainer/UI releases alone must not invalidate a partial or sealed run."""
    files = [
        "rsi/medchem/" + name + ".py"
        for name in (
            "assessment",
            "evaluation",
            "inference",
            "native_io",
            "tasks",
            "common",
            "analogue",
            "evidence",
            "physchem",
            "tradeoff",
        )
    ] + [
        "rsi/eval/stats.py",
        "rsi/eval/adapter_check.py",
        "rsi/serve/client.py",
        "rsi/store/schemas.py",
        "rsi/train/data.py",
        "configs/medchem-profile.yaml",
        "docker/medchem-cpu.lock",
        "docker/medchem.yaml",
    ]
    return digest(
        [(name, evaluation_protocol.surface(name, sha(ROOT / name))) for name in files]
    )


def _validate(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
        raise ValueError("invalid request")
    job = read(path)
    role, g = job["role"], job["generation"]
    if (
        type(g) is not int
        or g < 0
        or role not in {"gate", "steer", *FINAL}
        or path.name != f"{role}-{g:09d}.json"
        or set(job)
        != (
            {"role", "key", "generation", "fixed"}
            if role == "l2_holdout"
            else {"role", "key", "generation"}
        )
        or (g == 0) != (job["key"] == "M0")
        or (role in FINAL and g == 0)
    ):
        raise ValueError("invalid request")
    validate_key(job["key"])
    if role == "l2_holdout":
        validate_key(job["fixed"])
        if job["fixed"] in {"M0", job["key"]}:
            raise ValueError("expected distinct evolved, fixed and base models")
    return job


def _prediction_details(task, reply, row):
    """Auxiliary diagnostics only. Never adjust the independently computed v3 score."""
    if row["family"] != "prediction":
        return
    spec = task.verifier_spec
    reference = spec["expected"]
    answer = {} if row["invalid"] else json.loads(reply["answer"])
    if row["topic"] == "classification":
        row["positive"] = reference["above"]
    if row["topic"] == "estimation":
        row["wrong_unit"] = answer.get("unit") != reference["unit"]
        if not row["wrong_unit"]:
            # Use the original value to preserve errors large enough to
            # underflow on the v3 log scale.
            pred, actual = answer["value"], reference["value"]
            if type(pred) not in (int, float):
                return
            if spec["log"]:
                error = abs(pred - actual)
            elif min(pred, actual) > 0:
                error = abs(math.log10(pred) - math.log10(actual))
            else:
                return
            if math.isfinite(error):
                row["abs_log10_error"] = error


def response_record(cfg, task, key, seed, reply):
    """Bind the raw completion to the public question, outside all reports."""
    q = native_io.question(task, native_io.policy_hash(cfg, task.kind))
    issued = derive_seed("medchem-inference", task.task_id, seed)
    # A local provider may omit usage/ID information. Keep the exact raw
    # mapping in storage, including the distinction between absent and null.
    wire = {"reasoning": "", "ids": None, "finish_reason": "stop", **reply}
    receipt = native_io.bind(q, key, issued, wire)
    if any(k in reply and reply[k] != v for k, v in receipt.items()):
        raise ValueError("evaluation completion provenance mismatch")
    return {"receipt": receipt, "reply": reply}


def check_response(cfg, task, key, seed, record, row, *, development=False):
    """Verify both the draw identity and the unmodified score on reuse."""
    reply = record["reply"]
    if response_record(cfg, task, key, seed, reply) != record:
        raise ValueError("evaluation completion changed")
    verified = score_reply(task, seed, reply)
    _prediction_details(task, reply, verified)
    if development:
        from . import diagnostic_report

        verified["diagnostic"] = diagnostic_report.classify(task, reply)
    if dumps(verified) != dumps(row):
        raise ValueError("cached score disagrees with original completion")


def _stats(rows):
    result = summary(rows)
    blind = [r["primary"] for r in rows if r["family"] in {"ranking", "prediction"}]
    numeric = [r for r in rows if "wrong_unit" in r]
    errors = [r["abs_log10_error"] for r in numeric if "abs_log10_error" in r]
    result["blind_credit"] = mean(blind) if blind else None
    result["estimation"] = {
        "total": len(numeric),
        "valid": len(errors),
        "wrong_or_missing_unit": sum(r["wrong_unit"] for r in numeric),
        "mae_log10": mean(errors) if errors else None,
    }
    result["classification"] = {}
    for category in (False, True):
        credit = [r["primary"] for r in rows if r.get("positive") is category]
        result["classification"][str(category).lower()] = {
            "responses": len(credit),
            "recall": mean(credit) if credit else None,
        }
    result["p95_s"] = sorted(r["seconds"] for r in rows)[
        math.ceil(len(rows) * 0.95) - 1
    ]
    return result


def _comparison(job, tasks, candidate, baseline, fixed, previous, required):
    role = job["role"]
    result = dict(
        job,
        suite=VERSION,
        stats=summary(candidate) if role == "steer" else _stats(candidate),
    )
    if role == "steer":
        return result
    result.update(
        baseline=_stats(baseline),
        delta=paired(candidate, baseline, two_sided=True),
        vs_previous=paired(candidate, previous, two_sided=True) if previous else None,
    )
    arms = {"candidate": candidate, "M0": baseline}
    reference = "M0"
    if role == "l2_holdout":
        reference = "fixed"
        arms["fixed"] = fixed
        result["fixed_stats"] = _stats(fixed)
    compare_to = arms[reference]
    result["blind_forecast"] = forecast_comparison(
        arms, "candidate", reference, required
    )
    support = {
        skill: len({r["group"] for r in candidate if skill in r["components"]})
        for skill in SKILLS
    }
    result["skill_deltas"] = {
        skill: dict(
            paired(
                candidate,
                compare_to,
                skill=skill,
                alpha=0.05 / len(SKILLS),
                two_sided=True,
            ),
            clusters=n,
            descriptive_only=n < required or role == "gate",
        )
        for skill, n in support.items()
        if n
    }
    if role in FINAL:
        result["diagnostics"] = final_diagnostics(tasks, arms)
        contrast = paired(candidate, compare_to)
        result["contrast"] = dict(contrast, reference=reference)
        sufficient = result["stats"]["clusters"] >= required and min(
            support.values()
        ) >= max(2, math.ceil(required / len(SKILLS)))
        result["conclusion"] = (
            "insufficient_evidence"
            if not sufficient
            else "improvement_confirmed"
            if contrast["lower"] > 0
            else "not_confirmed"
        )
    return result


class Assessment:
    """Single consumer of a durable queue. A failed job yields to other generations."""

    def __init__(self, fleet, cfg, *, requests, reports, private, state):
        self.fleet = fleet
        self.cfg = cfg
        self.requests = Path(requests) / "continuous"
        self.reports = Path(reports) / "continuous"
        self.steer = Path(reports) / "steer"
        self.private = Path(private)
        self.state = Path(state)
        self.work = self.state / "continuous"
        self.work.mkdir(parents=True, exist_ok=True)
        self.cohorts = {}
        manifest = read(self.private / "manifest.json")
        protocol = _protocol_hash()
        self.identity = digest([MODEL_REV, protocol, manifest])
        self.previous_identities = [
            digest([MODEL_REV, previous, manifest])
            for previous in evaluation_protocol.predecessors(protocol)
        ]
        self.retry = {}
        self.last_was_steer = False
        self.db = sqlite3.connect(self.work / "cells.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cell (model TEXT, task TEXT, seed INTEGER, "
            "row TEXT NOT NULL, PRIMARY KEY(model, task, seed)) WITHOUT ROWID"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS completion (model TEXT, task TEXT, seed INTEGER, "
            "payload BLOB NOT NULL, PRIMARY KEY(model, task, seed)) WITHOUT ROWID"
        )

    def close(self):
        self.db.close()

    def _cohort(self, role):
        if role not in self.cohorts:
            cfg = self.cfg
            records = load(self.private, role, cfg)
            if len(records) != cfg["sizes"][role] or len(
                {r["group"] for r in records}
            ) != len(records):
                raise ValueError("invalid private split")
            tasks = task_set(records, role, cfg["seed"])
            n = (
                cfg["final_seeds"]
                if role in FINAL
                else cfg["gate_seeds"]
                if role == "gate"
                else 1
            )
            seeds = [derive_seed(cfg["seed"], role, i) for i in range(n)]
            inputs = [role, cfg["effort"], seeds, [t.task_id for t in tasks]]
            suite = digest([self.identity, *inputs])
            if role in FINAL and (claim := self.state / (role + ".json")).exists():
                # Recompute the previous suite from today's *exact* manifest,
                # effort, ordered task IDs and seeds. Never trust a supplied
                # suite ID. The complete per-arm binding is checked in _run.
                prior = read(claim)["suite_id"]
                if any(
                    digest([identity, *inputs]) == prior
                    for identity in self.previous_identities
                ):
                    suite = prior
            self.cohorts[role] = tasks, seeds, suite
        return self.cohorts[role]

    def _identity(self, key, suite):
        served = MODEL_REV
        if key != "M0":
            served = read(self.fleet.root / key / "binding.json")["served"]
            validate_key(served)
            if served == "M0":
                raise ValueError("invalid adapter")
        return digest([suite, key, served])

    def _rows(self, model, *, tasks=None, key=None):
        index = {t.task_id: t for t in tasks} if tasks is not None else None
        cursor = self.db.execute(
            "SELECT task,seed,row,payload FROM cell LEFT JOIN completion "
            "USING(model,task,seed) WHERE model=?",
            (model,),
        )
        rows = []
        for task_id, seed, data, blob in cursor:
            row = json.loads(data)
            if blob is None or (task_id, seed) != (row["t"], row["seed"]):
                raise ValueError("missing or mismatched evaluation completion")
            try:
                record = json.loads(zlib.decompress(blob))
            except (zlib.error, ValueError) as exc:
                raise ValueError("invalid evaluation completion") from exc
            original = record["original"]
            if record["checksum"] != digest([model, row, original]):
                raise ValueError("evaluation completion checksum mismatch")
            if index is not None:
                if task_id not in index:
                    raise ValueError("unexpected cached cells")
                check_response(self.cfg, index[task_id], key, seed, original, row)
            rows.append(row)
        return rows

    def _measure(self, key, model, tasks, seeds, progress):
        rows = self._rows(model, tasks=tasks, key=key)
        seen = {(r["t"], r["seed"]) for r in rows}
        missing = [(t, s) for t in tasks for s in seeds if (t.task_id, s) not in seen]
        total = len(tasks) * len(seeds)
        if total != len(rows) + len(missing):
            raise ValueError("unexpected cached cells")
        progress(len(rows), total)
        if not missing:
            return rows

        queries = [
            (t, derive_seed("medchem-inference", t.task_id, s), "") for t, s in missing
        ]

        def score(index, query, reply):
            task, seed = missing[index]
            if query != queries[index]:
                raise ValueError("evaluation response mismatch")
            row = score_reply(task, seed, reply)
            _prediction_details(task, reply, row)
            original = response_record(self.cfg, task, key, seed, reply)
            record = {"original": original, "checksum": digest([model, row, original])}
            with self.db:
                self.db.execute(
                    "INSERT INTO completion VALUES(?,?,?,?)",
                    (
                        model,
                        task.task_id,
                        seed,
                        zlib.compress(dumps(record).encode(), 3),
                    ),
                )
                self.db.execute(
                    "INSERT INTO cell VALUES(?,?,?,?)",
                    (model, task.task_id, seed, dumps(row)),
                )
            rows.append(row)
            progress(len(rows), total)

        # Both tables stay on the private evaluation volume. Never copy an
        # answer, individual score, task ID or dataset path into a report.
        self.fleet.ask(key, queries, lambda: None, fresh=True, on_reply=score)
        if len(rows) != total:
            raise RuntimeError("missing evaluation cells")
        return rows

    def _previous(self, generation, suite):
        if generation < 1:
            return None
        previous = self.reports / f"gate-{generation - 1:09d}.json"
        if previous.exists():
            report = read(previous)
            if report["suite_id"] == suite:
                return self._rows(report["model_id"])
        return None

    def _run(self, path, progress_path):
        job = _validate(path)
        role, key, generation = job["role"], job["key"], job["generation"]
        if role in FINAL:
            # Check the shared owner before even loading the protected data.
            claim = self.state / (role + ".json")
            if claim.exists():
                prior = read(claim)
                if any(prior.get(k) != v for k, v in job.items()):
                    raise ValueError("holdout cohort already locked")
            holdouts.acquire(self.private, self.state, job, continuous=True)
        tasks, seeds, suite = self._cohort(role)
        keys = [key] if role == "steer" else list(dict.fromkeys(["M0", key]))
        if role == "l2_holdout":
            keys.append(job["fixed"])
        identities = {k: self._identity(k, suite) for k in keys}
        if role in FINAL:
            # Bind the local suite and the asset-wide protocol owner. A
            # restart may finish exactly these arms, never substitute another.
            cohort = dict(job, suite_id=suite, identities=identities)
            if claim.exists() and read(claim) != cohort:
                raise ValueError("holdout cohort already locked")
            if not claim.exists():
                write(claim, cohort)
        rows = {}
        for arm in keys:

            def progress(completed, total, arm=arm):
                write(
                    progress_path,
                    dict(
                        job,
                        status="measuring",
                        model=arm,
                        completed=completed,
                        total=total,
                        updated_at=time.time(),
                    ),
                )

            rows[arm] = self._measure(arm, identities[arm], tasks, seeds, progress)
        previous = self._previous(generation, suite) if role == "gate" else None
        if generation == 1 and role == "gate":
            previous = rows["M0"]
        result = _comparison(
            job,
            tasks,
            rows[key],
            rows.get("M0"),
            rows.get(job.get("fixed")),
            previous,
            self.cfg["min_clusters"],
        )
        result.update(suite_id=suite, model_id=identities[key], finished_at=time.time())
        if role == "steer":
            write(self.steer / path.name, result)
        if role == "gate":
            # A later generation may have finished while this one was retrying.
            successor = self.reports / f"gate-{generation + 1:09d}.json"
            if successor.exists():
                other = read(successor)
                if other["suite_id"] == suite and other["vs_previous"] is None:
                    other["vs_previous"] = paired(
                        self._rows(other["model_id"]), rows[key], two_sided=True
                    )
                    write(successor, other)
        write(self.reports / path.name, result)
        progress_path.unlink(missing_ok=True)

    def poll(self):
        available = []
        steering = []
        for path in self.requests.glob("*.json"):
            if (
                not NAME.fullmatch(path.name)
                or (self.reports / path.name).is_file()
                or self.retry.get(path.name, (0, 0))[0] > time.monotonic()
            ):
                continue
            try:
                mtime = path.lstat().st_mtime_ns
            except FileNotFoundError:
                continue
            if path.name.startswith("steer-"):
                steering.append((int(path.stem.split("-")[1]), path))
            else:
                available.append((mtime, path))
        if not available and not steering:
            return False
        # Prefer one fresh, short steering job between independent gate jobs.
        # Do not interrupt long answers, reorder gate jobs, or let an endless
        # stream of steering requests starve the paired accuracy measurements.
        self.last_was_steer = bool(steering) and (
            not self.last_was_steer or not available
        )
        _, path = max(steering) if self.last_was_steer else min(available)
        progress = self.reports / path.with_suffix(".progress").name
        try:
            self._run(path, progress)
            self.retry.pop(path.name, None)
        except Exception as exc:  # noqa: BLE001 - isolate one broken job from other generations
            # Tracebacks may contain prompts. Keep these on our private volume.
            write(
                self.work / "errors" / path.name, {"traceback": traceback.format_exc()}
            )
            count = self.retry.get(path.name, (0, 0))[1] + 1
            backoff = min(60, 2 ** min(6, count - 1))
            self.retry[path.name] = time.monotonic() + backoff, count
            status = read(progress) if progress.is_file() else {}
            reason = (
                "missing_assets"
                if isinstance(exc, FileNotFoundError)
                else "invalid_input"
                if isinstance(exc, (ValueError, KeyError, TypeError))
                else "timeout"
                if isinstance(exc, TimeoutError)
                else "evaluation_error"
            )
            status.update(
                status="retry",
                reason=reason,
                attempts=count,
                retry_at=time.time() + backoff,
            )
            write(progress, status)
        return True


def serve():
    cfg = config()
    state = Path("/evalstate")
    fleet = Fleet(cfg, "/ckpt", state / "cache", evaluation=True)

    # A SIGTERM interrupts pending HTTP requests. SQLite commits each success
    # before publishing progress. SystemExit bypasses the per-request retry.
    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    with (state / "assessment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_for_servers(fleet)
        with closing(
            Assessment(
                fleet,
                cfg,
                requests="/requests",
                reports="/reports",
                private="/private",
                state=state,
            )
        ) as service:
            while True:
                if not service.poll():
                    time.sleep(1)


if __name__ == "__main__":
    serve()
