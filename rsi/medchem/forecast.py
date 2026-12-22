"""Supplemental, report-only forecast evaluation on the private GPU fleet.

Keep the existing assessment protocol and sealed cohorts untouched. The host
starts one evaluator, with priority for regular jobs between forecast batches.
No trainer, generator or model selector mounts these reports.
"""

from __future__ import annotations

import fcntl
import json
import signal
import time
import traceback
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path

import yaml

from rsi.continuous.serving import export_ready, export_valid, replay_lease
from rsi.store.schemas import derive_seed

from .assessment import Assessment, _stats, _validate
from .common import ROOT, config, digest, read, sha, write
from .data import keys
from .diagnostic_report import GenerationDiagnostics, ObservedFleet
from .evaluation import breakdown, forecast_comparison
from .inference import Fleet, wait_for_servers
from .tasks import MedChemFamily, unique

SUITE = "forecast-v1"
TOPICS = {
    "ordering": ("ranking", 0),
    "subset": ("ranking", 1),
    "classification": ("prediction", 1),
    "estimation": ("prediction", 0),
}
BATCH = 32


def frozen_tasks(private):
    """Reconstruct the exact frozen prompts and reject any partial cohort."""
    directory = private / SUITE
    manifest = read(directory / "manifest.json")
    path = directory / "cases.jsonl"
    if (
        directory.is_symlink()
        or path.is_symlink()
        or manifest["suite"] != SUITE
        or manifest["parent"] != digest(read(private / "manifest.json"))
        or not manifest["complete"]
        or manifest["counts"] != dict.fromkeys(TOPICS, manifest["per_topic"])
        or manifest["per_topic"] < 1
        or sha(path) != manifest["cases_sha256"]
    ):
        raise ValueError("invalid forecast manifest")
    seen, tasks = set(), []
    for line in path.read_text().splitlines():
        row = json.loads(line, object_pairs_hook=unique)
        case = row["case"]
        skill, variant = TOPICS[row["topic"]]
        markers = keys(case)
        if seen & markers:
            raise ValueError("forecast source collision")
        seen.update(markers)
        seed = derive_seed(SUITE, manifest["seed"], case["group"])
        task = MedChemFamily().make(
            case, skill, seed, role=SUITE, difficulty=1, variant=variant
        )
        if row["seed"] != seed or row["task_id"] != task.task_id:
            raise ValueError("changed forecast task")
        tasks.append(task)
    if Counter(t.verifier_spec["topic"] for t in tasks) != manifest["counts"]:
        raise ValueError("forecast task count mismatch")
    return manifest, tasks


class _Interleave:
    """Yield the fleet only after all replies in a window have been committed."""

    def __init__(self, fleet, window, between):
        self.fleet, self.window, self.between = fleet, window, between

    def __getattr__(self, attr):
        return getattr(self.fleet, attr)

    def ask(self, key, queries, check, *, fresh, on_reply):
        for start in range(0, len(queries), self.window):
            batch = queries[start : start + self.window]

            def reply(index, query, response, offset=start):
                on_reply(index + offset, query, response)

            self.fleet.ask(key, batch, check, fresh=fresh, on_reply=reply)
            if len(batch) == self.window:
                self.between()


class ForecastAssessment(Assessment):
    """Reuse durable assessment cells in a disjoint model/suite namespace."""

    def _measure(self, key, model, tasks, seeds, progress):
        # No diagnostics on steer or the single-use final arms.
        eligible = any(
            tasks
            and role in self.cohorts
            and any(tasks[0] is t for t in self.cohorts[role][0])
            for role in ("gate", SUITE)
        )
        previous = self.fleet
        if eligible:
            self.fleet = ObservedFleet(
                previous, GenerationDiagnostics(self.db), model, seeds
            )
        try:
            return super()._measure(key, model, tasks, seeds, progress)
        finally:
            self.fleet = previous

    def _run(self, path, progress_path):
        # Sealed jobs retain their original multi-arm claim and live paths.
        if not path.name.startswith(("gate-", "steer-")):
            return super()._run(path, progress_path)
        live = self.fleet.root
        with self._checkpoint(_validate(path)):
            if not path.name.startswith("gate-"):
                return super()._run(path, progress_path)
            if (self.private / SUITE).is_dir():
                self._interleaved_gate(path, progress_path, live)
            else:
                super()._run(path, progress_path)
            done = read(self.reports / path.name)
            model = done["model_id"]
            write(
                self.reports.parent / "diagnostics" / path.name,
                {
                    **{
                        k: done[k]
                        for k in ("key", "generation", "suite_id", "model_id")
                    },
                    "summary": GenerationDiagnostics(self.db).collect(
                        [model], self._rows(model)
                    ),
                },
            )

    def _interleaved_gate(self, path, progress_path, live):
        cfg = yaml.safe_load((ROOT / "configs/continuous.yaml").read_text())[
            "evaluation"
        ]
        if cfg["forecast_from_generation"] != 0 or cfg["forecast_batch_size"] != 32:
            raise ValueError("frozen all-generation forecast protocol")
        fleet = self.fleet

        def between():
            self.fleet = fleet
            # A gate may itself be using a replay. Resolve the next forecast
            # from /ckpt, then return to the leased gate copy even on failure.
            regular = fleet.root
            fleet.root = live
            try:
                self._poll_forecast()
            finally:
                fleet.root = regular
                self.fleet = scheduler

        scheduler = _Interleave(
            fleet, BATCH * cfg["regular_batches_per_forecast"], between
        )
        self.fleet = scheduler
        try:
            return super()._run(path, progress_path)
        finally:
            self.fleet = fleet

    def _forecast(self):
        if SUITE not in self.cohorts:
            manifest, tasks = frozen_tasks(self.private)
            seed = derive_seed(self.cfg["seed"], SUITE, 0)
            suite = digest([self.identity, manifest, self.cfg["effort"], seed, BATCH])
            claim = self.work / (SUITE + ".json")
            if claim.exists():
                if read(claim)["suite_id"] != suite:
                    raise ValueError("forecast protocol already locked")
            else:
                write(claim, {"suite_id": suite})
            self.cohorts[SUITE] = tasks, seed, suite
        return self.cohorts[SUITE]

    def _sample(self, job, directory, progress):
        tasks, seed, suite = self._forecast()
        key = job["key"]
        model = self._identity(key, suite)
        baseline = self._identity("M0", suite)
        rows, base = [], []
        for offset in range(0, len(tasks), BATCH):
            batch = tasks[offset : offset + BATCH]
            cache_id = digest([model, offset])
            cached = self._rows(cache_id, tasks=batch, key=key)
            if {(r["t"], r["seed"]) for r in cached} != {
                (t.task_id, seed) for t in batch
            }:

                def report(n, _, offset=offset):
                    detail = dict(
                        job,
                        status="measuring",
                        model_id=model,
                        suite_id=suite,
                        completed=offset + n,
                        total=len(tasks),
                        updated_at=time.time(),
                    )
                    write(
                        directory / "progress" / f"{job['generation']:09d}.json", detail
                    )
                    write(progress, detail)

                cached = self._measure(key, cache_id, batch, [seed], report)
                # Check for gate, steer and single-use jobs before the next
                # batch. Never cancel in-flight answers to switch adapters.
                if offset + len(batch) < len(tasks):
                    return
            rows.extend(cached)
            if key != "M0":
                base.extend(
                    self._rows(digest([baseline, offset]), tasks=batch, key="M0")
                )

        result = dict(
            job,
            suite_id=suite,
            stats=_stats(rows),
            topics=breakdown(rows, "topic"),
            finished_at=time.time(),
            descriptive_only=True,
            model_id=model,
            diagnostics=GenerationDiagnostics(self.db).collect(
                [digest([model, i]) for i in range(0, len(tasks), BATCH)], rows
            ),
        )
        if key != "M0":
            result["vs_m0"] = forecast_comparison(
                {"candidate": rows, "M0": base},
                "candidate",
                "M0",
                self.cfg["min_clusters"],
            )
        write(directory / f"{job['generation']:09d}.json", result)
        (directory / "progress" / f"{job['generation']:09d}.json").unlink(
            missing_ok=True
        )
        progress.unlink(missing_ok=True)

    def _pending_gate(self, directory):
        gates = sorted(self.reports.glob("gate-*.json"))
        base = (directory / "000000000.json").exists()
        # No generation cutoff. A reclaimed adapter may still be staging.
        for gate in gates:
            if not gate.stem.removeprefix("gate-").isdecimal():
                continue
            generation = int(gate.stem.split("-")[1])
            if (generation and not base) or (
                directory / f"{generation:09d}.json"
            ).exists():
                continue
            if self.retry.get((SUITE, generation), (0, 0))[0] > time.monotonic():
                continue
            try:
                key = _validate(self.requests / gate.name)["key"]
                if read(gate)["key"] != key:
                    return gate
            except (ValueError, OSError, TypeError, KeyError):
                # Record a retry for this generation only in _poll_forecast.
                return gate
            root = self.fleet.root
            if (
                key == "M0"
                or export_ready(root / key)
                or export_ready(root / ".forecast-cache" / key)
            ):
                return gate
        return None

    @contextmanager
    def _checkpoint(self, job):
        key = job["key"]
        original = self.fleet.root
        if key == "M0":
            yield
            return
        # An apparently complete live folder may be exactly why the host
        # staged a replay. Check the restored copy first, under its real lease.
        for root in (original / ".forecast-cache", original):
            folder = root / key
            if not export_ready(folder):
                continue
            with (
                replay_lease(folder) if root != original else nullcontext(),
                (folder / ".export.lock").open("rb") as lease,
            ):
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
                if not export_valid(folder, key):
                    continue
                try:
                    self.fleet.root = root
                    yield
                finally:
                    self.fleet.root = original
                return
        raise ValueError("evaluation replay integrity failure")

    def poll(self):
        return super().poll() or self._poll_forecast()

    def _poll_forecast(self):
        if time.monotonic() < getattr(self, "_next_check", 0):
            return False
        self._next_check = time.monotonic() + 10
        directory = self.reports.parent / SUITE
        progress = directory / "status.json"
        job = {"role": SUITE}
        try:
            if not (self.private / SUITE).is_dir():
                if not progress.exists():
                    write(progress, dict(job, status="unavailable"))
                return False
            gate = self._pending_gate(directory)
            if gate is None:
                return False
            job["generation"] = int(gate.stem.split("-")[1])
            original = _validate(self.requests / gate.name)
            job.update(generation=original["generation"], key=original["key"])
            target = directory / f"{job['generation']:09d}.json"
            if target.exists():
                return False
            key = job["key"]
            with self._checkpoint(job):
                scored = read(gate)
                if any(scored[k] != v for k, v in original.items()) or scored[
                    "model_id"
                ] != self._identity(key, scored["suite_id"]):
                    raise ValueError("forecast model does not match gate")
                self._sample(job, directory, progress)
            self.retry.pop((SUITE, job["generation"]), None)
            (directory / "retries" / gate.name).unlink(missing_ok=True)
            self._next_check = 0
        except Exception:  # noqa: BLE001 - never disrupt the main assessment queue
            write(
                self.work / "errors" / (SUITE + ".json"),
                {"traceback": traceback.format_exc()},
            )
            generation = job.get("generation")
            token = (SUITE, generation)
            count = self.retry.get(token, (0, 0))[1] + 1
            self.retry[token] = time.monotonic() + 60, count
            # Let the next available generation use the GPU during backoff.
            self._next_check = 0 if generation is not None else time.monotonic() + 60
            status = dict(job, status="retry", attempts=count, updated_at=time.time())
            if generation is not None:
                write(directory / "retries" / gate.name, status)
            write(progress, status)
        return True


def serve():
    cfg, state = config(), Path("/evalstate")
    fleet = Fleet(cfg, "/ckpt", state / "cache", evaluation=True)

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    with (state / "assessment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_for_servers(fleet)
        with closing(
            ForecastAssessment(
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
