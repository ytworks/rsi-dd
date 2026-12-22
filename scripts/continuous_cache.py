"""Oldest-first retention of committed MedChem snapshots. Dry run unless --apply."""

import argparse
import fcntl
import json
import os
import sqlite3
import stat
import struct
import tempfile
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

from rsi.continuous.serving import (
    BOUNDARY_VERSION,
    boundary_cursor,
    export_ready,
    export_valid,
    replay_lease,
    unseen,
)
from scripts.continuous_archive import (
    CONFIG,
    KEY,
    WEIGHTS,
    archive_boundary,
    archive_path,
    read,
    sha,
    stage_forecast,
    validate,
    verify_archive,
)
from scripts.continuous_archive import FILES as ARCHIVE_FILES
from scripts.continuous_reader import ledger_reader
from scripts.continuous_restore_check import boundary_rows, resume_inventory

FILES = {
    ".export.lock",
    "binding.json",
    "train_binding.json",
    "serve_binding.json",
    "optimizer.pt",
    "adapter/README.md",
    f"adapter/{CONFIG}",
    f"adapter/{WEIGHTS}",
    f"vllm/{CONFIG}",
    f"vllm/{WEIGHTS}",
}
ERRORS = (OSError, sqlite3.Error, ValueError, KeyError, TypeError, struct.error)


def inventory(folder, allowed, subdirs=()):
    """Only take ownership of the known layout. Reject links and foreign contents."""
    if folder.resolve() != folder:
        raise ValueError("unexpected checkpoint path")
    size = 0
    for path in folder.rglob("*"):
        st = path.lstat()
        name = path.relative_to(folder).as_posix()
        if stat.S_ISDIR(st.st_mode) and name in subdirs:
            continue
        if name not in allowed or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError(f"unexpected checkpoint entry: {path}")
        size += st.st_blocks * 512
    return size


def committed(root):
    """Read a consistent ledger snapshot without ever pruning via a directory glob."""
    ledger = root / "state/ledger.db"
    keys = [p.name for p in (root / "ckpt").iterdir() if KEY.fullmatch(p.name)]
    with ledger_reader(ledger) as db:
        db.execute("BEGIN")
        state = json.loads(db.execute("SELECT body FROM run WHERE id=1").fetchone()[0])
        pending = db.execute("SELECT body FROM pending WHERE id=1").fetchone()
        rows = []
        for key in keys:
            entry = db.execute(
                "SELECT step,ended,generation,body FROM steps WHERE key=?", (key,)
            ).fetchone()
            if not entry:  # May be between atomic rename and SQL commit, or a control.
                continue
            step, ended, generation, body = entry
            row = json.loads(body)
            if (step, bool(ended), generation, key) != (
                row["step"],
                row["ended"],
                row["generation"],
                row["key"],
            ) or row["identity"] != state["identity"]:
                raise ValueError("checkpoint does not belong to this run")
            rows.append(row)
    rows.sort(key=lambda row: row["step"])
    if (
        not rows
        or rows[-1]["key"] != state["latest"]
        or rows[-1]["step"] != state["step"]
    ):
        raise ValueError("latest committed snapshot missing or advanced, retry later")
    tip = rows[-1]
    folder = root / "ckpt" / tip["key"]
    if folder.resolve() != folder:
        raise ValueError("invalid latest checkpoint path")
    validate(folder, tip, full=True)
    pins = {tip["key"], tip["parent"], "M0"}
    if pending:
        batch = json.loads(pending[0])
        pins.update((batch["key"], batch["parent"]))
        if batch.get("reference_key"):
            pins.add(batch["reference_key"])
        pins.update(
            (ex.get("native") or {})["teacher"]
            for ex in batch.get("examples", [])
            if (ex.get("native") or {}).get("teacher")
        )
    return state, rows, pins


def protected(root, pins):
    """A generation may be served long after a newer one has begun training."""
    if (root / "state/branch.json").exists():
        pins.add(read(root / "state/branch.json")["parent"])
    served = read(root / "serve/latest.json")
    pins.add(served["key"])
    current = read(root / "state/current.json")
    pins.add(current["latest"])
    if current.get("generation_start"):
        pins.add(current["generation_start"])
    for p in (root / "incoming").glob("*/progress.json"):
        pins.add(read(p)["key"])
    # The selector replaces its registry before releasing the lease on a
    # candidate. Read transient claims FIRST while holding retention.lock.
    directory = root / "incoming/champions"
    for path in (
        *directory.glob("*.pins.json"),
        directory / "registry.json",
        directory / "educators.json",
    ):
        if path.exists():
            row = read(path)
            pins.update(row.get("pins", []))
            pins.update(
                row.get(k)
                for k in ("general", "teaching", "curriculum", "candidate", "queued")
            )
            pins.update(row.get("specialists", {}).values())
    meta = root / "meta"
    decision = read(meta / "decision.json") if (meta / "decision.json").exists() else {}
    if decision.get("status") == "shortlisted":
        # A shortlist is a live training consumer between GPU allocations.
        # The next stage needs the original optimizer and RNG as well as LoRA.
        pins.add(decision["parent"])
    for path in (meta / "incompatible").glob("*.json"):
        record = read(path)
        chain = record.get("strategy_id") or record.get("trial_id")
        if (
            isinstance(chain, str)
            and len(chain) == 32
            and all(c in "0123456789abcdef" for c in chain)
            and (meta / "retired" / chain / "receipt.json").is_file()
        ):
            receipt = read(meta / "retired" / chain / "receipt.json")
            if any(
                k in receipt
                and all(
                    receipt[k].get(field) == record.get(field)
                    for field in (
                        "trial_id",
                        "code",
                        "key",
                        "incumbent_key",
                        "candidate_key",
                    )
                )
                for k in ("request", "paused")
            ):
                continue
        pins.update(record.get(k) for k in ("key", "incumbent_key", "candidate_key"))
    if (meta / "paused.json").exists():
        paused = read(meta / "paused.json")
        pins.update(paused.get(k) for k in ("key", "incumbent_key", "candidate_key"))
    if (meta / "request.json").exists():
        job = read(meta / "request.json")
        result = decision
        if job.get("role") in ("teaching", "curriculum"):
            role_path = meta / "role-decision.json"
            result = read(role_path) if role_path.exists() else {}
        if (
            (meta / "active.json").exists()
            or (meta / "drain.json").exists()
            or result.get("generation") != job["generation"]
        ):
            pins.update(job.get(k) for k in ("key", "incumbent_key", "candidate_key"))
    # Gate and steer are checked separately against the ledger for each boundary.
    for pattern in ("sealed-*.json", "l2_holdout-*.json"):
        for p in (root / "requests/continuous").glob(pattern):
            job = read(p)
            result = root / "reports/continuous" / p.name
            if not result.exists() or not finished(read(result), job):
                pins.update((job["key"], job.get("fixed")))
    return min(current["step"], served["step"]) - 1


def finished(report, job):
    return bool(
        isinstance(report, dict)
        and report.get("finished_at")
        and isinstance(report.get("stats"), dict)
        and report["stats"].get("responses")
        and all(report.get(k) == v for k, v in job.items())
    )


def evaluated(root, row):
    # MedChem-Local-v3 requires all responses, even zero-credit ones.
    for role, required in (("gate", 192 * 3), ("steer", 32)):
        job = {"role": role, "generation": row["generation"], "key": row["key"]}
        name = f"{role}-{row['generation']:09}.json"
        report = root / "reports/continuous" / name
        if not report.exists():
            return False
        result = read(report)
        if not finished(result, job) or result["stats"]["responses"] != required:
            return False
    return True


def shared_export(root, folder, fingerprint):
    # The evaluator caches by content, independently of generation IDs.
    for p in (root / "ckpt").glob("*/binding.json"):
        if p.parent == folder or not KEY.fullmatch(p.parent.name):
            continue
        try:
            if read(p)["served"] == fingerprint:
                return True
        except ERRORS:
            # Never retire a private admission if another owner is uncertain.
            return True
    return False


def reclaim(root, row, *, apply):
    folder = root / "ckpt" / row["key"]
    if (root / "state/jobs" / f"{row['step']:012}.json").exists():
        return 0
    if not row["ended"] and (folder / "optimizer.pt").exists():
        return 0
    size = inventory(folder, FILES, {"vllm", "adapter"})
    with (folder / ".export.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        training = validate(folder, row, full=row["ended"])
        served = read(folder / "serve_binding.json")
        copy = folder / "vllm" / WEIGHTS
        # The previous cleaner could have already reclaimed just this copy.
        if (
            not KEY.fullmatch(served["served"])
            or any(served[k] != v for k, v in training.items())
            or (copy.exists() and sha(copy) != served["served"])
        ):
            raise ValueError("inconsistent serving copy")
        if row["ended"] and apply:
            # Never retire a boundary on the strength of a directory name.
            # Include the complete PEFT file, not just its tensor fingerprint.
            hashes = verify_archive(root, row)["sha256"]
            if (
                hashes[f"adapter/{WEIGHTS}"] != sha(folder / "adapter" / WEIGHTS)
                or hashes[f"vllm/{WEIGHTS}"] != served["served"]
                or hashes[f"vllm/{CONFIG}"] != served["served_config"]
            ):
                raise ValueError("retained generation differs from original")
        admitted = root / "admitted" / served["served"][:16]
        remove_admitted = (
            row["ended"]
            and admitted.is_dir()
            and not shared_export(root, folder, served["served"])
        )
        if remove_admitted:
            size += inventory(admitted, {CONFIG, WEIGHTS})
            if sha(admitted / WEIGHTS) != served["served"]:
                raise ValueError("admitted export differs from served adapter")
        if apply:
            # Only registered artifacts are moved. A crash cannot partially erase a
            # visible checkpoint. M0 and all external data live outside this tree.
            with tempfile.TemporaryDirectory(dir=root, prefix=".retiring-") as temp:
                if remove_admitted:
                    admitted.rename(Path(temp) / "admitted")
                folder.rename(Path(temp) / "snapshot")
        return size


def publish(root, result):
    path = root / "retention.json"
    previous = read(path) if path.exists() else {}
    now = result["time"]
    history = [x for x in previous.get("history", []) if now - 86400 <= x["time"] < now]
    history.append(
        {
            "time": now,
            "retained_bytes": result["retained_bytes"],
            "archive_bytes": result["archive_bytes"],
        }
    )
    result.update(
        total_removed=previous.get("total_removed", 0) + result["removed"],
        total_bytes=previous.get("total_bytes", 0) + result["removed_bytes"],
        history=history,
    )
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as f:
        json.dump(result, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def _archive(root, rows, state, pins):
    """Keep every available boundary, including any explicit pre-upgrade rescue."""
    sources = {
        row["generation"]: (row, root / "ckpt" / row["key"])
        for row in rows
        if row["ended"]
    }
    # A previous cleaner may already have retired a rescued checkpoint. Only
    # import it if its identity and tensors agree with this run's own ledger.
    for folder in (root / "protected-lora").glob("G[0-9]*"):
        number = folder.name[1:]
        if not number.isdecimal() or int(number) < 1:
            continue
        generation = int(number)
        if generation in sources or archive_path(root, generation).exists():
            continue
        with ledger_reader(root / "state/ledger.db") as db:
            entry = db.execute(
                "SELECT body FROM steps WHERE ended=1 AND generation=?", (generation,)
            ).fetchone()
        if entry:
            row = json.loads(entry[0])
            if row["identity"] != state["identity"] or row["generation"] != generation:
                raise ValueError("rescued checkpoint does not belong to this run")
            sources[generation] = (row, folder)
    copied, pending, errors = [], [], 0
    for generation, (row, folder) in sorted(sources.items()):
        try:
            if archive_boundary(root, row, folder):
                copied.append(generation)
        except ERRORS as exc:
            pins.add(row["key"])
            pending.append(generation)
            if not isinstance(exc, BlockingIOError):
                errors += 1
                traceback.print_exc()
    archives = []
    size = 0
    for directory in (root / "archive-lora").glob("G[0-9]*"):
        number = directory.name[1:]
        if not number.isdecimal() or directory.is_symlink():
            continue
        try:
            size += sum(
                (directory / name).lstat().st_blocks * 512
                for name in (*ARCHIVE_FILES, "manifest.json")
            )
        except OSError:
            if int(number) not in pending:
                errors += 1
            continue
        archives.append(int(number))
    return {
        "archived": copied,
        "archive_pending": pending,
        "archive_errors": errors,
        "archive_count": len(archives),
        "archive_latest": max(archives, default=None),
        "archive_bytes": size,
    }


def _release_replay(root, folder, row, *, damaged=False, selection=False):
    """Release only the temporary copy and a private admission unique to it."""
    allowed = {".export.lock", "binding.json", f"vllm/{CONFIG}", f"vllm/{WEIGHTS}"}
    inventory(folder, allowed, {"vllm"})
    lease = folder / ".export.lock"
    with (
        replay_lease(folder, exclusive=True),
        lease.open("rb") if lease.exists() else nullcontext() as lock,
    ):
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Never trust a path or fingerprint supplied by a damaged staging
        # copy. The archive remains authoritative and is never removed.
        fingerprint = verify_archive(root, row, replay=True)["sha256"][
            f"vllm/{WEIGHTS}"
        ]
        admitted = root / "admitted" / fingerprint[:16]
        with tempfile.TemporaryDirectory(dir=root, prefix=".finished-replay-") as tmp:
            if (
                not selection
                and not damaged
                and admitted.is_dir()
                and not shared_export(root, folder, fingerprint)
            ):
                inventory(admitted, {CONFIG, WEIGHTS})
                if sha(admitted / WEIGHTS) != fingerprint:
                    raise ValueError("wrong admission")
                admitted.rename(Path(tmp) / "admitted")
            folder.rename(Path(tmp) / "snapshot")


def _selector(root, state):
    """An uninitialized registry owns every unobserved generation by default."""
    marker = root / "state/branch.json"
    if state.get("fixed") or (
        marker.is_file() and not read(marker)["teacher_selection"]
    ):
        return None
    path = root / "incoming/champions/registry.json"
    registry = read(path) if path.is_file() else {}
    floor = state.get("inherited_generations", 0)
    head, gaps = boundary_cursor(registry, floor)
    registry.update(
        boundary_version=BOUNDARY_VERSION,
        boundary_head=head,
        boundary_gaps=sorted(gaps),
    )
    return registry


def _replay_valid(root, folder, row):
    """Require the exact archived binding plus both files named by it."""
    if not export_ready(folder):
        return False
    manifest = read(archive_path(root, row["generation"]) / "manifest.json")
    return (
        manifest["key"] == row["key"]
        and manifest["identity"] == row["identity"]
        and sha(folder / "binding.json") == manifest["sha256"]["binding.json"]
        and export_valid(folder, row["key"])
    )


def _selection(root, state, registry, pins):
    """Stage missing teachers separately from optimizer and private replay files.

    Restore at most one new candidate per sweep. Already claimed candidates
    stay available while the registry, a worker or an active trial owns them.
    """
    ckpt = root / "ckpt"
    restored, missing = [], []
    for gen, row in boundary_rows(
        root, state["identity"], state.get("inherited_generations", 0) + 1
    ).items():
        key = row["key"]
        replay = ckpt / ".selection-cache" / key
        required = unseen(registry, gen) or key in pins
        try:
            if replay.is_dir():
                if not required:
                    _release_replay(root, replay, row, selection=True)
                    continue
                if _replay_valid(root, replay, row) or restored:
                    continue
                _release_replay(root, replay, row, damaged=True, selection=True)
            if not required or restored or export_valid(ckpt / key, key):
                continue
            if (root / "state/jobs" / f"{row['step']:012}.json").exists():
                continue
            stage_forecast(root, row, selection=True)
            restored.append(gen)
        except BlockingIOError:
            continue
        except ERRORS:
            missing.append(gen)
            traceback.print_exc()
    return {"selection_restored": restored, "selection_missing": missing}


def _regular_requests(root, row, skip, failed):
    """Only a pending, immutable request for this boundary can claim its replay."""
    pending = []
    for role in ("gate", "steer"):
        name = f"{role}-{row['generation']:09d}.json"
        request = root / "requests/continuous" / name
        if (
            name in skip
            or (root / "reports/continuous" / name).is_file()
            or not request.is_file()
        ):
            continue
        try:
            expected = {
                "role": role,
                "generation": row["generation"],
                "key": row["key"],
            }
            if (
                request.is_symlink()
                or request.stat().st_size > 4096
                or read(request) != expected
            ):
                raise ValueError("invalid request")
            pending.append(name)
        except ERRORS:
            failed[name] = "request differs from ledger"
    return pending


def _forecast(root, state, *, skip=(), regular_skip=(), supplemental=True):
    """Share one disposable replay between regular and supplemental assessment."""
    waiting, ready, failed = [], [], {}
    result = {
        "forecast_pending": waiting,
        "forecast_replay": None,
        "forecast_errors": 0,
        "forecast_failed": failed,
        "regular_failed": {},
        "regular_deferred": [],
    }
    if (root / "state/branch.json").exists():
        return result  # development trials never open either private cohort

    def fail(gen, reason):
        failed[gen] = reason
        result["forecast_errors"] += 1

    baseline = {}
    try:
        base = root / "reports/forecast-v1/000000000.json"
        baseline = read(base) if supplemental and base.is_file() else {}
        if (
            supplemental
            and base.exists()
            and (
                not finished(
                    baseline, {"role": "forecast-v1", "generation": 0, "key": "M0"}
                )
                or not baseline.get("suite_id")
            )
        ):
            raise ValueError("invalid baseline")
    except ERRORS:
        fail(0, "invalid baseline")
        baseline = {}
    if supplemental and not baseline:
        waiting.append(0)
    try:
        rows = boundary_rows(root, state["identity"], 1)
    except ERRORS:
        fail(0, "invalid ledger")
        traceback.print_exc()
        return result
    for gen, row in rows.items():
        key = row["key"]
        folder = root / "ckpt/.forecast-cache" / key
        regular = _regular_requests(root, row, regular_skip, result["regular_failed"])
        extra = False
        try:
            report = root / "reports/forecast-v1" / f"{gen:09d}.json"
            job = {"role": "forecast-v1", "generation": gen, "key": key}
            if supplemental and report.is_file():
                final = read(report)
                if not (
                    finished(final, job)
                    and baseline
                    and final.get("suite_id") == baseline["suite_id"]
                    and final["stats"]["responses"] == baseline["stats"]["responses"]
                ):
                    raise ValueError("invalid supplemental report")
            elif supplemental:
                waiting.append(gen)
                gate = root / "reports/continuous" / f"gate-{gen:09d}.json"
                if gen not in skip and gate.is_file():
                    if read(gate)["key"] != key:
                        fail(gen, "gate checkpoint differs from ledger")
                    else:
                        extra = bool(baseline)
        except ERRORS:
            if gen not in waiting:
                waiting.append(gen)
            fail(gen, "invalid supplemental report")
        try:
            if not regular and not extra:
                if folder.is_dir():
                    _release_replay(root, folder, row, damaged=gen in skip)
                continue
            if folder.is_dir():
                if _replay_valid(root, folder, row):
                    result["forecast_replay"] = gen
                    continue
                _release_replay(root, folder, row, damaged=True)
                result["forecast_errors"] += 1
            if not export_valid(root / "ckpt" / key, key):
                # Failures before this slot becomes available must not exhaust
                # the retry budget for the newly restored copy.
                result["regular_deferred"].extend(regular)
                ready.append((row, regular, extra))
        except BlockingIOError:
            # Never stage another generation while this slot is still leased.
            result["forecast_replay"] = gen
        except ERRORS:
            result["regular_failed"].update(dict.fromkeys(regular, "invalid replay"))
            if extra or not regular:
                fail(gen, "invalid report or replay")
            traceback.print_exc()
    if result["forecast_replay"] is None:
        for row, regular, extra in ready:
            try:
                stage_forecast(root, row)
                result["forecast_replay"] = row["generation"]
                break
            except ERRORS:
                reason = "unavailable or invalid archive"
                result["regular_failed"].update(dict.fromkeys(regular, reason))
                if extra:
                    fail(row["generation"], reason)
                traceback.print_exc()
    return result


def sweep(root, *, apply=False, archive_only=False):
    root = root.resolve()
    with (root / "retention.lock").open("a") if apply else nullcontext() as lock:
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
        state, rows, pins = committed(root)
        archive = _archive(root, rows, state, pins) if apply else {}
        if archive_only:
            return archive
        # Read the observation watermark before claims, so a concurrent
        # handoff cannot make an old queue look like a completed diagnosis.
        registry = _selector(root, state)
        cutoff = protected(root, pins)
        errors, removed_bytes, removed = archive.get("archive_errors", 0), 0, []
        for row in rows:
            step, key = row["step"], row["key"]
            if step < 1 or step >= cutoff or key in pins:
                continue
            if row["ended"] and (
                row["generation"] >= state["completed"]
                or (registry is not None and unseen(registry, row["generation"]))
            ):
                continue
            try:
                if row["ended"] and not evaluated(root, row):
                    continue
                size = reclaim(root, row, apply=apply)
                if size:
                    removed.append(step)
                    removed_bytes += size
            except (FileNotFoundError, BlockingIOError):
                # A concurrent export or reader may still be using this snapshot.
                continue
            except ERRORS:
                errors += 1
                traceback.print_exc()
        if apply:
            if registry is not None:
                archive.update(_selection(root, state, registry, pins))
                errors += len(archive["selection_missing"])
            forecast = _forecast(root, state)
            archive.update(forecast)
            errors += forecast["forecast_errors"] + len(forecast["regular_failed"])
        retained_bytes = 0
        for path in (root / "ckpt").rglob("*"):
            try:
                st = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                retained_bytes += st.st_blocks * 512
        remaining = [row for row in rows if (root / "ckpt" / row["key"]).is_dir()]
        result = {
            **archive,
            "resume_inventory": resume_inventory(root, state, rows),
            "time": time.time(),
            "applied": apply,
            "removed": len(removed),
            "removed_bytes": removed_bytes,
            "remaining": len(remaining),
            "retained_bytes": retained_bytes,
            "errors": errors,
            "boundaries": [row["generation"] for row in remaining if row["ended"]],
            "through": state["step"],
            "steps": removed,
        }
        if apply:
            publish(root, result)
        return {k: v for k, v in result.items() if k != "history"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--watch-epoch")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--archive-only", action="store_true", help="skip all reclamation"
    )
    args = parser.parse_args()
    if args.archive_only and (not args.apply or args.watch_epoch):
        parser.error("--archive-only requires --apply and a single pass")
    root = args.root.resolve()
    publisher = None
    while True:
        if args.watch_epoch:
            supervisor = read(root / "supervisor.json")
            if (
                supervisor.get("epoch") != args.watch_epoch
                or supervisor.get("stopped")
                or (root / "state/stop").exists()
                or time.time() - supervisor["time"] > 180
            ):
                return
        try:
            result = sweep(root, apply=args.apply, archive_only=args.archive_only)
            if (
                not args.watch_epoch
                or result["removed"]
                or result["errors"]
                or result.get("archived")
            ):
                print(json.dumps(result), flush=True)
            if args.archive_only and result["archive_pending"]:
                raise SystemExit("generation archive incomplete, retry")
        except ERRORS:
            if not args.watch_epoch:
                raise
            traceback.print_exc()
        if not args.watch_epoch:
            return
        # Reporting and uploads must never hold retention.lock or stall archival.
        if args.apply and (publisher is None or publisher.poll() is not None):
            try:
                from scripts.continuous_release import launch

                publisher = launch(root)
            except (ImportError, OSError):
                traceback.print_exc()
        time.sleep(60)


if __name__ == "__main__":
    main()
