"""Host-only archive of completed comparison draws, outside all training mounts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from .atomic import sync_directory


def location(root, trial_id):
    if not re.fullmatch(r"[0-9a-f]{32}", trial_id):
        raise ValueError("invalid archived trial id")
    return root / "evalstate" / "meta-originals" / f"{trial_id}.zip"


def _sources(root, job, status):
    sources = {"journal": root / "trials" / ("trial-" + job["trial_id"]) / "journal"}
    strategy = job.get("strategy_id", "")
    if status != "shortlisted" and re.fullmatch("[0-9a-f]{32}", strategy):
        sources["material"] = root / "trials" / ("strategy-" + strategy)
    for prefix, directory in sources.items():
        if directory.is_symlink() or directory.parent.is_symlink():
            raise ValueError("unexpected link in trial workspace")
        for kind in ("replies", "scores"):
            folder = directory / kind
            if folder.is_symlink():
                raise ValueError("unexpected link in trial evidence")
            for file in sorted(folder.glob("*.json")):
                if file.is_symlink() or not re.fullmatch(
                    r"[0-9a-f]{64}\.json", file.name
                ):
                    raise ValueError("invalid trial evidence file")
                yield f"{prefix}/{kind}/{file.name}", file


def _verify_existing(target, job, decision, files):
    """Recheck data and settlement before retrying a failed publication."""
    try:
        with ZipFile(target) as z:
            manifest = json.loads(z.read("manifest.json"))
            if manifest["request"] != job or manifest["decision"] != decision:
                raise ValueError("archived trial changed")
            if files and files.keys() != manifest["files"].keys():
                raise ValueError("trial evidence changed after archival")
            for name, checksum in manifest["files"].items():
                raw = z.read(name)
                if hashlib.sha256(raw).hexdigest() != checksum or (
                    files and files[name].read_bytes() != raw
                ):
                    raise ValueError("trial reply differs from archive")
            _require_evidence(job, decision, manifest["files"])
    except (BadZipFile, KeyError) as exc:
        raise ValueError("invalid trial archive") from exc


def _target(root, job):
    target = location(root, job["trial_id"])
    if any(p.is_symlink() for p in (target, target.parent, target.parent.parent)):
        raise ValueError("invalid private archive path")
    return target


def archived_charge(root, job):
    """Recover only the settled cost, never a decision or a new job.

    Older supervisors published the archive before recording the allocation's
    end or cost. Repeating settlement with today's wall clock can therefore
    disagree with their receipt. persist() still compares the entire rebuilt
    decision and all the original evidence before any publication.
    """
    target = _target(root, job)
    if not target.exists():
        return None
    try:
        with ZipFile(target) as z:
            manifest = json.loads(z.read("manifest.json"))
        decision = manifest["decision"]
        charge = decision["slice_gpu_seconds"][job["slice_id"]]
        if (
            manifest["request"] != job
            or decision["trial_id"] != job["trial_id"]
            or decision["slice_id"] != job["slice_id"]
            or type(charge) not in (float, int)
            or not math.isfinite(charge)
            or charge < 0
            or decision["gpu_seconds"] != charge
        ):
            raise ValueError("archived trial changed")
        return charge
    except (BadZipFile, TypeError, KeyError) as exc:
        raise ValueError("invalid trial archive") from exc


def _sync_archive(target):
    # A failed or first publication may still have unsynced ancestor names.
    # Repeat the full barrier even when the ZIP is already visible on retry.
    for directory in target.parents[:3]:  # meta-originals, evalstate, run
        sync_directory(directory)


def _require_evidence(job, decision, files):
    if (
        job.get("recipe", {}).get("native_learning")
        and job.get("role") in ("teaching", "curriculum")
        and decision["status"] in ("adopted", "unchanged")
    ):
        # Native role comparisons score the parent and each crossed arm
        # on the same panel. Never publish a winner with missing originals.
        scores = [k for k in files if k.startswith("journal/scores/")]
        trials = decision.get("trials", [])
        expected = sum(t["cells"] for t in trials) + (
            trials[0]["cells"] if trials else 0
        )
        if (
            not scores
            or (expected and len(scores) != expected)
            or any(k.replace("/scores/", "/replies/") not in files for k in scores)
        ):
            raise ValueError("incomplete educator evidence")


def persist(root: Path, job, decision):
    """Publish before releasing the active slice or deleting temporary models.

    A failed write leaves the worker journal intact. Repeating settlement can
    never replace an earlier archive with a different or empty journal.
    """
    target = _target(root, job)
    files = dict(_sources(root, job, decision["status"]))
    if target.exists():
        _verify_existing(target, job, decision, files)
        _sync_archive(target)
        return
    _require_evidence(job, decision, files)
    if not files:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "record.zip"
        with staged.open("xb") as out:
            os.fchmod(out.fileno(), 0o600)
            with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=2) as z:
                for name, file in files.items():
                    raw = file.read_bytes()
                    hashes[name] = hashlib.sha256(raw).hexdigest()
                    z.writestr(name, raw)
                z.writestr(
                    "manifest.json",
                    json.dumps(
                        {"request": job, "decision": decision, "files": hashes},
                        sort_keys=True,
                        allow_nan=False,
                    ),
                )
            out.flush()
            os.fsync(out.fileno())
        os.replace(staged, target)
        _sync_archive(target)


def load_cell(root, trial_id, field, name):
    with ZipFile(location(root, trial_id)) as z:
        manifest = json.loads(z.read("manifest.json"))
        member = f"journal/{field}/{name}.json"
        raw = z.read(member)
        if (
            manifest["request"]["trial_id"] != trial_id
            or hashlib.sha256(raw).hexdigest() != manifest["files"][member]
        ):
            raise ValueError("archived cell changed")
        return json.loads(raw)
