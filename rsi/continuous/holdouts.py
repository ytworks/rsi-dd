"""Shared one-shot ownership for both local MedChem evaluation services.

Only this directory is mounted by both evaluators. It holds no model output,
measurements, scores, training history or operator credentials. Hard-link
publication on the same filesystem elects one owner even across containers.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from .atomic import sync_directory

ROLES = ("sealed", "l2_holdout")
CONFLICT = "another final comparison was already requested"


def _read(path):
    if path.is_symlink():
        return {"conflict": True}
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (ValueError, IsADirectoryError):
        return {"conflict": True}
    return data if isinstance(data, dict) and data else {"conflict": True}


def _path(directory, role):
    if role not in ROLES or directory.is_symlink():
        raise ValueError("invalid shared holdout")
    return directory / (role + ".json")


def check(directory, role, owner):
    existing = _read(_path(directory, role))
    if existing is not None and existing != owner:
        raise ValueError(CONFLICT)
    return existing is not None


def _reserve(directory, role, owner):
    path = _path(directory, role)
    if check(directory, role, owner):
        # The original writer may have stopped between link() and the
        # directory sync. A retry (including a mounted evaluator) must
        # establish the same durability before touching a protected panel.
        sync_directory(directory)
        return
    # Never overwrite another attempt. An interrupted writer either owns a
    # complete durable file or has no claim and can safely start again.
    with tempfile.NamedTemporaryFile(mode="w", dir=directory) as slot:
        json.dump(owner, slot, sort_keys=True, allow_nan=False)
        slot.flush()
        os.fsync(slot.fileno())
        try:
            os.link(slot.name, path)
        except FileExistsError:
            if not check(directory, role, owner):
                raise ValueError(CONFLICT) from None
        sync_directory(directory)


def _previous(assets, role):
    """Recognize pre-registry uses without importing any scores or examples."""
    finite = _read(assets / "evalstate" / (role + ".json"))
    if finite:
        yield {"finite": finite}
    else:
        for path in (assets / "reports").glob("*.json"):
            record = _read(path) or {}
            result = record.get("result", {})
            if (
                record.get("conflict")
                or not isinstance(result, dict)
                or result.get("role") == role
            ):
                yield {"conflict": True}
                break

    shared = assets / "continuous"
    prior = _read(shared / f".{role}-claim.json")
    if prior:
        yield prior
    fields = ("role", "key", "generation") + (
        ("fixed",) if role == "l2_holdout" else ()
    )
    for root in shared.glob("*"):
        if not root.is_dir():
            continue
        identified = prior and prior.get("lineage") == root.name
        incomplete = False
        for record in (
            root / "evalstate" / (role + ".json"),
            *(root / "requests/continuous").glob(f"{role}-*.json"),
            *(root / "reports/continuous").glob(f"{role}-*.json"),
            *(root / "reports/continuous").glob(f"{role}-*.progress"),
        ):
            data = _read(record)
            if data is None:
                continue
            if not all(field in data for field in fields):
                incomplete = True
                continue
            identified = True
            yield {"lineage": root.name, "request": {k: data[k] for k in fields}}
        if incomplete and not identified:
            yield {"conflict": True}


def prepare(assets):
    """Host migration before either evaluator starts, including old report-only runs."""
    directory = assets / "holdouts"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for role in ROLES:
        if _read(_path(directory, role)) is not None:
            continue
        previous = list(_previous(assets, role))
        if previous:
            owner = previous[0]
            if any(item != owner for item in previous):
                owner = {"conflict": True}
            _reserve(directory, role, owner)
    # A bind mount need not be a separate filesystem. Require the host's
    # sentinel, not Path.is_mount(), which misses same-device bind mounts.
    sentinel = directory / ".ready"
    if sentinel.is_symlink():
        raise ValueError("invalid shared holdout mount")
    if not sentinel.is_file():
        sentinel.touch(exist_ok=True)
    # A visible marker or imported claim can outlive a failed first sync.
    # Repeat both barriers before every handover, even on a warm mount.
    sync_directory(directory)
    sync_directory(assets)
    return directory


def reserve(assets, owner):
    role = owner["request"]["role"]
    _reserve(prepare(assets), role, owner)


def acquire(private, state, job, *, continuous):
    """Admit the exact original request only, before any protected draw."""
    if Path(private) == Path("/private"):
        # Containers cannot see sibling lineages, only the shared claim mount.
        directory = Path("/holdouts")
        sentinel = directory / ".ready"
        if sentinel.is_symlink() or not sentinel.is_file():
            raise ValueError("missing shared evaluation claim mount")
        lineage = os.environ.get("MC_LINEAGE")
        if continuous and not lineage:
            raise ValueError("missing evaluation lineage")
    else:
        directory = prepare(Path(private).parent)
        lineage = Path(state).parent.name
    owner = {"lineage": lineage, "request": job} if continuous else {"finite": job}
    _reserve(directory, job["role"], owner)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
