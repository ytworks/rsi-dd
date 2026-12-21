"""Offline, isolated comparison branches from the stopped main tip or clean M0.

No subprocesses, model loading, or edits to the source run. The caller must
hold the host's exclusive run lease while checking the source and copying.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from rsi.continuous.experiments import ARMS, SEEDS, V3_ARMS, fingerprint, spec
from scripts.continuous_archive import KEY, validate
from scripts.continuous_cache import FILES, inventory
from scripts.continuous_host import lease, read, setup, write


def _copy_tip(source, staging, expected):
    state = source / "state"
    command, final = read(state / "command.json"), read(source / "supervisor.json")
    if (
        not (state / "stop").is_file()
        or not final.get("stopped")
        or not command.get("epoch")
        or final.get("epoch") != command["epoch"]
    ):
        raise ValueError("source is not stopped")
    destination = staging / "state/ledger.db"
    # SQLite may create -shm and -wal even on a mode=ro open. The host lease
    # excludes writers, so copy the committed WAL too and recover only here.
    # A byte copy also leaves uncheckpointed commits visible to quick_check.
    for suffix in ("", "-wal"):
        file = state / ("ledger.db" + suffix)
        if file.is_symlink() or file.resolve() != file:
            raise ValueError("unsafe ledger path")
        if suffix and not file.exists():
            continue
        if not file.is_file():
            raise ValueError("missing or invalid ledger file")
        shutil.copyfile(file, staging / "state" / file.name)
    with closing(sqlite3.connect(destination)) as db:
        if (
            db.execute("PRAGMA quick_check").fetchall() != [("ok",)]
            or db.execute("SELECT 1 FROM pending").fetchone()
        ):
            raise ValueError("unclean training ledger or pending reservation")
        run = json.loads(db.execute("SELECT body FROM run WHERE id=1").fetchone()[0])
        current = read(state / "current.json")
        if (
            run["step"] != expected
            or expected < 2
            or run["epoch"] != command["epoch"]
            or any(
                run[k] != current.get(k)
                for k in ("epoch", "latest", "identity", "completed", "step", "within")
            )
        ):
            raise ValueError("stopped tip differs from request")
        parent, count, generation, within = "M0", 0, 0, 0
        for step, key, previous, g, ended, body in db.execute(
            "SELECT step,key,parent,generation,ended,body FROM steps ORDER BY step"
        ):
            row = json.loads(body)
            if (
                step != count + 1
                or previous != parent
                or not KEY.fullmatch(key)
                or g != generation + 1
                or row["identity"] != run["identity"]
                or (
                    row["step"],
                    row["key"],
                    row["parent"],
                    row["generation"],
                    row["ended"],
                )
                != (step, key, parent, g, bool(ended))
            ):
                raise ValueError("discontinuous training ledger")
            parent, count = key, step
            within += 1
            if ended:
                within, generation = 0, g
            if step >= expected - 1:
                folder = source / "ckpt" / key
                if folder.resolve() != folder:
                    raise ValueError("unsafe checkpoint directory")
                inventory(folder, FILES, ("adapter", "vllm"))
                binding = validate(folder, row, full=True)
                copy = staging / "ckpt" / key
                shutil.copytree(folder, copy)
                if validate(copy, row, full=True) != binding:
                    raise ValueError("snapshot copy mismatch")
        if (parent, count, generation, within) != (
            run["latest"],
            expected,
            run["completed"],
            run["within"],
        ):
            raise ValueError("cursor and training chain disagree")
        replay = json.loads(
            db.execute("SELECT body FROM replay WHERE id=1").fetchone()[0]
        )
        if (
            replay["key"] != parent
            or replay["cursor"] != run["cursor"]
            or replay["recipe"] != run["recipe"]
            or replay["step"] != count
            or fingerprint(
                {k: v for k, v in replay.items() if k not in ("key", "examples")}
            )
            != parent
        ):
            raise ValueError("last reservation mismatch")
        origin = fingerprint(run)
        run.update(epoch=None, target=None, gpu_seconds=0.0, last_trial=0)
        with db:
            db.execute(
                "UPDATE run SET body=? WHERE id=1", (json.dumps(run, allow_nan=False),)
            )
        tip = {"step": count, "key": parent}
        write(staging / "state/published.json", tip)
        # Re-export the verified tip before any worker may claim it as served.
        write(
            staging / "state/jobs" / f"{count:012}.json",
            dict(tip, ended=False, generation=g),
        )
        return parent, origin


def create(assets, name, arm, seed, updates, *, from_step):
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,60}", name) or name in ("main", "control"):
        raise ValueError("choose an unused development run name")
    parent = assets.resolve() / "continuous"
    target = parent / name
    if parent.resolve() != parent or target.exists() or target.is_symlink():
        raise ValueError("unsafe or occupied destination")
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".develop-") as work:
        path = Path(work)
        setup(path)
        tip, origin = ("M0", None)
        if from_step:
            tip, origin = _copy_tip(parent / "main", path, from_step)
        branch = spec(arm, from_step, tip, updates, seed, state_digest=origin)
        write(path / "state/branch.json", branch)
        write(path / "serve/development.json", branch)
        path.rename(target)
    return branch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--arm", choices=sorted(ARMS | V3_ARMS), required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument(
        "--from-step",
        type=int,
        required=True,
        help="0 for clean M0, otherwise the exact stopped tip",
    )
    args = p.parse_args()
    with lease(args.root):
        result = create(
            args.root,
            args.name,
            args.arm,
            args.seed,
            args.updates,
            from_step=args.from_step,
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
