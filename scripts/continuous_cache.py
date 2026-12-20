"""Reclaim only reproducible, inactive serving copies of intermediate updates."""

import argparse
import fcntl
import hashlib
import json
import re
import sqlite3
import time
import traceback
from contextlib import closing
from pathlib import Path

from rsi.train._runtime import tensors_sha256

KEEP = 128
WEIGHTS = "adapter_model.safetensors"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reclaim(root, row, *, apply):
    """The ledger and the original training adapter must agree before unlinking."""
    key = row["key"]
    if row["ended"] or not re.fullmatch("[0-9a-f]{64}", key):
        return 0
    folder = root / "ckpt" / key
    source = folder / "adapter"
    copy = folder / "vllm" / WEIGHTS
    lockfile = folder / ".export.lock"
    if (
        not copy.is_file()
        or not lockfile.is_file()
        or (folder / "optimizer.pt").exists()
        or (root / "state/jobs" / f"{row['step']:012}.json").exists()
        or any(p.resolve() != p for p in (copy, source / WEIGHTS, lockfile))
    ):
        return 0
    with lockfile.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        training = read(folder / "train_binding.json")
        served = read(folder / "serve_binding.json")
        if (
            training["key"] != key
            or training["step"] != row["step"]
            or training["peft"] != row["metrics"]["peft"]
            or training["peft_config"] != sha(source / "adapter_config.json")
            or training["peft"] != tensors_sha256(source)
            or any(served[k] != v for k, v in training.items())
            or served["served"] != sha(copy)
        ):
            raise ValueError("original and export records disagree")
        size = copy.stat().st_size
        if apply:
            copy.unlink()
        return size


def sweep(root, cursor=0, *, apply=False):
    root = root.resolve()
    latest = read(root / "serve/latest.json")
    keep = {latest["key"]}
    for p in (root / "incoming").glob("*/progress.json"):
        keep.add(read(p)["key"])
    ledger = root / "state/ledger.db"
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        tip = db.execute("SELECT MAX(step) FROM steps").fetchone()[0] or 0
        rows = db.execute(
            "SELECT step,key,body FROM steps WHERE ended=0 AND step>? AND step<=? "
            "ORDER BY step LIMIT 128",
            (cursor, min(tip, latest["step"]) - KEEP),
        ).fetchall()
    freed = 0
    for step, key, body in rows:
        if key in keep:
            continue
        try:
            row = json.loads(body)
            if row["key"] == key and row["step"] == step:
                freed += reclaim(root, row, apply=apply)
        except (KeyError, TypeError, OSError, ValueError):
            traceback.print_exc()
    return (rows[-1][0] if len(rows) == 128 else 0), freed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--watch-epoch")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    cursor = 0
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
            cursor, size = sweep(root, cursor, apply=args.apply)
            if size or not args.watch_epoch:
                print(json.dumps({"bytes": size, "applied": args.apply}), flush=True)
        except (OSError, sqlite3.Error, ValueError, KeyError):
            if not args.watch_epoch:
                raise
            traceback.print_exc()
        if not args.watch_epoch:
            return
        time.sleep(10 if cursor else 120)


if __name__ == "__main__":
    main()
