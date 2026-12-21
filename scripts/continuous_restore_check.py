"""Local, read-only check of the last two resumable steps and archived LoRA.

Run with python -m scripts.continuous_restore_check --root PATH [--generation N].
No trainer, serving processes, ledger rows or model files are changed.
"""

import argparse
import json
import pickle
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

from scripts.continuous_archive import KEY, validate, verify_archive

ERRORS = (OSError, ValueError, KeyError, TypeError, struct.error)


def boundary_rows(root, identity, minimum, *, exact=False):
    """Include generations whose working checkpoint has already been reclaimed."""
    uri = (root / "state/ledger.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        result = {}
        comparison = "=" if exact else ">="
        for step, key, generation, body in db.execute(
            "SELECT step,key,generation,body FROM steps WHERE ended=1 AND generation "
            + comparison
            + " ? ORDER BY step",
            (minimum,),
        ):
            row = json.loads(body)
            if (
                row["identity"] != identity
                or not KEY.fullmatch(key)
                or not row["ended"]
                or generation in result
                or (row["step"], row["key"], row["generation"])
                != (step, key, generation)
            ):
                raise ValueError("inconsistent generation boundary")
            # No need to keep historical trainer or curriculum snapshots in
            # memory when checking the archive.
            result[generation] = {
                k: row[k]
                for k in ("step", "key", "generation", "identity", "parent", "ended")
            }
            result[generation]["metrics"] = {"peft": row["metrics"]["peft"]}
        return result


def _inspect(folder, binding):
    """Optional deeper optimizer and RNG check in the training environment."""
    import torch

    state = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True)
    if (
        any(state[k] != binding[k] for k in ("step", "request", "peft"))
        or not state["layout"]
        or not state["optimizer"]["state"]
        or not state["optimizer"]["param_groups"]
        or not state["rng"]
    ):
        raise ValueError("inconsistent optimizer state")


def resume_inventory(root, state, rows, *, inspect=False):
    """Hash validation by default. Only the explicit diagnostic loads optimizer bytes."""
    tip = state["step"]
    by_step = {row["step"]: row for row in rows}
    result = {}
    expected = state["latest"]
    for position, step in (("latest", tip), ("previous", tip - 1)):
        if step < 1:
            result[position] = {
                "step": step,
                "status": "base" if step == 0 else "absent",
            }
            continue
        try:
            row = by_step[step]
            if (
                row["identity"] != state["identity"]
                or row["key"] != expected
                or not KEY.fullmatch(expected)
            ):
                raise ValueError("unexpected training parent")
            folder = root / "ckpt" / expected
            if folder.resolve() != folder or (folder / "optimizer.pt").is_symlink():
                raise ValueError("unexpected training path")
            binding = validate(folder, row, full=True)
            if inspect:
                _inspect(folder, binding)
            status = "state_checked" if inspect else "hash_checked"
        except (*ERRORS, RuntimeError, EOFError, pickle.UnpicklingError):
            status = "invalid"
        result[position] = {"step": step, "status": status}
        expected = by_step.get(step, {}).get("parent")
    return result


def check(root, generation=None, *, inspect=False):
    root = root.resolve()
    uri = (root / "state/ledger.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        state = json.loads(db.execute("SELECT body FROM run WHERE id=1").fetchone()[0])
        rows = [
            json.loads(row[0])
            for row in db.execute("SELECT body FROM steps ORDER BY step DESC LIMIT 2")
        ]
    result = resume_inventory(root, state, rows, inspect=inspect)
    if generation is not None:
        item = {"generation": generation, "resume": False}
        row = boundary_rows(root, state["identity"], generation, exact=True).get(
            generation
        )
        if row is None:
            item["status"] = "not_committed"
        else:
            try:
                verify_archive(root, row)
                item["status"] = "verified_lora_only"
            except FileNotFoundError:
                item["status"] = "missing"
            except ERRORS:
                item["status"] = "invalid"
        result["archive"] = item
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--generation", type=int)
    parser.add_argument("--inspect-optimizer", action="store_true")
    args = parser.parse_args()
    result = check(args.root, args.generation, inspect=args.inspect_optimizer)
    print(json.dumps(result, sort_keys=True))
    if any(
        item["status"] in {"invalid", "missing", "not_committed"}
        for item in result.values()
    ):
        raise SystemExit(1)
