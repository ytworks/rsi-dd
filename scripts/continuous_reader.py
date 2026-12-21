"""Read the training ledger without creating SQLite sidecars in a stopped run."""

import json
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path


def _signature(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


@contextmanager
def ledger_reader(ledger, *, timeout=5.0):
    ledger = ledger.resolve()
    wal = ledger.with_name(ledger.name + "-wal")
    shm = ledger.with_name(ledger.name + "-shm")
    try:
        stopped = json.loads((ledger.parents[1] / "supervisor.json").read_text()).get(
            "stopped"
        )
    except FileNotFoundError:
        stopped = False
    # Use SQLite's normal concurrent snapshot when the writer is present.
    # Even a mode=ro connection can create -wal and -shm on a closed database.
    # Rollback-journal databases never need WAL sidecars. Keep their normal
    # read lock, including an exclusive writer's right to block the report.
    with ledger.open("rb") as file:
        wal_mode = file.read(20)[18:20] == b"\x02\x02"
    if not wal_mode or (not stopped and wal.is_file() and shm.is_file()):
        with closing(
            sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True, timeout=timeout)
        ) as db:
            yield db
        return

    # Recover a detached WAL only in a private directory. immutable=1 on the
    # original would silently skip committed transactions still in the WAL.
    with tempfile.TemporaryDirectory(prefix="medchem-ledger-") as tmp:
        paths = ledger, wal
        before = [_signature(p) for p in paths]
        for path, sig in zip(paths, before, strict=True):
            if sig:
                shutil.copyfile(path, Path(tmp) / path.name)
        if before != [_signature(p) for p in paths]:
            raise sqlite3.OperationalError("ledger changed while taking snapshot")
        uri = (Path(tmp) / ledger.name).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as db:
            yield db
