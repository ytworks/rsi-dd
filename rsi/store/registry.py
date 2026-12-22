"""Durable record store: append-only JSONL per record type per generation,
plus a SQLite index (docs/PLAN.md §4.1, §5).

Layout under the root (default $RSI_DATA_ROOT, else ./data):

    records/gen_0003/attempt.jsonl     one envelope per line: {id, kind, gen, digest, record}
    state/gen_0003/done.jsonl          pipeline-state completion markers
    index.sqlite                       id -> (file, offset, length); done markers
    .registry.lock                     flock taken for every write

The JSONL files are the source of truth and the SQLite file is derived from
them: it records, per file, how many bytes it has indexed, and anything beyond
that is replayed (deleting index.sqlite just rebuilds it on the next open).

Write protocol, all under an exclusive flock so several writer processes are
safe: (1) bring the index up to date with the target file, cutting off an
unterminated last line left by a crashed writer; (2) look the id up: same
digest is a no-op, different digest raises `ConflictError`; (3) append the line
with one write and fsync; (4) commit the index row. A crash after (3) leaves a
complete line that the next writer or the next open indexes in step (1).
"""
from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, TypeVar

from rsi.store.artifacts import data_root, fsync_dir
from rsi.store.schemas import Record

R = TypeVar("R", bound=Record)

_ID_FIELDS = {
    "task": "task_id",
    "attempt": "attempt_id",
    "experience": "exp_id",
    "checkpoint": "ckpt_id",
    "strategyconfig": "strategy_id",
}
_DONE_KIND = "_done"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    kind TEXT NOT NULL, id TEXT NOT NULL, gen INTEGER NOT NULL, digest TEXT NOT NULL,
    path TEXT NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL,
    PRIMARY KEY (kind, id)
);
CREATE INDEX IF NOT EXISTS records_kind_gen ON records (kind, gen);
CREATE TABLE IF NOT EXISTS done (
    gen INTEGER NOT NULL, state TEXT NOT NULL, input_hash TEXT NOT NULL,
    output_ref TEXT NOT NULL, ts REAL NOT NULL,
    PRIMARY KEY (gen, state, input_hash)
);
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, indexed_bytes INTEGER NOT NULL);
"""


class RegistryError(Exception):
    pass


class ConflictError(RegistryError):
    """A different record (or a different output_ref) already exists under this key."""


class CorruptStoreError(RegistryError):
    pass


def kind_of(record_or_cls: Record | type[Record]) -> str:
    cls = record_or_cls if isinstance(record_or_cls, type) else type(record_or_cls)
    return cls.__name__.lower()


def record_id(record: Record) -> str:
    """The id a record is stored under.

    Attempt -> attempt_id; Task/Experience/Checkpoint/StrategyConfig -> their own id
    field; Verdict -> "<attempt_id>:<verifier_id>:<verifier_version>" (one verdict per
    attempt per verifier version); anything else -> its content digest.
    """
    kind = kind_of(record)
    if kind == "verdict":
        return f"{record.attempt_id}:{record.verifier_id}:{record.verifier_version}"  # type: ignore[attr-defined]
    value = getattr(record, _ID_FIELDS.get(kind, ""), None)
    if isinstance(value, str) and value:
        return value
    return record.digest()


class Registry:
    def __init__(self, root: str | os.PathLike[str] | None = None):
        self.root = data_root(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.root / ".registry.lock"
        self._tlock = threading.RLock()
        self._db = sqlite3.connect(
            self.root / "index.sqlite", timeout=60, isolation_level=None, check_same_thread=False
        )
        with self._exclusive():
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript(_SCHEMA)
            self._recover_all()

    def close(self) -> None:
        with self._tlock:
            self._db.close()

    def __enter__(self) -> "Registry":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ records

    def put(self, record: Record, gen: int | None = None) -> bool:
        """Store a record. Returns True if written, False if the identical record was already there.

        `gen` defaults to `record.gen` when the record has one. Ids are global per record
        type (not per generation). Raises `ConflictError` if a different record holds the id.
        """
        if gen is None:
            gen = getattr(record, "gen", None)
        if gen is None:
            raise ValueError(f"gen is required for {type(record).__name__}")
        kind, rid, digest = kind_of(record), record_id(record), record.digest()
        path = self._records_path(kind, gen)
        envelope = {"id": rid, "kind": kind, "gen": gen, "digest": digest,
                    "record": record.model_dump(mode="json")}
        with self._exclusive():
            self._recover_file(path)
            row = self._db.execute(
                "SELECT digest FROM records WHERE kind=? AND id=?", (kind, rid)
            ).fetchone()
            if row is not None:
                if row[0] == digest:
                    return False
                raise ConflictError(
                    f"{kind} {rid!r} already stored with digest {row[0]}, refusing {digest}"
                )
            offset, length = self._append(path, envelope)
            with self._tx():
                self._db.execute(
                    "INSERT INTO records VALUES (?,?,?,?,?,?,?)",
                    (kind, rid, gen, digest, self._rel(path), offset, length),
                )
                self._set_indexed(path, offset + length)
            return True

    def put_many(self, records: list[Record], gen: int | None = None) -> int:
        """Store several records; returns how many were new."""
        return sum(self.put(r, gen) for r in records)

    def get(self, cls: type[R], rid: str) -> R | None:
        with self._tlock:
            row = self._db.execute(
                "SELECT path, offset, length FROM records WHERE kind=? AND id=?",
                (kind_of(cls), rid),
            ).fetchone()
        if row is None:
            return None
        with open(self.root / row[0], "rb") as f:
            f.seek(row[1])
            line = f.read(row[2])
        return cls.model_validate(json.loads(line)["record"])

    def has(self, cls: type[Record], rid: str) -> bool:
        with self._tlock:
            return self._db.execute(
                "SELECT 1 FROM records WHERE kind=? AND id=?", (kind_of(cls), rid)
            ).fetchone() is not None

    def ids(self, cls: type[Record], gen: int | None = None) -> list[str]:
        q, args = "SELECT id FROM records WHERE kind=?", [kind_of(cls)]
        if gen is not None:
            q, args = q + " AND gen=?", [*args, gen]
        with self._tlock:
            return [r[0] for r in self._db.execute(q + " ORDER BY path, offset", args)]

    def iter_records(self, cls: type[R], gen: int | None = None) -> Iterator[R]:
        """Records of one type in write order, for one generation or all of them."""
        for rid in self.ids(cls, gen):
            rec = self.get(cls, rid)
            if rec is not None:
                yield rec

    # ------------------------------------------------------------ state markers

    def mark_done(self, gen: int, state: str, input_hash: str, output_ref: str) -> None:
        """Record that `state` of generation `gen` finished for this input.

        Repeating the call with the same output_ref is a no-op; a different output_ref
        for the same key raises `ConflictError`.
        """
        path = self.root / "state" / f"gen_{gen:04d}" / "done.jsonl"
        with self._exclusive():
            self._recover_file(path)
            prev = self.done_ref(gen, state, input_hash)
            if prev is not None:
                if prev == output_ref:
                    return
                raise ConflictError(
                    f"gen {gen} state {state!r} input {input_hash} already done with "
                    f"output {prev!r}, refusing {output_ref!r}"
                )
            ts = time.time()
            offset, length = self._append(path, {
                "kind": _DONE_KIND, "gen": gen, "state": state,
                "input_hash": input_hash, "output_ref": output_ref, "ts": ts,
            })
            with self._tx():
                self._db.execute(
                    "INSERT INTO done VALUES (?,?,?,?,?)", (gen, state, input_hash, output_ref, ts)
                )
                self._set_indexed(path, offset + length)

    def is_done(self, gen: int, state: str, input_hash: str) -> bool:
        return self.done_ref(gen, state, input_hash) is not None

    def done_ref(self, gen: int, state: str, input_hash: str) -> str | None:
        """The output_ref recorded by `mark_done`, or None."""
        with self._tlock:
            row = self._db.execute(
                "SELECT output_ref FROM done WHERE gen=? AND state=? AND input_hash=?",
                (gen, state, input_hash),
            ).fetchone()
        return None if row is None else row[0]

    def done_states(self, gen: int) -> list[tuple[str, str, str]]:
        """(state, input_hash, output_ref) for a generation, in completion order."""
        with self._tlock:
            return list(self._db.execute(
                "SELECT state, input_hash, output_ref FROM done WHERE gen=? ORDER BY ts, rowid",
                (gen,),
            ))

    # ---------------------------------------------------------------- internals

    def _records_path(self, kind: str, gen: int) -> Path:
        return self.root / "records" / f"gen_{gen:04d}" / f"{kind}.jsonl"

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    @contextmanager
    def _exclusive(self):
        """Exclusive across processes (flock) and across threads of this process."""
        with self._tlock:
            fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                os.close(fd)  # closing releases the flock

    @contextmanager
    def _tx(self):
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def _set_indexed(self, path: Path, n: int) -> None:
        self._db.execute(
            "INSERT INTO files VALUES (?, ?) ON CONFLICT(path) DO UPDATE SET indexed_bytes=excluded.indexed_bytes",
            (self._rel(path), n),
        )

    def _append(self, path: Path, obj: dict) -> tuple[int, int]:
        """Append one line and fsync. Caller holds the lock and has run `_recover_file`."""
        line = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
        created = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            offset = os.fstat(fd).st_size
            view = memoryview(line)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        if created:
            fsync_dir(path.parent)
        return offset, len(line)

    def _recover_all(self) -> None:
        for sub in ("records", "state"):
            for path in sorted((self.root / sub).glob("gen_*/*.jsonl")):
                self._recover_file(path)

    def _recover_file(self, path: Path) -> None:
        """Index complete lines the index has not seen and drop an unterminated tail.

        Caller holds the exclusive lock, so an unterminated tail can only come from a
        writer that died mid-write; that record was never acknowledged.
        """
        if not path.exists():
            return
        rel = self._rel(path)
        row = self._db.execute("SELECT indexed_bytes FROM files WHERE path=?", (rel,)).fetchone()
        indexed = row[0] if row else 0
        size = path.stat().st_size
        if size == indexed:
            return
        if size < indexed:
            raise CorruptStoreError(f"{rel} shrank from {indexed} to {size} bytes")
        with open(path, "rb") as f:
            f.seek(indexed)
            tail = f.read()
        good = tail.rfind(b"\n") + 1  # bytes of `tail` that are complete lines
        with self._tx():
            offset = indexed
            for line in tail[:good].splitlines(keepends=True):
                try:
                    env = json.loads(line)
                    if env["kind"] == _DONE_KIND:
                        self._db.execute(
                            "INSERT OR IGNORE INTO done VALUES (?,?,?,?,?)",
                            (env["gen"], env["state"], env["input_hash"], env["output_ref"], env["ts"]),
                        )
                    else:
                        self._db.execute(
                            "INSERT OR IGNORE INTO records VALUES (?,?,?,?,?,?,?)",
                            (env["kind"], env["id"], env["gen"], env["digest"], rel, offset, len(line)),
                        )
                except (ValueError, KeyError, TypeError) as e:
                    raise CorruptStoreError(f"{rel} has an unreadable line at byte {offset}: {e!r}") from e
                offset += len(line)
            self._set_indexed(path, indexed + good)
        if good < len(tail):
            with open(path, "r+b") as f:
                f.truncate(indexed + good)
                f.flush()
                os.fsync(f.fileno())
