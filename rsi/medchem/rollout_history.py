"""Private, durable receipts for independent training draws, including failures.

Queue files are disposable. A dispatched question, its retries and its queued
continuation share a ticket across replicas. The first saved draw for each role
and seed owns the original bytes, even when the student has since advanced.
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import uuid
import zlib
from contextlib import closing, contextmanager

from rsi.continuous import atomic

from . import native_io
from .common import digest, dumps
from .inference import validate_key, validate_unassisted


def _path(root, generation):
    return root / "rollouts" / f"{generation:09d}.sqlite"


def _decode(ticket, entry):
    checksum, data = entry
    record = json.loads(zlib.decompress(data))
    if record["ticket"] != ticket or digest(record) != checksum:
        raise ValueError("training draw checksum mismatch")
    return record


def training_draws(root, generation, ticket):
    """Offline inspection only. Do not expose raw completions in progress logs."""
    path = _path(root, generation)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return [
            _decode(ticket, entry)
            for entry in db.execute(
                "SELECT checksum,body FROM draws WHERE ticket=? ORDER BY rowid",
                (ticket,),
            )
        ]


def recovery(root, generation, ticket):
    """A pending continuation is not a failed continuation."""
    path = _path(root, generation)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(
            "SELECT recovered,teacher FROM outcomes WHERE ticket=?", (ticket,)
        ).fetchone()


class SupersededQuestion(ValueError):
    """A legacy retry for the same plan lost the routing election."""


def _routed(question, specialist):
    job = dict(question)
    job.pop("blind_specialist", None)
    if specialist is not None:
        job["blind_specialist"] = specialist
    return job


class Journal:
    def __init__(self, root, op, job, cfg):
        self.path = _path(root, job["gen"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.job = digest([op, job])
        self.ticket = job.get("dispatch_id")
        self.replaying = self.ticket is not None
        with closing(self._connect()) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS active(job TEXT PRIMARY KEY, ticket TEXT);
                CREATE TABLE IF NOT EXISTS draws(
                    ticket TEXT, role TEXT, seed INTEGER, checksum TEXT, body BLOB,
                    PRIMARY KEY(ticket,role,seed));
                CREATE TABLE IF NOT EXISTS delivery(
                    ticket TEXT PRIMARY KEY, request TEXT, first_hash TEXT, queued INTEGER);
                CREATE TABLE IF NOT EXISTS questions(
                    ticket TEXT PRIMARY KEY, request TEXT, specialist TEXT, queued INTEGER);
                CREATE TABLE IF NOT EXISTS outcomes(
                    ticket TEXT PRIMARY KEY, recovered INTEGER, teacher INTEGER);
                """
            )
            if self.ticket is None:
                # Root jobs (including direct worker calls) keep their ticket
                # until the corresponding audit event is safely published.
                inserted = db.execute(
                    "INSERT OR IGNORE INTO active VALUES (?,?)",
                    (self.job, uuid.uuid4().hex),
                ).rowcount
                self.replaying = not inserted
                (self.ticket,) = db.execute(
                    "SELECT ticket FROM active WHERE job=?", (self.job,)
                ).fetchone()
        if op == "question" and "dispatch_id" in job:
            with self._exclusive("question"), closing(self._connect()) as db, db:
                # A consumer may resume before its planner. Both must settle
                # the same queue order even when a later file is claimed first.
                saved = db.execute(
                    "SELECT request,specialist FROM questions WHERE ticket=?",
                    (self.ticket,),
                ).fetchone()
                if saved is None:
                    saved = self._adopt_legacy_question(db, job)
                if saved is None:
                    db.execute(
                        "INSERT INTO questions VALUES (?,?,?,1)",
                        (self.ticket, digest(job), job.get("blind_specialist")),
                    )
                else:
                    checksum, specialist = saved
                    if digest(job) != checksum:
                        if (
                            job.get("blind_specialist")
                            in (None, "historical", "specialist")
                            and digest(_routed(job, specialist)) == checksum
                        ):
                            raise SupersededQuestion("conflicting dispatched question")
                        raise ValueError("conflicting dispatched question")
                    # A producer can die between the durable rename and its
                    # receipt. The consumer is then the witness of delivery.
                    db.execute(
                        "UPDATE questions SET queued=1 WHERE ticket=? AND queued=0",
                        (self.ticket,),
                    )
        elif op in ("blind", "rescue") and "dispatch_id" in job:
            with self._exclusive("delivery"), closing(self._connect()) as db, db:
                # A consumed continuation establishes delivery even if its
                # producer died just after publishing the queue file.
                result = db.execute(
                    "UPDATE delivery SET queued=1 WHERE ticket=? AND first_hash=? "
                    "AND (queued IS NULL OR queued=1)",
                    (self.ticket, job["initial"]["completion_hash"]),
                )
                if not result.rowcount:
                    raise ValueError(
                        "independent continuation has a different first draw"
                    )

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    @contextmanager
    def _exclusive(self, *position):
        """Process-safe single owner per operation, without serializing inference.

        The lock spans lookup, a possible model call and the durable commit.
        A dead owner releases the lock. A waiter on a retired inode must
        reopen the current path before it can enter the critical section.
        """
        path = self.path.parent / (
            digest([self.path.name, self.ticket, *position]) + ".lock"
        )
        while True:
            with path.open("ab") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    current = path.stat()
                except FileNotFoundError:
                    continue
                if not os.path.samestat(current, os.fstat(handle.fileno())):
                    continue
                try:
                    yield
                finally:
                    path.unlink(missing_ok=True)
                return

    def _adopt_legacy_question(self, db, question):
        """Commit the first pending pre-receipt route, under the ticket lock.

        A registry change between two interrupted planner attempts could
        leave multiple files. Probe only content-addressed paths for this
        exact dispatch and plan. Use the original Work.take order, including
        its filename tie-break on filesystems with coarse timestamps.
        """
        directory = self.path.parent.parent / "work/question"
        entries = []
        for route in (None, "historical", "specialist"):
            checksum = digest(_routed(question, route))
            path = directory / (checksum + ".json")
            try:
                with path.open("rb") as source:
                    value = json.load(source)
                    modified = os.fstat(source.fileno()).st_mtime_ns
            except FileNotFoundError:
                continue
            if digest(value) != checksum:
                raise ValueError("legacy question checksum mismatch")
            entries.append((modified, path, route))
        if not entries:
            return None
        entries.sort()
        _, original, specialist = entries[0]
        # Never discard a competing route until the original file and
        # election both survive a restart. A worker which already holds an
        # open descriptor still has to check this receipt before any draw.
        atomic.sync_directory(directory)
        with db:
            db.execute(
                "INSERT INTO questions VALUES (?,?,?,1)",
                (self.ticket, original.stem, specialist),
            )
        if len(entries) > 1:
            for _, duplicate, _ in entries[1:]:
                duplicate.unlink(missing_ok=True)
            atomic.sync_directory(directory)
        return original.stem, specialist

    def handoff(self, question, put):
        """Commit the original routing choice before publishing queue work.

        The plan reply is already stored in draws. Only the historical
        teacher switch depends on mutable registry data between attempts.
        """
        with self._exclusive("question"), closing(self._connect()) as db, db:
            saved = db.execute(
                "SELECT request,specialist,queued FROM questions WHERE ticket=?",
                (self.ticket,),
            ).fetchone()
            if saved is None:
                if self.replaying:
                    if self._adopt_legacy_question(db, question) is not None:
                        return True
                    if db.execute(
                        "SELECT 1 FROM outcomes WHERE ticket=? UNION ALL "
                        "SELECT 1 FROM delivery WHERE ticket=? AND queued=1",
                        (self.ticket, self.ticket),
                    ).fetchone():
                        # The legacy student may already have consumed it.
                        return True
                with db:
                    db.execute(
                        "INSERT INTO questions VALUES (?,?,?,0)",
                        (
                            self.ticket,
                            digest(question),
                            question.get("blind_specialist"),
                        ),
                    )
            else:
                checksum, specialist, queued = saved
                question = _routed(question, specialist)
                if digest(question) != checksum:
                    raise ValueError("question changed on redelivery")
                if queued:
                    return True
            if not put("question", question):
                # Keep the claimed plan on disk until capacity returns.
                raise BlockingIOError("question queue full")
            db.execute("UPDATE questions SET queued=1 WHERE ticket=?", (self.ticket,))
            return True

    def finish(self):
        with closing(self._connect()) as db, db:
            db.execute(
                "DELETE FROM active WHERE job=? AND ticket=?", (self.job, self.ticket)
            )

    def report(self, stats):
        if "independent_draws" not in stats:
            return
        recovered = bool(stats.get("independent_recovered"))
        teacher = recovered and not stats["independent_student_recovered"]
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO outcomes VALUES (?,?,?)",
                (self.ticket, recovered, teacher),
            )

    def dispatch(self, kind, payload, put):
        """Keep inline/queued ownership fixed across a mid-question restart."""
        request = digest([kind, payload])
        with self._exclusive("delivery"), closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT request,queued FROM delivery WHERE ticket=?", (self.ticket,)
            ).fetchone()
            if row is not None:
                if row[0] != request:
                    raise ValueError("changed independent continuation")
                if row[1] is not None:
                    return bool(row[1])
            else:
                with db:
                    db.execute(
                        "INSERT INTO delivery VALUES (?,?,?,NULL)",
                        (self.ticket, request, payload["initial"]["completion_hash"]),
                    )
            queued = put(kind, payload)
            db.execute(
                "UPDATE delivery SET queued=? WHERE ticket=? AND queued IS NULL",
                (queued, self.ticket),
            )
            return bool(
                db.execute(
                    "SELECT queued FROM delivery WHERE ticket=?", (self.ticket,)
                ).fetchone()[0]
            )

    def draw(self, role, query, topic, produce):
        task, seed, extra = query
        validate_unassisted(task, extra, training=True)
        if set(task.verifier_spec) != {"draw", "style"}:
            raise ValueError("training inference requires a blinded question")
        question = native_io.question(task, native_io.policy_hash(self.cfg, task.kind))
        identity = (self.ticket, role, seed)
        prompt = {
            "question_id": question.question_id,
            "config": question.inference_config_hash,
            "prompt": task.prompt,
            "images": list(task.image_refs),
            "topic": topic,
            "role": role,
            "seed": seed,
        }
        with self._exclusive("draw", role, seed), closing(self._connect()) as db:
            row = db.execute(
                "SELECT checksum,body FROM draws WHERE ticket=? AND role=? AND seed=?",
                identity,
            ).fetchone()
            if row is None:
                # No write transaction is open while the model is serving.
                key, reply, routing = produce()
                record = {
                    "ticket": self.ticket,
                    "request": prompt,
                    "checkpoint": key,
                    "reply": reply,
                    "routing": routing,
                }
                with db:
                    db.execute(
                        "INSERT INTO draws VALUES (?,?,?,?,?)",
                        (
                            *identity,
                            digest(record),
                            zlib.compress(dumps(record).encode()),
                        ),
                    )
            else:
                record = _decode(self.ticket, row)
                if record["request"] != prompt:
                    raise ValueError("training question changed on replay")
                key, reply, routing = (
                    record["checkpoint"],
                    record["reply"],
                    record["routing"],
                )
        validate_key(key)
        if "question_id" in reply:
            native_io.verify(question, key, seed, reply)
        return key, reply, routing
