"""Single training writer. No service outside the trainer can change its parent."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
import zlib
from pathlib import Path

from .controller import end_generation
from .experiments import (
    DEFAULT_PROSE_SHARE,
    TRAINING_FIELDS,
    exploration_receipt,
    fingerprint,
    has_strategy_evidence,
    observed_change,
)


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


class Ledger:
    def __init__(self, path: Path, identity: str, initial: dict):
        self.db = db = sqlite3.connect(path, timeout=20)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS run(id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pending(id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS steps(step INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE,
                parent TEXT NOT NULL, generation INTEGER, ended INTEGER, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS consumed(id TEXT PRIMARY KEY, step INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS observation_index(id TEXT PRIMARY KEY, body TEXT NOT NULL)
                WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS replay(id INTEGER PRIMARY KEY CHECK(id=1),body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS training_history(
                step INTEGER PRIMARY KEY, payload BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS events(t REAL, kind TEXT, body TEXT);
            CREATE INDEX IF NOT EXISTS boundaries ON steps(ended,step);
        """)
        with db:
            db.execute(
                "INSERT OR IGNORE INTO run VALUES(1,?)",
                (
                    encode(
                        {
                            "identity": identity,
                            "latest": "M0",
                            "step": 0,
                            "completed": 0,
                            "within": 0,
                            "target": None,
                            "epoch": None,
                            "recipe": initial,
                            "cursor": {},
                            "gpu_seconds": 0.0,
                            "created": time.time(),
                            "counts": {},
                            "totals": {},
                            "history": [],
                            "last_trial": 0,
                        }
                    ),
                ),
            )
        if self.state()["identity"] != identity:
            raise ValueError(
                "base, data or training schema mismatch, choose a separate run"
            )

    def state(self):
        return json.loads(self.db.execute("SELECT body FROM run").fetchone()[0])

    def _set(self, s):
        self.db.execute("UPDATE run SET body=?", (encode(s),))

    def event(self, kind, data):
        self.db.execute(
            "INSERT INTO events VALUES(?,?,?)", (time.time(), kind, encode(data))
        )

    def begin(self, epoch, count, *, resume=False):
        s = self.state()
        if s["epoch"] != epoch:
            if not resume:
                s["target"] = end_generation(s["completed"], count)
            elif not s["epoch"]:
                raise ValueError("no prior run")
            s["epoch"] = epoch
            with self.db:
                self._set(s)
                self.event(
                    "resume" if resume else "start",
                    {"epoch": epoch, "target": s["target"]},
                )
        return s

    def pending(self):
        record = self.db.execute("SELECT body FROM pending").fetchone()
        return json.loads(record[0]) if record else None

    def reserve(self, b):
        s = self.state()
        if (
            b["parent"] != s["latest"]
            or b["step"] != s["step"] + 1
            or b["generation"] != s["completed"] + 1
        ):
            raise ValueError("stale batch")
        with self.db:
            self.db.execute("INSERT INTO pending VALUES(1,?)", (encode(b),))

    def abandon(self, reason):
        with self.db:
            b = self.pending()
            self.event("quarantine", {"key": b["key"], "reason": reason})
            self.db.execute("DELETE FROM pending")

    def used(self, item):
        return bool(
            self.db.execute("SELECT 1 FROM consumed WHERE id=?", (item,)).fetchone()
        )

    def observation(self, key):
        row = self.db.execute(
            "SELECT body FROM observation_index WHERE id=?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def commit(self, b, result, limit, *, observations=None):
        if (
            not math.isfinite(result["loss"])
            or result["step"] != b["step"]
            or b["key"] == b["parent"]
        ):
            raise ValueError("invalid training result")
        with self.db:
            s = self.state()
            if (
                self.pending() != b
                or b["parent"] != s["latest"]
                or s["step"] + 1 != b["step"]
            ):
                raise ValueError("mismatched checkpoint commit")
            g = b["generation"]
            ended = s["within"] + 1 == limit
            if b["recipe"].get("native_learning"):
                expected_ref = (
                    b["parent"] if s["within"] == 0 else s["generation_start"]
                )
                if b.get("reference_key") != expected_ref:
                    raise ValueError("generation reference changed")
            old_recipe = s["recipe"]
            # Compare a pre-distillation recipe to its migrated view without
            # rewriting any old pending request, receipt or checkpoint hash.
            if "prose_share" in b["recipe"] and "prose_share" not in old_recipe:
                old_recipe = dict(old_recipe, prose_share=DEFAULT_PROSE_SHARE)
            adaptive = s.get("adaptive_strategy") and old_recipe.get("learning_v3")
            if adaptive and old_recipe != b["recipe"]:
                # Every new decision starts a separate evidence window. The
                # committed rows keep all earlier (including inert) decisions.
                if "strategy_configured" not in b:
                    raise ValueError("missing adaptive trial provenance")
                s.pop("strategy_configured", None)
                s.pop("strategy_applied", None)
                s["strategy_decisions"] = s.get("strategy_decisions", 0) + 1
            s.update(
                step=b["step"],
                latest=b["key"],
                cursor=b["cursor"],
                recipe=b["recipe"],
                last_trial=b.get("last_trial", s["last_trial"]),
                within=0 if ended else s["within"] + 1,
                completed=g if ended else g - 1,
                gpu_seconds=s["gpu_seconds"] + float(result.get("train_s", 0)),
                metrics=result,
                updated=time.time(),
            )
            if b["recipe"].get("native_learning"):
                from rsi.medchem.exposure_history import commit

                s["generation_start"] = b["key"] if ended else b["reference_key"]
                s["cursor"] = commit(b["cursor"], result)
            for k, n in b.get("counts", {}).items():
                for group in ("totals", "counts"):
                    s[group][k] = s[group].get(k, 0) + n
            if "strategy_configured" in b:
                cfg = b["strategy_configured"]
                if (
                    not (adaptive or s.get("strategy_origin"))
                    or b.get("experiment") != s.get("experiment")
                    or s.get("strategy_configured")
                    or s.get("strategy_applied")
                    or cfg["configured_step"] != b["step"]
                    or cfg["previous"] != old_recipe[cfg["field"]]
                    or cfg["previous"] == cfg["limit"]
                    or cfg["limit"] != b["recipe"][cfg["field"]]
                ):
                    raise ValueError("invalid development strategy configuration")
                s["strategy_configured"] = cfg
            receipt = b.get("strategy_applied")
            if "strategy_probe" in b and observed_change(b["strategy_probe"], result):
                receipt = dict(b["strategy_probe"], observed=True)
            if receipt:
                config = s.get("strategy_configured")
                if (
                    not config
                    or config["limit"] != b["recipe"][config["field"]]
                    or not has_strategy_evidence(receipt, config)
                ):
                    raise ValueError("missing committed E8 strategy evidence")
                if receipt["field"] == "exploration":
                    if not b["recipe"].get(
                        "native_learning"
                    ) or receipt != exploration_receipt(config, b):
                        raise ValueError("missing committed exploration material")
                elif receipt["field"] == "teacher":
                    if config["configured_step"] >= b["step"] or not set(
                        receipt["row_ids"]
                    ).issubset(b["used"]):
                        raise ValueError("missing committed teacher material")
                elif receipt["field"] not in TRAINING_FIELDS and receipt[
                    "batch_ids"
                ] != fingerprint(b["ordered_ids"]):
                    raise ValueError("wrong committed E8 training examples")
                if (
                    not (adaptive or s.get("strategy_origin"))
                    or b.get("experiment") != s.get("experiment")
                    or s.get("strategy_applied")
                    or receipt["first_step"] != b["step"]
                ):
                    raise ValueError("invalid development strategy receipt")
                s["strategy_applied"] = receipt
                if adaptive:
                    s["strategy_changes"] = s.get("strategy_changes", 0) + 1
            # Never rewrite b: its digest binds the saved optimizer update
            # and the exact replay copy. History and receipts must always
            # come from the same scan of the last committed ledger.
            if observations is not None:
                history, delta = observations
            elif "observation_delta" in b and b.get("observation_epoch") != s["epoch"]:
                # Direct recovery without a domain reader: leave all cursors
                # untouched for the next reservation, never import stale done.
                history, delta = s["history"], {}
            else:
                history = b.get("history", s["history"])
                delta = b.get("observation_delta", {})
            s["history"] = json.loads(encode(history))
            if b["recipe"].get("native_learning") and s["history"]:
                traces = s["history"][-1]["collection"].setdefault("thought_topics", {})
                learned = set(result.get("native_learned", ()))
                for row in b["cursor"]["last"]["admissions"]:
                    if row["source_id"] in learned:
                        topic = row["topic"]
                        traces[topic] = traces.get(topic, 0) + 1
            # File offsets, pending joins and consumed draw IDs advance only
            # with their training step. Abandoning a reservation loses no logs.
            if delta:
                self.db.executemany(
                    "INSERT OR REPLACE INTO observation_index VALUES(?,?)",
                    ((key, encode(value)) for key, value in delta.items()),
                )
            row = {
                k: v
                for k, v in b.items()
                if k not in ("examples", "cursor", "history", "observation_delta")
            }
            if receipt:
                row["strategy_applied"] = receipt
            if b["recipe"].get("native_learning"):
                # The most recent replay is replaceable, this history is not.
                # The private payload and the audit hash commit with the same
                # step and consumed IDs. Never include it in published status.
                evidence = {
                    "key": b["key"],
                    "ordered_ids": b["ordered_ids"],
                    "examples": b["examples"],
                }
                payload = encode(evidence).encode("utf-8")
                row["training_history_hash"] = hashlib.sha256(payload).hexdigest()
                self.db.execute(
                    "INSERT INTO training_history VALUES(?,?)",
                    (b["step"], zlib.compress(payload, level=3)),
                )
            row.update(
                metrics=result,
                ended=ended,
                updated=s["updated"],
                counts=s["counts"],
                gpu_seconds=s["gpu_seconds"],
            )
            audit = b.get("cursor", {}).get("last", {})
            if "admissions" in audit:
                # The ordered list joins 1:1 to ordered_ids and metrics.per_example
                # in this SAME commit. No answer text, prompts or optimizer tensors.
                row["audit"] = {
                    k: audit[k]
                    for k in ("admissions", "queue_events", "queue_reasons")
                    if k in audit
                }
            if ended:
                row["state"] = dict(s, counts={})
                s["counts"] = {}
            self.db.execute(
                "INSERT INTO steps VALUES(?,?,?,?,?,?)",
                (b["step"], b["key"], b["parent"], g, int(ended), encode(row)),
            )
            self.db.executemany(
                "INSERT INTO consumed VALUES(?,?)",
                ((item, b["step"]) for item in b["used"]),
            )
            self._set(s)
            # For repairing a torn latest snapshot, keep one exact replay batch.
            self.db.execute("INSERT OR REPLACE INTO replay VALUES(1,?)", (encode(b),))
            self.db.execute("DELETE FROM pending")
        return row

    def last_batch(self):
        batch = self.db.execute("SELECT body FROM replay").fetchone()
        return json.loads(batch[0]) if batch else None

    def training_examples(self, step):
        """Recover exact committed training draws without loading the optimizer."""
        return self.read_training_examples(self.db, step)

    @staticmethod
    def read_training_examples(db, step):
        """Allow the review worker to verify one batch on a read-only connection."""
        record = db.execute(
            "SELECT body,payload FROM steps LEFT JOIN training_history USING(step) WHERE step=?",
            (step,),
        ).fetchone()
        if record is None or record[1] is None:
            raise ValueError("missing training history")
        row = json.loads(record[0])
        try:
            payload = zlib.decompress(record[1])
        except zlib.error as exc:
            raise ValueError("corrupt training history") from exc
        if hashlib.sha256(payload).hexdigest() != row.get("training_history_hash"):
            raise ValueError("training history checksum mismatch")
        data = json.loads(payload)
        if data["key"] != row["key"] or data["ordered_ids"] != row["ordered_ids"]:
            raise ValueError("training history belongs to a different reservation")
        return data["examples"]

    def since(self, step):
        for (row,) in self.db.execute(
            "SELECT body FROM steps WHERE step>? ORDER BY step", (step,)
        ):
            yield json.loads(row)

    def branch(self, source, generation):
        """Seed an empty database from one durable boundary. Source stays immutable."""
        if self.state()["epoch"] or self.pending():
            raise ValueError("branch is not empty")
        if generation == 0:
            return
        record = source.db.execute(
            "SELECT body FROM steps WHERE ended=1 AND generation=?", (generation,)
        ).fetchone()
        if not record:
            raise ValueError("missing generation")
        s = json.loads(record[0])["state"]
        if s["identity"] != self.state()["identity"]:
            raise ValueError("source identity mismatch")
        s.update(epoch=None, target=None)
        with self.db:
            self._set(s)
            self.db.executemany(
                "INSERT INTO steps VALUES(?,?,?,?,?,?)",
                source.db.execute("SELECT * FROM steps WHERE step<=?", (s["step"],)),
            )
            self.db.executemany(
                "INSERT INTO consumed VALUES(?,?)",
                source.db.execute("SELECT * FROM consumed WHERE step<=?", (s["step"],)),
            )
            if source.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_history'"
            ).fetchone():
                self.db.executemany(
                    "INSERT INTO training_history VALUES(?,?)",
                    source.db.execute(
                        "SELECT step,payload FROM training_history WHERE step<=?",
                        (s["step"],),
                    ),
                )
            self.event("fork", {"generation": generation, "parent": s["latest"]})
