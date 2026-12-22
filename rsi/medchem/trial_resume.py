"""Durable state for an isolated A/B trial. No eval or mainline write access."""

from __future__ import annotations

import re
from pathlib import Path

from rsi.store.schemas import derive_seed

from . import native_io
from .common import digest, read, version, write
from .inference import validate_unassisted


class IncompatibleTrial(ValueError):
    """Preserve the old journal and model pins for offline recovery."""


class Journal:
    """Bind every saved cell and update to one immutable parent and input snapshot."""

    def __init__(self, root: Path, request, opts):
        identity = request["trial_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", identity):
            raise ValueError("invalid trial identity")
        build = version()
        if "code" in request and request["code"] != build:
            raise IncompatibleTrial("trial worker code differs from trainer")
        self.folder = root / ("trial-" + identity)
        if self.folder.is_symlink():
            raise ValueError("invalid trial directory")
        self.folder.mkdir(exist_ok=True)
        self.path = self.folder / "journal"
        self.material = self.path
        self.continuation = False
        inputs = {k: v for k, v in request.items() if k not in {"budget", "slice_id"}}
        signature = digest(
            [build, inputs, opts["train_seeds"], opts["eval_seeds"], opts["steps"]]
        )
        if self.once("manifest", lambda: signature) != signature:
            raise IncompatibleTrial("trial inputs changed on resume")
        if "strategy_id" in request:
            origin = request["strategy_id"]
            self.continuation = opts["steps"] != 32
            if (
                not re.fullmatch(r"[0-9a-f]{32}", origin)
                or self.continuation
                and origin == identity
                or not self.continuation
                and origin != identity
            ):
                raise IncompatibleTrial("invalid strategy identity")
            self.material = root / ("strategy-" + origin)
            if self.material.is_symlink():
                raise IncompatibleTrial("invalid strategy workspace")

    def once(self, field, producer):
        shared = field in ("ready", "weak")
        path = (self.material if shared else self.path) / f"{field}.json"
        if path.exists():
            return read(path)
        if shared and self.continuation:
            raise IncompatibleTrial("missing strategy input snapshot")
        value = producer()
        write(path, value)
        return value

    def train_step(self, session, examples, lr, *, key, parent, metadata):
        steps = self.path / "steps"
        path = steps / f"{key}.json"
        signature = digest([parent, metadata, lr, [e.key() for e in examples]])
        if path.exists():
            saved = read(path)
            if saved["signature"] != signature:
                raise ValueError("trial update changed on resume")
            return saved["metrics"]
        # Only the last update of a chain needs its full checkpoint. start()
        # restores the optimizer and RNG. train_step also verifies/adopts a
        # committed checkpoint if interrupted before this receipt was written.
        if session.key != parent:
            session.start(parent)
        metrics = session.train_step(
            examples, lr, key=key, parent=parent, metadata=metadata
        )
        write(path, {"metrics": metrics, "signature": signature})
        return metrics


class ReplayFleet:
    """Save each reply as it arrives, then reissue only unfinished cells."""

    def __init__(self, fleet, journal, *, material=False):
        self.fleet = fleet
        self.path = (journal.material if material else journal.path) / "replies"

    def record_scores(self, key, tasks, rows):
        """Index scores by the same immutable draw identity as the raw reply."""
        by_id = {task.task_id: task for task in tasks}
        for row in rows:
            task = by_id[row["t"]]
            name = cell_id(key, task, row["seed"])
            path = self.path.parent / "scores" / f"{name}.json"
            evidence = {"key": key, "task": task.digest(), "score": row}
            if path.exists():
                if digest(read(path)) != digest(evidence):
                    raise ValueError("rescored trial cell changed")
            else:
                write(path, evidence)

    def ask(self, key, queries, check, *, fresh):
        queries = list(queries)
        for task, _, extra in queries:
            validate_unassisted(task, extra, training=True)
        paths = [
            self.path
            / (digest([native_io.PROTOCOL, key, task.digest(), seed, extra]) + ".json")
            for task, seed, extra in queries
        ]
        missing = [i for i, path in enumerate(paths) if not path.exists()]
        if missing:

            def persist(index, _query, reply):
                path = paths[missing[index]]
                write(path, {"response": reply, "binding": digest([path.name, reply])})

            self.fleet.ask(
                key, [queries[i] for i in missing], check, fresh=fresh, on_reply=persist
            )
        results = []
        for (task, seed, _), path in zip(queries, paths, strict=True):
            envelope = read(path)
            row = envelope["response"]
            if envelope["binding"] != digest([path.name, row]):
                raise ValueError("replayed trial response changed")
            if "question_id" in row:
                q = native_io.question(
                    task, native_io.policy_hash(self.fleet.cfg, task.kind)
                )
                native_io.verify(q, key, seed, row)
            results.append(row)
        return results


def cell_id(key, task, seed):
    issued = derive_seed("medchem-inference", task.task_id, seed)
    return digest([native_io.PROTOCOL, key, task.digest(), issued, ""])


def archived_score(root, trial_id, cfg, key, task, seed):
    """Offline audit against the original task, with no inference or repair."""
    from rsi.continuous.trial_archive import load_cell

    from .assessment import response_record
    from .evaluation import score_reply

    name = cell_id(key, task, seed)
    envelope = load_cell(root, trial_id, "replies", name)
    reply = envelope["response"]
    if envelope["binding"] != digest([name + ".json", reply]):
        raise ValueError("archived response changed")
    record = response_record(cfg, task, key, seed, reply)
    score = score_reply(task, seed, reply)
    expected = {"key": key, "task": task.digest(), "score": score}
    if digest(load_cell(root, trial_id, "scores", name)) != digest(expected):
        raise ValueError("archived score disagrees with original response")
    return record, score
