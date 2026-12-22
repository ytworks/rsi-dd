"""Read old training audit lines without changing the log or its offsets.

Pre-boundary writers could append a complete worker event directly after a
torn prefix. Only recover a complete canonical successor witnessed by the
private dispatch journal. Neither reader needs to load a model response.
"""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing

from .experiments import fingerprint


def _witnessed(root, generation, event):
    ticket = event["dispatch_id"]
    op, stats = event["op"], event["stats"]
    if (
        op not in ("question", "blind", "rescue")
        or not isinstance(ticket, str)
        or not ticket
        or event["attempt_id"]
        != fingerprint([generation, event["source"], event["seed"], op, ticket])
        or not isinstance(stats, dict)
        or not isinstance(event["calls"], list)
        or not event["calls"]
        or not math.isfinite(event["time"])
        or not event["actual"]
    ):
        return False
    path = root / "rollouts" / f"{generation:09d}.sqlite"
    if not path.is_file():
        return False
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        delivery = db.execute(
            "SELECT first_hash,queued FROM delivery WHERE ticket=?", (ticket,)
        ).fetchone()
        if not delivery or not delivery[0] or delivery[0] != event["first_hash"]:
            return False
        draws = set(db.execute("SELECT role,seed FROM draws WHERE ticket=?", (ticket,)))
        calls = [(c["role"], c["seed"]) for c in event["calls"]]
        if len(set(calls)) != len(calls) or not draws.issuperset(calls):
            return False
        if op == "question":
            requested = bool(
                stats.get("blind_requested") or stats.get("teacher_requested")
            )
            if (
                calls[0][0] != "student"
                or not 0 <= stats["credit"] <= 1
                or requested != delivery[1]
            ):
                return False
            if requested:
                return True  # Paired later by first_hash and dispatch_id.
        elif not delivery[1]:
            return False
        outcome = db.execute(
            "SELECT recovered,teacher FROM outcomes WHERE ticket=?", (ticket,)
        ).fetchone()
        recovered = stats["independent_recovered"]
        return outcome == (
            recovered,
            recovered and not stats["independent_student_recovered"],
        )


def read_attempt(line, root, generation, *, previously_read=False):
    """Return (event, recovered). Revisit only fused lines behind old offsets."""
    # Workers use sorted JSON. 'actual' is the first field of a native event.
    marker = b'{"actual":'
    if previously_read and line.find(marker, 1) == -1:
        return None, False
    try:
        event = json.loads(line)
    except ValueError:
        start = line.rfind(marker, 1)
        if start < 0 or not line.endswith(b"\n"):
            raise
        suffix = line[start:]
        event = json.loads(suffix)
        canonical = (
            json.dumps(
                event, allow_nan=False, sort_keys=True, separators=(",", ":")
            ).encode()
            + b"\n"
        )
        try:
            if suffix != canonical or not _witnessed(root, generation, event):
                raise ValueError("unverified legacy attempt suffix") from None
        except sqlite3.Error as exc:
            if getattr(exc, "sqlite_errorcode", None) in (
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            ):
                # Never advance an observation offset past a busy journal.
                raise OSError("attempt journal unavailable") from exc
            raise ValueError("missing legacy attempt evidence") from exc
        return event, True
    return (None if previously_read else event), False
