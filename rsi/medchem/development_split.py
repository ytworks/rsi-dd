"""A reproducible extra development panel inside the public asset pool.

Only the training remainder may reach generators, replay, auxiliary statistics
or the optimizer.  No selection by label, model output or legacy run state.
"""

from .common import digest
from .data import keys

SIZE = 256
VERSION = "skills-dev-v1"


def partition(records):
    if len(records) < SIZE + 16:
        raise ValueError(
            "not enough training sources for the independent development panel"
        )
    seen = set()
    for row in records:
        if (
            any(row.get(k, "train") != "train" for k in ("role", "split"))
            or "max_public_similarity" in row
        ):
            raise ValueError("only public training sources may be partitioned")
        markers = keys(row)
        if seen & markers:
            raise ValueError("overlapping article, identity or series")
        seen.update(markers)
    held = sorted(records, key=lambda r: digest([VERSION, r["group"]]))[:SIZE]
    groups = {r["group"] for r in held}
    return [r for r in records if r["group"] not in groups], [
        dict(r, split=VERSION, role=VERSION) for r in held
    ]


def training(records):
    return partition(records)[0]


def manifest(records, held):
    return {
        "version": VERSION,
        "sources": len(records),
        "reserved": len(held),
        "train_digest": digest([r["group"] for r in records]),
        "dev_digest": digest([r["group"] for r in held]),
        # Group IDs alone do not identify the measurements used in training.
        "train_content": digest(records),
        "dev_content": digest(held),
    }
