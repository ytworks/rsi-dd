"""Two disjoint development panels inside the public asset pool.

Only the training remainder may reach generators, replay, auxiliary statistics
or the optimizer.  No selection by label, model output or legacy run state.
"""

from .common import digest
from .data import keys

SIZE = 256
SCREENING = "meta_dev"
VERSION = "skills-dev-v1"
CONFIRMATION = "meta-confirm-v1"


def partition(records):
    """Return training, external branch comparison and META confirmation sources."""
    if len(records) < 2 * SIZE + 16:
        raise ValueError(
            "not enough training sources for two independent development panels"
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
    # Preserve the original skills-dev ordering. Select the META panel only
    # from the remainder, before any training or statistics are computed.
    panels = []
    for role in (VERSION, CONFIRMATION):
        held = sorted(records, key=lambda r: digest([role, r["group"]]))[:SIZE]
        groups = {r["group"] for r in held}
        panels.append([dict(r, split=role, role=role) for r in held])
        records = [r for r in records if r["group"] not in groups]
    return records, *panels


def training(records):
    return partition(records)[0]


def manifest(records, held, confirmation):
    return {
        "version": VERSION,
        "sources": len(records),
        "reserved": len(held),
        "train_digest": digest([r["group"] for r in records]),
        "dev_digest": digest([r["group"] for r in held]),
        # Group IDs alone do not identify the measurements used in training.
        "train_content": digest(records),
        "dev_content": digest(held),
        "confirmation_version": CONFIRMATION,
        "confirmation_reserved": len(confirmation),
        "confirmation_content": digest(confirmation),
    }
