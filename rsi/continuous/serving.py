"""Paths shared by the host and read-only adapter consumers."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

BOUNDARY_VERSION = 2


def export_job(row: dict) -> dict:
    """Only publish the public projection of a committed step, including on retry."""
    return {
        k: row[k]
        for k in (
            "generation",
            "step",
            "key",
            "parent",
            "recipe",
            "ended",
            "updated",
            "gpu_seconds",
            "counts",
            "metrics",
        )
    }


def export_ready(folder: Path) -> bool:
    """A directory alone can be a trainer-only snapshot or an incomplete export.

    Check availability here. The consumer still validates the content under
    its lease, and archival copies are hash-checked before being published.
    """
    return (
        folder.resolve() == folder
        and all(
            path.is_file() and not path.is_symlink()
            for path in (
                folder / ".export.lock",
                folder / "binding.json",
                folder / "vllm/adapter_config.json",
                folder / "vllm/adapter_model.safetensors",
            )
        )
        and not (folder / "vllm").is_symlink()
    )


def export_valid(folder: Path, key: str) -> bool:
    """Verify the bytes a serving client will actually use, including its config."""
    if not export_ready(folder):
        return False
    try:
        binding = json.loads((folder / "binding.json").read_text())
        if binding["key"] != key:
            return False
        for name, field in (
            ("adapter_config.json", "served_config"),
            ("adapter_model.safetensors", "served"),
        ):
            with (folder / "vllm" / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != binding[field]:
                    return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


@contextmanager
def replay_lease(folder: Path, *, exclusive=False):
    """A cache directory remains lockable even when .export.lock is damaged.

    A registry pin protects a logical key and may last forever. Only an active
    reader of this particular copy needs to defer its repair.
    """
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        if not os.path.samestat(os.fstat(fd), folder.stat()):
            raise FileNotFoundError("replay replaced while acquiring its lease")
        yield
    finally:
        os.close(fd)


def selection_folder(root: Path, key: str) -> Path:
    """A recovered teacher is never a resumable training checkpoint."""
    replay = root / ".selection-cache" / key
    return replay if replay.is_dir() and export_ready(replay) else root / key


def boundary_cursor(registry: dict, inherited: int = 0) -> tuple[int, set[int]]:
    """Migrate the pre-gap high-water mark without silently losing older teachers.

    The old selector set observed_generation to the last enqueued generation.
    Older generations could be skipped and their working copies reclaimed.
    Preserve actual queue entries and re-offer all uncertain predecessors.
    """
    head = max(
        inherited,
        registry.get("boundary_head") or registry.get("observed_generation") or 0,
    )
    gaps = {g for g in registry.get("boundary_gaps", ()) if g > inherited}
    if registry.get("boundary_version") != BOUNDARY_VERSION:
        # An intermediate release could copy a stale observed_generation
        # into boundary_head with an empty gap list. Re-audit it once too.
        gaps.update(range(inherited + 1, head))
        for queue in ("boundaries", "waiting"):
            for row in registry.get(queue, ()):
                gaps.discard(row.get("generation"))
    return head, gaps


def unseen(registry: dict, generation: int) -> bool:
    """A later available generation cannot acknowledge a missing earlier one."""
    head, gaps = boundary_cursor(registry)
    return generation > head or generation in gaps
