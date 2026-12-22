"""Crash-safe host and trainer records without training or YAML dependencies."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path


def _temporary(path):
    return path.with_name(f".rsi-pending-{uuid.uuid4().hex}-{path.name}.tmp")


def is_pending(path: Path, targets):
    """Only recognize stages for the named records in their own directory."""
    match = re.fullmatch(r"\.rsi-pending-[0-9a-f]{32}-(.+)\.tmp", path.name)
    return bool(match and match[1] in targets)


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path: Path, body, *, replace=True):
    """Publish a complete JSON record. Immutable queue entries use replace=False."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = _temporary(path)
    fd = os.open(staged, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(body, out, separators=(",", ":"), sort_keys=True, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        if replace:
            os.replace(staged, path)
        else:
            # Install an already-synced file only if the name is free. A
            # duplicate publisher must never detach a consumer's locked inode.
            try:
                os.link(staged, path)
            except FileExistsError:
                if path.read_bytes() != staged.read_bytes():
                    raise OSError("conflicting immutable record") from None
        sync_directory(path.parent)
    finally:
        staged.unlink(missing_ok=True)
