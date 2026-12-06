"""Content-addressed blob store: bytes or files in, sha256 hex digest out.

Layout: `<root>/artifacts/sha256/<first 2 hex>/<64 hex>`. Blobs are written to
a temp file in the same directory, fsynced and renamed, so a crash never
leaves a half-written blob under its final name, and concurrent writers of the
same content are harmless.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

_CHUNK = 1 << 20
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def data_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Explicit root, else $RSI_DATA_ROOT, else ./data."""
    return Path(root if root is not None else os.environ.get("RSI_DATA_ROOT") or "./data")


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class ArtifactNotFound(KeyError):
    pass


class ArtifactCorrupt(Exception):
    pass


class ArtifactStore:
    def __init__(self, root: str | os.PathLike[str] | None = None):
        self.root = data_root(root) / "artifacts" / "sha256"
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, sha256: str) -> Path:
        """Final path of a blob (whether or not it exists)."""
        if not _SHA_RE.match(sha256):
            raise ValueError(f"not a sha256 hex digest: {sha256!r}")
        return self.root / sha256[:2] / sha256

    def exists(self, sha256: str) -> bool:
        return self.path(sha256).is_file()

    def put_bytes(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        if not self.exists(sha):
            self._install(sha, lambda f: f.write(data))
        return sha

    def put_file(self, src: str | os.PathLike[str]) -> str:
        """Copy a file into the store. The source is left in place."""
        h = hashlib.sha256()
        with open(src, "rb") as f:
            while chunk := f.read(_CHUNK):
                h.update(chunk)
        sha = h.hexdigest()
        if self.exists(sha):
            return sha

        def copy(out) -> None:
            check = hashlib.sha256()
            with open(src, "rb") as f:
                while chunk := f.read(_CHUNK):
                    check.update(chunk)
                    out.write(chunk)
            if check.hexdigest() != sha:
                raise ArtifactCorrupt(f"{src} changed while it was being stored")

        self._install(sha, copy)
        return sha

    def get_path(self, sha256: str) -> Path:
        p = self.path(sha256)
        if not p.is_file():
            raise ArtifactNotFound(sha256)
        return p

    def get_bytes(self, sha256: str, verify: bool = True) -> bytes:
        data = self.get_path(sha256).read_bytes()
        if verify and hashlib.sha256(data).hexdigest() != sha256:
            raise ArtifactCorrupt(f"blob {sha256} does not match its digest")
        return data

    def _install(self, sha: str, write) -> None:
        dst = self.path(sha)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                write(f)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o444)
            os.replace(tmp, dst)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        fsync_dir(dst.parent)
