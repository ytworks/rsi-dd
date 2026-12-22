"""Immutable, generation-addressed LoRA copies for continuous MedChem runs.

Only the retention worker writes here, under retention.lock. A publisher can
read a completed directory without any lock. The binding records and the
manifest are *local* provenance. Only the four LoRA files are for distribution.
"""

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from contextlib import nullcontext
from pathlib import Path

from rsi.continuous.serving import export_valid
from rsi.train._runtime import tensors_sha256
from rsi.train.adapter_convert import convert

KEY = re.compile("[0-9a-f]{64}")
WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
LORA_FILES = tuple(f"{d}/{f}" for d in ("adapter", "vllm") for f in (CONFIG, WEIGHTS))
FILES = (*LORA_FILES, "train_binding.json", "binding.json")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(folder, row, *, full):
    record = read(folder / "train_binding.json")
    body = {k: v for k, v in record.items() if k != "manifest_hash"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if (
        record["manifest_hash"] != hashlib.sha256(encoded.encode()).hexdigest()
        or record["key"] != row["key"]
        or record["step"] != row["step"]
        or record["parent"] != row["parent"]
        or record["peft"] != row["metrics"]["peft"]
        or record["peft_config"] != sha(folder / "adapter" / CONFIG)
        or record["peft"] != tensors_sha256(folder / "adapter")
        or (full and record["optimizer"] != sha(folder / "optimizer.pt"))
    ):
        raise ValueError(f"checkpoint integrity failure at step {row['step']}")
    return record


def archive_path(root: Path, generation: int) -> Path:
    """Return the only valid local archive directory for a generation."""
    if type(generation) is not int or generation < 1:
        raise ValueError("expected positive generation")
    return Path(root).resolve() / "archive-lora" / f"G{generation:09d}"


def _identity(row):
    if not row["ended"] or not KEY.fullmatch(row["key"]):
        raise ValueError("only committed generation boundaries may be archived")
    return {
        "format": 1,
        **{k: row[k] for k in ("identity", "generation", "step", "key")},
    }


def _regular(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or path.resolve() != path:
        raise ValueError(f"unexpected archive input: {path}")


def _manifest(folder, row):
    for name in FILES:
        _regular(folder / name)
    train = validate(folder, row, full=False)
    hashes = {name: sha(folder / name) for name in FILES}
    serving = read(folder / "binding.json")
    if serving != {
        **train,
        "served_config": hashes[f"vllm/{CONFIG}"],
        "served": hashes[f"vllm/{WEIGHTS}"],
    }:
        raise ValueError("archive serving weights disagree with their binding")
    return {**_identity(row), "sha256": hashes}


def _check_export(root, row, manifest):
    # An export may first have appeared *after* an archive-only shutdown
    # pass. Never advertise a derived adapter that differs from the one used
    # during evaluation.
    path = Path(root).resolve() / "ckpt" / row["key"] / "binding.json"
    if path.exists() or path.is_symlink():
        _regular(path)
        served = read(path)
        if (
            served["key"] != row["key"]
            or served["served"] != manifest["sha256"][f"vllm/{WEIGHTS}"]
            or served["served_config"] != manifest["sha256"][f"vllm/{CONFIG}"]
        ):
            raise ValueError("archive differs from production export")


def verify_archive(root: Path, row: dict, *, replay=False) -> dict:
    """Validate all bytes and bindings against a committed steps.body ledger row.

    Return a manifest with format, identity, generation, step, key and sha256
    (relative file path to hex digest). Missing or inconsistent data raises.
    """
    folder = archive_path(root, row["generation"])
    _regular(folder / "manifest.json")
    manifest = read(folder / "manifest.json")
    if manifest != _manifest(folder, row):
        raise ValueError("archive differs from its committed manifest")
    # A damaged working binding must not veto repair of a disposable copy.
    # Reclamation and publication still require the strict production check.
    if not replay or export_valid(
        Path(root).resolve() / "ckpt" / row["key"], row["key"]
    ):
        _check_export(root, row, manifest)
    return manifest


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _copy(source, dest, name):
    src = source / name
    _regular(src)
    shutil.copyfile(src, dest / name)
    if sha(src) != sha(dest / name):
        raise ValueError(f"archival copy differs from {name}")


def _stage(source, staging, row):
    (staging / "adapter").mkdir()
    for name in ("train_binding.json", f"adapter/{CONFIG}", f"adapter/{WEIGHTS}"):
        _copy(source, staging, name)
    serving = source / "binding.json"
    if serving.exists() or serving.is_symlink():
        (staging / "vllm").mkdir()
        for name in ("binding.json", f"vllm/{CONFIG}", f"vllm/{WEIGHTS}"):
            _copy(source, staging, name)
    else:
        # A manual stop can leave a committed step before its first export.
        # Recreate only in private staging, never in the trainer's directory.
        if (source / "vllm").exists() or (source / "serve_binding.json").exists():
            raise ValueError("incomplete serving export")
        train = validate(staging, row, full=False)
        convert(staging / "adapter", staging / "vllm")
        serving_info = dict(
            train,
            served=sha(staging / "vllm" / WEIGHTS),
            served_config=sha(staging / "vllm" / CONFIG),
        )
        (staging / "binding.json").write_text(json.dumps(serving_info))
    manifest = _manifest(staging, row)
    (staging / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    for name in (*FILES, "manifest.json", "adapter", "vllm"):
        _sync(staging / name)
    _sync(staging)


def archive_boundary(root, row, source):
    """Atomically preserve both adapters once. Caller holds retention.lock."""
    dest = archive_path(root, row["generation"])
    if dest.resolve() != dest or source.resolve() != source:
        raise ValueError("unexpected archive path")
    if dest.exists():
        # Full verification is performed again before either release or upload.
        _regular(dest / "manifest.json")
        manifest = read(dest / "manifest.json")
        if any(manifest[k] != v for k, v in _identity(row).items()):
            raise ValueError("conflicting generation archive")
        _check_export(root, row, manifest)
        return False
    dest.parent.mkdir(mode=0o700, exist_ok=True)
    _sync(dest.parent.parent)
    path = source / ".export.lock"
    with path.open("rb") if path.exists() else nullcontext() as lock:
        if lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".staging-") as tmp:
            staging = Path(tmp) / "snapshot"
            staging.mkdir(mode=0o700)
            _stage(source, staging, row)
            staging.rename(dest)
            _sync(dest.parent)
    return True


def stage_forecast(root, row, *, selection=False):
    """Expose only a verified serving copy to the existing read-only evaluator mount.

    Called by the host retention worker under retention.lock. Never put a
    replay under ckpt/<key>, where it might be mistaken for an AdamW state.
    """
    manifest = verify_archive(root, row, replay=True)
    source = archive_path(root, row["generation"])
    cache = ".selection-cache" if selection else ".forecast-cache"
    target = root / "ckpt" / cache / row["key"]
    if target.resolve() != target or target.exists():
        raise ValueError("unexpected forecast replay path")
    target.parent.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".stage-") as tmp:
        staging = Path(tmp) / "snapshot"
        (staging / "vllm").mkdir(parents=True)
        (staging / ".export.lock").touch()
        for name in ("binding.json", f"vllm/{CONFIG}", f"vllm/{WEIGHTS}"):
            _copy(source, staging, name)
            if sha(staging / name) != manifest["sha256"][name]:
                raise ValueError("forecast replay differs from verified archive")
        staging.rename(target)
        _sync(target.parent)
