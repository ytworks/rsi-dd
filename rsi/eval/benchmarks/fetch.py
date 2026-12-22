"""Download the public benchmarks and record where every file came from.

Each benchmark gets ``<root>/<name>/`` with its data files and a
``manifest.json`` holding, per file, the source URL, the pinned revision
(commit, dataset revision or release tag) and the sha256. ``<root>/MANIFEST.json``
collects the per-benchmark manifests.

Revisions are pinned so that a later fetch yields the same bytes; pass
``latest=True`` to follow the default branch instead. Licences are the ones
stated on the dataset card / repository when the pins were chosen (2026-12-05)
and are re-read from the card at fetch time where the host exposes them.

GPQA is gated on Hugging Face (the terms must be accepted with an account).
Without a token that has been granted access it is recorded as ``not_fetched``;
nothing here works around the gate.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from rsi.eval.benchmarks.base import bench_root, sha256_file

MANIFEST = "manifest.json"


@dataclass(frozen=True)
class Source:
    name: str  # benchmark directory
    kind: str  # hf_dataset | github_release | github_tree
    repo: str
    revision: str  # dataset commit, release tag or git commit
    files: tuple[str, ...]  # hf: repo paths; release: asset names; tree: path prefix to keep
    licence: str  # as stated by the source when the revision was pinned
    licence_ref: str
    terms: str = ""
    gated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


SOURCES: dict[str, Source] = {s.name: s for s in (
    Source(
        "humaneval_plus", "github_release", "evalplus/humanevalplus_release", "v0.1.10", ("HumanEvalPlus.jsonl.gz",),
        "Apache-2.0", "https://github.com/evalplus/humanevalplus_release (LICENSE); dataset card "
        "https://huggingface.co/datasets/evalplus/humanevalplus (license: apache-2.0)",
        "Derived from OpenAI HumanEval (MIT).",
    ),
    Source(
        "mbpp_plus", "github_release", "evalplus/mbppplus_release", "v0.2.0", ("MbppPlus.jsonl.gz",),
        "Apache-2.0", "https://github.com/evalplus/mbppplus_release (LICENSE); dataset card "
        "https://huggingface.co/datasets/evalplus/mbppplus (license: apache-2.0)",
        "Derived from Google MBPP (CC-BY-4.0).",
    ),
    Source(
        "livecodebench", "hf_dataset", "livecodebench/code_generation_lite",
        "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"),
        "cc (variant not specified on the card)",
        "https://huggingface.co/datasets/livecodebench/code_generation_lite (license: cc)",
        "Problems originate from LeetCode, AtCoder and Codeforces; evaluation use only, never train on it.",
    ),
    Source(
        "aime_2024", "hf_dataset", "simplescaling/aime24_figures", "ba16fd97dd9adf50c55e4f55959e8539da401e01",
        ("aime24_figures.jsonl",), "Apache-2.0",
        "https://huggingface.co/datasets/simplescaling/aime24_figures (license: apache-2.0)",
        "AIME problems are written by the MAA; the card licenses the compilation.",
    ),
    Source(
        "aime_2025", "hf_dataset", "opencompass/AIME2025", "a6ad95f611d72cf628a80b58bd0432ef6638f958",
        ("aime2025-I.jsonl", "aime2025-II.jsonl"), "MIT",
        "https://huggingface.co/datasets/opencompass/AIME2025 (license: mit)",
        "AIME problems are written by the MAA; the card licenses the compilation.",
    ),
    Source(
        "gpqa_diamond", "hf_dataset", "Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6",
        ("gpqa_diamond.csv",), "CC-BY-4.0",
        "https://huggingface.co/datasets/Idavidrein/gpqa (license: cc-by-4.0, gated)",
        "Gated: access requires accepting the terms with a Hugging Face account. The authors ask that examples "
        "never be revealed online in plain text or images. Question text must not enter logs, fixtures or the repo.",
        gated=True,
    ),
    Source(
        "arc_agi_2", "github_tree", "arcprize/ARC-AGI-2", "f3283f727488ad98fe575ea6a5ac981e4a188e49",
        ("data/evaluation/",), "Apache-2.0", "https://github.com/arcprize/ARC-AGI-2 (LICENSE)",
        "Public evaluation set (120 tasks). The repository asks not to leak evaluation tasks into the method.",
    ),
)}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _entry(dest_dir: str, rel: str, url: str, revision: str) -> dict[str, Any]:
    path = os.path.join(dest_dir, rel)
    return {"path": rel, "url": url, "revision": revision, "sha256": sha256_file(path), "bytes": os.path.getsize(path)}


def _http_download(url: str, dest: str, *, retries: int = 4) -> None:
    import httpx

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last: Exception | None = None
    for attempt in range(retries):
        tmp = f"{dest}.part"
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(120.0, connect=30.0),
                              headers={"User-Agent": "benchmark-fetch"}) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for block in r.iter_bytes(1 << 20):
                        f.write(block)
            os.replace(tmp, dest)
            return
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            last = e
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500:
                break
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {last!r}")


def _hf_card_licence(repo: str, revision: str, token: str | None) -> str | None:
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=token).dataset_info(repo, revision=revision)
        lic = info.card_data.get("license") if info.card_data else None
        return str(lic) if lic else None
    except Exception:  # noqa: BLE001 - the licence note is best effort; the pinned value stays in the manifest
        return None


def _fetch_hf(src: Source, dest: str, revision: str, token: str | None) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    entries = []
    for name in src.files:
        hf_hub_download(src.repo, name, repo_type="dataset", revision=revision, local_dir=dest, token=token)
        url = f"https://huggingface.co/datasets/{src.repo}/resolve/{revision}/{name}"
        entries.append(_entry(dest, name, url, revision))
    return entries


def _fetch_release(src: Source, dest: str, revision: str) -> list[dict[str, Any]]:
    entries = []
    for name in src.files:
        url = f"https://github.com/{src.repo}/releases/download/{revision}/{name}"
        _http_download(url, os.path.join(dest, name))
        entries.append(_entry(dest, name, url, revision))
    return entries


_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def extract_tree(archive: str | io.BufferedIOBase, prefix: str, dest: str, *, max_bytes: int = 16 << 20) -> list[str]:
    """Copy the regular files directly under ``<top>/<prefix>`` of a GitHub tarball into ``dest``.

    Member names are never used as paths: only a validated base name is kept,
    links and nested directories are skipped, and nothing is extracted in place.
    """
    os.makedirs(dest, exist_ok=True)
    kept: list[str] = []
    opener = tarfile.open(archive, "r:gz") if isinstance(archive, str) else tarfile.open(fileobj=archive, mode="r:gz")
    with opener as tar:
        for member in tar:
            parts = member.name.split("/", 1)
            if len(parts) != 2 or not parts[1].startswith(prefix) or not member.isfile():
                continue
            base = parts[1][len(prefix):]
            if not _SAFE_NAME.match(base) or member.size > max_bytes:
                continue
            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            with open(os.path.join(dest, base), "wb") as out:
                out.write(fobj.read())
            kept.append(base)
    return sorted(kept)


def _fetch_tree(src: Source, dest: str, revision: str) -> list[dict[str, Any]]:
    prefix = src.files[0]
    sub = prefix.rstrip("/").split("/")[-1]
    with tempfile.TemporaryDirectory(prefix="rsi-fetch-") as tmp:
        archive = os.path.join(tmp, "repo.tar.gz")
        _http_download(f"https://codeload.github.com/{src.repo}/tar.gz/{revision}", archive)
        names = extract_tree(archive, prefix, os.path.join(dest, sub))
    if not names:
        raise RuntimeError(f"no files under {prefix} in {src.repo}@{revision}")
    return [
        _entry(dest, f"{sub}/{n}", f"https://raw.githubusercontent.com/{src.repo}/{revision}/{prefix}{n}", revision)
        for n in names
    ]


def _latest_revision(src: Source, token: str | None) -> str:
    import httpx

    if src.kind == "hf_dataset":
        from huggingface_hub import HfApi

        return str(HfApi(token=token).dataset_info(src.repo).sha)
    if src.kind == "github_release":
        r = httpx.get(f"https://api.github.com/repos/{src.repo}/releases/latest", timeout=30, follow_redirects=True)
        r.raise_for_status()
        return str(r.json()["tag_name"])
    r = httpx.get(f"https://api.github.com/repos/{src.repo}/commits/HEAD", timeout=30, follow_redirects=True)
    r.raise_for_status()
    return str(r.json()["sha"])


def write_manifest(dest: str, manifest: dict[str, Any]) -> None:
    os.makedirs(dest, exist_ok=True)
    tmp = os.path.join(dest, MANIFEST + ".part")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, os.path.join(dest, MANIFEST))


def read_manifest(root: str | None, name: str) -> dict[str, Any] | None:
    path = os.path.join(bench_root(root), name, MANIFEST)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def verify(root: str | None, name: str) -> list[str]:
    """Problems with a fetched benchmark: missing files or sha256 mismatches (empty list = intact)."""
    man = read_manifest(root, name)
    if man is None:
        return [f"{name}: no manifest"]
    if man.get("status") != "fetched":
        return [f"{name}: {man.get('status')}"]
    dest = os.path.join(bench_root(root), name)
    problems = []
    for e in list(man.get("files", [])) + list(man.get("derived", [])):
        path = os.path.join(dest, e["path"])
        if not os.path.exists(path):
            problems.append(f"{name}/{e['path']}: missing")
        elif sha256_file(path) != e["sha256"]:
            problems.append(f"{name}/{e['path']}: sha256 mismatch")
    return problems


def add_derived(root: str | None, name: str, rel: str, built_by: str) -> None:
    """Record a file computed from the fetched ones (index, reference outputs) in the manifest."""
    man = read_manifest(root, name)
    if man is None:
        raise FileNotFoundError(f"{name}: no manifest")
    dest = os.path.join(bench_root(root), name)
    path = os.path.join(dest, rel)
    entry = {"path": rel, "sha256": sha256_file(path), "bytes": os.path.getsize(path), "built_by": built_by}
    man["derived"] = [e for e in man.get("derived", []) if e["path"] != rel] + [entry]
    write_manifest(dest, man)


def fetch_one(
    name: str, root: str | None = None, *, token: str | None = None, latest: bool = False, force: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fetch one benchmark and write its manifest. Returns the manifest."""
    src = SOURCES[name]
    dest = os.path.join(bench_root(root), name)
    if not force:
        man = read_manifest(root, name)
        if man is not None and man.get("status") == "fetched" and not verify(root, name):
            log(f"{name}: already fetched ({len(man['files'])} files), sha256 verified")
            return man
    token = token or os.environ.get("HF_TOKEN") or None
    os.makedirs(dest, exist_ok=True)
    base: dict[str, Any] = {
        "benchmark": name, "source": {"kind": src.kind, "repo": src.repo}, "licence": src.licence,
        "licence_ref": src.licence_ref, "terms": src.terms, "fetched_at": _now(),
    }
    try:
        revision = _latest_revision(src, token) if latest else src.revision
        base["source"]["revision"] = revision
        if src.kind == "hf_dataset":
            files = _fetch_hf(src, dest, revision, token)
            card = _hf_card_licence(src.repo, revision, token)
            if card:
                base["licence_card_at_fetch"] = card
        elif src.kind == "github_release":
            files = _fetch_release(src, dest, revision)
        elif src.kind == "github_tree":
            files = _fetch_tree(src, dest, revision)
        else:
            raise ValueError(f"unknown source kind {src.kind!r}")
    except Exception as e:  # noqa: BLE001 - one unavailable benchmark must not stop the others
        reason = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"[:300]
        if src.gated:
            reason = ("gated dataset: accept the terms on the dataset page and pass a token with access "
                      f"(HF_TOKEN). Underlying error: {reason}")
        base["source"].setdefault("revision", src.revision)
        man = {**base, "status": "not_fetched", "reason": reason, "expected_files": list(src.files), "files": []}
        write_manifest(dest, man)
        log(f"{name}: NOT FETCHED - {reason}")
        return man
    man = {**base, "status": "fetched", "files": files, "derived": []}
    write_manifest(dest, man)
    log(f"{name}: fetched {len(files)} files, {sum(f['bytes'] for f in files)} bytes, revision {revision}")
    return man


def write_root_manifest(root: str | None = None) -> dict[str, Any]:
    top = bench_root(root)
    out: dict[str, Any] = {"written_at": _now(), "benchmarks": {}}
    for name in SOURCES:
        man = read_manifest(root, name)
        if man is not None:
            out["benchmarks"][name] = man
    near = os.path.join(top, "near_public.idx")
    if os.path.exists(near):
        out["near_public_index"] = {"path": "near_public.idx", "sha256": sha256_file(near),
                                    "bytes": os.path.getsize(near), "built_by": "rsi.eval.benchmarks.prepare"}
    blob = json.dumps(out["benchmarks"], sort_keys=True).encode()
    out["digest"] = hashlib.sha256(blob).hexdigest()
    os.makedirs(top, exist_ok=True)
    with open(os.path.join(top, "MANIFEST.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    return out
