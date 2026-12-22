"""The only networked phase. Validate before use and never mount raw sources in training."""

import base64
import http.client
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from .common import (
    BASE,
    EXTENDED,
    KERNEL_REV,
    MODEL_REV,
    SKILLS,
    TRAIN_REV,
    WEIGHT_SHA,
    config,
    digest,
    dumps,
    read,
    sha,
    write,
)
from .data import PUBLIC, MedChemDatasetBuilder, keys, load

ARCHIVE = "chembl_37_sqlite.tar.gz"
URL = (
    "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/" + ARCHIVE
)
CHECKSUM = "33c203740555f96067710cdfc1c3c55d890660e5908ec5cbf5817492c290d281"
SQLITE = "chembl_37/chembl_37_sqlite/chembl_37.db"
# EBI release checksums.txt and Content-Range total for chembl_37_sqlite.tar.gz.
ARCHIVE_BYTES = 5_764_252_857
SQLITE_BYTES = 30_480_314_368
RANGE_BYTES = 32 << 20
MIN_PROGRESS_BYTES = 256 << 10
MAX_RETRIES = 5


def _verified_archive(path: Path) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == ARCHIVE_BYTES
        and sha(path) == CHECKSUM
    )


def _range_length(response, start: int, end: int) -> int:
    """Check offsets before opening the partial file, including on retries."""
    headers = response.headers
    if headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ValueError("unexpected HTTP content encoding for ChEMBL archive")
    span = headers.get("Content-Range", "")
    if response.status == 206:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", span)
        if not match:
            raise ValueError(f"invalid ChEMBL Content-Range: {span!r}")
        first, last, total = map(int, match.groups())
        if first != start or not first <= last <= end or total != ARCHIVE_BYTES:
            raise ValueError(
                f"unexpected ChEMBL Content-Range: {span!r}, requested bytes={start}-{end}"
            )
        length = last - first + 1
    elif response.status == 200 and not start and not span:
        length = ARCHIVE_BYTES
    else:
        raise ValueError(
            f"unexpected HTTP {response.status} for ChEMBL range at {start}"
        )
    declared = headers.get("Content-Length")
    if declared is not None and (not declared.isdecimal() or int(declared) != length):
        raise ValueError(
            f"unexpected ChEMBL Content-Length: {declared!r}, expected {length}"
        )
    return length


def _download_archive(archive: Path) -> None:
    """Fetch bounded ranges. Keep the exact received prefix across process restarts."""
    part = archive.with_suffix(".part")
    if _verified_archive(part):
        part.replace(archive)
        return
    offset = part.stat().st_size if part.exists() else 0
    if offset >= ARCHIVE_BYTES:  # a previous complete but corrupt transfer
        offset = 0
    failures = 0
    while offset < ARCHIVE_BYTES:
        first = offset
        end = min(offset + RANGE_BYTES, ARCHIVE_BYTES) - 1
        req = urllib.request.Request(
            URL,
            headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                remaining = _range_length(response, offset, end)
                with part.open("ab" if offset else "wb") as dst:
                    while remaining:
                        # Save available bytes before the next socket read can fail.
                        block = response.read1(min(remaining, 512 << 10))
                        if not block:
                            raise ConnectionError(
                                f"short ChEMBL response at byte {offset}"
                            )
                        dst.write(block)
                        offset += len(block)
                        remaining -= len(block)
                    if response.headers.get("Content-Length") is None and response.read(
                        1
                    ):
                        dst.truncate(first)
                        raise ValueError("overlong ChEMBL response")
            if offset < ARCHIVE_BYTES and offset - first < MIN_PROGRESS_BYTES:
                raise ConnectionError(f"tiny ChEMBL range at byte {first}")
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (
                408,
                429,
                500,
                502,
                503,
                504,
            ):
                raise
            # An interrupted range can still deliver a usable prefix. Bound
            # consecutive attempts that stall or return only a trickle.
            if offset - first < MIN_PROGRESS_BYTES:
                if failures >= MAX_RETRIES:
                    raise ConnectionError(
                        f"ChEMBL download interrupted after {offset}/{ARCHIVE_BYTES} bytes, "
                        "rerun to resume"
                    ) from exc
                time.sleep(2**failures)
                failures += 1
                continue
        failures = 0
        print(f"ChEMBL 37  {offset:,} / {ARCHIVE_BYTES:,} bytes", flush=True)
    if not _verified_archive(part):
        raise ValueError("ChEMBL archive SHA-256 mismatch after complete download")
    part.replace(archive)


def database(root):
    dest = root / "chembl_37.db"
    cache = root / "database.json"
    if (
        dest.exists()
        and dest.stat().st_size == SQLITE_BYTES
        and cache.exists()
        and read(cache).get("archive") == CHECKSUM
        and sha(dest) == read(cache)["sha256"]
    ):
        return dest
    archive = root / ARCHIVE
    ready = _verified_archive(archive)
    part = archive.with_suffix(".part")
    have = part.stat().st_size if part.exists() else 0
    needed = SQLITE_BYTES + (0 if ready else max(0, ARCHIVE_BYTES - have))
    if shutil.disk_usage(root).free < needed:
        raise OSError(
            f"ChEMBL 37 needs {needed} more bytes for download and extraction"
        )
    if not ready:
        _download_archive(archive)
    with tarfile.open(archive, mode="r|gz") as tar:
        for entry in tar:
            if entry.name == SQLITE and entry.isfile() and entry.size == SQLITE_BYTES:
                with (
                    tar.extractfile(entry) as src,
                    dest.with_suffix(".tmp").open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst, 4 << 20)
                dest.with_suffix(".tmp").replace(dest)
                write(cache, {"sha256": sha(dest), "archive": CHECKSUM})
                return dest
    raise ValueError("verified archive does not contain expected SQLite database")


def datasets(root):
    cfg = config()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "public/manifest.json").exists() and (
        root / "private/manifest.json"
    ).exists():
        for role in ("train", *cfg["sizes"]):
            load(
                root
                / (
                    "public"
                    if role in {"train", "train_dev", "meta_dev"}
                    else "private"
                ),
                role,
                cfg,
            )
        return read(root / "public/manifest.json")
    return MedChemDatasetBuilder(cfg).build(database(root), root)


SOURCE_PINS = (
    (BASE, MODEL_REV, "model", "main", None),
    ("unsloth/Inkling-2-Mini", TRAIN_REV, "model", "main", None),
    (
        "kernels-community/mamba-ssm",
        KERNEL_REV,
        "kernel",
        "v6",
        "build/torch214-cu130-x86_64-linux/*",
    ),
    # mamba-ssm v6 resolves this kernel eagerly. The Python distribution
    # named einops does not satisfy kernels.get_kernel_dep().
    (
        "kernels-community/einops",
        "6e7a7a8cef4c5838c0048ed1e6d68159ffc21f62",
        "kernel",
        "v1",
        "build/torch-cuda/*",
    ),
    (
        "kernels-community/activation",
        "4f0a0db9ca95992e611290b1c22809ff9e261117",
        "kernel",
        "v2",
        "build/torch-stable-abi210-cu130-x86_64-linux/*",
    ),
)


def repo_name(repo, kind):
    return kind + "s--" + repo.replace("/", "--")


def verify_kernel(directory, repo, ref, pattern):
    build = directory / Path(pattern).parent
    meta = read(build / "metadata.json")
    if (
        meta["name"] != repo.split("/")[-1]
        or f"v{meta['version']}" != ref
        or meta["digest"]["algorithm"] != "sha256"
        or "__init__.py" not in meta["digest"]["files"]
    ):
        raise ValueError("incompatible kernel metadata for " + repo)
    pinned = {(r, tag) for r, _, kind, tag, _ in SOURCE_PINS if kind == "kernel"}
    for dep in meta.get("kernel-depends", []):
        if (dep["repo-id"], f"v{dep['version']}") not in pinned:
            raise ValueError("unpinned kernel dependency of " + repo)
    # Pure Python kernels have no .so. Verify the exact files for this build.
    for rel, expected in meta["digest"]["files"].items():
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("unexpected kernel path")
        if (
            not (build / rel).is_file()
            or sha(build / rel) != base64.b64decode(expected, validate=True).hex()
        ):
            raise ValueError(f"kernel file missing or changed: {repo}/{rel}")


def models(hf):
    from huggingface_hub import snapshot_download

    versions = {}
    for repo, rev, kind, ref, pattern in SOURCE_PINS:
        path = Path(
            snapshot_download(
                repo,
                revision=rev,
                repo_type=kind,
                cache_dir=hf / "hub",
                allow_patterns=pattern,
            )
        )
        if path.name != rev:
            raise ValueError("wrong revision")
        if kind == "model":
            if sha(path / "model-00001-of-00001.safetensors") != WEIGHT_SHA:
                raise ValueError("unexpected base weights")
        else:
            verify_kernel(path, repo, ref, pattern)
        refs = path.parent.parent / "refs"
        refs.mkdir(exist_ok=True)
        (refs / ref).write_text(rev)
        versions[repo] = rev
    write(hf / "revisions.json", versions)


def verify_models(hf):
    """Verify the exact offline resolution, including mutable refs/main."""
    hashes = {}
    for repo, rev, kind, ref, pattern in SOURCE_PINS:
        cache = hf / "hub" / repo_name(repo, kind)
        if (cache / "refs" / ref).read_text().strip() != rev:
            raise ValueError("unexpected cached revision for " + repo)
        directory = cache / "snapshots" / rev
        if kind == "model":
            if sha(directory / "model-00001-of-00001.safetensors") != WEIGHT_SHA:
                raise ValueError("base weights changed for " + repo)
            for name in ("tokenizer.json", "config.json", "chat_template.jinja"):
                if not (directory / name).is_file():
                    raise ValueError("missing model file " + name)
        else:
            verify_kernel(directory, repo, ref, pattern)
        hashes[repo] = {
            str(p.relative_to(directory)): sha(p)
            for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name != "model-00001-of-00001.safetensors"
        }
    return digest(hashes)


def stage_cache(hf, workspace):
    # Unsloth switches to an empty cache if the root of hub is read-only.
    # Provide private writable scratch space and keep each snapshot read-only.
    import os

    hub = workspace / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    for repo, rev, kind, ref, _ in SOURCE_PINS:
        name = repo_name(repo, kind)
        target = hf / "hub" / name
        if (target / "refs" / ref).read_text().strip() != rev:
            raise ValueError("unexpected revision")
        link = hub / name
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
        if link.resolve() != target.resolve():
            raise ValueError("unexpected writable cache entry")
    os.environ.update(HF_HOME=str(workspace), HF_HUB_CACHE=str(hub))


def verify_assets(root):
    public = read(root / "public/manifest.json")
    if public != read(root / "private/manifest.json"):
        raise ValueError("inconsistent data manifests")
    cfg = config()
    for role in ("train", *cfg["sizes"]):
        load(
            root
            / ("public" if role in {"train", "train_dev", "meta_dev"} else "private"),
            role,
            cfg,
        )
    return {
        "data": digest(public),
        "models": {r: v for r, v, *_ in SOURCE_PINS},
        "files": verify_models(root / "hf"),
    }


def audit_questions(root, cfg):
    """Fail before fetching weights if the exact fixed tasks or their keys are unusable."""
    from .evaluation import task_set
    from .tasks import MedChemScorer, images

    scorer = MedChemScorer()
    seen = set()
    for role in ("train", *cfg["sizes"]):
        records = load(root / ("public" if role in PUBLIC else "private"), role, cfg)
        for record in records:
            identifiers = keys(record)
            if not seen.isdisjoint(identifiers):
                raise ValueError(f"source, identity or series overlap in {role}")
            seen.update(identifiers)
        if role == "train":
            if len(records) < cfg["min_train"]:
                raise ValueError("training set too small")
            continue
        if len(records) != cfg["sizes"][role]:
            raise ValueError(f"incomplete {role} cohort")
        tasks = task_set(records, role, cfg["seed"])
        if len({t.task_id for t in tasks}) != len(records):
            raise ValueError(f"incomplete {role} tasks")
        if len(tasks) >= 8 and {t.verifier_spec["family"] for t in tasks} != (
            set(SKILLS) | set(EXTENDED.values())
        ):
            raise ValueError(f"missing problem families in {role}")
        for task in tasks:
            spec = task.verifier_spec
            if (
                not images(task)
                or not scorer.score(spec, dumps(spec["expected"])).passed
            ):
                raise ValueError(f"ungradable question in {role}")


def prepare():
    root = Path("/assets")
    print(datasets(root), flush=True)
    audit_questions(root, config())
    models(root / "hf")
    write(root / "ready.json", verify_assets(root))
