"""Manifest handling and archive extraction of the benchmark fetcher (no network)."""
import io
import json
import tarfile

import pytest

from rsi.eval.benchmarks import fetch
from rsi.eval.benchmarks.base import sha256_file


def make_tarball(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for name, data, kind in members:
            info = tarfile.TarInfo(name)
            if kind == "file":
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            elif kind == "symlink":
                info.type, info.linkname = tarfile.SYMTYPE, data.decode()
                tar.addfile(info)
            else:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)


def test_extract_tree_keeps_only_safe_regular_files(tmp_path):
    archive = tmp_path / "repo.tar.gz"
    make_tarball(archive, [
        ("ARC-AGI-2-abc/data/evaluation/", b"", "dir"),
        ("ARC-AGI-2-abc/data/evaluation/0a1b2c3d.json", b'{"train": [], "test": []}', "file"),
        ("ARC-AGI-2-abc/data/evaluation/ffffffff.json", b"{}", "file"),
        ("ARC-AGI-2-abc/data/training/11111111.json", b"{}", "file"),  # another directory
        ("ARC-AGI-2-abc/data/evaluation/sub/nested.json", b"{}", "file"),  # nested: skipped
        ("ARC-AGI-2-abc/data/evaluation/../../../escape.json", b"{}", "file"),  # traversal: skipped
        ("ARC-AGI-2-abc/data/evaluation/link.json", b"/etc/passwd", "symlink"),  # link: skipped
        ("ARC-AGI-2-abc/data/evaluation/.hidden", b"x", "file"),
        ("ARC-AGI-2-abc/README.md", b"readme", "file"),
    ])
    dest = tmp_path / "out"
    names = fetch.extract_tree(str(archive), "data/evaluation/", str(dest))
    assert names == ["0a1b2c3d.json", "ffffffff.json"]
    assert sorted(p.name for p in dest.iterdir()) == names
    assert not (tmp_path / "escape.json").exists() and not list(tmp_path.glob("**/nested.json"))
    assert json.loads((dest / "0a1b2c3d.json").read_text()) == {"train": [], "test": []}


def fetched_manifest(root, name="toy", files=(("a.jsonl", b"alpha\n"), ("b.jsonl", b"beta\n"))):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for rel, data in files:
        (d / rel).write_bytes(data)
        entries.append(fetch._entry(str(d), rel, f"https://example.invalid/{rel}", "rev1"))
    man = {"benchmark": name, "status": "fetched", "source": {"kind": "hf_dataset", "repo": "x/y", "revision": "rev1"},
           "licence": "MIT", "files": entries, "derived": []}
    fetch.write_manifest(str(d), man)
    return d


def test_manifest_records_and_verifies_sha256(tmp_path):
    d = fetched_manifest(tmp_path)
    man = fetch.read_manifest(tmp_path, "toy")
    assert [f["path"] for f in man["files"]] == ["a.jsonl", "b.jsonl"]
    assert man["files"][0] == {"path": "a.jsonl", "url": "https://example.invalid/a.jsonl", "revision": "rev1",
                               "sha256": sha256_file(d / "a.jsonl"), "bytes": 6}
    assert fetch.verify(tmp_path, "toy") == []
    (d / "a.jsonl").write_bytes(b"tampered\n")
    assert fetch.verify(tmp_path, "toy") == ["toy/a.jsonl: sha256 mismatch"]
    (d / "b.jsonl").unlink()
    assert fetch.verify(tmp_path, "toy") == ["toy/a.jsonl: sha256 mismatch", "toy/b.jsonl: missing"]
    assert fetch.verify(tmp_path, "absent") == ["absent: no manifest"]
    assert fetch.read_manifest(tmp_path, "absent") is None


def test_derived_files_are_recorded_and_verified(tmp_path):
    d = fetched_manifest(tmp_path)
    (d / "index.jsonl").write_text("{}\n")
    fetch.add_derived(tmp_path, "toy", "index.jsonl", "builder")
    (d / "index.jsonl").write_text("{}\n{}\n")
    fetch.add_derived(tmp_path, "toy", "index.jsonl", "builder")  # rebuilt: replaced, not duplicated
    man = fetch.read_manifest(tmp_path, "toy")
    assert [(e["path"], e["built_by"], e["bytes"]) for e in man["derived"]] == [("index.jsonl", "builder", 6)]
    assert fetch.verify(tmp_path, "toy") == []
    (d / "index.jsonl").write_text("changed\n")
    assert fetch.verify(tmp_path, "toy") == ["toy/index.jsonl: sha256 mismatch"]
    with pytest.raises(FileNotFoundError):
        fetch.add_derived(tmp_path, "absent", "x", "y")


def test_not_fetched_manifest_and_root_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "SOURCES", {
        "toy": fetch.SOURCES["aime_2025"], "gated": fetch.SOURCES["gpqa_diamond"], "never": fetch.SOURCES["arc_agi_2"]})
    fetched_manifest(tmp_path)
    fetch.write_manifest(str(tmp_path / "gated"), {
        "benchmark": "gated", "status": "not_fetched", "reason": "gated dataset", "files": [],
        "source": {"kind": "hf_dataset", "repo": "g/g", "revision": "r"}, "licence": "CC-BY-4.0"})
    assert fetch.verify(tmp_path, "gated") == ["gated: not_fetched"]
    top = fetch.write_root_manifest(tmp_path)
    assert set(top["benchmarks"]) == {"toy", "gated"} and len(top["digest"]) == 64
    assert json.loads((tmp_path / "MANIFEST.json").read_text())["benchmarks"]["gated"]["status"] == "not_fetched"
    # an intact benchmark is not downloaded again (no network is touched here)
    logs = []
    man = fetch.fetch_one("toy", tmp_path, log=logs.append)
    assert man["status"] == "fetched" and "already fetched" in logs[0]


def test_sources_are_pinned_and_documented():
    assert set(fetch.SOURCES) == {"humaneval_plus", "mbpp_plus", "livecodebench", "aime_2024", "aime_2025",
                                  "gpqa_diamond", "arc_agi_2"}
    for src in fetch.SOURCES.values():
        assert src.revision and src.licence and src.licence_ref.startswith("https://") and src.files
        if src.kind in ("hf_dataset", "github_tree"):
            assert len(src.revision) == 40 and set(src.revision) <= set("0123456789abcdef")  # a full commit id
    assert [s.name for s in fetch.SOURCES.values() if s.gated] == ["gpqa_diamond"]
