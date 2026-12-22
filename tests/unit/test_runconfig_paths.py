"""rsi.pipeline.runconfig.derive writes the derived config into another directory, so relative
benchmark spec and plugin paths must be resolved against the BASE config's directory first."""
from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from rsi.pipeline import runconfig

REPO = Path(__file__).resolve().parents[2]


def _base_copy(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    shutil.copytree(REPO / "configs", src)
    return src / "base.yaml"


def test_relative_benchmark_paths_become_absolute(tmp_path, monkeypatch):
    base = _base_copy(tmp_path)
    cfg = yaml.safe_load(base.read_text())
    cfg["benchmarks"] = [{"name": "mybench", "spec": "bench/mybench.yaml", "use": "report"}]
    cfg["benchmark_plugins"] = ["plugins/extra.py", "some_module"]
    base.write_text(yaml.safe_dump(cfg))
    # derive() validates the written config; the benchmark loader itself is not under test here
    monkeypatch.setattr(runconfig, "load_config", lambda p: None)

    out = runconfig.derive(base, tmp_path / "derived", [])

    got = yaml.safe_load(out.read_text())
    assert got["benchmarks"][0]["spec"] == str(base.parent / "bench" / "mybench.yaml")
    assert got["benchmark_plugins"] == [str(base.parent / "plugins" / "extra.py"), "some_module"]


def test_absolute_paths_and_defaults_are_unchanged(tmp_path, monkeypatch):
    base = _base_copy(tmp_path)
    cfg = yaml.safe_load(base.read_text())
    cfg["benchmarks"] = [{"name": "mybench", "spec": "/abs/mybench.yaml", "use": "report"}]
    base.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(runconfig, "load_config", lambda p: None)

    out = runconfig.derive(base, tmp_path / "derived", [])
    assert yaml.safe_load(out.read_text())["benchmarks"][0]["spec"] == "/abs/mybench.yaml"

    plain = _base_copy(tmp_path / "plain")
    out2 = runconfig.derive(plain, tmp_path / "derived2", [])
    assert yaml.safe_load(out2.read_text())["benchmarks"] == []
