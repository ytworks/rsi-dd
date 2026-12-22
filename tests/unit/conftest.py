import shutil
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def holdout_profile(tmp_path):
    """An imported domain with disjoint clusters for gate, holdout and sealed."""
    from rsi.domain import bench
    from rsi.domain.profile import load_profile

    src = Path(__file__).resolve().parents[2] / "configs" / "domains"
    path = tmp_path / "prof" / "ja_procedures.yaml"
    shutil.copytree(src / "ja_procedures", path.with_suffix(""))
    doc = yaml.safe_load((src / path.name).read_text())
    doc["splits"].update(gate=0.1, holdout=0.1)
    for source in doc["sources"]:
        source["roles"].append("holdout")
    path.write_text(yaml.safe_dump(doc, allow_unicode=True))
    yield load_profile(path)
    bench.forget(bench.bench_name("ja_procedures"))
