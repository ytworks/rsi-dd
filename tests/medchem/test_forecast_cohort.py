"""Synthetic cyclic molecules only. The protected production splits are never used."""

from __future__ import annotations

import json
import runpy

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem.common import ROOT, VERSION, config, digest, dumps, read, sha, write
from rsi.medchem.data import PUBLIC, cases, keys

cohort = runpy.run_path(str(ROOT / "scripts/medchem_forecast_cohort.py"))
TOPICS, build, reserve = cohort["TOPICS"], cohort["build"], cohort["reserve"]


def record(n):
    ring = "C1" + "C" * (n - 1) + "1"
    return next(
        cases(
            [(str(n), n, "LogD", "log10", "C" * i + ring, float(i)) for i in range(5)]
        )
    )


def fixtures(root):
    cfg = config()
    manifest = {"files": {}, "benchmark": VERSION, "config": digest(cfg)}
    for n, role in enumerate(("train", *cfg["sizes"]), 6):
        path = root / ("public" if role in PUBLIC else "private") / (role + ".jsonl")
        path.parent.mkdir(exist_ok=True)
        path.write_text(dumps(record(n)) + "\n")
        manifest["files"][role] = sha(path)
    for folder in ("public", "private"):
        write(root / folder / "manifest.json", manifest)


def test_exclusion_recomputed_identifiers_and_protected_reports(tmp_path):
    fixtures(tmp_path)
    candidates = tmp_path / "input.jsonl"
    fake = record(7)
    fake["group"] = digest("different")
    for x in fake["compounds"]:
        x.update(series="forged", identity="forged")
    rows = [record(n) for n in range(6, 17)]
    candidates.write_text("".join(dumps(c) + "\n" for c in [fake, *rows, rows[-1]]))
    public = tmp_path / "public"
    before = {f.name: sha(f) for f in public.iterdir()}
    report = build(tmp_path, candidates)
    assert not report["complete"] and report["per_topic"] == 32
    assert report["counts"] == dict.fromkeys(TOPICS, 1)
    assert {f.name: sha(f) for f in public.iterdir()} == before
    target = tmp_path / "private/forecast-v1"
    assert not target.stat().st_mode & 0o077
    saved = [
        json.loads(line) for line in (target / "cases.jsonl").read_text().splitlines()
    ]
    assert {x["case"]["group"] for x in saved} == {
        digest(str(n)) for n in range(13, 17)
    }
    assert len(read(target / "manifest.json")["baseline_credit"]) == 4
    assert "task_id" not in dumps(report)
    with pytest.raises(ValueError, match="unused"):
        build(tmp_path, candidates)


def test_repeatable_sampling_no_bridge_compounds_or_repeated_document():
    records = [record(n) for n in range(8, 15)]
    bridge = record(15)
    bridge["compounds"][-1] = record(6)["compounds"][0]
    records.extend([bridge, dict(record(16), group=record(6)["group"])])

    def draw(rows):
        return [
            (case["group"], task.task_id)
            for case, task in reserve(rows, keys(record(6)), 5, 1)
        ]

    selected = draw(records)
    assert len(selected) == 4 and selected == draw(reversed(records))
    assert all(group not in {digest("6"), digest("15")} for group, _ in selected)
