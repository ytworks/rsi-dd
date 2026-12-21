import sqlite3
from contextlib import closing

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem.common import ROOT, VERSION, config, digest, dumps, sha, write


@pytest.fixture
def train(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import medchem_train_qa

    return medchem_train_qa


@pytest.fixture
def trans(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import medchem_eval_transitions

    return medchem_eval_transitions


@pytest.fixture
def final(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import medchem_final_plan

    return medchem_final_plan


def case(i, unit):
    return {
        "group": f"group{i}",
        "endpoint": "Solubility",
        "assay": i,
        "unit": unit,
        "compounds": [
            {"identity": str(i), "series": str(i), "smiles": "C", "value": 1.0}
        ],
    }


def test_only_train_loads_and_units_are_not_converted(tmp_path, train):
    public = tmp_path / "public"
    public.mkdir()
    raw = tmp_path / "chembl.sqlite"
    items = [case(1, "μM"), case(2, "µM"), case(3, "mM")]
    with closing(sqlite3.connect(raw)) as db, db:
        db.execute(
            "CREATE TABLE activities(assay_id,standard_type,standard_units,standard_relation,standard_value,potential_duplicate)"
        )
        for i in (1, 2, 3):
            db.execute(
                "INSERT INTO activities VALUES(?,'Solubility',?,'=',1,0)",
                (i, "μM" if i == 1 else "µM"),
            )
    path = public / "train.jsonl"
    path.write_text("".join(dumps(x) + "\n" for x in items))
    write(
        public / "manifest.json",
        {
            "benchmark": VERSION,
            "config": digest(config()),
            "counts": {"train": 3},
            "files": {"train": sha(path)},
            "source": sha(raw),
        },
    )
    output = train.report(public, raw)
    assert len(output["panels"]) == 3
    assert len(output["unit_variants"]) == 1
    assert output["raw_assay_unit_check"]["unmatched"] == 1
    assert output["topic_provenance"]["observation"] == "observed_series"
    assert output["topic_provenance"]["comparability"] == "simulated_reporting"
    assert output["topic_provenance"]["ionization"] == "idealized_model"
    assert train.report(public)["raw_assay_unit_check"] is None
    with pytest.raises(ValueError):
        train.report(tmp_path / "private")
    with pytest.raises(ValueError):
        train.audit([dict(items[0], split="train_dev")])
    with pytest.raises(ValueError):
        train.audit([dict(items[0], max_public_similarity=0.1)])
    with pytest.raises(ValueError):
        train.audit([items[0], items[0]])
    with pytest.raises(ValueError):
        train.audit([dict(items[0], panel={"assay": 1})])


def cells():
    return [
        {
            "group": f"secret-group-{i}",
            "t": f"private-task-{i}",
            "seed": seed,
            "passed": bool(i % 2),
            "score": float(i % 2),
            "family": "ranking",
            "topic": "subset",
            "tokens": 100,
            "reasoning_tokens": 80,
        }
        for i in range(192)
        for seed in range(3)
    ]


def test_only_full_matched_gate_cells_and_aggregates(tmp_path, monkeypatch, trans):
    before = cells()
    after = [
        dict(
            r,
            tokens=5000,
            reasoning_tokens=None,
            score=1 - r["score"],
            passed=not r["passed"],
        )
        for r in before
    ]
    out = trans.transitions(before, after)
    assert out["transitions"]["right_to_wrong"]["responses"] == 288
    assert out["transitions"]["wrong_to_right"]["sources"] == 96
    assert out["transitions"]["wrong_to_right"]["reasoning_delta"] is None
    assert out["over_4096"]["after_passed"] == 288
    for bad in (
        after[:-1],
        after[:-1] + [after[0]],
        [dict(x, seed=x["seed"] + 1) for x in after],
    ):
        with pytest.raises(ValueError):
            trans.transitions(before, bad)
    monkeypatch.setattr(trans, "DB", tmp_path / "cells.sqlite")
    monkeypatch.setattr(trans, "REPORTS", tmp_path / "reports")
    with closing(sqlite3.connect(trans.DB)) as db, db:
        db.execute("CREATE TABLE cell(model,row)")
        for i, rows in enumerate((before, after)):
            report = {
                "generation": i,
                "role": "gate",
                "suite_id": digest("gate"),
                "model_id": digest(i),
                "stats": {
                    "credit": 0.5,
                    "exact": 0.5,
                    "responses": 576,
                    "clusters": 192,
                },
            }
            write(trans.REPORTS / f"gate-{i:09d}.json", report)
            db.executemany(
                "INSERT INTO cell VALUES(?,?)",
                ((digest(i), dumps(row)) for row in rows),
            )
    checksum = sha(trans.DB)
    report = dumps(trans.compare(0, 1))
    assert "secret" not in report and "private" not in report
    assert sha(trans.DB) == checksum
    write(trans.REPORTS / "gate-000000001.json", {"generation": 1, "role": "sealed"})
    with pytest.raises(ValueError):
        trans.compare(0, 1)


@pytest.mark.parametrize("role", ["sealed", "l2_holdout"])
def test_receipt_does_not_request_a_final_or_change_the_main_trainer(
    tmp_path, monkeypatch, role, final
):
    assets = tmp_path
    root = assets / "continuous/main"
    control = root.parent / "control"
    for lineage in (root, control):
        write(
            lineage / "state/current.json",
            {
                "identity": digest("mock-lineage"),
                "created": 1,
                "completed": 15,
                "within": 2,
                "step": 1530,
                "fixed": lineage == control,
            },
        )
    write(
        assets / "public/manifest.json",
        {"config": digest(config()), "benchmark": VERSION},
    )
    sent = []
    monkeypatch.setattr(final.host, "submit_final", lambda *args: sent.append(args))
    with pytest.raises(ValueError):
        final.register(assets, role, 16)
    receipt = final.register(assets, role, 18)
    assert not sent and not (root / "requests").exists()
    with pytest.raises(ValueError):
        final.register(assets, role, 19)
    with pytest.raises(ValueError):
        final.submit(assets, role, 18, "invalid")
    with pytest.raises(ValueError):
        final.submit(assets, role, 19, receipt["sha256"])
    assert not sent
    write(
        root / "state/generations/000000018.json",
        {"generation": 18, "key": digest(18), "step": 1912},
    )
    final.submit(assets, role, 18, receipt["sha256"])
    assert sent == [(root, 18, control if role == "l2_holdout" else None)]


def test_rephrasing_reuses_the_same_sources_and_rejects_duplicate_replies(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from rsi.medchem.data import keys
    from scripts import medchem_transfer_qa as qa

    cases = []
    for i in range(4):
        data = case(i, "mM")
        data["compounds"] = [
            dict(data["compounds"][0], smiles="C" * k, value=k) for k in range(2, 6)
        ]
        cases.append(data)
    with pytest.raises(ValueError):
        qa.reserve(cases, keys(cases[0]), 4)
    selected = qa.reserve(cases, keys(cases[0]), 2)
    assert cases[0] not in selected
    queries = list(qa.pairs(selected))
    assert len(queries) == 4
    assert queries[0][1].prompt != queries[1][1].prompt
    assert queries[0][1].image_refs == queries[1][1].image_refs
    assert queries[0][1].seed == queries[1][1].seed
    answers = [
        {
            "model": key,
            "task_id": t.task_id,
            "seed": t.seed,
            "truncated": False,
            "answer": dumps(t.verifier_spec["expected"]) if key != "M0" else "{}",
        }
        for key in ("M0", digest(20))
        for _, t in queries
    ]
    result = qa.summarize(selected, answers, digest(20))
    assert "task_id" not in dumps(result)
    assert result["sources"] == 2
    assert result["results"]["candidate"]["rephrased"]["credit"] == 1
    assert result["results"]["base"]["original"]["judgments"]["required"] >= 2
    with pytest.raises(ValueError):
        qa.summarize(selected, answers[:-1], digest(20))
    with pytest.raises(ValueError):
        qa.summarize(selected, answers + answers, digest(20))
