"""Domain checks on artificial cases, independent of the protected cohorts."""

from __future__ import annotations

import random
import re
from collections import Counter
from importlib import import_module
from itertools import product

import pytest

from rsi.medchem.common import EXTENDED, SKILLS, VERSION, config, dumps

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
chem = import_module("rdkit.Chem")
analogue = import_module("rsi.medchem.analogue")
tradeoff = import_module("rsi.medchem.tradeoff")
data = import_module("rsi.medchem.data")
ev = import_module("rsi.medchem.evaluation")
prep = import_module("rsi.medchem.prepare")


def example(group="example", *, paired=False):
    smiles = ["Cc1ccccc1F", "Fc1ccccc1Cl", "Cc1cccc(F)c1", "F[C@H](C)c1ccccc1"]
    base = list(zip(smiles, [0.1, 0.2, 0.3, 0.4], strict=True))
    case = next(data.cases((group, 7, "LogD", "", s, v) for s, v in base))
    if paired:
        case["panel"] = {
            "assay": 8,
            "endpoint": "Solubility",
            "unit": "uM",
            "values": dict(
                zip([c["smiles"] for c in case["compounds"]], [3, 4, 1, 2], strict=True)
            ),
        }
    return case


def test_pair_preserves_attachment_site_and_stereo():
    # The same atom counts do not distinguish two positional isomers.
    mols = ["Cc1ccccc1F", "Fc1ccccc1Cl", "Cc1cccc(F)c1", "c1ccccc1"]
    rows = {k: {"smiles": smi} for k, smi in zip("ABCD", mols, strict=True)}
    assert analogue.partners(rows, "A") == ["B"]
    assert not analogue.cores(mols[3])
    # Chirality retained on the shared, non-removable part of the molecule.
    a = "Fc1ccc([C@H](Br)c2ccccc2)cc1"
    b = "Clc1ccc([C@H](Br)c2ccccc2)cc1"
    c = b.replace("@", "@@")
    assert analogue.cores(a) & analogue.cores(b)
    assert not analogue.cores(a) & analogue.cores(c)
    assert analogue.cores(a) == analogue.cores(analogue._record(a, random.Random(9)))


def test_identity_directions_checked_by_drawing_and_record():
    case = example()
    t = ev.MedChemFamily().make(
        case,
        "structure",
        3,
        extended=True,
        variant=1,
        difficulty=2,
        target_smiles=case["compounds"][0]["smiles"],
    )
    spec = t.verifier_spec
    key = spec["expected"]
    # Re-parse the actual visible alternate SMILES; reconcile without the generator's map.
    records = dict(re.findall(r"^(R\d+)  (\S+)$", t.prompt, re.MULTILINE))
    parsed = {k: chem.MolToSmiles(chem.MolFromSmiles(s)) for k, s in records.items()}
    assert len(set(parsed.values())) == len(spec["draw"]) == 4
    assert parsed[key["record"]] == case["compounds"][0]["smiles"]
    assert key["partners"] and set(key["directions"]) == set(key["partners"])
    assert all(v == "higher" for v in key["directions"].values())
    assert analogue.score(key | {"record": "bad"}, key) == 0
    assert analogue.score(key | {"directions": {}}, key) == 0.75
    assert analogue.score(key | {"charge": False}, key) < 1
    assert analogue.score(key | {"partners": key["partners"] * 2}, key) < 1


def test_pareto_equal_rows_complete_witnesses_and_counterfactual():
    costs = {"A": (1, 2), "B": (2, 1), "C": (1, 2), "D": (1, 3), "E": (4, 4)}
    front, witnesses = tradeoff.frontier(costs)
    assert front == ["A", "B", "C"]
    assert witnesses == {"A": [], "B": [], "C": [], "D": ["A", "C"], "E": list("ABCD")}
    assert tradeoff.frontier(dict(reversed(costs.items()))) == (front, witnesses)
    assert tradeoff.frontier({k: v for k, v in costs.items() if k not in "AC"})[0] == [
        "B",
        "D",
    ]
    expected = {"frontier": front, "dominators": ["A", "C"], "axis_two": 1.0}
    assert tradeoff.score(expected | {"dominators": ["C", "A"]}, expected) == 1
    assert tradeoff.score(expected | {"frontier": ["A", "A"]}, expected) == 0
    assert tradeoff.score(expected | {"axis_two": True}, expected) == pytest.approx(
        2 / 3
    )


def test_cross_panel_join_never_imputes_or_collapses_stereochemistry():
    case = example()
    alternate = dict(case, endpoint="Solubility", unit="uM", assay=8)
    panel = data.second_panel(case, [alternate])
    assert panel["endpoint"] == "Solubility" and len(panel["values"]) == 4
    stereo = [
        v | {"smiles": v["smiles"].replace("@@", "@")} for v in alternate["compounds"]
    ]
    for modified in [
        {"group": "other"},
        {"endpoint": "LogD"},
        {"assay": 7},
        {"compounds": stereo},
        {"compounds": alternate["compounds"][:-1]},
    ]:
        assert not data.second_panel(case, [alternate | modified])
    # Same connectivity and equal observations do not justify a stereo assignment.
    rows = [
        (1, 7, "LogD", "", v["smiles"], v["value"]) for v in case["compounds"] + stereo
    ]
    assert not list(data.cases(rows))


@pytest.mark.parametrize(
    "skill,difficulty,variant", list(product(SKILLS, range(3), range(2)))
)
def test_extended_real_interface_roundtrip(skill, difficulty, variant):
    family = ev.MedChemFamily()
    score = ev.MedChemScorer()
    for endpoint in data.ENDPOINTS:
        case = example(paired=bool(variant))
        case.update(
            endpoint=endpoint, unit="log10" if endpoint in data.LOGS else "unit"
        )
        task = family.make(
            case, skill, 31, extended=True, difficulty=difficulty, variant=variant
        )
        s = task.verifier_spec
        assert s["family"] == EXTENDED[skill] and s["skills"] == [skill]
        ref = s["expected"]
        assert score.score(s, dumps(ref)).passed
        assert score.score(s, dumps(ref | {"bogus": True})).credit == 0
        for field in ref:
            assert not score.score(s, dumps(ref | {field: None})).passed
        if skill == "ranking":
            assert s["topic"] == ("paired_endpoints" if variant else "measured_vs_size")


def test_balanced_fixed_battery_and_diagnostics():
    series = [
        dict(example(str(i), paired=i in (2, 7)), max_public_similarity=(i % 4) / 4)
        for i in range(32)
    ]
    tasks = ev.task_set(series, "sealed", 4261)
    assert {t.group_id for t in tasks} == {s["group"] for s in series}
    assert VERSION == "MedChem-Local-v3"
    counts = Counter(t.verifier_spec["family"] for t in tasks)
    assert counts == dict.fromkeys((*SKILLS, *EXTENDED.values()), 4)
    assert sum(t.verifier_spec["topic"] == "paired_endpoints" for t in tasks) == 2
    assert sum(t.verifier_spec["topic"] == "measured_vs_size" for t in tasks) == 2
    assert [t.task_id for t in tasks] == [
        t.task_id for t in ev.task_set(series, "sealed", 4261)
    ]
    for t in tasks:
        assert "similarity" not in t.prompt and t.group_id not in t.prompt

    class Perfect:
        def ask(self, key, queries, check, **kwargs):
            return [
                {
                    "answer": dumps(t.verifier_spec["expected"]),
                    "tokens": 2,
                    "seconds": 1,
                    "calls": 1,
                    "truncated": False,
                    "gpu_seconds": 1,
                }
                for t, _, _ in queries
            ]

    rows = ev.measure(Perfect(), "M0", tasks, [1, 2], lambda: None)
    out = ev.final_diagnostics(tasks, {"M0": rows})
    assert 0 <= out["median_prediction_credit"] <= 1
    assert out["prediction_sources"] == 4 and out["local_pair_sources"] == 2
    part = out["by_model"]["M0"]
    assert part["similarity"]["below_0.5"] == {"sources": 16, "primary_credit": 1}
    assert part["topic"]["paired_endpoints"] == {"sources": 2, "primary_credit": None}
    assert all(k["primary_credit"] == 1 for k in ev.summary(rows)["families"].values())


def test_proximity_public_data_stays_unannotated_and_private_audited():
    public = example("public")
    secret = example("secret")
    splits = {"train": [public], "train_dev": [], "meta_dev": [], "sealed": [secret]}
    data.audit_proximity(splits)
    assert (
        secret["max_public_similarity"] == 1 and "max_public_similarity" not in public
    )


def test_heldout_ids_are_consistent_with_drawings_and_do_not_force_position_order():
    case = example()
    family = ev.MedChemFamily()
    for role in ("sealed", "l2_holdout"):
        task = family.make(case, "prediction", 17, role=role, difficulty=2)
        spec = task.verifier_spec
        letters = list(spec["values"])
        assert letters != list("ABCD")
        assert "Images in order: " + ", ".join(letters) in task.prompt
        assert (
            spec["draw"][letters.index(spec["labels"][0])] == spec["expected"]["smiles"]
        )
        assert spec["values"][spec["labels"][0]] == spec["expected"]["value"]


def test_forecast_diagnostic_is_insensitive_to_calculation_and_transcription():
    common = [
        {
            "t": str(i),
            "group": str(i),
            "seed": 1,
            "family": f,
            "primary": 0.25,
            "score": 0.25,
        }
        for i, f in enumerate(("ranking", "prediction", "physchem", "analogue"))
    ]
    better = [
        r | {"score": 1.0, "primary": 1.0 if i >= 2 else r["primary"]}
        for i, r in enumerate(common)
    ]
    delta = ev.forecast_comparison({"M0": common, "G6": better}, "G6", "M0", 32)
    assert delta["delta"] == 0 and delta["sources"] == 2 and delta["below_min_clusters"]


def test_audit_runs_before_models_and_rejects_repeated_sources(tmp_path, monkeypatch):
    cfg = dict(config(), sizes={"gate": 8}, min_train=1)

    def dataset(i):
        case = example(str(i))
        for c in case["compounds"]:
            c.update(identity=f"{i}:{c['identity']}", series=f"{i}:{c['series']}")
        return case

    records = {"train": [dataset(0)], "gate": [dataset(i) for i in range(1, 9)]}
    monkeypatch.setattr(prep, "load", lambda _, role, cfg: records[role])
    prep.audit_questions(tmp_path, cfg)
    records["gate"][0]["group"] = records["train"][0]["group"]
    with pytest.raises(ValueError, match="overlap"):
        prep.audit_questions(tmp_path, cfg)
