"""Drawing labels remain training targets and never become prompt annotations."""

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import balanced_stream, forecast_curriculum, practice
from rsi.medchem import structure_curriculum as graph
from rsi.medchem.common import dumps
from rsi.medchem.tasks import MedChemFamily, split_drawing


def test_all_graph_prompts_are_invariant_to_site_coordinates_elements_and_branches():
    source = graph.build_graph_tasks(["Cc1ccccc1F"], 0)
    other = graph.build_graph_tasks(["C[C@@H](Cl)CO"], 6)
    assert len(source) == len(other) == 6
    for a, b in zip(source, other, strict=True):
        assert a.prompt == b.prompt
        assert a.graph != b.graph
    assert source[2].graph["ring_bonds"]
    assert not other[2].graph["ring_bonds"]
    full = source[5].graph
    assert full["edges"] == source[2].graph["edges"]
    assert full["atoms"] == source[1].graph["atoms"]
    assert full["annotations"] == source[4].graph["atoms"]
    assert full["stereo"] == source[4].graph["stereo"]
    assert not graph.build_graph_tasks(["CCCC"], 0)[3].graph["neighbors"]


def test_fragment_assembly_exercises_neither_reveal_nor_drop_join_locations():
    left = graph.build_graph_tasks(split_drawing("CCC[C@@H](Br)C/C=C/COC"), 5)
    right = graph.build_graph_tasks(split_drawing("CCCCCCCNC"), 0)
    assert [q.prompt for q in left] == [q.prompt for q in right]
    (bond,) = left[3].graph["joins"]
    assert [*bond, "SINGLE"] in left[5].graph["edges"]
    assert dumps(bond) not in left[3].prompt


def test_scaffold_transfer_sparse_series_and_joint_selection_keep_targets_private():
    case = {
        "group": "new",
        "endpoint": "Solubility",
        "unit": "mg/L",
        "compounds": [
            {"smiles": "c1ccccc1", "value": 987.125},
            {"smiles": "CCC", "value": 1.25},
            {"smiles": "CCCl", "value": 1.25},
            {"smiles": "CCO", "value": 1.25},
        ],
    }
    task = MedChemFamily().make(
        case, "prediction", 22, difficulty=2, target_smiles="c1ccccc1"
    )
    stages = [forecast_curriculum.project(task, i, practice.CAUSAL) for i in range(9)]
    for ex in stages:
        assert "987.125" not in ex.prompt and "c1ccccc1" not in ex.prompt
        assert ex.image_refs == task.image_refs
        assert practice.verify_staged(ex, dumps(ex.verifier_spec["expected"]))
    assert stages[7].prompt.count(" = ") == 1
    assert stages[8].verifier_spec["expected"]["calculation"] == {
        "same_core": [],
        "sparse": True,
        "outside": True,
    }
    task = MedChemFamily().make(case, "ranking", 3, difficulty=2, variant=1)
    projected = forecast_curriculum.project(task, 5, practice.CAUSAL)
    actual = projected.verifier_spec["expected"]["calculation"]
    assert sorted(task.verifier_spec["expected"]["selected"]) == actual["selected"]
    assert any(len(group) > 1 for group in actual["order"])


def test_ledger_reaches_all_exercises_and_retains_unprojected_tasks():
    all_forecasts = set()
    for topic in (
        "transcription",
        "reassembly",
        "estimation",
        "classification",
        "ordering",
        "subset",
    ):
        ledger = balanced_stream.ExposureLedger({})
        delivered = set()
        for _ in range(160):
            i = ledger.stage(topic, {topic: {"estimate": 0}})
            ledger.progress[topic] += 1
            if i is not None:
                ledger.exercises[topic] += 1
                delivered.add(i)
        assert ledger.exercises[topic] <= 160 / 3 + 1
        if topic in ("transcription", "reassembly"):
            assert delivered == set(range(6))
        else:
            all_forecasts.update(delivered)
    assert all_forecasts == set(range(9))
