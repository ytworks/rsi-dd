"""No GPU, external model, or held-out data needed for curriculum checks."""

import json
from collections import Counter
from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE
from test_continuous_audit import audit, fixture
from test_stream import records

from rsi.medchem import balanced_stream as bs
from rsi.medchem import (
    field_loss,
    forecast_curriculum,
    live,
    practice,
    session,
    shadow,
    stream,
)
from rsi.medchem import structure_curriculum as graphs
from rsi.medchem.common import config, dumps
from rsi.medchem.tasks import MedChemFamily, split_drawing
from rsi.store.schemas import Task


@pytest.mark.parametrize(
    "a,b,stage",
    [
        ("CCCC", "CC(C)C", 2),
        ("Cc1ccccc1F", "Cc1cc(F)ccc1", 3),
        ("C[C@H](F)O", "C[C@@H](F)O", 4),
        ("C/C=C/C", "C/C=C\\C", 4),
        ("[13CH3]CO", "CCO", 4),
    ],
)
def test_graph_preserves_information_missing_from_aggregate_counts(a, b, stage):
    def answer(s):
        return graphs.build_graph_tasks([s], 0)[stage].graph

    assert answer(a) != answer(b)


@pytest.mark.parametrize("style", range(8))
def test_join_is_a_real_edge_with_panel_local_pixel_coordinates(style):
    panels = split_drawing("CC[C@@H](Br)C/C=C/COC")
    tasks = graphs.build_graph_tasks(panels, style)
    atoms = tasks[1].graph["atoms"]
    (join,) = tasks[3].graph["joins"]
    assert len(atoms) == 10 and atoms == sorted(atoms)
    assert all(0 <= x < 400 and 0 <= y < 320 and tag != "*" for _, x, y, tag in atoms)
    assert {atoms[i - 1][0] for i in join} == {1, 2}
    assert [*join, "SINGLE"] in tasks[2].graph["edges"]
    assert tasks[4].graph["stereo"] and tasks[4].graph["atoms"]


@pytest.mark.parametrize(
    "family,variant",
    [
        ("structure", 0),
        ("structure", 1),
        ("prediction", 0),
        ("prediction", 1),
        ("ranking", 0),
        ("ranking", 1),
    ],
)
def test_causal_exercises_recomputed_after_serialization_without_answer_prefix(
    family, variant
):
    task = MedChemFamily().make(CASE, family, 12, difficulty=2, variant=variant, gen=6)
    for i in range(5 if family == "structure" else 6):
        factory = graphs if family == "structure" else forecast_curriculum
        transformed = factory.project(task, i, practice.CAUSAL)
        restored = Task.model_validate_json(dumps(transformed.model_dump(mode="json")))
        assert restored.image_refs == task.image_refs
        assert (
            "smiles" not in restored.prompt
            and 'numerical "value"' not in restored.prompt
        )
        spec = restored.verifier_spec
        key = "graph" if family == "structure" else "calculation"
        assert set(spec["expected"]) == {key}
        answer = dumps(spec["expected"])
        verified = stream._verified(restored, answer)
        assert session._target(verified) == verified
        for changes in ({"prompt": task.prompt}, {"image_refs": ()}):
            assert not practice.verify_staged(
                restored.model_copy(update=changes), answer
            )
        altered = dict(spec, expected={key: {}})
        assert not practice.verify_staged(
            restored.model_copy(update={"verifier_spec": altered}),
            dumps(altered["expected"]),
        )
        assert not practice.verify_staged(
            restored, '{"' + key + '":{},"' + key + '":{}}'
        )
        if family == "structure":
            continue
        # The visible input cannot depend on any guessed hidden value.
        source = task.verifier_spec
        vals = {
            k: (v + 137.424 if k in source["labels"] else v)
            for k, v in source["values"].items()
        }
        new = factory.project(
            task.model_copy(update={"verifier_spec": dict(source, values=vals)}),
            i,
            practice.CAUSAL,
        )
        assert new.prompt == restored.prompt
        if i <= 2:
            assert new.verifier_spec["expected"] == restored.verifier_spec["expected"]


def test_same_answer_different_visible_evidence_and_threshold_get_distinct_ids():
    task = MedChemFamily().make(CASE, "ranking", 17, variant=1, difficulty=1)
    spec = task.verifier_spec
    original = stream._identity(task, "self")
    visible = next(k for k in spec["values"] if k not in spec["labels"])
    changed = task.model_copy(
        update={"verifier_spec": dict(spec, values={**spec["values"], visible: 99.0})}
    )
    assert stream._identity(changed, "self") != original
    changed = task.model_copy(
        update={"prompt": task.prompt.replace("at most ", "at most 5")}
    )
    assert stream._identity(changed, "self") != original
    assert stream._identity(task.model_copy(update={"gen": 18}), "self") == original


def test_balanced_references_keep_full_labels_and_pair_views_across_generation():
    policy = live.Recipe().v3_policy()
    trainer = stream.TrainStream(config(), records())
    cursor = {}
    panels = {}
    counts = Counter()
    for i in range(20):
        gen = 1 if i < 2 else 2
        xs, next_cursor, used = trainer.reserve_batch(gen, i, cursor, [], policy)
        assert not used and len({ex.task.group_id for ex in xs}) == len(xs) == 16
        repeated, again, _ = trainer.reserve_batch(
            gen, i, json.loads(dumps(cursor)), [], policy
        )
        assert repeated == xs and next_cursor == again
        cursor = next_cursor
        admissions = cursor["last"]["admissions"]
        assert not cursor["last"]["errors"]
        if not i:
            assert Counter(bs.bucket(x["topic"]) for x in admissions) == bs.TARGET
        for item, ex in zip(admissions, xs, strict=True):
            assert ex.task.task_id == item["task_id"]
            assert session._target(ex) == ex
            counts[bs.bucket(item["topic"])] += 1
            if item.get("curriculum"):
                assert not item["hidden"]
            if item.get("panel_view") and i < 4:
                panels[item["panel_view"]] = field_loss.primary_first(ex)
        assert cursor["curriculum_steps"] == {
            "structure_curriculum": counts["structure"],
            "numeric_curriculum": counts["estimation"],
        }
    assert set(panels) == {"full", "structure", "prediction", "reverse"}
    assert len({ex.task.image_refs for ex in panels.values()}) == 1
    full = json.loads(panels["full"].answer)
    assert full == json.loads(panels["reverse"].answer)
    assert (
        list(full)[-1] == "smiles"
        and next(iter(json.loads(panels["reverse"].answer))) == "smiles"
    )
    assert full == {
        **json.loads(panels["prediction"].answer),
        **json.loads(panels["structure"].answer),
    }
    assert (
        max(
            cursor["exposure"]["views"][f"estimation/{hard}/{short}"]
            for hard in (0, 1)
            for short in (0, 1)
        )
        <= 12
    )
    assert (
        min(
            cursor["exposure"]["views"][f"estimation/{hard}/{short}"]
            for hard in (0, 1)
            for short in (0, 1)
        )
        >= 8
    )


def test_shadow_matches_sources_and_disabling_curricula_has_real_effect():
    policy = live.Recipe().v3_policy()
    ablation = replace(policy, structure_graph=False, forecast_steps=False)
    result = shadow.training_sets(
        {"generation": 1, "applied_steps": 8},
        config(),
        {"train_seeds": [417, 733], "steps": 4},
        records(),
        [],
        None,
        {"A": policy, "B": ablation},
    )
    for seed in (417, 733):
        for a, b in zip(result["A", seed], result["B", seed], strict=True):
            assert len(a) == len(b) == 16
            assert [x.task.group_id for x in a] == [x.task.group_id for x in b]
            assert any(
                ex.task.verifier_spec.get("stage_aux") == practice.CAUSAL for ex in a
            )
            assert not any(ex.task.verifier_spec.get("stage_aux") for ex in b)


def test_audit_separates_visible_facts_numeric_coverage_and_full_gradients(tmp_path):
    def alter(row):
        item = row["audit"]["admissions"]
        item[0].update(curriculum=practice.CAUSAL, stage=4, hidden=False)
        item[1].update(projection="visible_steps")
        row["metrics"].update(
            numeric_distance_examples=2,
            numeric_distance_unmapped=1,
            gradient_audit={
                "norm": 3.0,
                "post_clip_norm": 1.0,
                "coordinates": 10,
                "parameter_delta_l2": 0.2,
                "families": {"ranking": {"cosine": 0.3, "descent_cosine": -0.1}},
                "pairs": {"ranking/structure": -0.2},
            },
        )

    result = audit.snapshot(tmp_path, fixture(tmp_path, broken=alter))
    assert "invalid_stage" not in result["errors"]
    assert result["counts"]["hidden"] == {"subset": 1}
    assert result["totals"]["visible_steps"] == 1
    assert result["totals"]["numeric_distance_examples"] == 2
    assert result["counts"]["stage"] == {"independent/ranking/4": 1}
    assert (
        result["distributions"]["exact_gradient/ranking/descent_cosine"]["median"]
        == -0.1
    )
    report = "\n".join(audit.lines(result))
    assert "数値距離損失を適用 2例" in report and "全座標の勾配測定 1回" in report


def test_committed_panel_receipt_replays_the_selected_target():
    from test_online_teacher import CASES, job, solved

    from rsi.medchem import retention_control, teacher

    case = CASES[0]
    prepared = teacher.prepare(
        dict(job("structure", planned=True), learning_v3=True),
        case,
        lambda *_: (
            "M0",
            {"answer": dumps({"target": 4, "variant": 0, "difficulty": 1})},
        ),
    )
    task = teacher.build(prepared, case, "M0")
    rows = []
    teacher.student(
        prepared,
        case,
        config(),
        lambda *_: ("M0", solved(task)),
        rows.append,
        lambda *_: False,
    )
    receipt = retention_control.capture(case, rows[0])
    assert receipt["format"] == retention_control.PANEL_FORMAT
    assert receipt["target_index"] == 4
    assert (
        retention_control.replay(
            case, json.loads(dumps(receipt)), generation=task.gen + 1
        ).task
        == task
    )


def test_disabled_stage_does_not_spend_exposures_or_advance_by_elapsed_steps():
    policy = live.Recipe().v3_policy()
    trainer = stream.TrainStream(config(), records())
    _, cursor, _ = trainer.reserve_batch(
        5, 400, {}, [], replace(policy, structure_graph=False)
    )
    assert "transcription" not in cursor["exposure"]["progress"]
    assert cursor["curriculum_steps"]["structure_curriculum"] == 0
    _, again, _ = trainer.reserve_batch(5, 401, cursor, [], policy)
    assert again["curriculum_steps"]["structure_curriculum"] == 3
    assert again["curriculum_steps"]["numeric_curriculum"] == 6
