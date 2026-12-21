"""Synthetic CPU checks of training-only forecast recovery and practice variants."""

import json
from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE, CFG, job, pair
from test_stream import records
from test_stream_mix import CASES, sample

from rsi.medchem import practice, stream, syllabus, teacher
from rsi.medchem.common import digest, dumps
from rsi.medchem.live import Recipe
from rsi.medchem.tasks import MedChemScorer


def miss(expected, primary, structure):
    result = dict(expected)
    if not primary:
        if "order" in result:
            result["order"] = result["order"][:-1]
        elif "selected" in result:
            result["selected"] = ["X"]
        elif "above" in result:
            result["above"] = not result["above"]
        else:
            result["unit"] = "incorrect"
    if not structure:
        result["smiles"] = "C"
    return dumps(result)


@pytest.mark.parametrize("family", ["prediction", "ranking"])
@pytest.mark.parametrize("variant", [0, 1])
@pytest.mark.parametrize(
    "a,b", list(product(product([True, False], repeat=2), repeat=2))
)
def test_recovery_combinations(family, variant, a, b):
    spec = dict(job(family, form=2 + variant, level=2), recover_forecasts=True)
    task = teacher.build(spec, CASE, "M0")
    expected = task.verifier_spec["expected"]
    first, second = (miss(expected, *flags) for flags in (a, b))
    stats, (row,), _ = pair(spec, first, second)
    restored = stream._restore(CASE, json.loads(dumps(row)))
    result = row["recipe"]["forecast_result"]
    assert result["student_passed"] == all(a)
    assert result["teacher_passed"] == all(b)
    assert result["student_primary"] == a[0]
    assert result["teacher_primary"] == b[0]
    sampled = all(a) or all(b)
    assert (row["origin"] == "self") == sampled
    assert bool(stats["blind_reference"]) != sampled
    assert MedChemScorer().score(restored.task.verifier_spec, restored.answer).passed
    assert bool(restored.reasoning) == (a[0] and all(b))
    assert bool(restored.sampled_ids) == bool(restored.reasoning)
    assert restored.task.image_refs == task.image_refs
    for key in ("values", "labels", "draw", "style", "threshold"):
        assert restored.task.verifier_spec.get(key) == task.verifier_spec.get(key)
    if sampled:
        assert result["trigger"] is None and restored.task.task_id == task.task_id
    elif a[0] or b[0]:
        assert result["trigger"] == "reference_after_aux_miss"
        assert result["recovery"] == "primary_only"
        assert restored.task.task_id != task.task_id
        assert restored.task.prompt.splitlines() == [
            s for s in task.prompt.splitlines() if not s.startswith('Give "smiles"')
        ]
        assert json.loads(restored.answer) == {
            k: v for k, v in expected.items() if k != "smiles"
        }
    else:
        assert result["trigger"] == "reference_after_primary_miss"
        assert restored.task.task_id == task.task_id
        assert json.loads(restored.answer) == expected


def test_recovery_reverified_on_replay_and_preserves_legacy_policy():
    old = job("ranking")
    assert not pair(old, "{}", "{}")[1]
    stats, (row,), _ = pair(dict(old, recover_forecasts=True), "{}", "{}")
    assert stats["blind_neither"] == 1
    assert stats["blind_reference_after_primary_miss"] == 1
    for field, value in [
        ("teacher_primary", True),
        ("student_passed", True),
        ("recovery", "primary_only"),
        ("version", "unknown"),
    ]:
        altered = json.loads(dumps(row))
        altered["recipe"]["forecast_result"][field] = value
        altered["id"] = digest({k: altered[k] for k in stream._FIELDS})
        with pytest.raises(ValueError):
            stream._restore(CASE, altered)
    with pytest.raises(ValueError):
        stream._restore(dict(CASE, split="train_dev"), row)
    altered = json.loads(dumps(row))
    altered["recipe"]["turn"] = {"answer": row["answer"]}
    with pytest.raises(ValueError):
        stream._restore(CASE, altered)


def test_reference_rotation_mixed_schemas_and_measured_counts():
    sources = [dict(CASE, group=f"train-{i}") for i in range(32)]
    rows = []
    for i, (family, form) in enumerate(product(("ranking", "prediction"), range(4))):
        spec = dict(
            job(family, form, 1 + form // 2),
            recover_forecasts=i != 4,
            source=sources[i]["group"],
            seed=520 + i,
        )
        rows.extend(pair(spec, "{}", "{}", case=sources[i])[1])
    trainer = stream.TrainStream(CFG, sources)
    strategy = Recipe(recover_forecasts=True, stagger_anchors=True)
    cursor = {"gen": 9}
    for block in range(4):
        examples, updated, used = trainer.reserve_batch(
            9, block, cursor, rows, strategy
        )
        replay = trainer.reserve_batch(
            9, block, json.loads(dumps(cursor)), json.loads(dumps(rows)), strategy
        )
        assert replay[1:] == (updated, used)
        assert [x.key() for x in replay[0]] == [x.key() for x in examples]
        info = updated["last"]
        assert len(used) == info["blind_references"] == 2
        assert info["blind_examples"] == 0
        assert info["origins"] == {"reference": 16}
        assert len(info["queue_events"]) == len(rows)
        assert info["queue_reasons"]["admitted"] == len(used)
        assert info["reference_slots"]["anchor"] == 8
        assert len({x.task.group_id for x in examples}) == 16
        for ex, meta in zip(examples, info["admissions"], strict=True):
            assert meta["task_id"] == ex.task.task_id
            assert meta["source_id"] == ex.task.group_id
            assert not {"prompt", "answer", "reasoning", "values"} & meta.keys()
            if meta["row_id"] is not None:
                form = syllabus.anchor_form(9, block, meta["family"])
                assert meta["topic"] == syllabus.FORMS[meta["family"]][form]
                assert meta["difficulty"] == 1 + form // 2
                assert not ex.reasoning and not ex.sampled_ids
        rows = [r for r in rows if r["id"] not in used]
        cursor = updated
    assert not rows


def test_projected_primary_reserves_no_hard_anchor_and_preserves_all_images():
    spec = dict(job("ranking", 2, 2), recover_forecasts=True)
    task = teacher.build(spec, CASE, "M0")
    _, (row,), _ = pair(spec, miss(task.verifier_spec["expected"], True, False), "{}")
    trainer = stream.TrainStream(
        CFG, [dict(CASE, group=f"train-{i}") for i in range(32)]
    )
    strategy = Recipe(recover_forecasts=True)
    _, cursor, used = trainer.reserve_batch(
        9, 2, {"gen": 9, "block": 2}, [row], strategy
    )
    assert not used and cursor["last"]["queue_reasons"] == {"difficulty": 1}
    batch, cursor, used = trainer.reserve_batch(
        9, 4, {"gen": 9, "block": 4}, [row], strategy
    )
    assert used == [row["id"]]
    meta = next(m for m in cursor["last"]["admissions"] if m["row_id"])
    assert meta["recovery"] == "primary_only"
    assert meta["original_id"] == task.task_id
    assert meta["task_id"] != meta["original_id"]
    assert (
        next(ex.task for ex in batch if ex.task.group_id == CASE["group"]).image_refs
        == task.image_refs
    )


def test_short_series_active_constraint_and_replay():
    slot = syllabus.Slot("ranking", 1, "anchor", "subset")
    outcomes = set()
    for seed in range(32):
        task = stream._make(CASE, slot, seed, 9, "M0", short_series=True)
        spec = task.verifier_spec
        sizes = practice._sizes(spec)
        limit = int(practice._LIMIT.search(task.prompt)[1])
        outcomes.add((len(sizes), max(sizes.values()) > limit))
        assert all(sizes[k] <= limit for k in spec["expected"]["selected"])
        assert MedChemScorer().score(spec, dumps(spec["expected"])).passed
        if len(sizes) == 2:
            assert len(spec["values"]) == 3
    assert outcomes == {(2, False), (2, True), (3, True)}
    with pytest.raises(ValueError):
        stream._make(dict(CASE, role="gate"), slot, 1, 9, "M0", short_series=True)


@pytest.mark.parametrize("form", [0, 1])
def test_graph_auxiliary_checked_against_drawings_and_full_target(form):
    slot = syllabus.Slot("structure", form, "anchor", syllabus.FORMS["structure"][form])
    base = stream._make(CASE, slot, 2, 9, "M0", target=CASE["compounds"][-1]["smiles"])
    task = practice.structures(base)
    expected = task.verifier_spec["expected"]
    assert ("join" in expected["graph"]) == bool(form)
    assert practice.verify_structure(task, dumps(expected))
    assert base.verifier_spec["expected"] == {"smiles": expected["smiles"]}
    assert not practice.verify_structure(task, dumps(dict(expected, smiles="C")))
    altered = dict(expected, graph=dict(expected["graph"], rings=False))
    assert not practice.verify_structure(task, dumps(altered))
    assert not practice.verify_structure(
        task.model_copy(update={"image_refs": ()}), dumps(expected)
    )


@pytest.mark.parametrize(
    "value,log,ordinal", [(-1.2, True, -2), (0.009, False, -3), (100, False, 2)]
)
def test_magnitude_unit_and_value_are_independently_verified(value, log, ordinal):
    case = dict(CASE, compounds=[dict(c, value=value) for c in CASE["compounds"]])
    if not log:
        case.update(endpoint="Papp", unit="cm/s")
    task = practice.numeric(
        stream._make(
            case, syllabus.Slot("prediction", 0, "anchor", "estimation"), 10, 9, "M0"
        )
    )
    expected = task.verifier_spec["expected"]
    assert expected["magnitude"] == ordinal and practice.verify_numeric(
        task, dumps(expected)
    )
    for override in (
        {"unit": "wrong"},
        {"value": value + 1},
        {"magnitude": ordinal + 1},
    ):
        assert not practice.verify_numeric(task, dumps({**expected, **override}))


def test_evidence_abstain_requires_all_ambiguous_reports():
    task = practice.numeric(
        stream._make(
            CASE,
            syllabus.Slot("evidence", 3, "anchor", "censored_comparability"),
            21,
            9,
            "M0",
        )
    )
    expected = task.verifier_spec["expected"]
    assert expected["abstain"] and practice.verify_numeric(task, dumps(expected))
    assert not practice.verify_numeric(task, dumps(dict(expected, abstain=[])))


def test_enhanced_variant_activation_and_permutation_across_resume():
    trainer = stream.TrainStream(CFG, records(32))
    strategy = Recipe().upgraded()
    cursor = {}
    totals = Counter()
    for step in range(16):
        examples, cursor, _ = trainer.reserve_batch(9, step, cursor, [], strategy)
        assert len({ex.task.group_id for ex in examples}) == 16
        for item in cursor["last"]["admissions"]:
            totals["graph"] += item["graph_aux"]
            totals["numeric"] += item["numeric_aux"]
            totals["short"] += item["hidden"] and item["rows"] == 3
    assert min(totals.values()) > 0
    start = [trainer._source(i, 1)["group"] for i in range(32)]
    again = [trainer._source(i, 1)["group"] for i in range(32, 64)]
    assert sorted(start) == sorted(again) and start != again
    replay = stream.TrainStream(CFG, records(32))
    assert (
        trainer.reserve_batch(9, 16, cursor, [], strategy)[1]
        == replay.reserve_batch(9, 16, json.loads(dumps(cursor)), [], strategy)[1]
    )


def test_direct_ablation_keeps_selection_and_drops_only_sampled_trace():
    rows = [sample(0), sample(1)]
    trainer = stream.TrainStream(CFG, CASES)
    strategy = Recipe(schedule="uniform", select="balanced", self_slots=2)
    full, _, chosen = trainer.reserve_batch(9, 0, {"gen": 9}, rows, strategy)
    direct, cursor, chosen2 = trainer.reserve_batch(
        9, 0, {"gen": 9}, rows, replace(strategy, direct_only=True)
    )
    assert chosen == chosen2 and chosen
    assert [(v.task, v.answer) for v in direct] == [(v.task, v.answer) for v in full]
    assert any(v.reasoning for v in full)
    assert not any(v.reasoning or v.sampled_ids for v in direct)
    assert not cursor["last"]["reasoning_examples"]


def test_teacher_short_pair_rebuilds_original_render_and_blocks_flag_tampering():
    for seed in range(80):
        spec = dict(
            job("ranking", 1), short_series=True, recover_forecasts=True, seed=seed
        )
        challenge = teacher.build(spec, CASE, "M0")
        if len(challenge.verifier_spec["values"]) == 3:
            break
    assert len(challenge.verifier_spec["values"]) == 3
    _, (row,), _ = pair(spec, "{}", "{}")
    ex = stream._restore(CASE, row)
    assert ex.task.task_id == challenge.task_id
    assert ex.task.image_refs == challenge.image_refs
    assert ex.task.prompt == challenge.prompt
    assert json.loads(ex.answer) == challenge.verifier_spec["expected"]
    row["recipe"]["short_series"] = False
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    with pytest.raises(ValueError):
        stream._restore(CASE, row)


def test_critic_and_short_tiebreaker_are_independent_and_never_cut_a_turn():
    rows = [sample(0), sample(1)]
    for i, row in enumerate(rows):
        row["recipe"]["turn"]["tokens"] = 5000 if not i else 18
        row["recipe"]["review"] = {"supported": not i}
        row["id"] = digest({k: row[k] for k in stream._FIELDS})
    trainer = stream.TrainStream(CFG, CASES)
    full = Recipe(
        schedule="uniform", select="balanced", self_slots=1, prefer_short=True
    )
    for policy, expected in [
        (full, rows[0]),
        (replace(full, critic=False), rows[1]),
        (replace(full, critic=False, prefer_short=False), rows[0]),
    ]:
        batch, cursor, ids = trainer.reserve_batch(9, 0, {"gen": 9}, rows, policy)
        assert ids == [expected["id"]]
        ex = next(x for x in batch if x.task.group_id == expected["source_id"])
        assert ex.sampled_ids == expected["recipe"]["turn"]["ids"]
        assert cursor["last"]["queue_reasons"] == {"admitted": 1, "category_quota": 1}


def test_queue_counters_partition_eligible_misses_without_hiding_exclusions():
    records = [dict(CASE, group=f"train-{i}") for i in range(32)]
    trainer = stream.TrainStream(CFG, records)
    ready = []
    for i, source in enumerate(records[:12]):
        spec = dict(
            job("ranking" if i < 10 else "prediction"),
            source=source["group"],
            recover_forecasts=True,
            seed=37 + i,
        )
        ready.extend(pair(spec, "{}", "{}", case=source)[1])
    policy = Recipe(recover_forecasts=True)
    batch, cursor, used = trainer.reserve_batch(
        9, 0, {"gen": 9}, ready, policy, exclude=[ready[2]["task_id"]]
    )
    summary = cursor["last"]
    assert len(batch) == 16 and set(used) == {ready[3]["id"], ready[10]["id"]}
    assert summary["retired_ids"] == [r["id"] for r in ready[:2]]
    assert summary["rejected_ids"] == [ready[2]["id"]]
    assert summary["queue_reasons"] == {
        "reference_overflow": 2,
        "rotation": 7,
        "excluded": 1,
        "admitted": 2,
    }
    assert len(summary["queue_events"]) == len(ready)
    assert "student_answer" not in dumps(summary)
