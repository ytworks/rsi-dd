"""CPU checks from measured training exercises to the final loss inputs."""

import json
from dataclasses import asdict, replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE
from test_stream import records

from rsi.medchem import field_loss, live, practice, session, stream
from rsi.medchem.common import config, dumps
from rsi.medchem.tasks import MedChemFamily
from rsi.store.schemas import Task


def stages(base):
    strategy = live.Recipe().upgraded()
    seen = {}
    for step in range(1, 180):
        task = practice.staged(base, step, strategy)
        level = task.verifier_spec["stage"]
        assert 0 <= level <= min(5, step // 8)
        seen.setdefault(level, task)
        if len(seen) == 6:
            break
    assert set(seen) == set(range(6))
    assert len({t.task_id for t in seen.values()}) == 6
    return seen


@pytest.mark.parametrize(
    "family,variant,key",
    [
        ("prediction", 0, "calculation"),
        ("structure", 0, "graph"),
        ("structure", 1, "graph"),
    ],
)
def test_all_stages_preserve_original_verified_answer_and_reject_corruption(
    family, variant, key
):
    target = CASE["compounds"][-1]["smiles"]
    base = MedChemFamily().make(
        CASE, family, 7, difficulty=2, variant=variant, target_smiles=target
    )
    original = base.verifier_spec["expected"].copy()
    if variant:
        assert len(base.image_refs) == 2
    if family == "prediction":
        assert set(original) == {"smiles", "value", "unit"}
    seen = stages(base)
    union = {}
    for i, task in sorted(seen.items()):
        assert (
            task.prompt.startswith(base.prompt) and task.image_refs == base.image_refs
        )
        assert task.group_id == base.group_id and task.task_id != base.task_id
        task = Task.model_validate_json(task.model_dump_json())
        expected = task.verifier_spec["expected"]
        assert expected == {**original, key: expected[key]}
        if i < 5:
            union.update(expected[key])
        else:
            assert expected[key] == {
                **union,
                **({"join": ["C", "C"]} if variant else {}),
            }
        answer = dumps(expected)
        assert practice.verify_staged(task, answer)
        ex = stream._verified(task, answer)
        assert session._target(ex, keep_turn=True) == ex
        assert practice.verify_staged(task, field_loss.primary_first(ex).answer)
        for override in ({key: {}}, {"smiles": "N"}, {"unexpected": "key"}):
            broken = dumps({**expected, **override})
            assert not practice.verify_staged(task, broken)
            with pytest.raises(ValueError, match="training stage"):
                session._target(replace(ex, answer=broken), keep_turn=True)
        if family == "prediction":
            for change in ({"value": -34.0}, {"unit": "wrong"}):
                assert not practice.verify_staged(task, dumps({**expected, **change}))
        # Replacing both a label in the ledger and the submitted auxiliary
        # object cannot bypass recomputation against the original measurements.
        altered = dict(task.verifier_spec, expected={**expected, key: {}})
        assert not practice.verify_staged(
            task.model_copy(update={"verifier_spec": altered}),
            dumps(altered["expected"]),
        )
        for change in ({"prompt": base.prompt}, {"image_refs": ()}):
            assert not practice.verify_staged(task.model_copy(update=change), answer)
        assert not practice.verify_staged(task, dumps(original))
    assert base.verifier_spec["expected"] == original
    assert "stage_aux" not in base.verifier_spec


@pytest.mark.parametrize(
    "value,endpoint,ordinal,sign,exponent,mantissa",
    [
        (-1.25, "LogD", -2, -1, 0, -1.25),
        (0.0, "LogD", 0, 0, 0, 0.0),
        (0.009, "Papp", -3, 1, -3, 9.0),
    ],
)
def test_worked_numeric_labels_use_the_right_scale_and_visible_ids(
    value, endpoint, ordinal, sign, exponent, mantissa
):
    rows = [dict(c, value=2.0) for c in CASE["compounds"]]
    rows[-1]["value"] = value
    case = dict(
        CASE,
        compounds=rows,
        endpoint=endpoint,
        unit="log10" if endpoint == "LogD" else "cm/s",
    )
    base = MedChemFamily().make(case, "prediction", 9, target_smiles=rows[-1]["smiles"])
    spec = base.verifier_spec
    staged = stages(base)[5]
    calc = staged.verifier_spec["expected"]["calculation"]
    known = sorted(set(spec["values"]) - set(spec["labels"]))
    assert calc == {
        "magnitude": ordinal,
        "sign": sign,
        "exponent": exponent,
        "mantissa": mantissa,
        "integer": int(abs(value)),
        "difference": 0.0,
        "lower_ids": known,
        "upper_ids": known,
        "range": "below",
        "tie": True,
        "order": known,
    }
    assert practice.verify_staged(staged, dumps(staged.verifier_spec["expected"]))
    # The prompt suffix must be independent of the withheld measurement.
    other = [dict(c) for c in rows]
    other[-1]["value"] = 5.678901
    updated = MedChemFamily().make(
        dict(case, compounds=other), "prediction", 9, target_smiles=rows[-1]["smiles"]
    )
    assert stages(updated)[5].prompt == staged.prompt


def test_stream_reservation_reaches_both_curricula_with_real_examples():
    policy = live.Recipe().upgraded()
    assert (
        policy.learning_v2 and policy.structure_curriculum and policy.numeric_curriculum
    )
    assert live.Recipe.parse(dumps(asdict(policy))) == policy
    cfg = config()
    provider = stream.TrainStream(cfg, records())
    seen = set()
    cursor = {}
    for step in range(1, 13):
        examples, cursor, _ = provider.reserve_batch(1, step, cursor, [], policy)
        assert len(examples) == 16
        for ex, audit in zip(examples, cursor["last"]["admissions"], strict=True):
            spec = ex.task.verifier_spec
            if not spec.get("stage_aux"):
                assert audit["stage"] is None
                continue
            seen.add(spec["family"])
            assert audit["stage"] == spec["stage"]
            assert audit["graph_aux"] == ("graph" in spec["expected"])
            assert audit["numeric_aux"] == ("calculation" in spec["expected"])
            assert session._target(ex, keep_turn=True) == ex
        if seen == {"structure", "prediction"}:
            break
    assert seen == {"structure", "prediction"}
    disabled = replace(policy, structure_curriculum=False, numeric_curriculum=False)
    assert disabled.upgraded() == disabled
    for step in range(1, 5):
        examples, cursor, _ = provider.reserve_batch(2, step, cursor, [], disabled)
        assert all(not e.task.verifier_spec.get("stage_aux") for e in examples)


def test_new_curricula_on_mature_parent_have_independent_durable_clocks():
    provider = stream.TrainStream(config(), records())
    policy = live.Recipe().upgraded()
    parent = {"applied_steps": 254}
    cursor = parent
    observed = set()
    for step in range(8):
        batch, cursor, _ = provider.reserve_batch(6, step, cursor, [], policy)
        for ex in batch:
            spec = ex.task.verifier_spec
            if spec.get("stage_aux"):
                assert spec["stage"] == 0
                observed.add(spec["family"])
        cursor = json.loads(dumps(cursor))
    assert observed == {"prediction", "structure"}
    assert parent == {"applied_steps": 254}
    assert cursor["applied_steps"] == 262
    assert cursor["curriculum_steps"] == {
        "numeric_curriculum": 8,
        "structure_curriculum": 8,
    }

    held = replace(policy, numeric_curriculum=False)
    for step in range(8):
        _, cursor, _ = provider.reserve_batch(7, step, cursor, [], held)
    assert cursor["curriculum_steps"] == {
        "numeric_curriculum": 8,
        "structure_curriculum": 16,
    }
    committed = json.loads(dumps(cursor))
    _, cursor, _ = provider.reserve_batch(8, 0, committed, [], policy)
    # A repeated reservation before commit cannot advance either clock twice.
    _, replayed, _ = provider.reserve_batch(8, 0, committed, [], policy)
    assert replayed == cursor
    assert cursor["applied_steps"] == 271
    assert cursor["curriculum_steps"] == {
        "numeric_curriculum": 9,
        "structure_curriculum": 17,
    }


@pytest.mark.parametrize("invalid", [-1, 1.0, True])
def test_invalid_clock_is_rejected_before_attempting_to_draw_examples(invalid):
    provider = stream.TrainStream(config(), records())
    parent = {"curriculum_steps": {"numeric_curriculum": invalid}}
    with pytest.raises(ValueError, match="curriculum progress"):
        provider.reserve_batch(6, 0, parent, [], live.Recipe().upgraded())


@pytest.mark.parametrize("aux", ["calculation", "magnitude"])
@pytest.mark.parametrize(
    "profile,ratios",
    [
        ("balanced", (1, 1, 2)),
        ("value", (6, 1, 1)),
        ("auxiliary", (3, 1, 4)),
    ],
)
def test_numeric_loss_profiles_preserve_opening_thinking_syntax_and_total(
    aux, profile, ratios
):
    torch = pytest.importorskip("torch")
    tags = (
        ["opening"] * 2
        + ["thinking"] * 3
        + ["syntax", "value", "unit"]
        + [aux] * 8
        + ["syntax"]
    )
    legacy = torch.tensor(
        [0.05] * 2 + [0.1] * 3 + [0.6 / (len(tags) - 5)] * (len(tags) - 5)
    )
    baseline = legacy.clone()
    result = field_loss.normalized_weights(legacy, tags, numeric=profile)
    assert torch.equal(legacy, baseline) and torch.equal(result[:5], legacy[:5])
    assert result.sum().item() == pytest.approx(1)

    def mass(field):
        return sum(
            weight.item()
            for tag, weight in zip(tags, result, strict=True)
            if tag == field
        )

    syntax = field_loss.SYNTAX_SHARE
    assert mass("syntax") == pytest.approx(0.6 * syntax)
    for field, ratio in zip(("value", "unit", aux), ratios, strict=True):
        assert mass(field) == pytest.approx(0.6 * (1 - syntax) * ratio / sum(ratios))
    assert (
        field_loss.normalized_weights(legacy, ["unmapped"] * len(tags), numeric=profile)
        is legacy
    )
    with pytest.raises(ValueError, match="numeric"):
        field_loss.normalized_weights(legacy, tags, numeric="unknown")


@pytest.fixture
def permuted_forecast():
    return MedChemFamily().make(
        CASE,
        "prediction",
        7,
        gen=9,
        difficulty=2,
        target_smiles=CASE["compounds"][-1]["smiles"],
    )


@pytest.mark.parametrize("staged", [False, True])
def test_measurement_and_answer_cannot_redefine_unit_or_target_together(
    permuted_forecast, staged
):
    base = permuted_forecast
    task = stages(base)[5] if staged else practice.numeric(base)
    # The ledger writes sorted keys. The first image is C, not A.
    task = Task.model_validate_json(dumps(task.model_dump(mode="json")))
    verify = practice.verify_staged if staged else practice.verify_numeric
    spec = task.verifier_spec
    expected = spec["expected"]
    assert verify(task, dumps(expected))
    for patch in ({"unit": "wrong"}, {"smiles": spec["draw"][0]}, {"value": 7}):
        both = {**expected, **patch}
        rewritten = task.model_copy(update={"verifier_spec": dict(spec, expected=both)})
        assert not verify(rewritten, dumps(both))
    # Neither omitting a requested subquestion nor forging its skill list can pass.
    removed = {k: v for k, v in expected.items() if k != "smiles"}
    partial = dict(spec, expected=removed, skills=["prediction"])
    assert not verify(
        task.model_copy(update={"verifier_spec": partial}), dumps(removed)
    )
    assert not verify(task.model_copy(update={"image_refs": ()}), dumps(expected))


def test_forecast_evidence_and_admission_follow_image_labels_on_ledger_replay(
    permuted_forecast,
):
    from rsi.medchem import syllabus, turns

    task = permuted_forecast
    replay = Task.model_validate_json(dumps(task.model_dump(mode="json")))
    (target,) = task.verifier_spec["labels"]
    assert target == "D"
    assert list(task.verifier_spec["values"]) != list(replay.verifier_spec["values"])
    audits = []
    for item in (task, replay):
        assert turns.forecast_evidence(item, "D has 7 heavy atoms") == 1
        assert turns.forecast_evidence(item, "D has 5 heavy atoms") == -1
        slot = syllabus.Slot("prediction", 2, "anchor", "estimation")
        example = stream._verified(item, dumps(item.verifier_spec["expected"]))
        audits.append(
            practice.admission(example, None, slot, "reference", "anchor", True)
        )
    assert audits[0] == audits[1]
    invalid = replay.model_copy(
        update={"prompt": replay.prompt.replace("C, B, D", "C, B, C")}
    )
    assert turns.forecast_evidence(invalid, "D has 7 heavy atoms") == -1
