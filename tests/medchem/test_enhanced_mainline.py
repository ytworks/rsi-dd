"""Migration, cost controls and immutable MedChem-v3 boundaries."""

from collections import Counter
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
from test_stream import records

from rsi.continuous.ledger import Ledger
from rsi.medchem import contrasts, live, shadow, syllabus, teacher
from rsi.medchem.common import SKILLS, config, digest, dumps
from rsi.medchem.stream import TrainStream
from scripts import continuous_telemetry as telemetry
from scripts import continuous_upgrade as upgrade


def legacy():
    fields = set(live.Strategy.choices()) | {
        "self_slots",
        "repair_slots",
        "trace_mass",
        "thought_slots",
        "objective",
        "targets",
    }
    return {k: v for k, v in asdict(live.Recipe()).items() if k in fields}


def test_upgrade_only_for_next_reservation(tmp_path, monkeypatch):
    for name in ("STEER", "QUEUE", "META"):
        monkeypatch.setattr(live, name, tmp_path / name)
    cfg = config()
    ledger = Ledger(tmp_path / "run.db", digest("main"), legacy())
    state = ledger.begin("old", None)
    provider = live.MedChemProvider(ledger, None, TrainStream(cfg, records(64)), "old")
    batch = provider.reserve(state, set())
    batch["recipe"] = legacy()
    ledger.reserve(batch)
    provider.enhanced = True
    state = ledger.begin("new", None, resume=True)
    assert state["target"] is None
    assert ledger.pending() == batch
    ledger.commit(batch, {"step": 1, "loss": 1.0}, 8)
    newer = provider.reserve(ledger.state(), set())
    assert newer["parent"] == batch["key"] and newer["step"] == 2
    recipe = live.Recipe.parse(dumps(newer["recipe"]))
    assert all(getattr(recipe, name) for name in live.AUDIT_SWITCHES)
    assert not replace(recipe, field_loss=False).upgraded().field_loss
    assert not recipe.long_window and not recipe.direct_only
    ledger.reserve(newer)
    row = ledger.commit(newer, {"step": 2, "loss": 0.9}, 8)
    assert len(row["audit"]["admissions"]) == len(row["ordered_ids"]) == 16
    assert not any(
        k in dumps(row["audit"]) for k in ('"answer":', '"prompt":', '"reasoning":')
    )
    assert not ledger.pending() and ledger.state()["latest"] == newer["key"]


def test_replay_old_records_and_validate_full_schemas():
    for enhanced in (False, True):
        policy = live.Recipe().upgraded() if enhanced else live.Recipe()
        assert live.Recipe.parse(dumps(asdict(policy))) == policy
    assert live.Recipe.parse(dumps(legacy())) == live.Recipe()
    with pytest.raises(ValueError):
        live.Recipe.parse(dumps(dict(legacy(), field_loss=True)))
    with pytest.raises(ValueError):
        live.Recipe.parse(dumps(dict(asdict(live.Recipe()), max_grad_norm=0.1)))


def test_stagger_balances_and_does_not_skip_forms():
    recipe = live.Recipe().upgraded()
    estimates = syllabus.signals(dict.fromkeys(SKILLS, 0.5), [])
    seen = []
    for block in range(4):
        plan = syllabus.schedule(
            16,
            17,
            recipe,
            estimates,
            831,
            panels=True,
            block_offset=block,
            stagger=True,
        )
        assert Counter(s.form for s in plan[:8]) == dict.fromkeys(range(4), 2)
        seen.extend((s.family, s.form) for s in plan[:8])
    assert len(set(seen)) == 32
    source = records(37)
    stream = [
        c["group"]
        for i in range(12)
        for c in syllabus.window(source, 16, i * 16, 45, 17, reshuffle=True)
    ]
    for off in range(0, 192, 16):
        assert len(set(stream[off : off + 16])) == 16
    assert stream[:37] != stream[37:74] and set(stream[:37]) == set(stream[37:74])


def test_same_probe_not_new_support_or_success():
    weak = dict.fromkeys(SKILLS, 0.5)
    weak.update(diagnostic="n1")
    h = {
        "weak": weak,
        "collection": {
            "trained_topics": {},
            "by_topic": {
                "ordering": {
                    "n": 4,
                    "sources": ["a", "b", "c", "d"],
                    "tokens": 300,
                    "first_primary": 0.6,
                    "recovered": 1,
                }
            },
        },
    }
    stats = syllabus.signals(weak, [h, h, h], strategy=live.Recipe().upgraded())
    assert stats["ordering"]["seen"] == 4 and stats["ordering"]["change"] == 0
    job = {
        "block": 3,
        "adaptive_review": True,
        "slot": {"family": "structure", "purpose": "practice"},
    }
    assert teacher.review_due(
        job, {"structure": {"probe_sources": 8, "mastery": 0, "gap": 0}}
    )
    assert not teacher.review_due(
        job, {"structure": {"probe_sources": 8, "mastery": 0.98, "gap": 0.01}}
    )


def test_service_roll_preserves_active_trial_and_inference():
    running = {
        "train",
        "dispatcher",
        "assessment",
        "shadow",
        *(f"generate{i}" for i in range(5)),
        *(f"vllm{i}" for i in range(7)),
    }
    assert set(upgrade.services_to_upgrade(running, True)) == {
        "train",
        "dispatcher",
        "assessment",
        "generate0",
        "generate1",
        "generate2",
    }
    assert len(upgrade.services_to_upgrade(running, False)) == 8


def test_measurement_frequency_and_role_changes(tmp_path, monkeypatch):
    def fake(*args, **kwargs):
        return SimpleNamespace(stdout="".join(f"{i}, 90, 7000\n" for i in range(8)))

    monkeypatch.setattr(telemetry.subprocess, "run", fake)
    monkeypatch.setattr(telemetry.time, "time", lambda: 100)
    for _ in range(2):
        telemetry.sample(tmp_path, True, upgrade.host.read, upgrade.host.write)
    stat = telemetry.utilization(tmp_path, 120)
    assert stat["observations"] == 1 and stat["roles"]["trial_train"] == 90


def test_eligible_and_confirmed_experiments_only():
    recipe = live.Recipe().upgraded()
    active = {"recipe": asdict(recipe), "step": 100, "gpu_seconds": 2500}

    def plan(decision, role="strategy"):
        return telemetry.trial_plan(active, decision, role, {"min_gpu_hours": 2})

    assert plan({}, "teaching")["steps"] == 4
    assert plan({})["control"] == "forecast"
    assert plan({"control_cycle": 0})["steps"] == 16
    first = {
        "status": "shortlisted",
        "steps": 16,
        "arms": {"incumbent": active["recipe"]},
        "shortlist": asdict(replace(recipe, lr=0.00005)),
        "generation": 17,
    }
    assert plan(first)["steps"] == 32
    assert plan(dict(first, steps=32))["steps"] == 128
    assert plan(dict(first, steps=32))["hours"] > plan(first)["hours"]
    assert "shortlist" not in plan(dict(first, status="incomplete"))
    assert len(contrasts.design(recipe, "forecast")) == 4
    rows = {
        arm: [{"group": "dev", "seed": 11, "score": credit}]
        for arm, credit in (("incumbent", 0.1), ("x", 0.2), ("y", 0.3), ("both", 0.5))
    }
    assert contrasts.interaction(rows) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        contrasts.interaction(dict(rows, x=[]))


def test_blind_and_transcription_regression_cannot_hide_in_a_skill():
    a = [
        {"family": f, "primary": 0.5, "topic": syllabus.FORMS[f][0]}
        for f in syllabus.FAMILIES
    ]
    b = [
        dict(r, primary={"structure": 0, "analogue": 1}.get(r["family"], 0.5))
        for r in a
    ]
    assert not shadow.regression_cost(shadow.skill_deltas(a, b))
    assert shadow.regression_cost(shadow.detailed_deltas(a, b)) > 0


def test_matched_enhanced_trial_sources():
    cfg = config()
    recipe = live.Recipe().upgraded()
    arms = contrasts.design(recipe, "answer")
    batches = shadow.training_sets(
        {"generation": 17},
        cfg,
        {"train_seeds": [42, 51], "steps": 4},
        records(64),
        [],
        dict.fromkeys(SKILLS, 0.5),
        arms,
    )
    for seed in (42, 51):
        baseline = batches["incumbent", seed]
        assert len({ex.task.group_id for batch in baseline for ex in batch}) == 64
        assert all(batches[arm, seed] == baseline for arm in arms)
