"""A real queue with scarce reasoning slots, failed IDs and rolling generations."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
from test_all_failed_exploration import CASES, CFG, POLICY, PROC, collection
from test_verified_experience import reply

from rsi.medchem import exposure_history, stream
from rsi.medchem.common import dumps


def test_malformed_ids_cannot_take_a_slot_from_learnable_pairs():
    def forged(i, y):
        return dict(reply(dumps(y if i else dict(y, value=999)), str(i)), ids=[0])

    _, _, bad, _ = collection(0, generate=forged)
    _, _, valid, _ = collection(1)
    trainer = stream.TrainStream(CFG, CASES, proc=PROC)
    _, cursor, used = trainer.reserve_batch(
        2, 1, {}, [bad, valid], replace(POLICY, self_slots=1)
    )
    assert used == [valid["id"]]
    assert cursor["last"]["reasoning_examples"] == 1
    assert cursor["last"]["native_available"] == ["estimation"]


def test_skill_debt_crosses_updates_and_generations_and_only_actual_gradient_counts():
    def structure(i, y):
        return reply(dumps(y if i else dict(y, smiles="N")), str(i))

    def contrast(i, y):
        return reply(dumps(y if i else dict(y, difference=-4321)), str(i))

    trainer = stream.TrainStream(CFG, CASES, proc=PROC)
    policy = replace(POLICY, self_slots=2, thought_slots=2)
    cursor = {}
    waiting = collection(0, "rationale", generate=contrast)[2]
    for step in range(1, 5):
        pool = [
            collection(3 * step, "structure", historical=True, generate=structure)[2],
            collection(3 * step + 1, "structure", form=1, generate=structure)[2],
            collection(3 * step + 2, "prediction")[2],
            waiting,
        ]
        batch, reserved, used = trainer.reserve_batch(
            step + 1, step, cursor, pool, policy
        )
        if step == 1:
            assert "observation" in reserved["last"]["native_available"]
            # Simulate a step that needed a fallback on every native branch.
            cursor = exposure_history.commit(reserved, {"native_learned": []})
            assert not cursor["native_exposure"]["trained"]
            assert cursor["native_exposure"]["debt"]["observation"] == 1
        else:
            metrics = {
                "native_learned": [ex.task.group_id for ex in batch if ex.native]
            }
            cursor = exposure_history.commit(reserved, metrics)
            assert exposure_history.commit(cursor, metrics) == cursor
            if waiting["id"] in used:
                assert cursor["native_exposure"]["trained"]["observation"] == 1
                assert cursor["native_exposure"]["debt"]["observation"] == 0
                break
        cursor = json.loads(dumps(cursor))
    else:
        pytest.fail("continuous history and structure pressure starved the comparison")
