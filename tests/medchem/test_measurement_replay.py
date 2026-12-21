"""Older measurement evidence must pass today's verifier before supervision."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

import test_verified_experience as experience
from test_blind import CASE, CFG
from test_online_teacher import CASES
from test_teacher_v3 import make_pair, policy
from test_turns import PROC

from rsi.medchem import live, reasoning, stream
from rsi.medchem.common import digest, dumps
from rsi.medchem.session import _target


@pytest.mark.parametrize("version", [None, 3, 4, 5])
@pytest.mark.parametrize(
    "suffix,keep",
    [
        (", the units are mg/kg", False),
        (", which is in mg/kg", False),
        (" nM or mg/kg", False),
        (" nM", True),
    ],
)
def test_full_turn_is_rechecked_in_queue_and_existing_reservation(
    monkeypatch, version, suffix, keep
):
    case = dict(CASE, endpoint="IC50", unit="nM")
    monkeypatch.setattr(experience, "CASE", case)
    _, (row,) = experience.generate("student")
    trace = f"B = 2{suffix}"
    turn = row["recipe"]["turn"]
    turn.update(experience.reply(turn["answer"], trace), evidence_version=version)
    if version is None:
        del turn["evidence_version"]
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    before = dumps(row)

    restored = stream._restore(case, row)
    assert restored.reasoning == (trace if keep else None)
    # A pre-upgrade reservation stores the raw example and skips queue replay.
    pending = replace(restored, reasoning=trace, sampled_ids=turn["ids"])
    for ex in (restored, live.load_example(live.dump_example(pending))):
        target, count = reasoning.target(PROC, _target(ex, keep_turn=True))
        assert json.loads(target.answer) == {"value": 3, "unit": "nM"}
        assert count == (len(trace.encode()) if keep else 0)
        assert target.reasoning == (trace if keep else None)
        assert target.sampled_ids == (turn["ids"] if keep else None)
    assert dumps(row) == before


def _legacy_projection(partial, extra_tokens=0):
    old = dict(
        partial,
        recipe=dict(partial["recipe"], step_verifier="visible-claims-v2"),
        tokens=partial["tokens"] + extra_tokens,
    )
    old["id"] = digest({k: old[k] for k in stream._FIELDS})
    return old


def test_late_v2_rows_cannot_evict_a_verified_projection_from_the_last_eight():
    _, partial = make_pair()
    stale = [_legacy_projection(partial, n) for n in range(8)]
    trainer = stream.TrainStream(CFG, [CASE, *CASES[1:]])
    recipe = replace(policy(), balanced_mix=True)
    _, cursor, used = trainer.reserve_batch(9, 1, {}, [partial, *stale], recipe)
    assert used == [partial["id"]]
    assert cursor["last"]["rejected_ids"] == [row["id"] for row in stale]
    assert cursor["last"]["retired_reference_overflow"] == 0


def test_v2_selectors_do_not_displace_the_full_reference():
    full, partial = make_pair()
    old = _legacy_projection(partial)
    trainer = stream.TrainStream(CFG, [CASE, *CASES[1:]])
    recipe = replace(policy(), balanced_mix=True)
    batch, cursor, used = trainer.reserve_batch(9, 1, {}, [old, full], recipe)
    assert used == [full["id"]]
    assert old["id"] in cursor["last"]["rejected_ids"]
    assert cursor["last"]["visible_steps"] == 0
    assert cursor["last"]["blind_references"] == 1
    assert any(
        ex.key() == stream._restore(CASE, full, strategy=recipe).key() for ex in batch
    )

    batch, _, used = trainer.reserve_batch(9, 1, {}, [partial], recipe)
    assert used == [partial["id"]]
    (projected,) = [ex for ex in batch if ex.task.verifier_spec.get("visible_steps")]
    raw = live.dump_example(projected)
    assert _target(live.load_example(raw)) == projected
    # v2 carried the stamp on its queue row only, not the serialized task.
    del raw["task"]["verifier_spec"]["step_verifier"]
    with pytest.raises(ValueError, match="unverified visible evidence"):
        _target(live.load_example(raw))
