"""No verifier data on the wire, even when the held-out answer changes."""

from dataclasses import FrozenInstanceError, asdict

import pytest

pytest.importorskip("rdkit")
from test_inference import query

from rsi.medchem import blind, native_io, tasks
from rsi.medchem.common import config, dumps


def test_fixed_public_question_ignores_private_labels_and_model():
    task, _, _ = query(7)
    cfg = config()
    stamp = native_io.policy_hash(cfg, task.kind)
    original = native_io.question(task, stamp)
    changed = task.model_copy(
        update={
            "proposer_ckpt": "different",
            "verifier_spec": dict(
                task.verifier_spec, expected={"secret": "DO-NOT-SEND"}
            ),
        }
    )
    assert (
        original
        == native_io.question(changed, stamp)
        == native_io.question(blind.view(task), stamp)
    )
    assert (
        tasks.messages(task)
        == tasks.messages(changed)
        == tasks.messages(blind.view(task))
    )
    assert "DO-NOT-SEND" not in dumps([asdict(original), tasks.messages(changed)])
    with pytest.raises(FrozenInstanceError):
        original.prompt = ""
    for key, value in (("prompt", task.prompt + " "), ("image_refs", ("other",))):
        assert original != native_io.question(
            task.model_copy(update={key: value}), stamp
        )
    assert original != native_io.question(
        task, native_io.policy_hash(dict(cfg, effort="medium"), task.kind)
    )


def test_inference_identity_has_no_generation_or_source_of_truth():
    task, _, _ = query(19)
    stamp = native_io.policy_hash(config(), task.kind)
    first = native_io.question(task, stamp)
    assert first == native_io.question(
        task.model_copy(update={"gen": 100, "seed": 77}), stamp
    )
    assert "verifier_spec" not in asdict(first) and "expected" not in asdict(first)
