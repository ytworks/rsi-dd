import pytest
from pydantic import ValidationError

from rsi.store.schemas import InferenceConfig, Task, derive_seed


def task(**kw):
    base = dict(
        task_id="t1", gen=0, domain="code", kind="azr_deduction", prompt="p",
        verifier_spec={"type": "exec"}, proposer_ckpt="g0", seed=1,
    )
    return Task(**(base | kw))


def test_digest_is_stable_and_content_sensitive():
    assert task().digest() == task().digest()
    assert task().digest() != task(prompt="q").digest()


def test_json_round_trip():
    t = task(parent_ids=("a", "b"))
    assert Task.model_validate_json(t.model_dump_json()) == t


def test_records_are_frozen_and_strict():
    with pytest.raises(ValidationError):
        task().prompt = "x"
    with pytest.raises(ValidationError):
        task(unknown=1)
    with pytest.raises(ValidationError):
        InferenceConfig(reasoning_effort=1.0, max_tokens=10)


def test_derive_seed_is_deterministic():
    assert derive_seed(1, "EVAL", "t1") == derive_seed(1, "EVAL", "t1")
    assert derive_seed(1, "EVAL", "t1") != derive_seed(2, "EVAL", "t1")


def test_optional_multimodal_fields_preserve_existing_ids():
    from rsi.store.schemas import Verdict, content_hash

    t = task()
    assert t.digest() == content_hash(t.model_dump(mode="json", exclude={"image_refs", "group_id"}))
    assert t.digest() != task(image_refs=("abc",)).digest()
    v = Verdict(attempt_id="a", passed=False, verifier_id="test", verifier_version="1", evidence_hash="ok")
    assert v.digest() == content_hash(v.model_dump(mode="json", exclude={"credit", "component_scores"}))
    assert v.digest() != v.model_copy(update={"credit": .5}).digest()
