from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
from test_inference import query

from rsi.medchem import inference, live, shadow, trial_resume
from rsi.medchem.common import dumps


@pytest.mark.parametrize(
    "field",
    [
        "prefer_short",
        "primary_first",
        "revision",
        "critic",
        "retain_revision_context",
        "partial_evidence",
        "opsd",
        "direct_only",
    ],
)
def test_recipe_and_model_cannot_reenable_assistance(field):
    recipe = live.Recipe().v4_policy()
    options = shadow.alternatives(
        recipe,
        [
            {
                "origin": "self",
                "recipe": {"turn": {}, "evidence_format": "assay-json-v2"},
            }
        ],
    )
    assert field not in options and field not in live.ONLINE_FIELDS
    with pytest.raises(ValueError):
        live.Recipe.parse(dumps(dict(asdict(recipe), **{field: True})))
    with pytest.raises(ValueError):
        shadow.candidates(recipe, options, {"answer": dumps({field: True})}, 1)


def test_shadow_replay_and_calibration_refuse_hint_before_cache(tmp_path):
    task, seed, _ = query(9)
    fleet = trial_resume.ReplayFleet(object(), SimpleNamespace(path=tmp_path))
    for hint in ["\nVerified answer", " ", None]:
        with pytest.raises(ValueError, match="append"):
            fleet.ask("M0", [(task, seed, hint)], lambda: None, fresh=True)
    with pytest.raises(ValueError, match="changed"):
        inference.validate_unassisted(
            task.model_copy(update={"prompt": task.prompt + " extra"})
        )
