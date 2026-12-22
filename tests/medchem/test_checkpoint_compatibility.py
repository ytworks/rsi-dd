"""Check native M0 isolation before launching or adopting any optimizer update."""

from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
from test_live import run  # noqa: F401

from rsi.medchem import live
from rsi.medchem.common import digest, dumps
from scripts import continuous_host as host


def test_existing_lineage_is_not_opened_even_on_an_explicit_resume(tmp_path):
    host.setup(tmp_path)
    ledger = tmp_path / "state/ledger.db"
    ledger.write_bytes(b"legacy")
    (tmp_path / "state/stop").touch()
    old = list(tmp_path.rglob("*"))
    for resume in (True, False):
        with pytest.raises(ValueError, match="historical"):
            host.bind_native_lineage(tmp_path, resume=resume)
    assert list(tmp_path.rglob("*")) == old
    assert ledger.read_bytes() == b"legacy"


def test_fresh_root_allows_retry_before_model_load_and_same_protocol_resume(tmp_path):
    host.setup(tmp_path)
    host.bind_native_lineage(tmp_path, resume=False)
    host.bind_native_lineage(tmp_path, resume=False)
    (tmp_path / "state/ledger.db").touch()
    host.bind_native_lineage(tmp_path, resume=True)
    host.write(tmp_path / "state/native-lineage.json", {"format": "old"})
    with pytest.raises(ValueError):
        host.bind_native_lineage(tmp_path, resume=True)


@pytest.mark.parametrize(
    "change", ["profile", "missing", "feedback", "native_data", "incomplete"]
)
def test_replay_rejects_old_or_altered_pending_before_loading_student(run, change):  # noqa: F811
    ctrl = run.connect()
    s = ctrl.ledger.state()
    s["recipe"] = asdict(live.Recipe().v4_policy())
    b = ctrl.provider.reserve(s, set())
    assert b["parent"] == b["reference_key"] == "M0"
    assert len(b["examples"]) == b["counts"]["reference"] == 16
    if change == "profile":
        b["loss_profile"] = "m0-opening-and-verified-turns-v1"
    elif change == "missing":
        del b["loss_profile"]
    elif change == "incomplete":
        del b["recipe"]["prose_share"]
    elif change == "native_data":
        b["examples"][0]["native"] = {"trials": []}
    else:
        b["examples"][0]["feedback"] = "old feedback"
    b["key"] = digest({k: v for k, v in b.items() if k not in ("key", "examples")})
    for action in (ctrl.provider.recover, ctrl.provider.update):
        with pytest.raises(ValueError):
            action(b)
    assert not run.trainer.updates


def test_frozen_reference_follows_committed_generation_boundary(run):  # noqa: F811
    ctrl = run.connect()
    s = ctrl.ledger.state()
    recipe = live.Recipe().v4_policy()
    assert live.Recipe.parse(dumps(asdict(recipe))) == recipe
    s["recipe"] = asdict(recipe)
    with ctrl.ledger.db:
        ctrl.ledger._set(s)
    rows = [ctrl.tick(lambda: False) for _ in range(4)]
    assert [r["reference_key"] for r in rows] == [
        "M0",
        "M0",
        rows[1]["key"],
        rows[1]["key"],
    ]
    assert len(run.trainer.updates) == 4
    assert ctrl.ledger.state()["generation_start"] == rows[-1]["key"]
