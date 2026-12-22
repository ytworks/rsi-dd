"""An already prepared update cannot vouch for provisional worker receipts."""

from contextlib import closing
from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_all_failed_exploration import CASES, CFG, POLICY
from test_attempt_replay import (
    _retry_with_changed_outcome,
    engine,  # noqa: F401
    old_pair,  # noqa: F401
    system,  # noqa: F401
)
from test_native_answer_ce import StrictProcessor

from rsi.continuous.controller import RunController
from rsi.continuous.ledger import Ledger
from rsi.medchem import live, teacher_effect
from rsi.medchem.common import digest, read, write
from rsi.medchem.stream import TrainStream

LIMIT = {"batch_size": 16, "initial_examples": 16, "max_examples": 16}


def _provider(ledger, epoch):
    return live.MedChemProvider(
        ledger,
        SimpleNamespace(proc=StrictProcessor()),
        TrainStream(CFG, CASES),
        "build",
        enhanced=True,
        legacy_writer_epoch=epoch,
    )


def _scores(history):
    return [score for h in history for score in h["collection"]["by_topic"].values()]


@pytest.fixture
def pending(old_pair, tmp_path):  # noqa: F811
    spec, paths = old_pair
    mark = digest([spec["gen"], spec["source"], spec["seed"]])
    path = tmp_path / "pending.db"
    ledger = Ledger(path, "asset", asdict(POLICY))
    with closing(ledger.db):
        state = ledger.begin("old", None)
        state.update(step=8, completed=spec["gen"] - 1, latest=digest("parent"))
        with ledger.db:
            ledger._set(state)
        batch = _provider(ledger, "old").reserve(ledger.state(), set())
        assert batch["observation_delta"][mark]["done"] == ["blind", "question"]
        assert _scores(batch["history"])[0]["teacher_recovered"] == 1
        # Old pending batches predate epoch tagging. Keep their actual digest.
        del batch["observation_epoch"]
        batch["key"] = digest(
            {k: v for k, v in batch.items() if k not in ("examples", "key")}
        )
        ledger.reserve(batch)
    ledger = Ledger(path, "asset", asdict(POLICY))
    with closing(ledger.db):
        ledger.begin("new", None, resume=True)
        yield ledger, batch, mark, paths["blind"]


@pytest.mark.parametrize("weights_saved", [True, False])
@pytest.mark.parametrize("peer", ["conflict", "same", "unconfirmed", "unreadable"])
def test_recovered_step_rechecks_receipts_but_keeps_exact_training(
    pending, monkeypatch, weights_saved, peer
):
    ledger, batch, mark, blind = pending
    event = read(blind)
    if peer == "conflict":
        event = _retry_with_changed_outcome(event)
    write(live.QUEUE / "4" / blind.name, event)
    provider = _provider(ledger, "old" if peer == "unconfirmed" else "new")
    if peer == "unreadable":

        def unavailable(*args, **kwargs):
            raise OSError("log unavailable")

        monkeypatch.setattr(teacher_effect, "_read_events", unavailable)

    calls = []
    last = batch["cursor"]["last"]
    draw = last["admissions"][0]
    result = {"step": batch["step"], "loss": 1, "native_learned": [draw["source_id"]]}

    def recover(b):
        assert b == batch
        provider._validate_batch(b)
        calls.append("recover")
        return result if weights_saved else None

    def update(b):
        assert b == batch
        calls.append("update")
        return result

    monkeypatch.setattr(provider, "recover", recover)
    monkeypatch.setattr(provider, "update", update)
    row = RunController(ledger, provider, LIMIT).tick(lambda: False)
    assert calls == (["recover"] if weights_saved else ["recover", "update"])
    assert ledger.pending() is None and ledger.last_batch() == batch
    assert ledger.training_examples(batch["step"]) == batch["examples"]
    assert row["key"] == ledger.state()["latest"] == batch["key"]
    history = ledger.state()["history"]
    assert history == row["state"]["history"]
    exposure = history[-1]["collection"]
    assert exposure["trained_topics"] == last["trained_topics"]
    assert exposure["thought_topics"] == {draw["topic"]: 1}
    receipt = ledger.observation(mark)
    if peer == "same":
        assert receipt["done"] == ["blind", "question"]
        assert _scores(history) == _scores(batch["history"])
    else:
        assert not _scores(history)
        if peer == "unreadable":
            assert receipt is None
        else:
            assert "done" not in receipt and "pending" in receipt
            if peer == "conflict":
                assert receipt["pending"]["blind"]["conflict"]


@pytest.mark.parametrize("direct", [True, False])
def test_old_receipts_deferred_if_provider_unavailable(pending, direct):
    ledger, batch, mark, blind = pending
    write(live.QUEUE / "4" / blind.name, _retry_with_changed_outcome(read(blind)))
    result = {"step": batch["step"], "loss": 1}
    if direct:
        ledger.commit(batch, result, 1)
    else:
        RunController(ledger, SimpleNamespace(recover=lambda b: result), LIMIT).tick(
            lambda: False
        )
    assert not _scores(ledger.state()["history"])
    assert ledger.observation(mark) is None and ledger.last_batch() == batch
    delta = {}
    assert not teacher_effect.observations_since(
        live.QUEUE,
        ledger.state()["history"],
        batch["generation"],
        ledger=ledger,
        updates=delta,
        legacy_writers_stopped=True,
    )
    assert delta[mark]["pending"]["blind"]["conflict"]


def test_failed_commit_rechecks_new_arrivals_without_repeating_update(
    pending, monkeypatch
):
    ledger, batch, mark, blind = pending
    provider = _provider(ledger, "new")
    controller = RunController(ledger, provider, LIMIT)
    saved = {}
    before = ledger.state()

    def update(b):
        assert not saved
        saved[b["key"]] = {"step": b["step"], "loss": 1}
        return saved[b["key"]]

    def interrupted(state):
        assert ledger.observation(mark)["done"] == ["blind", "question"]
        raise OSError("interrupted transaction")

    monkeypatch.setattr(provider, "recover", lambda b: saved.get(b["key"]))
    monkeypatch.setattr(provider, "update", update)
    with (
        monkeypatch.context() as m,
        pytest.raises(OSError, match="interrupted transaction"),
    ):
        m.setattr(ledger, "_set", interrupted)
        controller.tick(lambda: False)
    assert ledger.pending() == batch and ledger.state() == before
    assert ledger.observation(mark) is None
    write(live.QUEUE / "4" / blind.name, _retry_with_changed_outcome(read(blind)))
    row = controller.tick(lambda: False)
    assert not _scores(row["state"]["history"])
    assert ledger.observation(mark)["pending"]["blind"]["conflict"]
    assert ledger.pending() is None and ledger.last_batch() == batch
