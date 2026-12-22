"""A queued pre-journal continuation has one student, even across an ACK crash."""

from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_attempt_replay import _TORN, _poll
from test_online import system  # noqa: F401
from test_online_teacher import job
from test_rollout_history import _events, engine  # noqa: F401
from test_verified_experience import reply

from rsi.continuous.attempts import observation_ticket
from rsi.medchem import blind, live, rollout_history, teacher
from rsi.medchem.common import digest, dumps, read, write
from scripts.continuous_audit import _attempts


@pytest.mark.parametrize(
    "kind,family", [("blind", "prediction"), ("rescue", "rationale")]
)
@pytest.mark.parametrize("prior", ["unclaimed", "same", "conflict"])
@pytest.mark.parametrize("interrupt", [False, True])
def test_adopt_legacy_continuation(
    engine,  # noqa: F811
    monkeypatch,
    kind,
    family,
    prior,
    interrupt,
):
    current, old, student, retry, *_ = engine.workers
    spec = dict(job(family), learning_v3=True, native_learning=True, exploration=3)
    gen, source, seed = (spec[k] for k in ("gen", "source", "seed"))
    mark = digest([gen, source, seed])
    task = teacher.build(spec, engine.records[0], "M0")
    truth = dumps(task.verifier_spec["expected"])
    success = True
    draws = []

    def infer(select, query, *, follow_latest):
        assert not query[2] and set(query[0].verifier_spec) == {"draw", "style"}
        won = success and query[1] == blind.draw_seed(seed, 1)
        draws.append(query[1])
        return select(), reply(truth if won else "{}", "original")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    student.solve("question", spec)
    handle, continuation = old.work.take(kind)
    workers = [student]
    if prior == "unclaimed":
        with handle:
            Path(handle.name).unlink()
    else:
        assert old.solve(kind, continuation, handle)["independent_recovered"] == 1
        workers.append(old)

    # Recreate the old wire format and the pending work file. An old worker
    # may have durably appended a result but crashed before retiring the job.
    (live.QUEUE / "rollouts").rename(live.QUEUE / "unavailable")
    continuation.pop("dispatch_id")
    assert old.work.put(kind, continuation)
    for worker in workers:
        path = worker.directory / f"attempts-{gen:09}.jsonl"
        event = read(path)
        event.pop("dispatch_id")
        event.pop("first_hash")
        event["attempt_id"] = digest([gen, source, seed, event["op"]])
        if worker is old:
            event["calls"][0]["wait"] = 0.01
            event["stats"]["reasoning_published"] ^= 1
        write(path, event)
        if interrupt and worker is student:
            path.write_bytes(_TORN + path.read_bytes())
    index = {}
    assert not _poll(gen, index)[0] and "pending" in index[mark]
    if prior != "unclaimed" and not interrupt:
        # An older reader committed this pair's original proof before
        # shutdown. Its unverified cursor requires re-indexing on upgrade.
        for half in index[mark]["pending"].values():
            half["proof"] = half["proof"][:2]
        index = {k: v for k, v in index.items() if not k.startswith("cursor-v2:")}
    success = prior != "conflict"
    handle, queued = current.work.take(kind)
    if interrupt:

        def crash(*args):
            raise OSError("before ACK")

        with monkeypatch.context() as m, pytest.raises(OSError, match="before ACK"):
            m.setattr(current.work, "retire", crash)
            current.solve(kind, queued, handle)
        assert not _poll(gen, index)[0]
        calls = len(draws)
        handle, queued = retry.work.take(kind)
        retry.solve(kind, queued, handle)
        assert len(draws) == calls
        assert (
            _events(retry, spec)[0]["dispatch_id"]
            == _events(current, spec)[0]["dispatch_id"]
        )
    else:
        current.solve(kind, queued, handle)
    event = _events(current, spec)[0]
    ticket = event["dispatch_id"]
    assert event["legacy_attempt_id"] == digest([gen, source, seed, kind])
    assert event["first_hash"] == continuation["initial"]["completion_hash"]
    assert "original" not in dumps(event)
    records = rollout_history.training_draws(live.QUEUE, gen, ticket)
    assert records and all(row["reply"]["reasoning"] == "original" for row in records)
    assert current.work.size(kind) == 0
    if not interrupt:
        path = current.directory / f"attempts-{gen:09}.jsonl"
        path.write_bytes(_TORN + path.read_bytes())
    result, _ = _poll(gen, index)
    assert digest([gen, source, seed, ticket]) not in index
    (live.QUEUE.parent / "incoming").symlink_to(live.QUEUE, target_is_directory=True)
    errors = Counter()
    audited = list(_attempts(live.QUEUE.parent, gen, errors))
    if success:
        [item] = result[0]["by_topic"].values()
        assert item["n"] == item["teacher_recovered"] == 1
        assert item["calls"] == 4 and index[mark]["done"] == sorted([kind, "question"])
        assert len(audited) == 2
        assert errors["duplicate_attempt"] == (prior == "same") + interrupt
        assert errors["recovered_after_incomplete_attempt"] == 1
    else:
        assert not result and index[mark]["pending"][kind]["conflict"]
        assert not audited and errors["unconfirmed_handoff"]
    assert _poll(gen, index) == ([], {})

    # Reusing the seed in a new dispatch must not inherit this outcome.
    student.solve("question", spec)
    handle, fresh = retry.work.take(kind)
    assert fresh["dispatch_id"] != ticket
    retry.solve(kind, fresh, handle)
    new_event = _events(retry, spec)[-1]
    assert observation_ticket(new_event, gen) == fresh["dispatch_id"]
    with pytest.raises(ValueError):
        observation_ticket(
            dict(new_event, legacy_attempt_id=event["legacy_attempt_id"]), gen
        )
    [window], updates = _poll(gen, index)
    [row] = window["by_topic"].values()
    assert row["n"] == 1 and row["teacher_recovered"] == success
    assert mark not in updates
    new_mark = digest([gen, source, seed, fresh["dispatch_id"]])
    assert index[new_mark]["done"] == sorted([kind, "question"])
