"""An unchanged log length does not mean a legacy writer has finished."""

import fcntl
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_attempt_replay import (
    _TORN,
    _poll,
    _retry_with_changed_outcome,
    engine,  # noqa: F401
    old_pair,  # noqa: F401
    system,  # noqa: F401
)

from rsi.continuous.ledger import Ledger
from rsi.medchem import live, online, teacher_effect
from rsi.medchem.common import digest, dumps, read, write


@pytest.mark.parametrize("replica", ["0", "4"])
@pytest.mark.parametrize("existing", [False, True], ids=["empty", "at_eof"])
@pytest.mark.parametrize("outcome", ["conflict", "identical", "interrupted"])
def test_legacy_peer_holds_write_lock_before_first_byte(
    old_pair,  # noqa: F811
    monkeypatch,
    replica,
    existing,
    outcome,
):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    peer = live.QUEUE / replica / paths["blind"].name
    cursor = "file:" + str(peer.relative_to(live.QUEUE))
    index = {}
    if existing:
        # Let the normal reader reach EOF before the successful pair arrives.
        for path in paths.values():
            path.rename(path.with_suffix(".saved"))
        peer.write_bytes(b"broken\n")
        assert not _poll(gen, index)[0]
        assert index[cursor] == peer.stat().st_size
        for path in paths.values():
            path.with_suffix(".saved").rename(path)

    expected = sum(read(path)["stats"]["tokens"] for path in paths.values())
    retry = read(paths["blind"])
    if outcome == "conflict":
        _retry_with_changed_outcome(retry)
    question = paths["question"]
    question.write_bytes(_TORN + question.read_bytes())
    locked, release = Event(), Event()
    serialize = online.dumps

    def pause_before_write(event):
        if event is retry:
            locked.set()
            assert release.wait(10), "reader blocked behind the writer"
            if outcome == "interrupted":
                raise OSError("before append")
        return serialize(event)

    # Use the production append path. Pause after LOCK_EX and before write(),
    # while a fresh file is empty or a previously indexed file is still at EOF.
    monkeypatch.setattr(online, "dumps", pause_before_write)
    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(online._append_attempt, peer, retry, durable=False)
        try:
            assert locked.wait(10)
            assert peer.stat().st_size == index.get(cursor, 0)
            assert not _poll(gen, index)[0]
            assert set(index[mark]["pending"]) == {"question", "blind"}
            assert _poll(gen, index) == ([], {})
        finally:
            release.set()
        if outcome == "interrupted":
            with pytest.raises(OSError, match="before append"):
                writer.result()
        else:
            writer.result()

    # Even an interrupted writer that left no new bytes must wake this pair.
    for path in paths.values():
        path.unlink()
    result, staged = _poll(gen + 1, index, commit=False)
    assert _poll(gen + 1, index) == (result, staged)
    if outcome == "conflict":
        assert not result and index[mark]["pending"]["blind"]["conflict"]
        assert "done" not in index[mark]
    else:
        [item] = result[0]["by_topic"].values()
        assert item["n"] == item["teacher_recovered"] == 1
        assert item["calls"] == 4 and item["tokens"] == expected
        assert index[mark]["done"] == ["blind", "question"]
    assert _poll(gen + 1, index) == ([], {})


@pytest.mark.parametrize("epoch", [None, "previous", "current"])
def test_provider_reserves_batch_while_only_authorized_epoch_can_import(
    old_pair,  # noqa: F811
    tmp_path,
    epoch,
):
    from test_all_failed_exploration import CASES, CFG, POLICY
    from test_native_answer_ce import StrictProcessor

    from rsi.medchem.stream import TrainStream

    spec, _ = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    state = {
        "step": 8,
        "completed": gen - 1,
        "within": 0,
        "last_trial": 0,
        "cursor": {},
        "history": [],
        "latest": digest("parent"),
        "epoch": "current",
        "identity": "asset",
        "recipe": asdict(POLICY),
    }
    ledger = Ledger(tmp_path / "provider.db", "asset", asdict(POLICY))
    with closing(ledger.db):
        provider = live.MedChemProvider(
            ledger,
            SimpleNamespace(proc=StrictProcessor()),
            TrainStream(CFG, CASES),
            "build",
            enhanced=True,
            legacy_writer_epoch=epoch,
        )
        batch = provider.reserve(state, set())
        assert len(batch["examples"]) == 16
        receipt = batch["observation_delta"][mark]
        assert ("done" in receipt) == (epoch == "current")
        assert ("pending" in receipt) == (epoch != "current")


@pytest.mark.parametrize("change", ["create", "replace", "none", "read_error"])
def test_final_check_covers_all_peers_and_releases_locks(
    old_pair,  # noqa: F811
    monkeypatch,
    change,
):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    retry = _retry_with_changed_outcome(read(paths["blind"]))
    first = live.QUEUE / "0" / paths["blind"].name
    last = live.QUEUE / "4" / first.name
    last.touch()
    if change != "create":
        # Replacing the inode with a conflicting record of exactly this
        # size must invalidate the cursor even if the last byte is a newline.
        first.write_bytes(b"x" * len(dumps(retry)) + b"\n")
    lock = fcntl.flock
    checked = []

    def interleave(src, flags):
        lock(src, flags)
        if Path(src.name) != last:
            return
        checked.append(flags)
        if first.exists():
            with first.open("ab") as writer, pytest.raises(BlockingIOError):
                lock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if change == "read_error":
            raise OSError("injected error acquiring last lock")
        if change in ("create", "replace"):
            write(first, retry)

    index = {}
    with monkeypatch.context() as patch:
        patch.setattr(fcntl, "flock", interleave)
        result, _ = _poll(gen, index)
    assert checked == [fcntl.LOCK_SH | fcntl.LOCK_NB]
    for path in (first, last):
        with path.open("ab") as writer:
            lock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if change == "read_error":
        assert not index and not result
        result, _ = _poll(gen, index)
    if change in ("create", "replace"):
        assert not result and "pending" in index[mark]
        assert not _poll(gen, index)[0]
        assert index[mark]["pending"]["blind"]["conflict"]
    else:
        assert result and index[mark]["done"] == ["blind", "question"]
    assert _poll(gen, index) == ([], {})


def test_busy_eof_cursor_cannot_follow_a_replacement_on_restart(old_pair):  # noqa: F811
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    peer = live.QUEUE / "4" / paths["blind"].name
    retry = _retry_with_changed_outcome(read(paths["blind"]))
    peer.write_bytes(b"x" * len(dumps(retry)) + b"\n")
    index = {
        "file:4/" + peer.name: peer.stat().st_size,
        "boundary-v1:file:4/" + peer.name: 3,
    }
    with peer.open("ab") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        assert not _poll(gen, index)[0]
        write(peer, retry)
    assert not _poll(gen + 1, index)[0]
    assert index[mark]["pending"]["blind"]["conflict"]
    assert _poll(gen + 1, index) == ([], {})


@pytest.mark.parametrize("kind", ["question", "rescue", "blind"])
@pytest.mark.parametrize("conflict", [False, True])
def test_queued_retry_before_log_open_only_defers_its_draw(
    old_pair,  # noqa: F811
    kind,
    conflict,
):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    work = online.Work(live.QUEUE / "work")
    assert work.put(kind, spec)
    unrelated = dict(read(paths["question"]), seed=987, stats={"credit": 1}, calls=[])
    write(live.QUEUE / "0" / paths["blind"].name, unrelated)
    index = {}
    [window], _ = _poll(gen, index)
    [item] = window["by_topic"].values()
    assert item["n"] == 1 and not item["teacher_recovered"]
    assert "pending" in index[mark]
    # The worker can claim, die and be reclaimed before opening its log.
    handle, _ = work.take(kind)
    with handle:
        assert _poll(gen, index) == ([], {})
    handle, _ = work.take(kind)
    with handle:
        retry = read(paths["blind"])
        if conflict:
            _retry_with_changed_outcome(retry)
        online._append_attempt(
            live.QUEUE / "4" / paths["blind"].name, retry, durable=False
        )
        assert not _poll(gen, index)[0]
        Path(handle.name).unlink()
    assert work.put(kind, dict(spec, dispatch_id="another-ticket"))
    result, _ = _poll(gen + 1, index)
    if conflict:
        assert not result and index[mark]["pending"]["blind"]["conflict"]
    else:
        [item] = result[0]["by_topic"].values()
        assert item["teacher_recovered"] == item["n"] == 1 and item["calls"] == 4
    assert _poll(gen + 1, index) == ([], {})


def test_late_cost_waits_for_idle_logs_without_rescoring(old_pair):  # noqa: F811
    spec, paths = old_pair
    gen = spec["gen"]
    index = {}
    assert _poll(gen, index)[0]
    plan = dict(read(paths["question"]), op="plan", stats={"tokens": 42, "calls": 1})
    write(live.QUEUE / "0" / paths["blind"].name, plan)
    with (live.QUEUE / "4" / paths["blind"].name).open("ab") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        assert not _poll(gen, index)[0]
        assert _poll(gen, index) == ([], {})
    [window], _ = _poll(gen, index)
    [item] = window["by_topic"].values()
    assert item["n"] == item["teacher_recovered"] == 0
    assert item["tokens"] == item["late_tokens"] == 42 and item["calls"] == 1
    assert _poll(gen, index) == ([], {})


def test_ticketed_only_scan_needs_no_legacy_checks(old_pair, monkeypatch):  # noqa: F811
    spec, paths = old_pair
    for path in paths.values():
        write(path, dict(read(path), dispatch_id="ticket"))
    for name in ("_outstanding_draws", "_unverified_logs"):
        monkeypatch.setattr(teacher_effect, name, lambda *a: pytest.fail("legacy scan"))
    [window], _ = _poll(spec["gen"], {})
    [item] = window["by_topic"].values()
    assert item["teacher_recovered"] == item["n"] == 1


@pytest.mark.parametrize("outcome", ["conflict", "identical", "interrupted"])
def test_invisible_claim_cannot_be_settled_by_an_idle_scan(
    old_pair,  # noqa: F811
    outcome,
):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    work = online.Work(live.QUEUE / "work")
    # Reproduce the pre-journal producer replacing a claimed inode. Both
    # handles are live. The first consumer's ACK detaches the second.
    job = work.root / "blind" / (digest(spec) + ".json")
    write(job, spec)
    first, _ = work.take("blind")
    with first:
        write(job, spec)
        second, _ = work.take("blind")
        job.unlink()
    index = {}
    with second:
        question = read(paths["question"])
        with paths["question"].open("ab") as log:
            log.write(
                (dumps(dict(question, time=question["time"] + 1)) + "\n").encode()
            )
        write(
            live.QUEUE / "0" / paths["blind"].name,
            dict(
                question, dispatch_id="new", source="new", stats={"credit": 1}, calls=[]
            ),
        )
        assert not list(work.root.glob("*/*.json"))
        # Direct queue readers have no shutdown proof by default. Several
        # identical snapshots and a generation rollover prove nothing.
        [window], _ = _poll(gen, index, legacy_writers_stopped=None)
        [item] = window["by_topic"].values()
        assert item["sources"] == ["new"] and item["calls"] == 0
        assert "done" not in index[mark]
        assert _poll(gen + 1, index, legacy_writers_stopped=False) == ([], {})
        if outcome != "interrupted":
            result = read(paths["blind"])
            if outcome == "conflict":
                _retry_with_changed_outcome(result)
            online._append_attempt(paths["blind"], result, durable=False)
            assert not _poll(gen + 1, index, legacy_writers_stopped=False)[0]
    # A real shutdown is sufficient, even if there is no further append.
    staged = _poll(gen + 1, index, commit=False)
    assert _poll(gen + 1, index) == staged
    if outcome == "conflict":
        assert not staged[0] and index[mark]["pending"]["blind"]["conflict"]
    else:
        [item] = staged[0][0]["by_topic"].values()
        assert item["teacher_recovered"] == item["n"] == 1
        assert item["calls"] == 4 and index[mark]["done"] == ["blind", "question"]
    assert _poll(gen + 1, index) == ([], {})
