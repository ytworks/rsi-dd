"""Accounting-only recovery of complete legacy events after torn writes."""

import fcntl
import json
from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_online import system  # noqa: F401
from test_rollout_history import _native, engine  # noqa: F401
from test_verified_experience import reply

from rsi.continuous.ledger import Ledger
from rsi.medchem import blind, live, teacher, teacher_effect
from rsi.medchem.common import digest, dumps, read, write
from scripts.continuous_audit import _attempts

_TORN = b'{"actual":"interrupted\xe6'


def _replay(spec, monkeypatch, path):
    """A v1 boundary pass skipped the damaged row, advancing past its bytes."""
    (live.QUEUE.parent / "incoming").symlink_to(live.QUEUE, target_is_directory=True)
    index = {}

    def collect():
        updates = {}
        blocks = teacher_effect.observations_since(
            live.QUEUE,
            [],
            spec["gen"],
            ledger=SimpleNamespace(observation=index.get),
            updates=updates,
            legacy_writers_stopped=True,
        )
        index.update(updates)
        return [item for b in blocks for item in b["by_topic"].values()]

    with monkeypatch.context() as m:

        def old(line, *args, **kwargs):
            return json.loads(line), False

        m.setattr(teacher_effect, "read_attempt", old)
        original = collect()
    location = "file:" + str(path.relative_to(live.QUEUE))
    assert index[location] == path.stat().st_size
    for key in index:
        if key.startswith("boundary-v1:"):
            index[key] = True
    raw = path.read_bytes()
    imported = collect()
    assert not collect() and path.read_bytes() == raw
    assert index[location] == len(raw)
    errors = Counter()
    attempts = list(_attempts(live.QUEUE.parent, spec["gen"], errors))
    return original, imported, attempts, errors


@pytest.mark.parametrize("kind", ["plan", "single"])
@pytest.mark.parametrize("damage", [None, "cost", "identity"])
def test_journal_without_delivery_for_this_operation(
    engine,  # noqa: F811
    monkeypatch,
    kind,
    damage,
):
    planner, helper, student, *_ = engine.workers
    spec = (
        _native(seed=102, planned=True, mode="planner")
        if kind == "plan"
        else dict(_native(), score=0.9)
    )
    task = teacher.build(spec, engine.records[0], "M0")

    def infer(select, query, *, follow_latest):
        assert not query[2] and set(query[0].verifier_spec) == {"draw", "style"}
        answer = (
            '{"target":0,"variant":1,"difficulty":1}'
            if query[0].kind == "medchem_plan"
            else dumps(task.verifier_spec["expected"])
            if kind == "single"
            else "{}"
        )
        return select(), reply(answer, "original")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    if kind == "plan":
        planner.solve("plan", spec)
        handle, queued = student.work.take("question")
        student.solve("question", queued, handle)
        handle, queued = helper.work.take("blind")
        helper.solve("blind", queued, handle)
        path = planner.directory
    else:
        student.solve("question", spec)
        path = student.directory
    path = path / f"attempts-{spec['gen']:09}.jsonl"
    event = read(path)
    if damage == "cost":
        event["calls"][0]["tokens"] += 1
        event["stats"]["tokens"] += 1
    if damage == "identity":
        event["first_hash"] = digest("another draw")
    path.write_bytes(_TORN + (dumps(event) + "\n").encode())

    original, imported, audit, errors = _replay(spec, monkeypatch, path)
    if damage:
        assert not imported and errors == {"incomplete_attempt": 1}
        return
    assert errors == {"recovered_after_incomplete_attempt": 1}
    [item] = imported
    assert item["calls"] == 1 and item["tokens"] == event["stats"]["tokens"]
    if kind == "plan":
        assert original[0]["n"] == 1 and item["n"] == 0
        assert item["late_tokens"] == item["tokens"]
        assert item["routing"][0]["role"] == "curriculum"
        assert len(audit) == 3
    else:
        assert not original and len(audit) == 1
        assert item["n"] == item["first_primary"] == 1
        assert item["teacher_attempted"] == 0


@pytest.fixture
def old_pair(engine, monkeypatch):  # noqa: F811
    _, helper, student, *_ = engine.workers
    spec = _native()
    task = teacher.build(spec, engine.records[0], "M0")
    truth = dumps(task.verifier_spec["expected"])
    winning = blind.draw_seed(spec["seed"], 1)

    def infer(select, query, *, follow_latest):
        return select(), reply(truth if query[1] == winning else "{}", "original")

    monkeypatch.setattr(engine.pool, "ask_one", infer)
    student.solve("question", spec)
    handle, queued = helper.work.take("blind")
    assert helper.solve("blind", queued, handle)["independent_recovered"] == 1
    # Encode the f33d792 event schema. This generation had neither the
    # dispatch journal nor the two dispatch fields in its audit records.
    (live.QUEUE / "rollouts").rename(live.QUEUE / "unavailable")
    paths = {}
    for worker in (student, helper):
        path = worker.directory / f"attempts-{spec['gen']:09}.jsonl"
        event = read(path)
        event.pop("dispatch_id")
        event.pop("first_hash")
        event["attempt_id"] = digest(
            [spec["gen"], spec["source"], spec["seed"], event["op"]]
        )
        write(path, event)
        paths[event["op"]] = path
    return spec, paths


@pytest.mark.parametrize("damaged", ["question", "blind", "both"])
@pytest.mark.parametrize(
    "mismatch", [None, "student", "task", "seed", "credit", "conflict"]
)
def test_pre_journal_pair_requires_matching_jobs(
    old_pair, monkeypatch, damaged, mismatch
):
    spec, paths = old_pair
    for op, path in paths.items():
        event = read(path)
        if op == "blind":
            if mismatch == "student":
                event["student"] = digest("different")
            if mismatch == "task":
                for call in event["calls"]:
                    call["task_id"] = digest("different")
            if mismatch == "seed":
                event["calls"][0]["seed"] += 1
            if mismatch == "credit":
                event["stats"]["blind_student_passed"] = 1
        write(path, event)
        if damaged in (event["op"], "both"):
            path.write_bytes(_TORN + path.read_bytes())
            fused = path
        if mismatch == "conflict" and op == "blind":
            event["stats"]["tokens"] += 1
            event["calls"][0]["tokens"] += 1
            with path.open("ab") as out:
                out.write(_TORN + (dumps(event) + "\n").encode())

    original, imported, audit, errors = _replay(spec, monkeypatch, fused)
    assert not original
    affected = (2 if damaged == "both" else 1) + int(mismatch == "conflict")
    if mismatch:
        assert not imported and errors == {"incomplete_attempt": affected}
        return
    [item] = imported
    assert item["n"] == item["teacher_recovered"] == 1
    assert item["first_primary"] == 0 and item["calls"] == 4
    assert len(audit) == 2 and errors == {
        "recovered_after_incomplete_attempt": affected
    }


@pytest.mark.parametrize("first", ["question", "blind"])
@pytest.mark.parametrize("fused", ["question", "blind", "both"])
@pytest.mark.parametrize("upgrade", [False, True])
def test_delayed_legacy_proof_survives_commit_restart_and_archival(
    old_pair, tmp_path, first, fused, upgrade
):
    spec, paths = old_pair
    generation = spec["gen"]
    early = paths[first]
    late = paths["question" if first == "blind" else "blind"]
    tokens = sum(read(path)["stats"]["tokens"] for path in paths.values())
    for op, path in paths.items():
        if fused in (op, "both"):
            path.write_bytes(_TORN + path.read_bytes())
    remaining = late.read_bytes()
    late.write_bytes(remaining[:-1])  # the last newline has not landed
    db = tmp_path / "ledger.db"
    location = "file:" + str(early.relative_to(live.QUEUE))
    boundary = "boundary-v1:" + location
    mark = digest([generation, spec["source"], spec["seed"]])

    def collect(when, commit=True):
        ledger = Ledger(db, "id", {})
        updates = {}
        try:
            windows = teacher_effect.observations_since(
                live.QUEUE,
                [],
                when,
                ledger=ledger,
                updates=updates,
                legacy_writers_stopped=True,
            )
            if updates:
                state = ledger.state()
                step = state["step"] + 1
                batch = {
                    "step": step,
                    "generation": state["completed"] + 1,
                    "key": str(step),
                    "parent": state["latest"],
                    "cursor": {},
                    "recipe": {},
                    "used": [],
                    "observation_delta": updates,
                }
                ledger.reserve(batch)
                if commit:
                    ledger.commit(batch, {"step": step, "loss": 1}, 1)
                else:
                    ledger.abandon("interrupted")
            return windows, updates
        finally:
            ledger.db.close()

    if upgrade:
        # A v2 cursor skipped a fused line or retained only the summary of
        # a clean one. Neither receipt included a pair proof.
        _, previous = collect(generation, commit=False)
        previous[boundary] = 2
        if fused in (first, "both"):
            previous.pop(mark)
        else:
            previous[mark]["pending"][first].pop("proof")
        ledger = Ledger(db, "id", {})
        with ledger.db:
            ledger.db.executemany(
                "INSERT INTO observation_index VALUES(?,?)",
                [(k, dumps(v)) for k, v in previous.items()],
            )
        ledger.db.close()
    windows, staged = collect(generation)
    assert not windows and staged[location] == early.stat().st_size
    assert staged[boundary] == 3 and staged[mark]["pending"][first]["proof"]
    assert "original" not in dumps(staged)
    early.unlink()  # the committed proof alone must be sufficient
    assert not collect(generation + 1)[0]
    late.write_bytes(remaining)
    interrupted = collect(generation + 12, commit=False)
    windows, updates = collect(generation + 12)
    assert (windows, updates) == interrupted
    [item] = windows[0]["by_topic"].values()
    assert item["n"] == item["teacher_recovered"] == 1
    assert (item["calls"], item["tokens"]) == (4, tokens)
    assert updates[mark]["done"] == ["blind", "question"]
    assert collect(generation + 13) == ([], {})
    with late.open("ab") as src:
        src.write(remaining)
    assert not collect(generation + 14)[0]


@pytest.mark.parametrize("mismatch", ["task", "cost", "none"])
def test_unresolved_suffix_does_not_block_newer_rows_or_accept_conflicts(
    old_pair, mismatch
):
    spec, paths = old_pair
    question, teacher_path = paths["question"], paths["blind"]
    original = read(question)
    later = teacher_path.read_bytes()
    teacher_path.unlink()
    # The first receipt is pending. Other, unrelated rows must still advance.
    unrelated = dict(original, seed=987, stats={"credit": 0.7}, calls=[])
    question.write_bytes(
        _TORN + question.read_bytes() + b"broken\n" + (dumps(unrelated) + "\n").encode()
    )
    [window] = teacher_effect.observations_since(
        live.QUEUE, [], spec["gen"], legacy_writers_stopped=True
    )
    [item] = window["by_topic"].values()
    assert item["n"] == 1 and item["first_primary"] == 0.7
    assert item["tokens"] == item["teacher_recovered"] == 0
    history = json.loads(dumps([window]))
    if mismatch == "task":
        helper = json.loads(later)
        for call in helper["calls"]:
            call["task_id"] = digest("unrelated")
        later = (dumps(helper) + "\n").encode()
    if mismatch == "cost":
        original["calls"][0]["tokens"] += 1
        original["stats"]["tokens"] += 1
    with question.open("ab") as handle:
        handle.write(_TORN + (dumps(original) + "\n").encode())
    teacher_path.write_bytes(later)
    result = teacher_effect.observations_since(
        live.QUEUE, history, spec["gen"] + 1, legacy_writers_stopped=True
    )
    if mismatch != "none":
        assert not result
    else:
        [item] = result[0]["by_topic"].values()
        assert item["teacher_recovered"] == item["n"] == 1
        assert item["calls"] == 4


@pytest.mark.parametrize("first", ["question", "blind"])
@pytest.mark.parametrize("conflict", [True, False])
@pytest.mark.parametrize("clock_delta", [-1, 1])
def test_v2_pending_clean_receipt_and_same_operation_fused_retry(
    old_pair, first, conflict, clock_delta
):
    spec, paths = old_pair
    early = paths[first]
    late = paths["blind" if first == "question" else "question"]
    remaining = late.read_bytes()
    late.unlink()
    index = {}

    def collect():
        updates = {}
        windows = teacher_effect.observations_since(
            live.QUEUE,
            [],
            spec["gen"],
            ledger=SimpleNamespace(observation=index.get),
            updates=updates,
            legacy_writers_stopped=True,
        )
        index.update(updates)
        return windows

    assert not collect()
    mark = digest([spec["gen"], spec["source"], spec["seed"]])
    index[mark]["pending"][first].pop("proof")
    index["boundary-v1:file:" + str(early.relative_to(live.QUEUE))] = 2
    retry = read(early)
    retry["time"] += clock_delta
    if conflict:
        retry["calls"][0]["tokens"] += 1
        retry["stats"]["tokens"] += 1
    with early.open("ab") as handle:
        handle.write(_TORN + (dumps(retry) + "\n").encode())
    late.write_bytes(remaining)
    windows = collect()
    if conflict:
        assert not windows and index[mark]["pending"][first]["conflict"]
    else:
        [item] = windows[0]["by_topic"].values()
        assert item["teacher_recovered"] == item["n"] == 1
        assert item["calls"] == 4
    assert not collect()


def _retry_with_changed_outcome(event):
    assert event["op"] == "blind" and event["stats"]["independent_recovered"] == 1
    event["stats"].update(
        independent_recovered=0,
        independent_student_recovered=0,
        all_failed=1,
        blind_recovered=0,
    )
    return event


def _poll(generation, index, *, commit=True, legacy_writers_stopped=True):
    """Replay archived attempts, with no old worker unless explicitly simulated."""
    delta = {}
    result = teacher_effect.observations_since(
        live.QUEUE,
        [],
        generation,
        ledger=SimpleNamespace(observation=index.get),
        updates=delta,
        legacy_writers_stopped=legacy_writers_stopped,
    )
    if commit:
        index.update(json.loads(dumps(delta)))
    return result, delta


@pytest.mark.parametrize("locked", ["0", "4"])
@pytest.mark.parametrize("torn", ["question", "blind", "retry", "none"])
@pytest.mark.parametrize("prior_read", [False, True])
def test_unread_conflict_cannot_seal_a_legacy_success(
    old_pair, locked, torn, prior_read
):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    retry = live.QUEUE / locked / paths["blind"].name
    write(retry, _retry_with_changed_outcome(read(paths["blind"])))
    if torn != "none":
        path = retry if torn == "retry" else paths[torn]
        path.write_bytes(_TORN + path.read_bytes())
    index = {}
    if prior_read:
        # A previous pass advanced the cursor on an unrecognized torn retry.
        name = "file:" + str(retry.relative_to(live.QUEUE))
        index[name] = retry.stat().st_size
        index["boundary-v1:" + name] = 2
    with retry.open("rb") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        assert not _poll(gen, index)[0]
        assert set(index[mark]["pending"]) == {"question", "blind"}
        assert _poll(gen, index) == ([], {})
    # On restart both original halves can be archived. The late conflict
    # alone must be enough to prevent charging costs or a teacher success.
    for path in paths.values():
        path.unlink()
    result, staged = _poll(gen + 1, index, commit=False)
    assert not result and staged[mark]["pending"]["blind"]["conflict"]
    assert _poll(gen + 1, index) == (result, staged)
    assert _poll(gen + 1, index) == ([], {})
    assert "done" not in index[mark]


@pytest.mark.parametrize("peer", ["unrelated", "identical", "archived", "incomplete"])
def test_unlock_rechecks_pending_pair_and_allows_independent_progress(old_pair, peer):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    question = read(paths["question"])
    paths["question"].write_bytes(_TORN + paths["question"].read_bytes())
    busy = live.QUEUE / "4" / paths["blind"].name
    if peer == "identical":
        busy.write_bytes(paths["blind"].read_bytes())
    elif peer == "incomplete":
        busy.write_bytes(b'{"actual":')
    else:
        busy.write_bytes(b"broken\n")

    # A different generation's training observation and a current journaled
    # event in the contested generation may still be counted immediately.
    other = dict(question, source="other", stats={"credit": 1}, calls=[])
    write(live.QUEUE / "0" / f"attempts-{gen - 1:09d}.jsonl", other)
    write(
        live.QUEUE / "0" / busy.name,
        dict(other, dispatch_id="ticket", source="ticketed"),
    )
    index = {}
    with busy.open("rb") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        first, changes = _poll(gen, index, commit=False)
        assert _poll(gen, index) == (first, changes)
        [stats] = first[0]["by_topic"].values()
        assert stats["sources"] == ["other", "ticketed"] and stats["n"] == 2
        assert "pending" in index[mark]
        assert _poll(gen, index) == ([], {})

    for path in paths.values():
        path.unlink()
    if peer == "archived":
        moved = busy.rename(busy.with_suffix(".archived"))
        assert _poll(gen, index) == ([], {})
        moved.rename(busy)
    [window], changes = _poll(gen + 2, index)
    [stats] = window["by_topic"].values()
    assert stats["sources"] == [spec["source"]]
    assert stats["n"] == stats["teacher_recovered"] == 1
    assert stats["calls"] == 4 and changes[mark]["done"] == ["blind", "question"]
    assert _poll(gen + 2, index) == ([], {})


@pytest.mark.parametrize("new_file", [False, True])
def test_unseen_retry_published_during_generation_scan(old_pair, monkeypatch, new_file):
    spec, paths = old_pair
    generation = spec["gen"]
    mark = digest([generation, spec["source"], spec["seed"]])
    paths["question"].write_bytes(_TORN + paths["question"].read_bytes())
    retry = live.QUEUE / "0" / paths["blind"].name
    if not new_file:
        retry.write_bytes(b"broken\n")
    conflict = _retry_with_changed_outcome(read(paths["blind"]))
    read_attempt = teacher_effect.read_attempt

    def interleave(*args, **kwargs):
        event, fused = read_attempt(*args, **kwargs)
        if event and event["op"] == "question":
            with retry.open("ab") as out:
                out.write((dumps(conflict) + "\n").encode())
        return event, fused

    index = {}
    with monkeypatch.context() as patch:
        patch.setattr(teacher_effect, "read_attempt", interleave)
        assert not _poll(generation, index)[0]
    assert "pending" in index[mark]
    assert not _poll(generation, index)[0]
    assert index[mark]["pending"]["blind"]["conflict"]
    assert _poll(generation, index) == ([], {})
