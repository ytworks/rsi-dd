"""Legacy observations must survive a log swap while a reader is excluded."""

import fcntl
import os
from contextlib import closing

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_attempt_replay import (
    _poll,
    _retry_with_changed_outcome,
    engine,  # noqa: F401
    old_pair,  # noqa: F401
    system,  # noqa: F401
)

from rsi.continuous.ledger import Ledger
from rsi.medchem import live, teacher_effect
from rsi.medchem.common import digest, dumps, read, write


def _step(db, gen, *, commit=True):
    ledger = Ledger(db, "test", {})
    with closing(ledger.db):
        delta = {}
        rows = teacher_effect.observations_since(
            live.QUEUE,
            [],
            gen,
            ledger=ledger,
            updates=delta,
            legacy_writers_stopped=True,
        )
        if delta:
            state = ledger.state()
            step = state["step"] + 1
            batch = {
                "step": step,
                "generation": state["completed"] + 1,
                "parent": state["latest"],
                "key": str(step),
                "recipe": {},
                "cursor": {},
                "used": [],
                "observation_delta": delta,
            }
            ledger.reserve(batch)
            if commit:
                ledger.commit(batch, {"step": step, "loss": 1}, 1)
            else:
                ledger.abandon("interrupted")
        return rows, delta


@pytest.mark.parametrize("extra", [0, 41], ids=["same_size", "larger"])
@pytest.mark.parametrize("replacement", ["before_release", "after_release", "in_place"])
def test_busy_unread_log_cannot_transfer_offset_across_restart(
    old_pair,  # noqa: F811
    tmp_path,
    extra,
    replacement,
):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    db = tmp_path / "ledger.db"
    peer = live.QUEUE / "4" / paths["blind"].name
    key = "file:4/" + peer.name
    retry = _retry_with_changed_outcome(read(paths["blind"]))
    # Commit the cursor before the student and teacher logs are visible.
    for path in paths.values():
        path.rename(path.with_suffix(".saved"))
    peer.write_bytes(b"x" * (len(dumps(retry).encode()) - extra) + b"\n")
    offset = peer.stat().st_size
    rows, delta = _step(db, gen)
    assert not rows and delta[key] == offset
    for path in paths.values():
        path.with_suffix(".saved").rename(path)
    with peer.open("ab", buffering=0) as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        writer.write(b"partial")
        staged = _step(db, gen, commit=False)
        assert not staged[0] and staged[1][mark]["pending"]
        assert _step(db, gen) == staged
        assert _step(db, gen) == ([], {})
        if replacement == "before_release":
            write(peer, retry)
    if replacement == "after_release":
        write(peer, retry)
    elif replacement == "in_place":
        peer.write_text(dumps(retry) + "\n")
    assert peer.stat().st_size == offset + extra
    for path in paths.values():
        path.unlink()
    rows, delta = _step(db, gen + 1)
    assert not rows and delta[mark]["pending"]["blind"]["conflict"]
    assert _step(db, gen + 1) == ([], {})


@pytest.mark.parametrize("legacy", [False, True])
def test_replaced_file_at_open_and_unbound_legacy_offset(
    old_pair,  # noqa: F811
    monkeypatch,
    legacy,
):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    peer = live.QUEUE / "4" / paths["blind"].name
    key = "file:4/" + peer.name
    retry = _retry_with_changed_outcome(read(paths["blind"]))
    for path in paths.values():
        path.rename(path.with_suffix(".saved"))
    peer.write_bytes(b"broken\n")
    index = {}
    assert not _poll(gen, index)[0]
    if legacy:
        # Older ledgers persisted offsets without a matching file identity.
        index = {key: index[key], "boundary-v1:" + key: 3}
    for path in paths.values():
        path.with_suffix(".saved").rename(path)
    with peer.open("ab") as writer:
        writer.write(b"partial")
    stat = type(peer).stat

    def replace_after_stat(path, *args, **kwargs):
        info = stat(path, *args, **kwargs)
        if path == peer:
            monkeypatch.setattr(type(peer), "stat", stat)
            write(peer, retry)
        return info

    monkeypatch.setattr(type(peer), "stat", replace_after_stat)
    assert not _poll(gen, index)[0]
    assert index[mark]["pending"]["blind"]["conflict"]
    assert _poll(gen, index) == ([], {})


def test_trusted_cursors_only_read_new_complete_records(
    old_pair,  # noqa: F811
    monkeypatch,
):
    spec, paths = old_pair
    gen = spec["gen"]
    index = {}
    assert _poll(gen, index)[0]
    lines = []
    read_attempt = teacher_effect.read_attempt

    def capture(line, *args, **kwargs):
        lines.append(line)
        return read_attempt(line, *args, **kwargs)

    monkeypatch.setattr(teacher_effect, "read_attempt", capture)
    assert _poll(gen, index) == ([], {})
    retry = paths["blind"].read_bytes()
    with paths["blind"].open("ab") as writer:
        writer.write(retry)
    assert not _poll(gen, index)[0]  # already credited
    assert _poll(gen, index) == ([], {})
    assert lines == [retry]
    lines.clear()
    with paths["blind"].open("ab") as writer:
        writer.write(retry[:-1])
    assert not _poll(gen, index)[0]
    # A partial tail is outside the witness. No old JSON is re-parsed when
    # its newline arrives, nor does an unchanged tail need a second scan.
    with monkeypatch.context() as patch:
        patch.setattr(
            teacher_effect, "_verified_prefix", lambda *args: pytest.fail("rescanned")
        )
        assert _poll(gen, index) == ([], {})
    with paths["blind"].open("ab") as writer:
        writer.write(b"\n")
    assert not _poll(gen, index)[0]  # already credited
    assert _poll(gen, index) == ([], {})
    assert lines == [retry]


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("rewrite", ["longer", "same_boundaries", "restored_mtime"])
def test_same_inode_restore_before_either_half_is_visible(
    old_pair,  # noqa: F811
    tmp_path,
    busy,
    rewrite,
):
    spec, paths = old_pair
    gen = spec["gen"]
    mark = digest([gen, spec["source"], spec["seed"]])
    peer = live.QUEUE / "4" / paths["blind"].name
    retry = (dumps(_retry_with_changed_outcome(read(paths["blind"]))) + "\n").encode()
    db = tmp_path / "restore.db"
    for path in paths.values():
        path.rename(path.with_suffix(".saved"))
    # Middle-only corruption can preserve the first and last megabyte,
    # every old newline and even the previous file size and modification time.
    if rewrite == "longer":
        before, after = b"x" * (len(retry) - 42) + b"\n", retry
    else:
        pad = b"x" * (1 << 20) + b"\n"
        before = pad + b"x" * (len(retry) - 1) + b"\n" + pad
        after = pad + retry + pad
        if rewrite == "same_boundaries":
            after += b"new bytes\n"
    peer.write_bytes(before)
    stat = peer.stat()
    assert not _step(db, gen)[0]
    with peer.open("r+b", buffering=0) as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        if busy:
            writer.seek(0, os.SEEK_END)
            writer.write(b"partial")
            assert _step(db, gen) == ([], {})
        writer.seek(0)
        writer.write(after)
        writer.truncate()
    if rewrite == "restored_mtime":
        os.utime(peer, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert peer.stat().st_ino == stat.st_ino
    for path in paths.values():
        path.with_suffix(".saved").rename(path)
    staged = _step(db, gen + 1, commit=False)
    rows, delta = _step(db, gen + 1)
    assert (rows, delta) == staged
    assert not rows and delta[mark]["pending"]["blind"]["conflict"]
    assert _step(db, gen + 1) == ([], {})
