"""Checkpoint lineage on top of the registry.

`Checkpoint` records are immutable (the registry refuses a different record
under the same id), so a checkpoint is stored once with status `candidate` and
every later status change is a separate appended `LineageEvent`. The status
and the current promoted checkpoint of a track are obtained by replaying the
events in `seq` order:

    registered   the candidate exists
    promoted     it becomes the current checkpoint of its track
    rejected     it failed the gate; the current checkpoint does not change
    rolled_back  it was current and is withdrawn; the previously promoted
                 checkpoint becomes current again
"""
from __future__ import annotations

import fcntl
import os
import time
from contextlib import contextmanager
from enum import Enum

from rsi.store.registry import Registry
from rsi.store.schemas import Checkpoint, CkptStatus, Record, Track, content_hash


class LineageError(Exception):
    pass


class LineageEventKind(str, Enum):
    registered = "registered"
    promoted = "promoted"
    rejected = "rejected"
    rolled_back = "rolled_back"


_STATUS = {
    LineageEventKind.registered: CkptStatus.candidate,
    LineageEventKind.promoted: CkptStatus.promoted,
    LineageEventKind.rejected: CkptStatus.rejected,
    LineageEventKind.rolled_back: CkptStatus.rolled_back,
}


class LineageEvent(Record):
    event_id: str  # hash of (track, kind, ckpt_id, key); the same logical event is written once
    seq: int  # global order of events
    gen: int
    track: Track
    kind: LineageEventKind
    ckpt_id: str
    current_before: str | None
    current_after: str | None
    reason: str
    detail: dict[str, str] = {}
    ts: float


class Lineage:
    def __init__(self, registry: Registry):
        self.registry = registry
        self._lock_path = registry.root / ".lineage.lock"

    # ------------------------------------------------------------------ reads

    def events(self, track: Track | None = None) -> list[LineageEvent]:
        evs = sorted(self.registry.iter_records(LineageEvent), key=lambda e: e.seq)
        return [e for e in evs if track is None or e.track == track]

    def checkpoint(self, ckpt_id: str) -> Checkpoint:
        ck = self.registry.get(Checkpoint, ckpt_id)
        if ck is None:
            raise LineageError(f"unknown checkpoint {ckpt_id!r}")
        return ck

    def status(self, ckpt_id: str) -> CkptStatus | None:
        """Status after the last event about this checkpoint; None if it was never registered."""
        last = None
        for e in self.events():
            if e.ckpt_id == ckpt_id:
                last = _STATUS[e.kind]
        return last

    def promoted_history(self, track: Track) -> list[str]:
        """Promoted checkpoints still in force, oldest first; the last one is current."""
        stack: list[str] = []
        for e in self.events(track):
            if e.kind == LineageEventKind.promoted:
                stack.append(e.ckpt_id)
            elif e.kind == LineageEventKind.rolled_back:
                stack.remove(e.ckpt_id)
        return stack

    def current(self, track: Track) -> str | None:
        stack = self.promoted_history(track)
        return stack[-1] if stack else None

    def current_after(self, track: Track, gen: int) -> str | None:
        """The current checkpoint once the events of generations <= `gen` are applied: what
        generation `gen` left in force (its promotion, or its parent when it was rejected or
        produced no candidate; a later rollback of one of those generations included). Events of
        later generations are ignored, so the answer does not move when the lineage goes on."""
        stack: list[str] = []
        for e in self.events(track):
            if e.gen > gen:
                continue
            if e.kind == LineageEventKind.promoted:
                stack.append(e.ckpt_id)
            elif e.kind == LineageEventKind.rolled_back and e.ckpt_id in stack:
                stack.remove(e.ckpt_id)
        return stack[-1] if stack else None

    def parent(self, ckpt_id: str) -> str | None:
        return self.checkpoint(ckpt_id).parent_id

    def ancestors(self, ckpt_id: str) -> list[str]:
        """Parent, grandparent, ... up to the root."""
        out, cur = [], self.parent(ckpt_id)
        while cur is not None:
            out.append(cur)
            cur = self.parent(cur)
        return out

    def best_ancestor(self, ckpt_id: str) -> str:
        """The accuracy anchor for candidates trained from `ckpt_id` (PLAN §4.9, condition 4).

        Walks from `ckpt_id` towards the root and returns the first checkpoint that was not
        promoted through the efficiency branch. A main-branch promotion is significantly
        better than everything before it; an efficiency promotion is only non-inferior, so
        the anchor stays behind it and non-inferiority margins cannot stack.
        """
        branch = {e.ckpt_id: e.detail.get("branch", "main") for e in self.events()
                  if e.kind == LineageEventKind.promoted}
        for cid in [ckpt_id, *self.ancestors(ckpt_id)]:
            if branch.get(cid, "main") != "efficiency":
                return cid
        return ([ckpt_id, *self.ancestors(ckpt_id)])[-1]

    def consecutive_rejections(self, track: Track, before_gen: int | None = None) -> int:
        """Rejected generations since the last promotion, counting only generations < `before_gen`."""
        n = 0
        for e in self.events(track):
            if before_gen is not None and e.gen >= before_gen:
                continue
            if e.kind == LineageEventKind.promoted:
                n = 0
            elif e.kind == LineageEventKind.rejected:
                n += 1
        return n

    # ----------------------------------------------------------------- writes

    def register_candidate(self, ckpt: Checkpoint, gen: int, reason: str = "") -> bool:
        """Store the checkpoint and its `registered` event. Idempotent; returns True if new."""
        if ckpt.status != CkptStatus.candidate:
            raise LineageError("checkpoints are stored as candidates; status changes are lineage events")
        self.registry.put(ckpt, gen=gen)
        return self._append(LineageEventKind.registered, ckpt, gen, reason, key=gen) is not None

    def bootstrap(self, ckpt: Checkpoint, reason: str = "bootstrap", gen: int = 0) -> None:
        """Register a root checkpoint and make it current. Idempotent."""
        self.register_candidate(ckpt, gen, reason)
        if self.status(ckpt.ckpt_id) == CkptStatus.candidate:
            self.promote(ckpt.ckpt_id, gen, reason)

    def import_chain(self, source: "Lineage", ckpt_id: str, *, make_current: bool = False,
                     reason: str = "imported") -> list[str]:
        """Copy a checkpoint of another run's lineage and its ancestors into this one (returned,
        root first), so that a sub-run can train from it or use it in a role. The records are
        the source's, unchanged. With `make_current` the checkpoint also becomes the current one
        of its track, as `bootstrap` does for a root. Idempotent."""
        chain = [ckpt_id, *source.ancestors(ckpt_id)][::-1]
        for cid in chain:
            self.register_candidate(source.checkpoint(cid), 0, reason)
        if make_current and self.current(self.checkpoint(ckpt_id).track) != ckpt_id:
            self.promote(ckpt_id, 0, reason)
        return chain

    def promote(self, ckpt_id: str, gen: int, reason: str, branch: str = "main") -> None:
        ck = self.checkpoint(ckpt_id)
        with self._locked():
            if self._has(LineageEventKind.promoted, ck, gen):
                return
            self._require_candidate(ck)
            self._append(LineageEventKind.promoted, ck, gen, reason, key=gen, detail={"branch": branch},
                         current_after=ckpt_id, locked=True)

    def reject(self, ckpt_id: str, gen: int, reason: str) -> None:
        """Mark a candidate rejected. The current checkpoint (its parent) stays in force."""
        ck = self.checkpoint(ckpt_id)
        with self._locked():
            if self._has(LineageEventKind.rejected, ck, gen):
                return
            self._require_candidate(ck)
            self._append(LineageEventKind.rejected, ck, gen, reason, key=gen, locked=True)

    def rollback(self, track: Track, reason: str) -> str:
        """Withdraw the current checkpoint and return to the previously promoted one (returned)."""
        if not reason.strip():
            raise LineageError("a rollback needs a reason")
        with self._locked():
            stack = self.promoted_history(track)
            if len(stack) < 2:
                raise LineageError(f"track {track.value}: no earlier promoted checkpoint to roll back to")
            cur, prev = stack[-1], stack[-2]
            gen = next(e.gen for e in self.events(track) if e.ckpt_id == cur)
            self._append(LineageEventKind.rolled_back, self.checkpoint(cur), gen, reason,
                         key=f"seq{len(self.events())}", current_after=prev, locked=True)
            return prev

    # -------------------------------------------------------------- internals

    def _require_candidate(self, ck: Checkpoint) -> None:
        st = self.status(ck.ckpt_id)
        if st != CkptStatus.candidate:
            raise LineageError(f"checkpoint {ck.ckpt_id!r} is {st.value if st else 'not registered'}, not a candidate")

    @staticmethod
    def _event_id(kind: LineageEventKind, ck: Checkpoint, key) -> str:
        return content_hash([ck.track.value, kind.value, ck.ckpt_id, key])

    def _has(self, kind: LineageEventKind, ck: Checkpoint, key) -> bool:
        eid = self._event_id(kind, ck, key)
        return any(e.event_id == eid for e in self.events(ck.track))

    def _append(self, kind, ck: Checkpoint, gen: int, reason: str, *, key, detail=None,
                current_after: str | None = None, locked: bool = False) -> LineageEvent | None:
        if not locked:
            with self._locked():
                return self._append(kind, ck, gen, reason, key=key, detail=detail,
                                    current_after=current_after, locked=True)
        if self._has(kind, ck, key):
            return None
        before = self.current(ck.track)
        ev = LineageEvent(
            event_id=self._event_id(kind, ck, key), seq=len(self.events()), gen=gen, track=ck.track, kind=kind,
            ckpt_id=ck.ckpt_id, current_before=before,
            current_after=current_after if current_after is not None else before,
            reason=reason, detail=detail or {}, ts=time.time(),
        )
        self.registry.put(ev, gen=gen)
        return ev

    @contextmanager
    def _locked(self):
        fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)
