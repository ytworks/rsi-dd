"""The existing code-task family (deduction / abduction / induction) behind the family interface.

Nothing is reimplemented: proposals go through ``rsi.curriculum.proposer.propose`` and answers
through ``rsi.curriculum.azr_tasks.verify``. The triple buffer is kept in ``<state_dir>/azr.json``.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rsi.curriculum import azr_tasks, proposer
from rsi.curriculum.families.base import (
    BaseFamily,
    FamilyBatch,
    FamilyState,
    make_record,
)
from rsi.curriculum.proposer import ProposerConfig, Reference, TripleBuffer
from rsi.store.schemas import InferenceConfig, Task, Verdict
from rsi.verify.sandbox import DEFAULT_LIMITS, SandboxLimits


def _ref_to_json(r: Reference) -> dict[str, Any]:
    return {"ref_id": r.ref_id, "program": r.program, "examples": [list(e) for e in r.examples],
            "description": r.description, "difficulty": r.difficulty}


def _ref_from_json(d: dict[str, Any]) -> Reference:
    return Reference(d["ref_id"], d["program"], tuple(tuple(e) for e in d["examples"]),
                     d.get("description", ""), d.get("difficulty"))


class AzrFamily(BaseFamily):
    name = "azr"
    domain = azr_tasks.DOMAIN
    kinds = azr_tasks.KINDS

    def __init__(self, config: ProposerConfig | None = None, limits: SandboxLimits = DEFAULT_LIMITS):
        """``config.inference`` and ``config.capability_hint`` are replaced by the arguments of ``propose``."""
        self.config = config or ProposerConfig()
        self.limits = limits

    # -- buffer --------------------------------------------------------------
    def load_buffer(self, state_dir: Path | str, *, before: tuple[int, int] | None = None) -> TripleBuffer:
        """The stored triple buffer; ``before=(gen, seed)`` gives the buffer that propose call saw."""
        state = FamilyState.load(state_dir, self.name)
        entries = state.entries if before is None else state.visible(*before)
        return TripleBuffer((_ref_from_json(e["ref"]) for e in entries), ngram=self.config.ngram)

    def add_references(self, state_dir: Path | str, refs: Iterable[Reference], *, gen: int = -1,
                       seed: int = 0) -> None:
        """Store references under the tag ``(gen, seed)``, replacing what that tag held. With a negative
        ``gen`` (the default) they are seed data that every propose call sees, e.g. starter programs."""
        state = FamilyState.load(state_dir, self.name)
        state.commit(gen, seed, [{"key": r.ref_id, "ref": _ref_to_json(r)} for r in refs])

    # -- interface -----------------------------------------------------------
    async def propose(self, client: Any, n_calls: int, *, gen: int, ckpt: str, seed: int, difficulty: float,
                      state_dir: Path, inference: InferenceConfig, capability_hint: str = "") -> FamilyBatch:
        state = FamilyState.load(state_dir, self.name)
        buffer = TripleBuffer((_ref_from_json(e["ref"]) for e in state.visible(gen, seed)), ngram=self.config.ngram)
        cfg = dataclasses.replace(self.config, inference=inference, capability_hint=capability_hint)
        batch = await proposer.propose(client, n_calls, gen=gen, ckpt=ckpt, seed=seed, buffer=buffer,
                                       difficulty=difficulty, config=cfg)
        state.commit(gen, seed, [{"key": r.ref_id, "ref": _ref_to_json(r)} for r in batch.references])
        records = [make_record(self.name, r.index, r.status, r.attempt, key=r.program_hash, redundancy=r.redundancy,
                               task_ids=r.task_ids, flags=r.flags) for r in batch.records]
        return FamilyBatch(list(batch.tasks), records, dict(batch.rejections), n_calls)

    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "") -> Verdict:
        return azr_tasks.verify(task, attempt_text, attempt_id=attempt_id, limits=self.limits)
