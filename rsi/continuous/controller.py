"""Step and generation boundaries independent of rollout, serving and scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class DomainProvider(Protocol):
    def reserve(self, state: dict, excluded: set[str]) -> dict: ...
    def update(self, reservation: dict) -> dict: ...
    def recover(self, reservation: dict) -> dict | None: ...


def end_generation(completed, count):
    if count is None:
        return None
    if type(count) is not int or count < 1:
        raise ValueError("GENS must be a positive integer")
    return completed + count


def steps_for(generation, cfg):
    n, first, limit = (
        cfg[k] for k in ("batch_size", "initial_examples", "max_examples")
    )
    if generation < 1 or not 0 < n <= first <= limit or first % n or limit % n:
        raise ValueError("invalid generation or batch size")
    return min(limit, first << min(generation - 1, limit.bit_length())) // n


@dataclass
class RunController:
    ledger: object
    provider: DomainProvider
    cfg: dict

    def tick(self, stopped, excluded=frozenset()):
        """A prepared batch survives a crash. Renamed weights win over replay."""
        state = self.ledger.state()
        if stopped() or state["completed"] == state["target"]:
            return None
        batch = self.ledger.pending()
        replay = batch is not None
        if not batch:
            batch = self.provider.reserve(state, excluded)
            if stopped():
                return None
            self.ledger.reserve(batch)
        result = self.provider.recover(batch)
        if result is None:
            result = self.provider.update(batch)
        limit = steps_for(state["completed"] + 1, self.cfg)
        if replay and (
            "observation_delta" in batch
            or (batch["recipe"].get("learning_v3") and batch.get("history"))
        ):
            # A checkpoint binds the original examples, but worker events
            # may have arrived between reservation and recovery. Never use
            # speculative scores as the starting point for their replay.
            refresh = getattr(self.provider, "refresh_observations", None)
            observations = refresh(state, batch) if refresh else (state["history"], {})
            return self.ledger.commit(batch, result, limit, observations=observations)
        return self.ledger.commit(batch, result, limit)
