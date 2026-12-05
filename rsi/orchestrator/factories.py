"""Named sets of stage implementations. The CLI picks one with `stage_set` / `--stages`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from rsi.orchestrator.config import ConfigError, RunConfig, StrategyStore
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import Stages
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry


@dataclass(frozen=True)
class Services:
    """What a stage implementation may be built from."""

    config: RunConfig
    registry: Registry
    artifacts: ArtifactStore
    strategies: StrategyStore
    lineage: Lineage


def _fake(sv: Services) -> Stages:
    from rsi.orchestrator.fakes import FakeScript, FakeStages

    return FakeStages(sv.artifacts, sv.strategies, FakeScript.from_env()).bundle()


def _real(sv: Services) -> Stages:
    # TODO(real stages): wire the implementations once rsi.analyze, rsi.curriculum, rsi.teacher,
    # rsi.verify (stage wrapper), rsi.select, rsi.train, rsi.eval (stage wrapper) and rsi.meta expose
    # callables matching rsi.orchestrator.stages. PROMOTE is ready: rsi.orchestrator.promoter.DecidePromoter.
    # Import them inside this function so that the orchestrator stays importable without them.
    raise NotImplementedError(
        "the 'real' stage set is not wired yet (see TODO in rsi/orchestrator/factories.py); "
        "use --stages fake for a dry run"
    )


STAGE_SETS: dict[str, Callable[[Services], Stages]] = {"fake": _fake, "real": _real}


def build_stages(name: str, services: Services) -> Stages:
    if name not in STAGE_SETS:
        raise ConfigError(f"unknown stage set {name!r}; available: {sorted(STAGE_SETS)}")
    return STAGE_SETS[name](services)
