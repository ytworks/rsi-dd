"""GPU-second and token budgets per generation and per stage, with a hard stop.

A stage announces spending before it happens (`StageBudget.charge`). The charge
is refused with `BudgetExceeded` when it would pass either the stage allotment
of this execution or what is left of the generation budget. Accepted charges
are appended to a ledger file, so spending of an execution that later crashed
still counts against the generation.

Spending that has already happened - a model response that came back - is not
announced but settled (`StageBudget.settle`): it is entered in the ledger whatever
the limits say, then `BudgetExceeded` is raised if a limit is now passed. A
settlement may carry a key (the attempt id of a stored response); a key is entered
once per generation, so a response that is reused later is never charged twice,
and `StageBudget.settled` tells whether a stored response still has to be charged
(a process that stored it and stopped before settling, or code from before keys).

An execution of a stage is (state, input hash). Its allotment covers every process
that works on it: what earlier processes of the same execution spent (a crash and
a rerun, a hand-over between containers) is read from the ledger and counts against
the stage limit; an execution whose earlier processes already passed the stage limit
is not started again with the same limit (`GenerationBudget.open`).

Ledger lines written by this version carry `"v": 2`. In a generation whose ledger
holds older lines, stored responses cannot be told settled or not; they are taken
as settled (the behaviour of the code that wrote them).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

_EPS = 1e-9


class Allotment(BaseModel):
    """Limits; None means unlimited."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    gpu_s: float | None = Field(default=None, ge=0)
    tokens: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class Usage:
    gpu_s: float = 0.0
    tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.gpu_s + other.gpu_s, self.tokens + other.tokens)


class BudgetExceeded(Exception):
    def __init__(self, scope: str, resource: str, limit: float, spent: float, requested: float):
        self.scope, self.resource, self.limit, self.spent, self.requested = scope, resource, limit, spent, requested
        super().__init__(
            f"{scope} budget exceeded: {resource} limit {limit:g}, already spent {spent:g}, requested {requested:g}"
        )


LEDGER_VERSION = 2  # lines with settlement keys; older lines have no "v"


class BudgetLedger:
    """Append-only JSONL of accepted charges and settled spending for one generation."""

    def __init__(self, path: Path):
        self.path = path

    def append(self, state: str, input_hash: str, usage: Usage, key: str | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = {"ts": time.time(), "state": state, "input_hash": input_hash, "gpu_s": usage.gpu_s,
                "tokens": usage.tokens, "v": LEDGER_VERSION}
        if key is not None:
            line["key"] = key
        with open(self.path, "a+b") as f:
            if f.tell() > 0:  # a crash can leave an unterminated last line; do not glue onto it
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write((json.dumps(line) + "\n").encode())

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:  # last line cut off by a crash
                continue
        return out

    def total(self) -> Usage:
        return sum((Usage(e["gpu_s"], e["tokens"]) for e in self.entries()), Usage())

    def by_state(self) -> dict[str, Usage]:
        out: dict[str, Usage] = {}
        for e in self.entries():
            out[e["state"]] = out.get(e["state"], Usage()) + Usage(e["gpu_s"], e["tokens"])
        return out


class StageBudget:
    """Budget of one stage execution. `spent` is what this process charged and settled;
    `stage_spent` is what earlier processes of the same execution did (from the ledger)."""

    def __init__(self, state: str, input_hash: str, stage: Allotment, generation: Allotment,
                 generation_spent: Usage, ledger: BudgetLedger | None, *, stage_spent: Usage = Usage(),
                 keys: set[str] | None = None, legacy: bool = False):
        self.state, self.input_hash = state, input_hash
        self._stage, self._gen, self._gen_spent0, self._ledger = stage, generation, generation_spent, ledger
        self.stage_spent = stage_spent
        self._keys = set(keys or ())
        self._legacy = legacy
        self.spent = Usage()

    def _limits(self):
        g = self._gen_spent0 + self.spent
        s = self.stage_spent + self.spent
        yield f"stage {self.state}", "gpu_s", self._stage.gpu_s, s.gpu_s
        yield f"stage {self.state}", "tokens", self._stage.tokens, s.tokens
        yield "generation", "gpu_s", self._gen.gpu_s, g.gpu_s
        yield "generation", "tokens", self._gen.tokens, g.tokens

    def check(self, *, gpu_s: float = 0.0, tokens: int = 0) -> None:
        """Raise `BudgetExceeded` if spending this much more would pass a limit."""
        if gpu_s < 0 or tokens < 0:
            raise ValueError("charges must be non-negative")
        req = {"gpu_s": gpu_s, "tokens": tokens}
        for scope, resource, limit, spent in self._limits():
            if limit is not None and spent + req[resource] > limit + _EPS:
                raise BudgetExceeded(scope, resource, limit, spent, req[resource])

    def charge(self, *, gpu_s: float = 0.0, tokens: int = 0) -> None:
        """Reserve spending. Call before the work is started; nothing is recorded if it is refused."""
        self.check(gpu_s=gpu_s, tokens=tokens)
        use = Usage(gpu_s, tokens)
        if self._ledger is not None and (gpu_s or tokens):
            self._ledger.append(self.state, self.input_hash, use)
        self.spent = self.spent + use

    def settled(self, key: str) -> bool:
        """Whether the spending of a stored response, entered under `key`, is in the ledger, i.e.
        whether reusing the response is free. Also true without a ledger (a replay writes none) and
        in a generation whose ledger was begun by code without keys (see the module docstring)."""
        return self._ledger is None or self._legacy or key in self._keys

    def settle(self, key: str | None = None, *, gpu_s: float = 0.0, tokens: int = 0) -> None:
        """Enter spending that has already happened, whatever the limits say; then raise
        `BudgetExceeded` if this execution or the generation is now past a limit.

        With a `key`, the spending is entered once: a key that is in the ledger already is not
        entered again (and nothing is raised for it). Without one, every call is entered."""
        if gpu_s < 0 or tokens < 0:
            raise ValueError("charges must be non-negative")
        if key is not None:
            if key in self._keys:
                return
            self._keys.add(key)
        prior = list(self._limits())
        use = Usage(gpu_s, tokens)
        if self._ledger is not None and (gpu_s or tokens or key is not None):
            self._ledger.append(self.state, self.input_hash, use, key=key)
        self.spent = self.spent + use
        req = {"gpu_s": gpu_s, "tokens": tokens}
        for scope, resource, limit, spent in prior:
            if limit is not None and spent + req[resource] > limit + _EPS:
                raise BudgetExceeded(scope, resource, limit, spent, req[resource])

    def remaining(self) -> Allotment:
        """What can still be charged (None = unlimited)."""
        left: dict[str, float | None] = {"gpu_s": None, "tokens": None}
        for _, resource, limit, spent in self._limits():
            if limit is not None:
                r = max(limit - spent, 0)
                left[resource] = r if left[resource] is None else min(left[resource], r)
        return Allotment(gpu_s=left["gpu_s"], tokens=None if left["tokens"] is None else int(left["tokens"]))


class GenerationBudget:
    def __init__(self, generation: Allotment, stages: dict[str, Allotment], ledger: BudgetLedger | None):
        self.generation, self.stages, self.ledger = generation, stages, ledger

    def spent(self) -> Usage:
        return self.ledger.total() if self.ledger is not None else Usage()

    def open(self, state: str, input_hash: str) -> StageBudget:
        """Budget for one execution of `state`. Raises `BudgetExceeded` if the generation budget is used up,
        or if earlier processes of this execution already went past its stage allotment."""
        entries = self.ledger.entries() if self.ledger is not None else []
        spent, mine = Usage(), Usage()
        keys: set[str] = set()
        legacy = False
        for e in entries:
            use = Usage(e["gpu_s"], e["tokens"])
            spent = spent + use
            if e["state"] == state and e["input_hash"] == input_hash:
                mine = mine + use
            if "key" in e:
                keys.add(e["key"])
            legacy = legacy or "v" not in e
        for resource, limit, used in (("gpu_s", self.generation.gpu_s, spent.gpu_s),
                                      ("tokens", self.generation.tokens, spent.tokens)):
            if limit is not None and limit > 0 and used >= limit - _EPS:
                raise BudgetExceeded("generation", resource, limit, used, 0)
        stage = self.stages.get(state, Allotment())
        for resource, limit, used in (("gpu_s", stage.gpu_s, mine.gpu_s), ("tokens", stage.tokens, mine.tokens)):
            if limit is not None and used > limit + _EPS:  # only a settled overrun gets there
                raise BudgetExceeded(f"stage {state}", resource, limit, used, 0)
        return StageBudget(state, input_hash, stage, self.generation, spent, self.ledger, stage_spent=mine,
                           keys=keys, legacy=legacy)
