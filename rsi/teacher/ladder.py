"""Teacher escalation ladder (docs/PLAN.md §4.4).

Compute is raised step by step and the ladder stops at the first answer the
deterministic verifier accepts:

L1  one sample at the highest reasoning effort.
L2  k samples, cumulative 4 -> 8 -> 16; the verifier picks the winner.
L3  self-revision: the failed answer and the verifier's failure evidence are fed
    back, up to 3 rounds, each round revising the previous round's answer.
L4  verifier-guided search — not implemented (``NotImplementedError``); the
    default policy stops at L3. L5 (more passes) is Track B only and out of scope.

The ladder starts at ``policy.start_level`` (chosen by ``CostPolicy``) and
climbs to ``policy.max_level``.

Token budget: ``budget_tokens`` bounds the sum of ``Attempt.out_tokens``. Every
request is capped at ``min(policy.max_tokens, remaining)`` and parallel requests
are only issued while their combined worst case fits, so the bound holds as
long as the server honours ``max_tokens``.

Failure evidence: the only verifier information that reaches the model is the
text ``failure_feedback`` builds from ``Verdict.flags`` through a fixed table.
The ladder never reads ``Task.verifier_spec``, so hidden expected values cannot
leak into a revision prompt.

An answer cut off at the token cap counts as failed without being verified.
Failed requests are counted (``TeacherResult.n_errors``) and skipped;
exceptions raised by ``verify_fn`` (e.g. ``SandboxUnavailable``) propagate.
"""
from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

from rsi.store.schemas import (
    Attempt,
    InferenceConfig,
    Role,
    Task,
    Verdict,
    content_hash,
    derive_seed,
)
from rsi.teacher.cost_policy import CostPolicy

LADDER_ID = "teacher.ladder"
VERSION = "1.0.0"

VerifyFn = Callable[[Task, str], "Verdict | Awaitable[Verdict]"]


class CompletionClient(Protocol):
    async def complete(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                       role: Role = Role.student, level: int = 0, ckpt: str = "",
                       messages: list[dict] | None = None, tools: list[dict] | None = None) -> Attempt: ...


@dataclass(frozen=True)
class LadderPolicy:
    start_level: int = 1
    max_level: int = 3
    reasoning_effort: float = 0.99
    max_tokens: int = 8192                       # cap of one sample
    k_schedule: tuple[int, ...] = (4, 8, 16)     # L2: cumulative number of samples
    max_revisions: int = 3                       # L3
    min_call_tokens: int = 256                   # do not start a request with less budget left
    max_parallel: int = 16

    def __post_init__(self) -> None:
        if not 1 <= self.start_level <= self.max_level <= 4:
            raise ValueError("need 1 <= start_level <= max_level <= 4")
        if self.max_tokens < 1 or self.min_call_tokens < 1 or self.max_parallel < 1:
            raise ValueError("max_tokens, min_call_tokens and max_parallel must be positive")
        if list(self.k_schedule) != sorted(set(self.k_schedule)) or (self.k_schedule and self.k_schedule[0] < 1):
            raise ValueError("k_schedule must be strictly increasing and positive")


@dataclass(frozen=True)
class TeacherResult:
    task_id: str
    solved: bool
    winner: Attempt | None            # the verified attempt
    attempts: tuple[Attempt, ...]     # every sample, in the order issued
    verdicts: tuple[Verdict, ...]     # aligned with ``attempts``
    total_tokens: int
    wall_s: float                     # elapsed time of the whole ladder
    start_level: int
    final_level: int                  # last level that ran
    stop_reason: str                  # solved | budget | exhausted
    n_errors: int = 0                 # requests that raised


# --- failure evidence --------------------------------------------------------

_FLAG_TEXT: dict[str, str] = {
    "wrong_answer": "The answer was checked and is wrong (at least one check, possibly one not shown to you, failed).",
    "runtime_error": "Running your answer raised an exception.",
    "load_error": "Your code could not be loaded: it raised while being defined, or does not define the required "
                  "function.",
    "syntax_error": "Your code is not valid Python.",
    "timeout": "Running your answer exceeded the time limit.",
    "sandbox_crash": "Running your answer crashed the interpreter or exceeded a resource limit.",
    "protocol_violation": "Your code interfered with the test harness.",
    "unsupported_output_type": "The returned value is not a plain built-in value (int, str, list, dict, ...).",
    "nondeterministic": "The result changed between two runs; it must be deterministic.",
    "parse_error": "The final line could not be parsed in the required answer format.",
    "no_code": "No complete Python code block defining the required function was found in your answer.",
    "code_too_long": "Your code is too long.",
    "undecided": "The checker could not establish that your answer equals the expected one; give it in a "
                 "simpler closed form.",
    "worker_crash": "The checker could not evaluate your answer; give it in a simpler form.",
    "truncated": "Your answer was cut off at the length limit before it finished; be more concise.",
    "invalid_input": "The arguments you gave could not be run.",
}
_PREFIX_TEXT: dict[str, str] = {
    "forbidden_import": "Your code imports a module that is not allowed: {}.",
    "forbidden_name": "Your code uses a name that is not allowed: {}.",
    "forbidden_attr": "Your code uses an attribute that is not allowed: {}.",
    "killed": "Running your answer was stopped: {}.",
}
_SAFE_FLAG = re.compile(r"^[a-z][a-z_]{0,39}$")
_SAFE_DETAIL = re.compile(r"^[A-Za-z_][A-Za-z_.:]{0,39}$")


def failure_feedback(verdict: Verdict) -> str:
    """Revision instruction built from the verdict's flags only.

    Known flags map to fixed sentences. An unknown flag is shown only if it is
    a bare lowercase identifier (no digits, no punctuation), so a verifier that
    put data into a flag still could not leak a value this way.
    """
    lines: list[str] = []
    for flag in verdict.flags:
        head, _, detail = flag.partition(":")
        if flag in _FLAG_TEXT:
            lines.append(_FLAG_TEXT[flag])
        elif head in _PREFIX_TEXT and _SAFE_DETAIL.match(detail):
            lines.append(_PREFIX_TEXT[head].format(detail))
        elif _SAFE_FLAG.match(flag):
            lines.append(f"The verifier rejected the answer (check failed: {flag}).")
    if not lines:
        lines.append("The verifier rejected the answer.")
    body = "\n".join(f"- {ln}" for ln in dict.fromkeys(lines))
    return (
        "Your previous answer was checked by an automatic verifier and did not pass.\n"
        f"{body}\n\n"
        "Find the mistake, correct it, and give a complete new answer in exactly the format the task asks for."
    )


# Lower is a better starting point for revision.
_REVISION_RANK = (("wrong_answer",), ("runtime_error",), ("timeout", "sandbox_crash", "nondeterministic"))


def _rank(verdict: Verdict) -> int:
    if "truncated" in verdict.flags:
        return 9
    if any(f in ("parse_error", "no_code", "syntax_error", "load_error") for f in verdict.flags):
        return 5
    for i, group in enumerate(_REVISION_RANK):
        if any(f in group for f in verdict.flags):
            return i
    return 4


# --- the ladder --------------------------------------------------------------

@dataclass
class _State:
    client: CompletionClient
    task: Task
    verify_fn: VerifyFn
    ckpt: str
    seed: int
    policy: LadderPolicy
    budget: int
    attempts: list[Attempt] = field(default_factory=list)
    verdicts: list[Verdict] = field(default_factory=list)
    used: int = 0
    n_errors: int = 0
    n_calls: int = 0
    winner: Attempt | None = None
    out_of_budget: bool = False

    def wave_size(self, want: int) -> tuple[int, int]:
        """(number of parallel requests, max_tokens of each) that fit the remaining budget; (0, 0) if none."""
        remaining = self.budget - self.used
        if remaining < self.policy.min_call_tokens:
            return 0, 0
        cap = self.policy.max_tokens
        if remaining < cap:
            return 1, remaining
        return max(1, min(want, self.policy.max_parallel, remaining // cap)), cap

    async def _verify(self, att: Attempt, max_tokens: int) -> Verdict:
        if att.out_tokens >= max_tokens:
            return Verdict(attempt_id=att.attempt_id, passed=False, verifier_id=LADDER_ID, verifier_version=VERSION,
                           evidence_hash=content_hash({"truncated": att.attempt_id}), flags=("truncated",))
        if inspect.iscoroutinefunction(self.verify_fn):
            verdict = await self.verify_fn(self.task, att.text)
        else:
            verdict = await asyncio.to_thread(self.verify_fn, self.task, att.text)
            if inspect.isawaitable(verdict):
                verdict = await verdict
        if verdict.attempt_id != att.attempt_id:
            verdict = verdict.model_copy(update={"attempt_id": att.attempt_id})
        return verdict

    async def sample(self, level: int, want: int, messages: list[dict] | None = None) -> bool:
        """Issue up to ``want`` samples (in budget-sized waves) and verify them. True once one passes."""
        left = want
        while left > 0 and self.winner is None:
            n, cap = self.wave_size(left)
            if n == 0:
                self.out_of_budget = True
                return False
            config = InferenceConfig(reasoning_effort=self.policy.reasoning_effort, max_tokens=cap)
            first = self.n_calls
            self.n_calls += n
            left -= n

            async def one(i: int) -> Attempt:
                return await self.client.complete(
                    task_id=self.task.task_id, prompt=self.task.prompt, config=config,
                    seed=derive_seed(self.seed, self.task.task_id, "teacher", first + i),
                    role=Role.teacher, level=level, ckpt=self.ckpt, messages=messages,
                )

            got = await asyncio.gather(*[one(i) for i in range(n)], return_exceptions=True)
            atts: list[Attempt] = []
            for g in got:
                if isinstance(g, asyncio.CancelledError):
                    raise g
                if isinstance(g, BaseException):
                    self.n_errors += 1
                else:
                    atts.append(g)
            self.used += sum(a.out_tokens for a in atts)
            verdicts = await asyncio.gather(*[self._verify(a, cap) for a in atts])
            for a, v in zip(atts, verdicts):
                self.attempts.append(a)
                self.verdicts.append(v)
                if v.passed and self.winner is None:
                    self.winner = a
        return self.winner is not None

    def revision_base(self) -> tuple[Attempt, Verdict] | None:
        failed = [(a, v) for a, v in zip(self.attempts, self.verdicts) if not v.passed]
        return min(failed, key=lambda av: _rank(av[1]), default=None)


async def _level1(st: _State) -> None:
    await st.sample(1, 1)


async def _level2(st: _State) -> None:
    done = 0
    for k in st.policy.k_schedule:
        if await st.sample(2, k - done) or st.out_of_budget:
            return
        done = k


async def _level3(st: _State) -> None:
    base = st.revision_base()
    if base is None:                      # the ladder started here: one first answer to revise
        if await st.sample(3, 1) or st.out_of_budget:
            return
        base = st.revision_base()
    for _ in range(st.policy.max_revisions):
        if base is None:
            return
        prev, verdict = base
        messages = [
            {"role": "user", "content": st.task.prompt},
            {"role": "assistant", "content": prev.text or "(no answer)"},
            {"role": "user", "content": failure_feedback(verdict)},
        ]
        n_before = len(st.attempts)
        if await st.sample(3, 1, messages) or st.out_of_budget:
            return
        if len(st.attempts) > n_before:   # revise the newest answer next; keep the base if the request failed
            base = (st.attempts[-1], st.verdicts[-1])


async def _level4(st: _State) -> None:
    """Verifier-guided search (branch on partial solutions, beam by tests passed). Stub."""
    raise NotImplementedError("L4 verifier-guided search is not implemented; use LadderPolicy(max_level<=3)")


_LEVELS: dict[int, Callable[[_State], Awaitable[None]]] = {1: _level1, 2: _level2, 3: _level3, 4: _level4}


def resolve_policy(policy: LadderPolicy | CostPolicy | None, task: Task, seed: int) -> LadderPolicy:
    """A ``CostPolicy`` picks the starting level for this task; None is the default ladder from L1."""
    if policy is None:
        return LadderPolicy()
    if isinstance(policy, CostPolicy):
        return LadderPolicy(start_level=policy.choose(task.domain, task.est_difficulty, seed=seed))
    return policy


async def solve(
    client: CompletionClient,
    task: Task,
    verify_fn: VerifyFn,
    *,
    ckpt: str,
    seed: int,
    policy: LadderPolicy | CostPolicy | None = None,
    budget_tokens: int,
) -> TeacherResult:
    """Run the ladder on one task.

    ``verify_fn(task, text) -> Verdict`` may be sync (run in a worker thread) or async.
    ``policy`` is a ``LadderPolicy``, or a ``CostPolicy`` from which the starting level is drawn.
    """
    if budget_tokens < 1:
        raise ValueError("budget_tokens must be positive")
    pol = resolve_policy(policy, task, seed)
    st = _State(client, task, verify_fn, ckpt, seed, pol, budget_tokens)
    t0 = time.perf_counter()
    level = pol.start_level
    for level in range(pol.start_level, pol.max_level + 1):
        await _LEVELS[level](st)
        if st.winner is not None or st.out_of_budget:
            break
    reason = "solved" if st.winner is not None else "budget" if st.out_of_budget else "exhausted"
    return TeacherResult(
        task_id=task.task_id, solved=st.winner is not None, winner=st.winner,
        attempts=tuple(st.attempts), verdicts=tuple(st.verdicts), total_tokens=st.used,
        wall_s=time.perf_counter() - t0, start_level=pol.start_level, final_level=level,
        stop_reason=reason, n_errors=st.n_errors,
    )


__all__ = ["LadderPolicy", "TeacherResult", "failure_feedback", "resolve_policy", "solve"]
