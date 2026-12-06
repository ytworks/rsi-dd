"""Teacher escalation ladder (docs/PLAN.md §4.4).

Compute is raised step by step and the ladder stops at the first answer the
deterministic verifier accepts:

L1  one sample at the highest reasoning effort.
L2  k samples, cumulative 4 -> 8 -> 16; the verifier picks the winner.
L3  self-revision: the failed answer and the verifier's failure evidence are fed
    back, up to 3 rounds, each round revising the previous round's answer.
L4  verifier-guided search (``rsi.teacher.search``): best-first search over revision
    chains, several revisions per expanded candidate, candidates ranked by verifier
    evidence. Available, but the default policy stops at L3.
L5  (more passes) is Track B only and not part of this ladder.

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

Task families: ``solve(attempt_fn=..., feedback_fn=...)`` replaces the plain completion
request and the feedback text by a family's own (``TaskFamily.attempt`` /
``TaskFamily.feedback`` of ``rsi.curriculum.registry``); without them a sample is one
``client.complete`` on ``task.prompt`` and feedback is ``failure_feedback``. A ``verify_fn``
that declares a keyword parameter ``attempt`` also receives the ``Attempt`` (for verdicts
that depend on more than the text, e.g. a tool-call trace).

An answer cut off at the token cap counts as failed without being verified (an attempt
a family composed from several requests is always handed to the verifier: its token
count is a sum, not a sign of truncation).
Failed requests are counted (``TeacherResult.n_errors``) and skipped;
exceptions raised by ``verify_fn`` (e.g. ``SandboxUnavailable``) propagate.
"""
from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import Awaitable, Callable, Sequence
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
# (task, *, config, seed, level, messages) -> Attempt: one teacher sample
AttemptFn = Callable[..., Awaitable[Attempt]]
FeedbackFn = Callable[[Verdict], str]
# (task, attempt, verdict) -> how promising a failed answer is for L4, higher is better; None = flags only
ScoreFn = Callable[[Task, Attempt, Verdict], "float | None | Awaitable[float | None]"]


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
    search_children: int = 3                     # L4: revisions written per expanded candidate
    search_beam: int = 4                         # L4: failed candidates kept for expansion
    search_expansions: int = 6                   # L4: candidates expanded at most
    search_depth: int = 3                        # L4: longest chain of revisions below a starting candidate
    search_history: int = 2                      # L4: (answer, feedback) turns of the chain shown to the model

    def __post_init__(self) -> None:
        if not 1 <= self.start_level <= self.max_level <= 4:
            raise ValueError("need 1 <= start_level <= max_level <= 4")
        if self.max_tokens < 1 or self.min_call_tokens < 1 or self.max_parallel < 1:
            raise ValueError("max_tokens, min_call_tokens and max_parallel must be positive")
        if min(self.search_children, self.search_beam, self.search_expansions, self.search_depth,
               self.search_history) < 1:
            raise ValueError("the search_* settings must be positive")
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
    # aligned with ``attempts``: id of the failed attempt whose verifier feedback this one answers
    # (L3 revisions, L4 children), None for a fresh sample
    revision_of: tuple[str | None, ...] = ()
    search_expansions: int = 0        # L4: candidates expanded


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
    attempt_fn: AttemptFn | None = None
    feedback_fn: FeedbackFn | None = None
    score_fn: ScoreFn | None = None
    revision_of: list[str | None] = field(default_factory=list)
    search_expansions: int = 0
    verify_takes_attempt: bool = False

    def feedback(self, verdict: Verdict) -> str:
        return (self.feedback_fn or failure_feedback)(verdict)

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
        if att.out_tokens >= max_tokens and att.n_api_calls <= 1:
            return Verdict(attempt_id=att.attempt_id, passed=False, verifier_id=LADDER_ID, verifier_version=VERSION,
                           evidence_hash=content_hash({"truncated": att.attempt_id}), flags=("truncated",))
        kw = {"attempt": att} if self.verify_takes_attempt else {}
        if inspect.iscoroutinefunction(self.verify_fn):
            verdict = await self.verify_fn(self.task, att.text, **kw)
        else:
            verdict = await asyncio.to_thread(lambda: self.verify_fn(self.task, att.text, **kw))
            if inspect.isawaitable(verdict):
                verdict = await verdict
        if verdict.attempt_id != att.attempt_id:
            verdict = verdict.model_copy(update={"attempt_id": att.attempt_id})
        return verdict

    async def sample(self, level: int, want: int, messages: list[dict] | None = None,
                     parent: str | None = None) -> bool:
        """Issue up to ``want`` samples (in budget-sized waves) and verify them. True once one passes.

        ``parent`` is the attempt the ``messages`` revise; it is recorded in ``revision_of``.
        """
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
                seed = derive_seed(self.seed, self.task.task_id, "teacher", first + i)
                if self.attempt_fn is not None:
                    return await self.attempt_fn(self.task, config=config, seed=seed, level=level,
                                                 messages=messages)
                return await self.client.complete(
                    task_id=self.task.task_id, prompt=self.task.prompt, config=config, seed=seed,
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
                self.revision_of.append(parent)
                if v.passed and self.winner is None:
                    self.winner = a
        return self.winner is not None

    def revision_base(self) -> tuple[Attempt, Verdict] | None:
        failed = [(a, v) for a, v in zip(self.attempts, self.verdicts) if not v.passed]
        return min(failed, key=lambda av: _rank(av[1]), default=None)


def infer_revision_of(attempts: Sequence[Attempt], verdicts: Sequence[Verdict],
                      start_level: int) -> tuple[str | None, ...]:
    """``TeacherResult.revision_of`` for a ladder run recorded before that field existed (L1-L3).

    Follows ``_level3``: the first revision answers the failed attempt ``revision_base`` picks, each
    later one the newest answer. Exact unless a revision request failed in between.
    """
    out: list[str | None] = []
    prev: str | None = None       # the latest level-3 answer
    for i, att in enumerate(attempts):
        if att.level != 3 or (start_level == 3 and i == 0):
            out.append(None)
        elif prev is not None:
            out.append(prev)
        else:
            failed = [(a, v) for a, v in zip(attempts[:i], verdicts[:i]) if not v.passed]
            base = min(failed, key=lambda av: _rank(av[1]), default=None)
            out.append(base[0].attempt_id if base else None)
        if att.level == 3:
            prev = att.attempt_id
    return tuple(out)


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
            {"role": "user", "content": st.feedback(verdict)},
        ]
        n_before = len(st.attempts)
        if await st.sample(3, 1, messages, parent=prev.attempt_id) or st.out_of_budget:
            return
        if len(st.attempts) > n_before:   # revise the newest answer next; keep the base if the request failed
            base = (st.attempts[-1], st.verdicts[-1])


async def _level4(st: _State) -> None:
    """Verifier-guided best-first search over revision chains (``rsi.teacher.search``)."""
    from rsi.teacher import search

    await search.run(st)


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
    attempt_fn: AttemptFn | None = None,
    feedback_fn: FeedbackFn | None = None,
    score_fn: ScoreFn | None = None,
) -> TeacherResult:
    """Run the ladder on one task.

    ``verify_fn(task, text) -> Verdict`` may be sync (run in a worker thread) or async.
    ``policy`` is a ``LadderPolicy``, or a ``CostPolicy`` from which the starting level is drawn.
    ``attempt_fn`` / ``feedback_fn`` replace the plain request and ``failure_feedback`` (task
    families); ``score_fn`` adds evidence to the ranking of L4 candidates. See the module docstring.
    """
    if budget_tokens < 1:
        raise ValueError("budget_tokens must be positive")
    pol = resolve_policy(policy, task, seed)
    try:
        takes_attempt = "attempt" in inspect.signature(verify_fn).parameters
    except (TypeError, ValueError):  # a callable without an inspectable signature
        takes_attempt = False
    st = _State(client, task, verify_fn, ckpt, seed, pol, budget_tokens, attempt_fn=attempt_fn,
                feedback_fn=feedback_fn, score_fn=score_fn, verify_takes_attempt=takes_attempt)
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
        stop_reason=reason, n_errors=st.n_errors, revision_of=tuple(st.revision_of),
        search_expansions=st.search_expansions,
    )


__all__ = ["AttemptFn", "FeedbackFn", "LadderPolicy", "ScoreFn", "TeacherResult", "failure_feedback",
           "infer_revision_of", "resolve_policy", "solve"]
