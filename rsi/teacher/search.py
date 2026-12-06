"""Ladder level 4: verifier-guided search over revision chains (docs/PLAN.md §4.4).

Level 3 revises one answer in a straight line. Level 4 keeps several failed candidates and
always works on the most promising one:

1. Every failed answer the ladder has produced so far is a starting candidate (if the ladder
   starts at level 4, ``search_children`` fresh samples are drawn first).
2. The best candidate is expanded: ``search_children`` revisions are sampled from the same
   conversation (the task, the candidate's answer, the verifier's feedback on it, preceded by
   up to ``search_history - 1`` earlier turns of its chain) with different seeds.
3. A revision that passes ends the search. The failed ones join the candidates unless their
   chain is ``search_depth`` revisions long; the best ``search_beam`` candidates are kept. An
   expanded candidate is not expanded again.
4. Stop after ``search_expansions`` expansions, when no candidate is left, or when the task's
   token budget is used up (requests are sized by the ladder so the budget is never passed).

Ranking uses verifier evidence only (`evidence_score`): the class of the failure — an answer
that ran and was wrong is closer than one that crashed, timed out, could not be parsed or was
cut off — plus, when available, the share of checks passed. That share comes from a flag such
as ``checks_passed:3/5`` if a verifier emits one, and from ``score_fn``; `visible_example_score`
is such a function for tasks whose prompt shows input/output examples: it runs the candidate
program on those shown examples. Nothing here reads ``Task.verifier_spec``, so a hidden
expected value can neither rank a candidate nor reach a prompt.
"""
from __future__ import annotations

import asyncio
import inspect
import re
from dataclasses import dataclass
from typing import Any, Protocol

from rsi.analyze import failure_taxonomy as ft
from rsi.store.schemas import Attempt, Task, Verdict

LEVEL = 4

# How close a failure class is to a pass, in [0, 1). Unknown flags count as "other".
CLASS_SCORE: dict[str, float] = {
    ft.WRONG_ANSWER: 0.6, ft.RUNTIME_ERROR: 0.45, ft.TIMEOUT: 0.35, ft.OTHER: 0.3, ft.TOOL_CALL_FAILURE: 0.3,
    ft.POLICY_VIOLATION: 0.2, ft.FORMAT_VIOLATION: 0.15, ft.TRUNCATED: 0.0, ft.REPETITION_LOOP: 0.0,
}
_CHECKS = re.compile(r"^[a-z_]*(?:passed|checks?)[:=](\d{1,6})/(\d{1,6})$")


def checks_passed(flags: tuple[str, ...]) -> float | None:
    """Share of checks passed if a flag reports one as ``<name>:<passed>/<total>``, else None."""
    for flag in flags:
        m = _CHECKS.match(flag)
        if m and int(m.group(2)) > 0:
            return min(1.0, int(m.group(1)) / int(m.group(2)))
    return None


def evidence_score(verdict: Verdict, share: float | None = None) -> float:
    """Promise of a failed answer from its verdict: failure class (the worst flag decides) plus the
    share of checks passed (``share``, else a ``passed:i/n`` flag, else 0). Higher is better."""
    scores = [CLASS_SCORE[ft.flag_class(f)[0]] for f in verdict.flags if not _CHECKS.match(f)]
    base = min(scores) if scores else CLASS_SCORE[ft.OTHER]
    if share is None:
        share = checks_passed(verdict.flags)
    return base + (min(1.0, max(0.0, share)) if share is not None else 0.0)


_EXAMPLE = re.compile(r"^\s*([A-Za-z_]\w*)\s*\((.*)\)\s*->\s*(\S.*)$")


def visible_example_score(task: Task, attempt: Attempt, verdict: Verdict | None = None, *,
                          max_examples: int = 8) -> float | None:
    """Share of the examples shown in ``task.prompt`` (lines ``f(<literals>) -> <literal>``) that the
    program in the answer reproduces, each run in the sandbox. None when the prompt shows no such
    examples or the answer holds no program defining that function. Blocking (sandbox runs)."""
    from rsi.curriculum import azr_tasks as az
    from rsi.verify import _canon
    from rsi.verify.exec_check import HiddenCase, check_hidden_tests

    cases: list[tuple[str, HiddenCase]] = []
    for line in task.prompt.splitlines():
        m = _EXAMPLE.match(line)
        if m is None:
            continue
        args = az.parse_call(f"{m.group(1)}({m.group(2)})", m.group(1))
        ok, value = az.parse_literal(m.group(3))
        if args is not None and ok and not _canon.has_opaque(_canon.encode([list(args), value])):
            cases.append((m.group(1), HiddenCase(args, value)))
    if not cases or len({name for name, _ in cases}) != 1:
        return None
    entry = cases[0][0]
    code = az.extract_program(attempt.text, entry)
    if code is None:
        return None
    cases = cases[:max_examples]
    passed = sum(check_hidden_tests("", code, entry, [case]).passed for _, case in cases)
    return passed / len(cases)


class Ladder(Protocol):
    """What the search needs from the ladder's state (``rsi.teacher.ladder._State``)."""
    task: Task
    policy: Any                       # LadderPolicy: search_children / _beam / _expansions / _depth / _history
    attempts: list[Attempt]
    verdicts: list[Verdict]
    out_of_budget: bool
    score_fn: Any
    search_expansions: int

    def feedback(self, verdict: Verdict) -> str: ...

    async def sample(self, level: int, want: int, messages: list[dict] | None = None,
                     parent: str | None = None) -> bool: ...


@dataclass(frozen=True)
class Node:
    attempt: Attempt
    verdict: Verdict
    score: float
    depth: int                            # revisions between a starting candidate and this answer
    order: int                            # position among the ladder's attempts (ties: earlier first)
    chain: tuple[tuple[str, str], ...]    # (answer, feedback) turns ending with this node's own

    @property
    def rank(self) -> tuple[float, int, int]:
        return (-self.score, self.depth, self.order)


def chain_messages(prompt: str, chain: tuple[tuple[str, str], ...]) -> list[dict]:
    messages = [{"role": "user", "content": prompt}]
    for answer, feedback in chain:
        messages.append({"role": "assistant", "content": answer or "(no answer)"})
        messages.append({"role": "user", "content": feedback})
    return messages


async def _node(st: Ladder, attempt: Attempt, verdict: Verdict, depth: int, order: int,
                chain: tuple[tuple[str, str], ...]) -> Node:
    share = None
    if st.score_fn is not None and "truncated" not in verdict.flags:
        if inspect.iscoroutinefunction(st.score_fn):
            share = await st.score_fn(st.task, attempt, verdict)
        else:
            share = await asyncio.to_thread(st.score_fn, st.task, attempt, verdict)
            if inspect.isawaitable(share):
                share = await share
    return Node(attempt, verdict, evidence_score(verdict, share), depth, order,
                chain + ((attempt.text, st.feedback(verdict)),))


async def _nodes(st: Ladder, first: int, depth: int, chain: tuple[tuple[str, str], ...]) -> list[Node]:
    """Nodes of the failed attempts from position ``first`` on."""
    todo = [(i, a, v) for i, (a, v) in enumerate(zip(st.attempts, st.verdicts)) if i >= first and not v.passed]
    return list(await asyncio.gather(*[_node(st, a, v, depth, i, chain) for i, a, v in todo]))


async def run(st: Ladder) -> None:
    """Search until an answer passes (``st.winner`` is set by ``st.sample``), the candidates or the
    expansions run out, or the budget does. Leaves the number of expansions in ``st.search_expansions``."""
    pol = st.policy
    frontier = await _nodes(st, 0, 0, ())
    if not frontier:  # the ladder started at this level
        if await st.sample(LEVEL, pol.search_children) or st.out_of_budget:
            return
        frontier = await _nodes(st, 0, 0, ())
    frontier = sorted(frontier, key=lambda n: n.rank)[:pol.search_beam]
    while frontier and st.search_expansions < pol.search_expansions:
        node = frontier.pop(0)
        first = len(st.attempts)
        solved = await st.sample(LEVEL, pol.search_children,
                                 chain_messages(st.task.prompt, node.chain[-pol.search_history:]),
                                 parent=node.attempt.attempt_id)
        st.search_expansions += 1
        if solved or st.out_of_budget:
            return
        if node.depth + 1 < pol.search_depth:
            frontier += await _nodes(st, first, node.depth + 1, node.chain)
        frontier = sorted(frontier, key=lambda n: n.rank)[:pol.search_beam]
