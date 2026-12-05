"""SELECT: frontier filter, redundancy filter, one training example per kept task - and
everything TRAIN needs next to it.

A task is kept when the student did not solve it every time (p_S < 1) and a verified answer
exists (p_T > 0). The verified answer may be the teacher's or one of the student's own
correct samples (an unstable task): the student's n samples plus the verifier are the same
procedure as ladder level 2. Which verified answer becomes the example's target is
`select.params.target`:

    shortest (default)  the shortest answer that passed verification twice (VERIFY's recheck)
    any                 a random one of the task's verified answers - the ones VERIFY rechecks:
                        the student's correct samples and the teacher's winner (only the
                        winner for a task carried over from the unsolved pool), without those
                        that failed VERIFY's recheck. They are put in a random order drawn
                        from the stage seed and the task id alone; going down that order, the
                        first one that has passed twice is the target: VERIFY's shortest answer
                        has, every other one is verified again here (through the task's family,
                        its tool trace included). The retain set keeps the shortest answer.

The target comes with the model's reasoning when it was recorded, rendered at the standard
effort. Steps, in order:

1. Tasks of a family whose verifier failed the false-positive probe of VERIFY are excluded.
2. Tool traces. Every example of a task whose family offers tools in its function-calling
   loop (`offered_tools`) declares those tools (`SFTExample.tools`), as the server declared
   them to the model, also when the answer called none (its reasoning is then that of the
   loop's request, `direct_reply_id`). An answer that was reached through
   tool calls (`Attempt.tool_calls` holds the trace of the family's loop) becomes ONE example
   that holds the whole episode: the tools, every model turn with its calls (and its
   reasoning and text when they were recorded), every tool result, and the final answer;
   the loss covers the model's turns and never the tool results (`train_turns="all"`). The
   bare prompt -> answer pair is never written: it would teach the model to answer without
   the tools. Every loss of TRAIN trains on such an episode with its tools and turns (sft as
   written; the srt phase as a generation and a revision example of the episode; the
   on-policy rounds of opsd and grpo sample new episodes through the family's loop and use
   this one's answer as the teacher's privileged context). Such an answer is left out, and
   counted (`n_tool_trace`, with the reasons under `tool_traces`), when
   - `select.params.include_tool_traces` is false (default true, for every loss);
   - the tools its family offers are not known here (`offered_tools`);
   - the trace cannot be rendered exactly as the server renders it (`rsi.train.data` refuses
     it), or is not a trace of executed calls;
   - a turn is not what the family's loop sent back to the model (its recorded digest,
     `turn_sha256`, differs from the rebuilt turn's; traces recorded before turns were sent
     back with their reasoning have none). This also leaves out episodes whose turns had
     reasoning when `select.params.include_reasoning` is false: without it the earlier turns
     are not what the model saw.
   The conversation is exactly the one the family's loop sent: every earlier model turn with
   its reasoning, and the tools declared on every turn - the same rule as the on-policy
   rounds of TRAIN (`rsi.pipeline.rollout.episode_turns`).
3. Frontier: tasks are ranked by f = p_T * (1 - p_S) (`rsi.curriculum.frontier`); the scorer
   hook (`ExperienceScorer`) may reorder or drop them.
4. Redundancy: going down the ranking, an example whose token n-grams (prompt and answer)
   overlap an already kept example of the same family and kind by more than `max_similarity`
   (Jaccard) is dropped. Before the ranking, every training example this stage writes -
   the solver's examples, the retain-set entries and the proposer's examples - is checked on
   all of the text training reads of it (`trained_text`: the conversation with every model
   turn, its reasoning and tool calls, the answer and its reasoning) against every benchmark
   this process can account for (`rsi.eval.isolation.filter_training_tasks`); a near-duplicate
   of a benchmark item, or text with a benchmark canary, is removed. Such an example gets no
   `Experience` record and is in none of the files below. That removal is silent by contract
   (PLAN §4.9): nothing here records which examples or how many; in the summary a solver
   example is part of `n_redundant`, and a proposer example is one of the rewarded proposals
   that has no example, like one whose text was not recorded. TRAIN adds text SELECT never saw
   (the student's failed answers in SRT revision examples, new on-policy samples) and runs the
   same check (`clean_records`, on `record_text`) on every file a trainer reads, right before
   it is written.
5. Size: the best `fraction` of what is left, at most `max_examples`. When the strategy asks
   for gradient selection (`gradient_mode` other than "none") this step is left to TRAIN,
   which applies both to the gradient-alignment score; they are not applied twice.

`select.params` of the strategy: max_similarity (0.9; 1 turns the filter off), fraction (1.0),
max_examples (none), include_reasoning (true), include_tool_traces (true, see 2), max_retain (512),
target (shortest | any, see above).
`curriculum.params`: proposer_reward_threshold (0.2), lambda_rep (0.5).

Outputs:

    selected_set_ref           artifact: JSONL of `rsi.train.data.SFTExample`, best first
    `Experience` records       one per ranked task; scores: select, frontier, p_s, solution_tokens,
                               from_student, student_failed, teacher_solved, redundancy, carried
    in the stage's work directory (`ctx.work_dir`):
    experiences.jsonl          every task with a verified answer as an SFT example plus "meta":
                               label student_failed | student_unstable | student_solved, solved_by,
                               p_s, frontier, selected, rank, shortest_tokens (of the task's
                               shortest verified answer, whatever the target), ... . student_solved are tasks the
                               student solved every time (at most `max_retain`, for retain sets);
                               student_failed with solved_by "teacher" is the reference material.
    proposer_examples.jsonl    SFT examples whose target is a proposal of this generation with a
                               proposer reward above the threshold (`proposal_reward`:
                               validity * mean((1 - p_S) * 1[p_T > 0]) - lambda_rep * redundancy),
                               without those the benchmark check of step 4 removes
    proposals.jsonl            the reward of every proposal call; `rewarded`: accepted, above the
                               threshold and its prompt recorded (decided before any example is
                               built, so it does not tell which ones became examples)
    select_summary.json        counts, what happened to tool traces (`tool_traces`: include, reason,
                               n_rendered, left_out), with target any how the targets were drawn
                               (`target`), and the artifact digests of the three files above

The gradient-alignment score of PLAN §4.6 (`rsi.select`) needs the training image; it is not
computed here. This stage leaves what it needs: the labels above.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from rsi.curriculum.families.tool_use import turn_digest
from rsi.curriculum.frontier import (
    DEFAULT_LAMBDA,
    TaskStats,
    partition,
    proposal_reward,
)
from rsi.curriculum.proposer import jaccard, ngram_set
from rsi.orchestrator.config import StrategySpec
from rsi.orchestrator.stages import SelectInput, SelectOutput, StageContext, StageFailure
from rsi.pipeline.runtime import Runtime, family_registry, verify_answer
from rsi.serve.client import attempt_id_for
from rsi.store.schemas import Attempt, Experience, Task, content_hash, derive_seed
from rsi.train.data import SFTExample, served_effort_name

PROPOSER_EXAMPLES = "proposer_examples.jsonl"
EXPERIENCES = "experiences.jsonl"
PROPOSALS = "proposals.jsonl"
ACCEPTED = "accepted"

SHORTEST, ANY = "shortest", "any"
TARGETS = (SHORTEST, ANY)  # values of select.params.target


@dataclass(frozen=True)
class Candidate:
    task_id: str
    prompt: str
    answer: str
    reasoning: str | None
    out_tokens: int
    frontier_score: float
    p_s: float
    family: str = ""
    kind: str = ""
    turns: tuple[dict[str, Any], ...] = ()  # a tool episode: the messages between the prompt and the answer
    tools: tuple[dict[str, Any], ...] | None = None  # ... and the tools that were offered

    def example(self, effort: str, example_id: str) -> SFTExample:
        return SFTExample(messages=({"role": "user", "content": self.prompt}, *self.turns), answer=self.answer,
                          reasoning=self.reasoning, reasoning_effort=effort, weight=1.0, id=example_id,
                          tools=self.tools, train_turns="all" if self.turns else "last")


class ExperienceScorer(Protocol):
    """Scores candidates for selection; higher is better, <= 0 drops the candidate."""

    def __call__(self, candidates: list[Candidate]) -> list[float]: ...


def identity_scorer(candidates: list[Candidate]) -> list[float]:
    """Keeps every candidate with the same score, i.e. the ranking is the frontier score alone."""
    return [1.0] * len(candidates)


def redundancy_filter(texts: Sequence[str], groups: Sequence[Hashable], threshold: float,
                      ngram: int = 4) -> tuple[list[bool], list[float]]:
    """Greedy near-duplicate filter over items given best first.

    Item i is dropped when the Jaccard similarity of its token n-grams to an earlier kept item
    of the same group exceeds `threshold`. Returns (kept, similarity); `similarity[i]` is the
    highest similarity of i to an earlier kept item of its group (for a dropped item: the
    first one found above the threshold).
    """
    kept: dict[Hashable, list[frozenset]] = {}
    keep, sims = [], []
    for text, group in zip(texts, groups):
        grams = ngram_set(text, ngram)
        best = 0.0
        for other in kept.get(group, ()):
            lo, hi = sorted((len(grams), len(other)))
            if hi == 0 or lo / hi <= best:  # the size ratio bounds the similarity
                continue
            best = max(best, jaccard(grams, other))
            if best > threshold:
                break
        keep.append(best <= threshold)
        sims.append(round(best, 6))
        if keep[-1]:
            kept.setdefault(group, []).append(grams)
    return keep, sims


def _label(p_s: float) -> str:
    return "student_solved" if p_s >= 1.0 else "student_failed" if p_s <= 0.0 else "student_unstable"


def _jsonl(lines: Sequence[dict]) -> bytes:
    return "".join(json.dumps(ln, ensure_ascii=False, sort_keys=True) + "\n" for ln in lines).encode()


# ---------------------------------------------------------------- tool traces

def tool_trace_policy(strategy: StrategySpec) -> tuple[bool, str]:
    """(whether answers reached through tool calls become training examples, why)."""
    params = strategy.select.params
    if "include_tool_traces" in params:
        value = params["include_tool_traces"]
        if not isinstance(value, bool):
            raise StageFailure(f"strategy select.params.include_tool_traces: expected true or false, got {value!r}")
        return value, f"select.params.include_tool_traces is {str(value).lower()}"
    return True, ("default: every loss of TRAIN trains on a tool episode with the tools that were offered "
                  "and every model turn")


def answer_target(params: Mapping[str, Any]) -> str:
    """`select.params.target`: which verified answer of a task becomes its example's target."""
    value = params.get("target", SHORTEST)
    if value not in TARGETS:
        raise StageFailure(f"strategy select.params.target: expected one of {', '.join(TARGETS)}, got {value!r}")
    return value


def offered_tools(family: str) -> tuple[dict[str, Any], ...] | None:
    """The tool specs a family offers in its function-calling loop: its `tool_specs` attribute
    when it has one, and the simulator's for the built-in tool-use family
    (`ToolUseFamily.attempt` offers `rsi.verify.toolsim.TOOL_SPECS`). None: not known."""
    specs = getattr(family_registry().FAMILIES.get(family), "tool_specs", None)
    if specs is None and family == "tool_use":
        from rsi.verify import toolsim

        specs = toolsim.TOOL_SPECS
    return tuple(dict(t) for t in specs) if specs else None


def trace_records(att: Attempt) -> list[dict[str, Any]] | None:
    """The trace of an attempt as a list of executed calls, or None when `Attempt.tool_calls` is
    not one: a trace record has `turn` (int), `name`, `content` (the result shown to the model)
    and optionally `attempt_id` (the request of that turn), `id` and `arguments`; a call the
    family rejected was never part of a clean episode."""
    recs = [dict(r) for r in att.tool_calls]
    ok = all(type(r.get("turn")) is int and isinstance(r.get("name"), str) and isinstance(r.get("content"), str)
             and isinstance(r.get("id") or "", str) and r.get("status") != "rejected" for r in recs)
    return recs if ok and recs == sorted(recs, key=lambda r: r["turn"]) else None


def final_turn_id(att: Attempt, turns: Sequence[Attempt | None]) -> str | None:
    """Attempt id of the request that gave the final answer of an episode, the way
    `ToolUseFamily.attempt` makes its requests: task id "<task id>/turn<k>", a seed derived
    from the episode's, and as token limit what the earlier turns left of the episode's.
    None when a turn's record is missing. The caller checks the text of what it finds."""
    if any(t is None for t in turns):
        return None
    left = att.config.max_tokens - sum(t.out_tokens for t in turns)
    if left <= 0:
        return None
    cfg = att.config if left == att.config.max_tokens else att.config.model_copy(update={"max_tokens": left})
    k = len(turns)
    return attempt_id_for(task_id=f"{att.task_id}/turn{k}", ckpt=att.ckpt, role=att.role, config=cfg,
                          level=att.level, seed=derive_seed(att.seed, att.task_id, "turn", k))


def direct_reply_id(rt: Runtime, att: Attempt) -> str | None:
    """Attempt id of the request that gave an answer without tool calls inside a family's
    function-calling loop (its first request, `final_turn_id` with no turns before it), when that
    request is recorded with the same text; None for an attempt that is a request itself."""
    if att.tool_calls or att.n_api_calls != 1:
        return None
    rid = final_turn_id(att, [])
    req = rt.registry.get(Attempt, rid) if rid is not None and rid != att.attempt_id else None
    return rid if req is not None and req.text == att.text and not req.tool_calls else None


class NotAsSampled(ValueError):
    """A turn of a tool episode differs from what the family's loop sent back to the model."""


NOT_AS_SAMPLED = "turns the model saw otherwise than training renders them"


def episode_turns(recs: Sequence[Mapping[str, Any]], turn_attempts: Mapping[str, Attempt],
                  reasoning: Mapping[str, str]) -> tuple[dict[str, Any], ...]:
    """The messages of a function-calling episode between the task prompt and the final answer:
    per turn the model's message (its text, its reasoning when recorded, its calls) and one
    tool result per call, as the family's loop sent them. `NotAsSampled` when a rebuilt turn's
    digest differs from the one the loop recorded for it (`tool_use.turn_digest`)."""
    out: list[dict[str, Any]] = []
    by_turn: dict[int, list[Mapping[str, Any]]] = {}
    for r in recs:
        by_turn.setdefault(r["turn"], []).append(r)
    for turn in sorted(by_turn):
        calls = by_turn[turn]
        aid = calls[0].get("attempt_id")
        request = turn_attempts.get(aid) if isinstance(aid, str) else None
        msg: dict[str, Any] = {"role": "assistant", "content": request.text if request is not None else ""}
        if isinstance(aid, str) and reasoning.get(aid):
            msg["reasoning_content"] = reasoning[aid]
        msg["tool_calls"] = [{"id": r.get("id") or "", "type": "function",
                              "function": {"name": r["name"], "arguments": r.get("arguments") or {}}} for r in calls]
        # the turn must be what the family's loop sent back to the model with its later requests (the
        # trace's `turn_sha256`); a trace without it predates turns sent back with their reasoning
        if {r.get("turn_sha256") for r in calls} != {turn_digest(msg)}:
            raise NotAsSampled(f"turn {turn} is not the message the loop sent back to the model")
        out.append(msg)
        out += [{"role": "tool", "tool_call_id": r.get("id") or "", "content": r["content"]} for r in calls]
    return tuple(out)


class _Episodes:
    """The function-calling episodes among the verified answers of one SELECT: the records of
    their requests (one registry lookup each), and the example material of an answer."""

    def __init__(self, rt: Runtime, attempts: Sequence[Attempt]):
        self.records = {a.attempt_id: recs for a in attempts if (recs := trace_records(a)) is not None}
        self.requests: dict[str, Attempt] = {}
        self.final: dict[str, str] = {}  # episode attempt id -> attempt id of the request with the final answer
        self._tools: dict[str, tuple[dict[str, Any], ...] | None] = {}
        for a in attempts:
            recs = self.records.get(a.attempt_id)
            if recs is None:
                continue
            ids = list(dict.fromkeys(r.get("attempt_id") for r in recs))
            turns = [rt.registry.get(Attempt, i) if isinstance(i, str) else None for i in ids]
            self.requests.update({t.attempt_id: t for t in turns if t is not None})
            last = final_turn_id(a, turns)
            got = rt.registry.get(Attempt, last) if last is not None else None
            if got is not None and got.text == a.text and not got.tool_calls:
                self.requests[last] = got
                self.final[a.attempt_id] = last

    @property
    def request_ids(self) -> list[str]:
        return list(self.requests)

    def build(self, att: Attempt, plain: Candidate, reasoning: Mapping[str, str]) -> tuple[str, Candidate | None]:
        """(why not, None), or ("", the candidate with the episode's turns and tools)."""
        recs = self.records.get(att.attempt_id)
        if recs is None:
            return "not a trace of executed tool calls", None
        if plain.family not in self._tools:
            self._tools[plain.family] = offered_tools(plain.family)
        tools = self._tools[plain.family]
        if tools is None:
            return f"the tools offered by family {plain.family or '?'} are not known", None
        final = reasoning.get(self.final.get(att.attempt_id, ""))
        try:
            turns = episode_turns(recs, self.requests, reasoning)
        except NotAsSampled:
            return NOT_AS_SAMPLED, None
        return "", Candidate(plain.task_id, plain.prompt, plain.answer, final, plain.out_tokens,
                             plain.frontier_score, plain.p_s, plain.family, plain.kind, turns=turns, tools=tools)


# ---------------------------------------------------------------- benchmark items stay out

_NOT_TEXT = frozenset({"role", "type", "id", "tool_call_id"})  # message fields that hold no written text


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for k, v in value.items() if k not in _NOT_TEXT for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return [] if value is None or isinstance(value, (bool, int, float)) else [json.dumps(value, default=str)]


def trained_text(ex: SFTExample) -> str:
    """Every text of an example that training reads, in order: the conversation (each message's
    content, a model turn's reasoning and tool calls with their arguments, the tool results), the
    answer and its reasoning. The declared tools are the family's fixed specs and are left out."""
    return "\n".join(s for s in (*_strings(list(ex.messages)), ex.answer, ex.reasoning or "") if s)


# The fields of a trainer's input record (an SFT example `rsi.train.data.SFTExample`, an OPSD rollout
# `Rollout` with the teacher's privileged context, a GRPO line `rsi.train.grpo.GRPORollout`, a loop
# self-distillation record) in the order their text is read; any other field is read after them,
# except the ones below that hold no written text (ids, numbers, efforts) and the declared tools (the
# family's fixed specs). A field added to a record later is checked without a change here.
RECORD_TEXT_FIELDS = ("messages", "teacher_messages", "turns", "answer", "reasoning")
RECORD_NOT_TEXT = frozenset({"id", "group", "tools", "reasoning_effort", "teacher_reasoning_effort", "train_turns",
                             "output_token_ids", "weight", "reward", "complete"})


def record_text(record: Mapping[str, Any]) -> str:
    """Every text of a trainer's input record (a line of its JSONL file) that the trainer reads, in
    order: each message's content, a model turn's reasoning and tool calls with their arguments, the
    tool results - of the student's messages, the teacher's messages and the episode's turns -, then
    the final answer and its reasoning, then any other text field. For an SFT example it is
    `trained_text`."""
    fields = [*RECORD_TEXT_FIELDS, *sorted(k for k in record if k not in RECORD_TEXT_FIELDS
                                           and k not in RECORD_NOT_TEXT)]
    return "\n".join(s for f in fields for s in _strings(record.get(f)) if s)


def clean_records(records: Sequence[Mapping[str, Any]], stage: str = "TRAIN") -> list[Any]:
    """`trainable` for the records of a trainer's input file, on `record_text`: what is written
    right before a trainer reads it. Silent like SELECT's check (see `trainable`)."""
    return trainable(records, text_of=record_text, stage=stage)


def trainable(items: Sequence[Any], text_of: Callable[[Any], str], stage: str = "SELECT") -> list[Any]:
    """`items` without the ones whose text (`text_of`: all of what training would read of it) is a
    near-duplicate of a benchmark item (bundled benchmarks on disk, registered and installed user
    benchmarks) or carries a benchmark canary. Silent by contract: the result says nothing about
    what was removed, and the caller must not either. Without benchmark data (no bench root, or an
    empty one, and no registered user benchmark) nothing is checked. `StageFailure` when a
    registered benchmark cannot be covered: then nothing can be passed as clean."""
    from rsi.eval.benchmarks import bench_root, plugins, target
    from rsi.eval.isolation import filter_training_tasks

    root = bench_root()
    try:
        on_disk = os.path.isdir(root) and any(True for _ in os.scandir(root))
    except OSError:
        on_disk = False
    if not items or not (on_disk or plugins.user_benchmarks()):
        return list(items)
    try:
        index = target.training_index(root)
    except target.FilterUnavailable as e:
        raise StageFailure(f"{stage} cannot check the training examples against the benchmarks: {e}") from e
    return filter_training_tasks(list(items), text_of=text_of, index=index)


class Select:
    def __init__(self, rt: Runtime, scorer: ExperienceScorer = identity_scorer):
        self.rt, self.scorer = rt, scorer

    def __call__(self, ctx: StageContext, inp: SelectInput) -> SelectOutput:
        rt = self.rt
        strategy = rt.strategy(ctx)
        params = strategy.select.params
        target = answer_target(params)
        rows: dict[str, dict] = {}
        solved: dict[str, dict] = {}
        flagged: set[str] = set()
        rounds = []
        for ref in inp.candidate_refs:
            data = rt.get_json(ref)
            rounds.append(data)
            flagged.update(data.get("flagged_families") or ())
            rows.update({c["task_id"]: c for c in data["candidates"]})
            solved.update({c["task_id"]: c for c in data.get("solved") or ()})
        excluded = sorted(tid for tid, c in rows.items() if c.get("family") in flagged)
        trusted = {tid: c for tid, c in rows.items() if c.get("family") not in flagged}
        stats = [TaskStats(task_id=c["task_id"], domain=c["domain"], p_s=c["p_s"],
                           p_t=1.0 if c["solution"] else 0.0, redundancy=min(1.0, max(0.0, c["redundancy"])))
                 for c in trusted.values()]
        part = partition(stats)

        retain = sorted((c for c in solved.values() if c.get("family") not in flagged and c["solution"]),
                        key=lambda c: content_hash([ctx.seed, c["task_id"]]))[:int(params.get("max_retain", 512))]
        proposals, rewarded, prompts = self._proposals(rounds, rows, flagged, strategy.curriculum.params)
        tasks = {t.task_id: t for t in rt.tasks([a.stats.task_id for a in part.keep] + [c["task_id"] for c in retain])}
        # the verified answer each kept task's example is built from (VERIFY's `solution` record shape)
        solution = {a.stats.task_id: trusted[a.stats.task_id]["solution"] for a in part.keep}
        drawn = None
        if target == ANY:
            solution, drawn = self._any_answers(ctx, rounds, {tid: trusted[tid] for tid in solution}, tasks)
        solution_ids = [solution[a.stats.task_id]["attempt_id"] for a in part.keep]
        wanted = solution_ids + [c["solution"]["attempt_id"] for c in retain]
        attempts = {a.attempt_id: a for a in rt.attempts(wanted)}
        include_traces, trace_reason = tool_trace_policy(strategy)
        episodes = _Episodes(rt, [a for a in attempts.values() if a.tool_calls] if include_traces else [])
        tools_of: dict[str, tuple[dict[str, Any], ...] | None] = {}

        def family_tools(family: str) -> tuple[dict[str, Any], ...] | None:
            if family not in tools_of:
                tools_of[family] = offered_tools(family)
            return tools_of[family]

        # an answer a family's loop gave without calling a tool: its reasoning is that of the loop's request
        replies: dict[str, str] = {}
        for row, sol in [*((trusted[a.stats.task_id], solution[a.stats.task_id]) for a in part.keep),
                         *((c, c["solution"]) for c in retain)]:
            if family_tools(row.get("family", "")):
                rid = direct_reply_id(rt, attempts[sol["attempt_id"]])
                if rid is not None:
                    replies[sol["attempt_id"]] = rid
        # one pass over the generation's reasoning file for everything that becomes an example
        extra = (rt.extras.load(ctx.gen, wanted + [p["attempt_id"] for p in rewarded] + episodes.request_ids
                                + list(replies.values()))
                 if params.get("include_reasoning", True) else {})
        reasoning = {aid: e["reasoning"] for aid, e in extra.items() if e.get("reasoning")}
        effort = served_effort_name(rt.standard.reasoning_effort)
        left_out: Counter[str] = Counter()  # tool traces that do not become examples, by reason

        def candidate(row: dict, sol: dict, score: float, p_s: float) -> Candidate | None:
            """The example material of the verified answer `sol` of a task; None for a tool trace that is
            left out. An answer to a task whose family offers tools declares them, also without calls."""
            att = attempts[sol["attempt_id"]]
            family = row.get("family", "")
            cand = Candidate(row["task_id"], tasks[row["task_id"]].prompt, att.text,
                             reasoning.get(replies.get(att.attempt_id, att.attempt_id)), att.out_tokens, score, p_s,
                             family, row.get("kind", ""), tools=family_tools(family))
            if not att.tool_calls:
                episode = cand
            else:
                why, episode = ("not included", None) if not include_traces else episodes.build(att, cand, reasoning)
                if episode is None:
                    left_out[why] += 1
                    return None
            if episode.tools:
                try:
                    episode.example(effort, "")  # the renderer refuses what it cannot write as the server does
                except ValueError:
                    left_out["cannot be rendered as the server renders it"] += 1
                    return None
            return episode

        retain = [(c, cand) for c in retain if (cand := candidate(c, c["solution"], 0.0, c["p_s"])) is not None]
        n_retain_left_out = sum(left_out.values())
        cands = [cand for a in part.keep  # best frontier score first
                 if (cand := candidate(trusted[a.stats.task_id], solution[a.stats.task_id], a.score,
                                       a.stats.p_s)) is not None]
        n_tool_trace = sum(left_out.values()) - n_retain_left_out
        n_built = len(cands)
        # the proposer's examples: prompt of a rewarded proposal -> the proposal (with its reasoning)
        proposer: list[SFTExample] = []
        for p in rewarded:
            att = rt.registry.get(Attempt, p["attempt_id"])
            if att is not None and att.text:
                proposer.append(SFTExample(
                    messages=tuple(prompts[p["attempt_id"]]), answer=att.text, reasoning=reasoning.get(att.attempt_id),
                    reasoning_effort=served_effort_name(att.config.reasoning_effort), weight=1.0,
                    id=f"proposal:{att.attempt_id}"))
        # Benchmark items stay out of every training example, the solver's and the proposer's, checked on
        # everything training reads of it. Silent: what this removes is not recorded anywhere; in the counts
        # below a solver example is part of n_redundant, a proposer example is one of the rewarded proposals
        # (`rewarded` in proposals.jsonl) that are not in proposer_examples.jsonl.
        clean = {id(x) for x in trainable(
            [*cands, *(kept for _, kept in retain), *proposer],
            text_of=lambda x: trained_text(x if isinstance(x, SFTExample) else x.example(effort, "")))}
        cands = [c for c in cands if id(c) in clean]
        retain = [(c, kept) for c, kept in retain if id(kept) in clean]
        proposer = [ex for ex in proposer if id(ex) in clean]
        scores = self.scorer(cands)
        order = [i for i in sorted(range(len(cands)), key=lambda i: (-scores[i], i)) if scores[i] > 0]
        keep, sims = redundancy_filter([cands[i].prompt + "\n" + cands[i].answer for i in order],
                                       [(cands[i].family, cands[i].kind) for i in order],
                                       float(params.get("max_similarity", 0.9)))
        similarity = dict(zip(order, sims))
        distinct = [i for i, ok in zip(order, keep) if ok]
        limit = len(distinct)
        if params.get("gradient_mode", "none") == "none":  # else TRAIN cuts, by the gradient score
            limit = math.ceil(float(params.get("fraction", 1.0)) * limit)
            if "max_examples" in params:
                limit = min(limit, int(params["max_examples"]))
        rank = {i: r for r, i in enumerate(distinct[:limit])}

        selected, experiences = [], []
        for i, c in enumerate(cands):
            row, sol = trusted[c.task_id], solution[c.task_id]
            from_student = sol["role"] == "student"
            exp = Experience(
                exp_id=content_hash([c.task_id, sol["attempt_id"], ctx.input_hash]),
                task_id=c.task_id, student_attempt_ids=tuple(row["student_attempt_ids"]),
                # the verified answer the example is built from; a student sample when role is "student"
                teacher_attempt_id=sol["attempt_id"],
                teacher_cost_tokens=row["teacher_cost_tokens"],
                scores={"select": scores[i], "frontier": c.frontier_score, "p_s": c.p_s,
                        "solution_tokens": float(c.out_tokens), "from_student": float(from_student),
                        "student_failed": float(c.p_s <= 0.0), "teacher_solved": float(not from_student),
                        "redundancy": similarity.get(i, 0.0), "carried": float(bool(row.get("carried")))},
                selected=i in rank)
            rt.put_record(ctx, exp)
            ex = c.example(effort, exp.exp_id)
            if i in rank:
                selected.append((rank[i], ex.to_dict()))
            experiences.append({**ex.to_dict(), "meta": {
                "task_id": c.task_id, "family": c.family, "domain": row["domain"], "kind": c.kind,
                "label": _label(c.p_s), "solved_by": sol["role"], "level": sol["level"],
                "p_s": c.p_s, "frontier": c.frontier_score,
                "shortest_tokens": c.out_tokens if sol is row["solution"] else int(row["solution"]["out_tokens"]),
                "teacher_cost_tokens": row["teacher_cost_tokens"], "carried": bool(row.get("carried")),
                "select": scores[i], "redundancy": similarity.get(i, 0.0), "selected": i in rank,
                "rank": rank.get(i)}})
        for c, kept in retain:  # tasks the student solved every time: not training material, kept for retain sets
            if not (kept.answer or kept.reasoning):
                continue
            ex = kept.example(effort, f"retain:{c['task_id']}")
            experiences.append({**ex.to_dict(), "meta": {
                "task_id": c["task_id"], "family": c.get("family", ""), "domain": c["domain"], "kind": c["kind"],
                "label": "student_solved", "solved_by": "student", "level": 0, "p_s": c["p_s"], "frontier": 0.0,
                "shortest_tokens": kept.out_tokens, "teacher_cost_tokens": 0, "carried": False,
                "select": 0.0, "redundancy": 0.0, "selected": False, "rank": None}})

        data = _jsonl([ex for _, ex in sorted(selected, key=lambda x: x[0])])
        files = {EXPERIENCES: _jsonl(experiences), PROPOSER_EXAMPLES: _jsonl([ex.to_dict() for ex in proposer]),
                 PROPOSALS: _jsonl(proposals)}
        for name, blob in files.items():
            (ctx.work_dir / name).write_bytes(blob)
        accepted = [p["reward"] for p in proposals if p["status"] == ACCEPTED]
        summary = {"n_tasks": len(rows), "keep": len(part.keep), "drop": len(part.drop), "hold": len(part.hold),
                   "n_selected": len(selected), "with_reasoning": sum(cands[i].reasoning is not None for i in rank),
                   "unsolved_pool": sorted(a.stats.task_id for a in part.hold),
                   "flagged_families": sorted(flagged), "n_excluded_flagged": len(excluded),
                   # keep = n_tool_trace + n_scored_out + n_redundant + n_over_limit + n_selected
                   "n_tool_trace": n_tool_trace, "n_scored_out": len(cands) - len(order),
                   "n_redundant": n_built - (len(cands) - len(order)) - len(distinct),
                   "n_over_limit": len(distinct) - len(rank), "n_retain": len(experiences) - len(cands),
                   "tool_traces": {"include": include_traces, "reason": trace_reason,
                                   "n_rendered": sum(bool(c.turns) for c in cands) + sum(bool(k.turns) for _, k in retain),
                                   "left_out": dict(sorted(left_out.items()))},
                   "labels": {lab: sum(e["meta"]["label"] == lab for e in experiences)
                              for lab in ("student_failed", "student_unstable", "student_solved")},
                   "n_proposals": len(proposals), "n_proposer_examples": len(proposer),
                   "mean_proposer_reward": round(sum(accepted) / len(accepted), 6) if accepted else None,
                   "files": {name: rt.put_blob(ctx, name, blob) for name, blob in files.items()}}
        if drawn is not None:
            summary["target"] = drawn
        (ctx.work_dir / "select_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
        return SelectOutput(selected_set_ref=rt.put_blob(ctx, "selected.jsonl", data),
                            n_candidates=len(part.keep), n_selected=len(selected))

    def _any_answers(self, ctx: StageContext, rounds: Sequence[dict], rows: Mapping[str, dict],
                     tasks: Mapping[str, Task]) -> tuple[dict[str, dict], dict[str, Any]]:
        """`select.params.target` any: per task of `rows` a random one of its verified answers that
        passed verification twice, as VERIFY's `solution` record; and how they were drawn.

        The verified answers are the ones VERIFY rechecks (`rsi.pipeline.verify`): from the attempt
        sets its candidates name, the student's correct samples and, below p_S = 1, the teacher's
        winner; of a task carried over from the unsolved pool the winner alone. Those that failed
        VERIFY's recheck are not among them. The order in which they are tried is a shuffle seeded
        by the stage seed and the task id only; VERIFY's shortest answer has passed twice already,
        any other is verified again here through the task's family."""
        rt = self.rt
        pools: dict[str, list[str]] = {}
        for data in rounds:
            mine = [c for c in data["candidates"] if rows.get(c["task_id"]) is c]  # the row that is in `rows`
            if not mine:
                continue
            refs = [data.get(k) for k in ("student_attempt_set_ref", "teacher_attempt_set_ref")]
            if None in refs:
                raise StageFailure("strategy select.params.target=any needs the attempt sets VERIFY names next to its "
                                   "candidates (student_attempt_set_ref, teacher_attempt_set_ref); these candidates "
                                   "name none, so the task's other verified answers are not known")
            student, teacher = rt.get_json(refs[0]), rt.get_json(refs[1])["results"]
            failed = set(data.get("recheck_failed") or ())
            for c in mine:
                tid, shortest = c["task_id"], c["solution"]["attempt_id"]
                if c.get("carried"):
                    pool = [shortest]
                else:
                    pool = [a for a, ok in zip(student["attempts"].get(tid, ()), student["passed"].get(tid, ())) if ok]
                    winner = (teacher.get(tid) or {}).get("winner")
                    if winner and c["p_s"] < 1.0:
                        pool.append(winner)
                pools[tid] = sorted((set(pool) - failed) | {shortest})
        counts: Counter[str] = Counter()

        async def main() -> list[dict]:
            sem = asyncio.Semaphore(rt.verify_concurrency)

            async def draw(tid: str) -> dict:
                shortest = rows[tid]["solution"]
                order = list(pools[tid])
                random.Random(derive_seed(ctx.seed, "select-target", tid)).shuffle(order)
                for aid in order:
                    if aid == shortest["attempt_id"]:
                        return shortest
                    att = rt.registry.get(Attempt, aid)
                    if att is None:
                        raise StageFailure(f"verified answer {aid} of task {tid} is not in the registry")
                    counts["n_rechecked"] += 1
                    if (await verify_answer(rt, tasks[tid], att, sem)).passed:
                        return {"attempt_id": aid, "role": att.role.value, "level": att.level,
                                "out_tokens": att.out_tokens}
                    counts["n_recheck_failed"] += 1
                return shortest  # not reached: the shortest answer is in every pool

            return await asyncio.gather(*[draw(tid) for tid in rows])

        chosen = dict(zip(rows, asyncio.run(main())))
        return chosen, {"mode": ANY, "n_tasks": len(rows), "n_verified_answers": sum(map(len, pools.values())),
                        "n_not_shortest": sum(chosen[t] is not rows[t]["solution"] for t in rows),
                        "n_rechecked": counts["n_rechecked"], "n_recheck_failed": counts["n_recheck_failed"]}

    def _proposals(self, rounds: Sequence[dict], rows: dict[str, dict], flagged: set[str],
                   params: dict) -> tuple[list[dict], list[dict], dict[str, list[dict]]]:
        """(the reward of every proposal call of the rounds, those above the threshold whose prompt
        was recorded, the recorded prompts by attempt id)."""
        rt = self.rt
        lam = float(params.get("lambda_rep", DEFAULT_LAMBDA))
        threshold = float(params.get("proposer_reward_threshold", 0.2))
        proposals: list[dict] = []
        prompts: dict[str, list[dict]] = {}
        seen: set[str] = set()
        for data in rounds:
            ref = data.get("task_set_ref")
            if ref is None or ref in seen:  # candidates written before the task set was recorded with them
                continue
            seen.add(ref)
            ts = rt.get_json(ref)
            if ts.get("prompts_ref"):
                prompts.update(rt.get_json(ts["prompts_ref"]))
            for r in ts["records"]:
                family = r.get("family", "azr")
                if family in flagged:
                    continue
                # a task that is no candidate was solved every time (or never sampled): no frontier value
                terms = [(rows[t]["p_s"], 1.0 if rows[t]["solution"] else 0.0) if t in rows else (1.0, 0.0)
                         for t in r["task_ids"]]
                reward = proposal_reward(r["status"] == ACCEPTED, terms, min(1.0, max(0.0, r["redundancy"])), lam)
                proposals.append({"family": family, "round": ts.get("round", 0), "index": r["index"],
                                  "attempt_id": r["attempt_id"], "status": r["status"],
                                  "task_ids": list(r["task_ids"]), "redundancy": r["redundancy"],
                                  "n_frontier": sum((1.0 - p) * t > 0 for p, t in terms),
                                  "reward": round(reward, 6), "rewarded": False})
        best = [p for p in proposals if p["status"] == ACCEPTED and p["reward"] > threshold
                and p["attempt_id"] in prompts]
        for p in best:  # a fact about the reward, settled before any example is built or left out
            p["rewarded"] = True
        return proposals, best, prompts


def load_experiences(path: Any) -> list[tuple[SFTExample, dict[str, Any]]]:
    """(example, meta) pairs of an `experiences.jsonl` written by SELECT."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                meta = d.pop("meta", None) or {}
                out.append((SFTExample.from_dict(d), meta))
    return out
