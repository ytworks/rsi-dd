"""On-policy data for the round-based trainers (docs/PLAN.md §4.7 "ラウンド制オンポリシー")
and the probe that stops the rounds. Everything here runs in the dev image: it talks to the
model servers and to the sandbox, never to torch.

    samples   k answers per selected task from the adapter a round starts from, at the
              standard inference config (`sample_rollouts`), or the STUDENT stage's own
              samples when that adapter is still the one STUDENT used (`student_samples`:
              the first round then costs no request)
    OPSD      `opsd_rollouts`: `rsi.train.data.Rollout` records; the teacher sees the same
              prompt plus the privileged context, the verified solution of the task
    GRPO      `grpo_rollouts`: one group per task, reward R = 1[verified] * (1 - lambda * tokens / B_std)
    probe     `run_probe`: accuracy on procedurally generated tasks of the `dev` split
              (`rsi.eval.holdout_gen`; never the gate), `stop_after` / `best_round`

Samples are not written to the registry: they come from adapters that are no checkpoints, and
the capability profile of the next generation is computed from the registry's attempts. They
are kept as JSONL chunks in the stage's work directory, so an interrupted sampling pass
continues with the missing chunks.

A sample of TRAIN's rounds is one attempt through the task's family (`family_loop=True`):
`family.attempt` runs the function-calling loop of a tool-use task, with the tool-call cap of
`rsi.pipeline.runtime.with_tool_calls` (as STUDENT samples it), and is one request for every
other family. Without `family_loop` (Track B's loop self-distillation) a sample is one plain
request with the task prompt and no tools, as before. Verdicts come from
`rsi.pipeline.runtime.verify_answer`, i.e. from the task's family, over the final answer and,
for a tool loop, its trace (a rejected tool call fails the sample).

Episodes. A sample reached through tool calls is recorded with `turns`: every model turn (its
text, its reasoning when the server returned one, its tool calls as the server returned them)
followed by the tool results the loop sent back, then `answer` / `reasoning`, the final reply
(empty when the episode ended after tool results: a rejected call, or no tokens left). Every
sample of a task whose family offers tools carries them (`tools`; `rsi.pipeline.select.offered_tools`).
The training records render an episode as SELECT renders its examples (`rsi.train.data`): one
sequence of prompt, model turns, tool results and final reply, every model turn in the loss
and no tool result, the tools declared throughout. That sequence is what the model saw: the
family's loop declares the tools on every request and sends every earlier turn back with its
reasoning (`rsi.curriculum.families.tool_use.turn_message`), so the input of turn k is the
sequence before turn k, and GRPO / OPSD score every turn under the input it was sampled with.
Each turn rebuilt here from the stored requests is checked against the digest the loop recorded
of what it sent (`turn_sha256` of the trace, `tool_use.turn_digest`); an episode whose model saw
something else (an episode recorded before turns went back with their reasoning, a reasoning
that was not kept) becomes no record (`NOT_AS_SAMPLED`). A sample that cannot be rendered
exactly as the server renders it (e.g. a call whose arguments are no JSON object), or whose
tool calls are not an executed episode, becomes no record either; `opsd_rollouts` /
`grpo_rollouts` count it under its reason (`left_out`), and a GRPO group is then formed by the
samples that remain.

Benchmark material. A sample is the student's own text, which SELECT never saw: before TRAIN
writes the records for a trainer it checks every one against the benchmarks on all the text
the trainer reads of it - prompt, episode turns, final answer and reasoning, and the OPSD
teacher's privileged context (`rsi.pipeline.select.clean_records`) - and leaves out, silently,
those that hold a benchmark item or a canary; GRPO's groups and their learning signal
(`mixed_groups`) are judged on what is left. A records file written earlier (a resumed stage)
is checked again before it is trained on (`rsi.pipeline.train`).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from rsi.curriculum.families.tool_use import turn_digest, turn_message
from rsi.eval.harness import evaluate
from rsi.eval.holdout_gen import generate, split_of
from rsi.orchestrator.budget import BudgetExceeded, check_start_on, settle_on
from rsi.orchestrator.stages import StageContext, StageFailure
from rsi.pipeline.runtime import (
    RecordingClient,
    Runtime,
    family_for,
    verify_answer,
    with_tool_calls,
)
from rsi.pipeline.select import direct_reply_id, final_turn_id, offered_tools
from rsi.serve.client import Completion
from rsi.store.schemas import Attempt, InferenceConfig, Role, Task, Verdict, derive_seed
from rsi.teacher.ladder import failure_feedback
from rsi.train.data import Rollout

PROBE_SPLIT = "dev"
CHUNK_TASKS = 64
MAX_FAILED_FRACTION = 0.1  # of the requests of one sampling pass or one probe; above it nothing is kept

PRIVILEGED_HEADER = "\n\n[Reference solution. An automatic verifier has confirmed that it is correct.]\n"
PRIVILEGED_FOOTER = ("\n[End of the reference solution.]\n\n"
                     "Solve the task and answer in exactly the format the task asks for.")


@dataclass(frozen=True)
class Item:
    """One selected experience: the task and its verified solution."""

    exp_id: str
    task: Task
    answer: str
    reasoning: str | None = None
    p_s: float | None = None  # the student's pass rate on the task
    from_student: bool | None = None  # the solution is one of the student's own samples
    student_attempt_ids: tuple[str, ...] = ()
    tools: tuple[dict[str, Any], ...] | None = None  # the tools offered at the task (its family's)
    turns: tuple[dict[str, Any], ...] = ()  # the solution's episode before its final answer


def task_tools(task: Task) -> tuple[dict[str, Any], ...] | None:
    """The tools the task's family offers in its function-calling loop; None when it offers none
    (or no family owns the task)."""
    try:
        name = family_for(task).name
    except StageFailure:
        return None
    return offered_tools(name, task)


# ---------------------------------------------------------------- feedback, through the task's family

def revision_feedback(task: Task, verdict: Verdict) -> str:
    """The revision instruction the teacher ladder would send for this failed answer: the task
    family's feedback, else the ladder's own. Built from the verdict's flags only."""
    try:
        return family_for(task).feedback(verdict)
    except StageFailure:  # no family owns this kind
        return failure_feedback(verdict)


# ---------------------------------------------------------------- privileged context

def teacher_messages(prompt: str, answer: str, reasoning: str | None = None) -> list[dict[str, str]]:
    """What the OPSD teacher sees: the student's prompt followed by the verified solution
    (its reasoning too when given)."""
    body = answer if not reasoning else f"Reasoning:\n{reasoning}\n\nAnswer:\n{answer}"
    return [{"role": "user", "content": prompt + PRIVILEGED_HEADER + body + PRIVILEGED_FOOTER}]


# ---------------------------------------------------------------- sampling

class Sampler:
    """A completion client behind the stage budget that keeps the reasoning and the finish reason.

    Budget as in `RecordingClient`: the worst case of a request is checked before it is sent and
    what it produced is charged afterwards; once a charge is refused every later call raises it.
    """

    def __init__(self, ctx: StageContext, inner: Any, *, model: str = ""):
        self.ctx, self.inner = ctx, inner
        self.model = model
        self.exceeded: BudgetExceeded | None = None

    async def aclose(self) -> None:
        close = getattr(self.inner, "aclose", None)
        if close is not None:
            await close()

    async def request(self, **kw: Any) -> Completion:
        """Persist the response before settling. Recovery of the same key never pays or samples twice."""
        if self.exceeded is not None:
            raise self.exceeded
        budget = self.ctx.budget
        spec = {**kw, "config": kw["config"].model_dump(mode="json"), "model": self.model,
                "input_hash": self.ctx.input_hash}
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        key = f"rollout:{digest}"
        path = self.ctx.work_dir / "rollout_responses" / digest[:2] / f"{digest}.json"
        try:
            cached = path.is_file()
            if cached:
                row = json.loads(path.read_bytes())
                full = Completion(attempt=Attempt.model_validate(row.pop("attempt")), **row)
            else:
                check_start_on(budget)
                budget.check(tokens=kw["config"].max_tokens)
                try:
                    if hasattr(self.inner, "complete_full"):
                        full = await self.inner.complete_full(**kw)
                    else:
                        full = Completion(attempt=await self.inner.complete(**kw))
                except Exception as err:
                    if cost := getattr(err, "gpu_s", 0):
                        settle_on(budget, None, gpu_s=cost, detail={"kind": "request", "outcome": "failed"})
                    raise
                row = {f.name: getattr(full, f.name, None) for f in fields(Completion)
                       if f.name != "attempt" and hasattr(full, f.name)}
                row["attempt"] = full.attempt.model_dump(mode="json")
                _write(path, json.dumps(row, ensure_ascii=False).encode())
            if not cached or (hasattr(budget, "settle") and not budget.settled(key)):
                settle_on(budget, key, tokens=full.attempt.out_tokens, gpu_s=full.attempt.gpu_s,
                          detail={"kind": "request", "outcome": "ok", "rollout": True})
            budget.check()  # a cached response must not bypass an earlier overrun
            return full
        except BudgetExceeded as e:
            self.exceeded = e
            raise

    async def sample(self, *, task: Task, config: InferenceConfig, seed: int, ckpt: str) -> Completion:
        """One plain request with the task prompt, no tools."""
        return await self.request(task_id=task.task_id, prompt=task.prompt, config=config, seed=seed,
                                  role=Role.student, level=0, ckpt=ckpt)


class Requests:
    """The client a task family's `attempt` gets for one sample: its requests go through the
    `Sampler` (and its budget) and are kept, in the order they were made, with the reasoning and
    finish reason the `Attempt` record has no field for."""

    def __init__(self, sampler: Sampler):
        self.sampler = sampler
        self.made: list[Completion] = []

    async def complete_full(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                            role: Role = Role.student, level: int = 0, ckpt: str = "",
                            messages: list[dict] | None = None, tools: list[dict] | None = None) -> Completion:
        """One request, with its reasoning (a tool loop sends it back with the turn)."""
        full = await self.sampler.request(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role,
                                          level=level, ckpt=ckpt, messages=messages, tools=tools)
        self.made.append(full)
        return full

    async def complete(self, **kw: Any) -> Attempt:
        return (await self.complete_full(**kw)).attempt


def _sample_record(task_id: str, index: int, *, answer: str, reasoning: str | None, out_tokens: int,
                   max_tokens: int, finish_reason: str | None, passed: bool | None, flags: Sequence[str] = (),
                   source: str, tool_calls: bool = False) -> dict:
    truncated = out_tokens >= max_tokens or finish_reason == "length"
    return {"task_id": task_id, "index": index, "answer": answer, "reasoning": reasoning or None,
            "out_tokens": out_tokens, "complete": not truncated, "passed": passed, "flags": list(flags),
            "source": source, "tool_calls": tool_calls}


# ---------------------------------------------------------------- episodes

class EpisodeError(ValueError):
    """The requests of an attempt do not make up the episode its tool trace describes."""


class NotAsSampled(EpisodeError):
    """A model turn rebuilt from the stored requests is not what the loop sent back to the model."""


def episode_turns(att: Attempt, requests: Sequence[tuple[Attempt, str | None]]) -> tuple[list[dict], int | None]:
    """(the messages between the task prompt and the final reply, the index of the final reply's
    request or None) of an attempt made of `requests` (in the order they were made, each with
    its reasoning).

    A request with tool calls is a model turn: an assistant message with its text, its reasoning
    and its calls as the server returned them (`tool_use.turn_message`), followed by one tool
    result per call as the family's loop sent it back (`tool_call_id` and `content` of the trace
    records of that request, `Attempt.tool_calls` of the attempt). A request without tool calls
    is the final reply; nothing may follow it, and its text is the attempt's answer.
    `EpisodeError` otherwise, and `NotAsSampled` when a turn's message differs from what the
    loop sent back with the later requests (its trace records' `turn_sha256`; a trace without
    one was recorded before the loop sent turns back with their reasoning).
    """
    by_request: dict[str, list[Mapping[str, Any]]] = {}
    for rec in att.tool_calls:
        if not (isinstance(rec, Mapping) and isinstance(rec.get("attempt_id"), str) and isinstance(rec.get("turn"), int)
                and isinstance(rec.get("content"), str)):
            raise EpisodeError("the tool calls are not a trace of executed calls")
        by_request.setdefault(rec["attempt_id"], []).append(rec)
    turns: list[dict] = []
    final = None
    for k, (req, reasoning) in enumerate(requests):
        if final is not None:
            raise EpisodeError("a request follows the final reply")
        if not req.tool_calls:
            final = k
            continue
        recs = by_request.pop(req.attempt_id, [])
        if len(recs) != len(req.tool_calls):
            raise EpisodeError(f"turn {k} made {len(req.tool_calls)} tool call(s), the trace records {len(recs)}")
        msg = turn_message(req.text, reasoning, req.tool_calls)
        if {r.get("turn_sha256") for r in recs} != {turn_digest(msg)}:
            raise NotAsSampled(f"turn {k} is not the message the loop sent back to the model")
        turns.append(msg)
        turns += [{"role": "tool", "tool_call_id": r.get("id") or "", "content": r["content"]} for r in recs]
    if by_request:
        raise EpisodeError("the trace records calls of requests that are not the attempt's")
    if (requests[final][0].text if final is not None else "") != att.text:
        raise EpisodeError("the final reply is not the attempt's answer")
    return turns, final


def sample_record(task_id: str, index: int, att: Attempt, requests: Sequence[tuple[Attempt, str | None, str | None]],
                  *, passed: bool | None, flags: Sequence[str] = (), source: str,
                  tools: Sequence[Mapping[str, Any]] | None = None) -> dict:
    """The record of one sample made through a family's `attempt` from its `requests` (attempt,
    reasoning, finish reason). A single request gives the record of `_sample_record`; an episode
    adds `turns`, and `answer` / `reasoning` / `complete` are those of its final reply. `tools`
    (the family's) are added when given. Tool calls that are not an executed episode give a
    record with `tool_calls` true and no `turns`, which never becomes a training record; one
    whose turns the model saw otherwise also has `not_as_sampled` true."""
    turns: list[dict] = []
    final = None
    not_as_sampled = False
    try:
        turns, final = episode_turns(att, [(a, r) for a, r, _ in requests])
    except NotAsSampled:
        not_as_sampled = True
    except EpisodeError:
        pass
    reasoning, complete = None, True
    if final is not None:
        req, reasoning, finish = requests[final]
        complete = not (req.out_tokens >= req.config.max_tokens or finish == "length")
    rec = {"task_id": task_id, "index": index, "answer": att.text, "reasoning": reasoning or None,
           "out_tokens": att.out_tokens, "complete": complete, "passed": passed, "flags": list(flags),
           "source": source, "tool_calls": bool(att.tool_calls)}
    if tools:
        rec["tools"] = [dict(t) for t in tools]
    if turns:
        rec["turns"] = turns
    if not_as_sampled:
        rec["not_as_sampled"] = True
    return rec


def recorded_requests(rt: Runtime, att: Attempt) -> list[Attempt] | None:
    """The recorded requests an attempt of the registry was made of, in order. A function-calling
    episode: its tool-call turns (the attempt ids in its trace) and its final reply when it made
    one (`reply_request`). A single request: the request of a family's loop that gave the reply
    without a tool call (`rsi.pipeline.select.direct_reply_id`), else the attempt itself. None when
    they are not all in the registry, or when tool calls of a single request were never executed."""
    if not att.tool_calls:
        if att.n_api_calls != 1:
            return None
        rid = direct_reply_id(rt, att)
        return [rt.registry.get(Attempt, rid) if rid is not None else att]
    ids = list(dict.fromkeys(r.get("attempt_id") if isinstance(r, Mapping) else None for r in att.tool_calls))
    if not all(isinstance(i, str) for i in ids):
        return None
    turns = [rt.registry.get(Attempt, i) for i in ids]
    if any(t is None for t in turns):
        return None
    final = reply_request(rt, att, turns)
    reqs = turns + ([final] if final is not None else [])
    return reqs if len(reqs) == att.n_api_calls else None


def reply_request(rt: Runtime, att: Attempt, turns: Sequence[Attempt]) -> Attempt | None:
    """The recorded request that gave the final reply of an attempt composed by a family's loop
    after the tool-call requests `turns`: found by the id `ToolUseFamily.attempt` gives it
    (`rsi.pipeline.select.final_turn_id`), and only if its text is the attempt's answer and it
    called no tool; None otherwise. Its reasoning is stored under its own id, not the attempt's."""
    rid = final_turn_id(att, turns)
    req = rt.registry.get(Attempt, rid) if rid is not None and rid != att.attempt_id else None
    return req if req is not None and req.text == att.text and not req.tool_calls else None


async def family_sample(task: Task, client: Requests, *, config: InferenceConfig, seed: int, ckpt: str) -> Attempt:
    """One student attempt at `task` through its family (`StageFailure` when no family owns it)."""
    family = family_for(task)
    return await family.attempt(client, task, config=config, seed=seed, ckpt=ckpt, role=Role.student, level=0)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sample_rollouts(rt: Runtime, ctx: StageContext, *, model: str, ckpt: str, tasks: Sequence[Task], k: int,
                    config: InferenceConfig, seed: int, verify: bool, cache_dir: Path,
                    family_loop: bool = False) -> list[dict]:
    """`k` samples per task from the served `model`; one record per sample, ordered by task, then index.

    With `family_loop` a sample is one attempt through the task's family at
    `with_tool_calls(rt, task, config)` (`sample_record`: a tool-use task's sample is an episode);
    without it one plain request with the task prompt. With `verify` every sample gets the task
    verifier's verdict (`passed`, `flags`); a single request cut off at the token cap fails
    without being run. Finished chunks of `CHUNK_TASKS` tasks are kept in `cache_dir` (a
    directory of the stage's work directory) and not requested again. Raises `StageFailure` when
    more than `MAX_FAILED_FRACTION` of a chunk's samples fail (nothing of that chunk is kept).
    """
    chunks = [list(tasks[i:i + CHUNK_TASKS]) for i in range(0, len(tasks), CHUNK_TASKS)]

    async def main() -> list[dict]:
        client = Sampler(ctx, rt.client_factory(model), model=model)
        sem = asyncio.Semaphore(rt.verify_concurrency)

        async def one(task: Task, i: int) -> dict | None:
            sample_seed = derive_seed(seed, task.task_id, "rollout", i)
            requests = Requests(client)
            try:
                if family_loop:
                    att = await family_sample(task, requests, config=with_tool_calls(rt, task, config),
                                              seed=sample_seed, ckpt=ckpt)
                else:
                    full = await client.sample(task=task, config=config, ckpt=ckpt, seed=sample_seed)
                    att = full.attempt
            except (asyncio.CancelledError, StageFailure):
                raise
            except Exception:  # noqa: BLE001 - counted below; a refused charge is raised after the chunk
                return None
            passed, flags = None, ()
            if verify:
                verdict = await verify_answer(rt, task, att, sem)
                passed, flags = verdict.passed, verdict.flags
            if family_loop:
                return sample_record(task.task_id, i, att,
                                     [(f.attempt, f.reasoning, f.finish_reason) for f in requests.made],
                                     passed=passed, flags=flags, source="sampled", tools=task_tools(task))
            return _sample_record(task.task_id, i, answer=att.text, reasoning=full.reasoning,
                                  out_tokens=att.out_tokens, max_tokens=config.max_tokens,
                                  finish_reason=full.finish_reason, passed=passed, flags=flags, source="sampled",
                                  tool_calls=bool(att.tool_calls))

        out: list[dict] = []
        try:
            for n, chunk in enumerate(chunks):
                path = cache_dir / f"chunk-{n:05d}.jsonl"
                if path.is_file():
                    out += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    continue
                got = await asyncio.gather(*[one(t, i) for t in chunk for i in range(k)])
                if client.exceeded is not None:
                    raise client.exceeded
                failed = sum(g is None for g in got)
                if failed > MAX_FAILED_FRACTION * len(got):
                    raise StageFailure(f"{failed} of {len(got)} rollout requests to {model!r} failed; is the "
                                       f"server at {rt.urls} serving it? Rerun to continue from this chunk.")
                recs = [g for g in got if g is not None]
                _write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode())
                out += recs
        finally:
            await client.aclose()
        return out

    return asyncio.run(main())


def student_samples(rt: Runtime, gen: int, items: Sequence[Item], k: int, adapter_hash: str | None,
                    config: InferenceConfig, *, need_verdicts: bool = False) -> list[dict] | None:
    """The STUDENT stage's samples of the items' tasks as rollout samples (`sample_record`; up to
    `k` per task, in sampling order), or None unless every task has at least one sample that is
    on-policy for `adapter_hash`: an attempt at `with_tool_calls(rt, task, config)` - the config
    STUDENT samples a task with - by a checkpoint with exactly that adapter (None: the base
    model), all of whose requests are recorded (`recorded_requests`: one request without tool
    calls, or a function-calling episode). With `need_verdicts` a sample without a stored
    verdict also means None.
    """
    ckpt_adapter: dict[str, str | None] = {}

    def on_policy(att: Attempt | None, task: Task) -> bool:
        if att is None or att.role != Role.student or att.config != with_tool_calls(rt, task, config):
            return False
        if att.ckpt not in ckpt_adapter:
            try:
                ckpt_adapter[att.ckpt] = rt.lineage.checkpoint(att.ckpt).adapter_hash
            except Exception:  # noqa: BLE001 - not a checkpoint of this lineage
                ckpt_adapter[att.ckpt] = "?"
        return ckpt_adapter[att.ckpt] == adapter_hash

    chosen: list[tuple[Item, list[tuple[Attempt, list[Attempt]]]]] = []
    for item in items:
        usable = []
        for att in (rt.registry.get(Attempt, aid) for aid in item.student_attempt_ids):
            reqs = recorded_requests(rt, att) if on_policy(att, item.task) else None
            if reqs is not None:
                usable.append((att, reqs))
        if not usable:
            return None
        chosen.append((item, usable[:k]))
    verdicts = rt.verdict_index(gen)
    extra = rt.extras.load(gen, [r.attempt_id for _, atts in chosen for _, reqs in atts for r in reqs])
    out: list[dict] = []
    for item, atts in chosen:
        tools = task_tools(item.task)
        for i, (att, reqs) in enumerate(atts):
            v = verdicts.get(att.attempt_id)
            if v is None and need_verdicts:
                return None
            made = [(r, extra.get(r.attempt_id, {}).get("reasoning"), extra.get(r.attempt_id, {}).get("finish_reason"))
                    for r in reqs]
            out.append(sample_record(item.task.task_id, i, att, made, passed=None if v is None else v.passed,
                                     flags=() if v is None else v.flags, source="student_stage", tools=tools))
    return out


# ---------------------------------------------------------------- training records

NO_TEXT = "no text"
NOT_AN_EPISODE = "tool calls that are not an executed episode"
NOT_AS_SAMPLED = "turns the model saw otherwise than training renders them"
UNRENDERABLE = "cannot be rendered as the server renders it"


def _unusable(sample: Mapping[str, Any]) -> str | None:
    """Why a sample cannot become a training record, or None. It needs something the model
    wrote (text, reasoning or a tool-call turn); tool calls must come with their episode, as
    the model saw it."""
    if sample.get("not_as_sampled"):
        return NOT_AS_SAMPLED
    if sample.get("tool_calls") and not sample.get("turns"):
        return NOT_AN_EPISODE
    if not (sample["answer"] or sample["reasoning"] or sample.get("turns")):
        return NO_TEXT
    return None


def _episode(s: Mapping[str, Any]) -> dict[str, Any]:
    """The `tools` / `turns` arguments of a record built from sample `s`."""
    return {"tools": s.get("tools") or None, "turns": tuple(s.get("turns") or ())}


def opsd_rollouts(items: Sequence[Item], samples: Sequence[dict], *, effort: str | float,
                  round_no: int, privileged_reasoning: bool = False,
                  left_out: Counter | None = None) -> list[Rollout]:
    """One `Rollout` per usable sample (`_unusable`); the samples left out are counted in
    `left_out` by reason. A sample cut off at the token cap is kept as an incomplete rollout:
    the student did write those tokens. An episode is the student's whole sequence of model
    turns; the teacher sees the same tools, turns and final reply after its privileged prompt."""
    by_task = {it.task.task_id: it for it in items}
    out = []
    for s in samples:
        item = by_task.get(s["task_id"])
        if item is None:
            continue
        why = _unusable(s)
        if why is None:
            prompt = item.task.prompt
            try:
                out.append(Rollout(
                    messages=({"role": "user", "content": prompt},),
                    teacher_messages=tuple(teacher_messages(prompt, item.answer,
                                                            item.reasoning if privileged_reasoning else None)),
                    answer=s["answer"], reasoning=s["reasoning"], complete=bool(s["complete"]),
                    reasoning_effort=effort, id=f"{item.exp_id}:r{round_no}:{s['index']}", **_episode(s)))
                continue
            except ValueError:  # rsi.train.data refuses what it cannot render as the server does
                why = UNRENDERABLE
        if left_out is not None:
            left_out[why] += 1
    return out


def grpo_reward(passed: bool, out_tokens: int, b_std: int, lambda_len: float) -> float:
    """R = 1[verified] * (1 - lambda_len * tokens / B_std) (PLAN §4.7 item 5), never below 0."""
    if not passed:
        return 0.0
    return max(0.0, 1.0 - lambda_len * out_tokens / b_std)


def grpo_rollouts(items: Sequence[Item], samples: Sequence[dict], *, effort: str | float, round_no: int,
                  b_std: int, lambda_len: float, left_out: Counter | None = None) -> list[dict]:
    """Lines for `rsi.train.grpo.train_grpo`: the usable samples of one task form one group (the
    others are counted in `left_out` by reason). An episode's line carries its `tools` and
    `turns`; its reward is that of its verdict, which covers the final answer and the trace,
    and of all its output tokens."""
    by_task = {it.task.task_id: it for it in items}
    out = []
    for s in samples:
        item = by_task.get(s["task_id"])
        if item is None:
            continue
        why = _unusable(s)
        if why is None:
            if s["passed"] is None:
                raise ValueError(f"sample {s['index']} of task {s['task_id']} has no verdict; GRPO needs one")
            line = {"id": f"{item.exp_id}:r{round_no}:{s['index']}", "group": item.task.task_id,
                    "messages": [{"role": "user", "content": item.task.prompt}], "answer": s["answer"],
                    "reasoning": s["reasoning"], "complete": bool(s["complete"]), "reasoning_effort": effort,
                    "reward": grpo_reward(bool(s["passed"]), int(s["out_tokens"]), b_std, lambda_len)}
            episode = _episode(s)
            if episode["tools"] or episode["turns"]:
                try:  # what train_grpo renders: the same record as a Rollout
                    ro = Rollout(messages=line["messages"], teacher_messages=line["messages"], answer=line["answer"],
                                 reasoning=line["reasoning"], complete=line["complete"], reasoning_effort=effort,
                                 **episode)
                except ValueError:
                    why = UNRENDERABLE
                else:
                    line.update({k: [dict(m) for m in v] for k, v in (("tools", ro.tools), ("turns", ro.turns)) if v})
        if why is None:
            out.append(line)
        elif left_out is not None:
            left_out[why] += 1
    return out


def mixed_groups(lines: Sequence[dict]) -> int:
    """Groups whose rewards are not all equal: the only ones GRPO learns from."""
    rewards: dict[Any, set[float]] = {}
    for ln in lines:
        rewards.setdefault(ln["group"], set()).add(ln["reward"])
    return sum(len(r) > 1 for r in rewards.values())


# ---------------------------------------------------------------- probe

def probe_tasks(seed: int, n_per_template: int, domains: Sequence[str] | None = None) -> list[Task]:
    """Procedural tasks of the `dev` split. The gate and the sealed split are never used to stop
    or to pick a round (PLAN §4.9, rule 7)."""
    tasks = generate(PROBE_SPLIT, seed, n_per_template, list(domains) if domains else None)
    stray = [t.task_id for t in tasks if split_of(t.prompt) != PROBE_SPLIT]
    if stray:
        raise RuntimeError(f"probe tasks outside the {PROBE_SPLIT} split: {stray[:3]}")
    return tasks


def run_probe(rt: Runtime, ctx: StageContext, *, model: str, ckpt: str, tasks: list[Task],
              seeds: list[int]) -> dict:
    """Accuracy of the served `model` on `tasks` at the standard config. Nothing is stored."""
    async def main():
        client = RecordingClient(rt, ctx, rt.client_factory(model), store=False)
        try:
            res = await evaluate(client, tasks, rt.standard, seeds, ckpt, concurrency=rt.max_concurrency)
        finally:
            await client.aclose()
        client.raise_if_exceeded()
        return res

    res = asyncio.run(main())
    failed = sum(r.failed for r in res)
    if failed > MAX_FAILED_FRACTION * len(res):
        raise StageFailure(f"{failed} of {len(res)} probe requests to {model!r} failed, e.g. "
                           f"{next(r.error for r in res if r.failed)!r}; rerun to probe again")
    by: dict[str, list[bool]] = {}
    for r in res:
        by.setdefault(r.domain, []).append(r.correct)
    n = max(len(res), 1)
    return {"accuracy": round(sum(r.correct for r in res) / n, 6), "n": len(res),
            "correct": sum(r.correct for r in res), "failed": failed,
            "truncated": sum(r.truncated for r in res),
            "mean_tokens": round(sum(r.out_tokens for r in res) / n, 2),
            "accuracy_by_domain": {d: round(sum(v) / len(v), 6) for d, v in sorted(by.items())}}


def best_round(scores: Sequence[float]) -> int:
    """Index of the best probe score; the earliest one on a tie."""
    if not scores:
        raise ValueError("no probe scores")
    return max(range(len(scores)), key=lambda i: (scores[i], -i))


def stop_after(scores: Sequence[float], patience: int) -> bool:
    """True when the last `patience` scores did not improve on the best one before them."""
    return bool(scores) and len(scores) - 1 - best_round(scores) >= patience
