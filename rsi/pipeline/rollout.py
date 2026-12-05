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
"""
from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.eval.harness import evaluate
from rsi.eval.holdout_gen import generate, split_of
from rsi.orchestrator.budget import BudgetExceeded
from rsi.orchestrator.stages import StageContext, StageFailure
from rsi.pipeline import runtime as _runtime
from rsi.pipeline.runtime import RecordingClient, Runtime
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


# ---------------------------------------------------------------- verifier, through the task's family

async def verify_sample(rt: Runtime, task: Task, att: Attempt, sem: asyncio.Semaphore) -> Verdict:
    """Verdict of one sampled answer, as the STUDENT stage gets it: through the task's family
    where the runtime dispatches on families, and failed without a run when it was cut off."""
    family_aware = getattr(_runtime, "verify_answer", None)
    if family_aware is not None:
        return await family_aware(rt, task, att, sem)
    return await rt.verify_attempt(task, att, sem)


def revision_feedback(task: Task, verdict: Verdict) -> str:
    """The revision instruction the teacher ladder would send for this failed answer: the task
    family's feedback, else the ladder's own. Built from the verdict's flags only."""
    family_for = getattr(_runtime, "family_for", None)
    if family_for is not None:
        try:
            return family_for(task).feedback(verdict)
        except StageFailure:  # no family owns this kind
            pass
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

    def __init__(self, ctx: StageContext, inner: Any):
        self.ctx, self.inner = ctx, inner
        self.exceeded: BudgetExceeded | None = None

    async def aclose(self) -> None:
        close = getattr(self.inner, "aclose", None)
        if close is not None:
            await close()

    async def sample(self, *, task: Task, config: InferenceConfig, seed: int, ckpt: str) -> Completion:
        if self.exceeded is not None:
            raise self.exceeded
        try:
            self.ctx.budget.check(tokens=config.max_tokens)
        except BudgetExceeded as e:
            self.exceeded = e
            raise
        kw = dict(task_id=task.task_id, prompt=task.prompt, config=config, seed=seed, role=Role.student, level=0,
                  ckpt=ckpt)
        if hasattr(self.inner, "complete_full"):
            full = await self.inner.complete_full(**kw)
        else:
            full = Completion(attempt=await self.inner.complete(**kw))
        try:
            self.ctx.budget.charge(tokens=full.attempt.out_tokens, gpu_s=full.attempt.gpu_s)
        except BudgetExceeded as e:
            self.exceeded = e
            raise
        return full


def _sample_record(task_id: str, index: int, *, answer: str, reasoning: str | None, out_tokens: int,
                   max_tokens: int, finish_reason: str | None, passed: bool | None, flags: Sequence[str] = (),
                   source: str) -> dict:
    truncated = out_tokens >= max_tokens or finish_reason == "length"
    return {"task_id": task_id, "index": index, "answer": answer, "reasoning": reasoning or None,
            "out_tokens": out_tokens, "complete": not truncated, "passed": passed, "flags": list(flags),
            "source": source}


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sample_rollouts(rt: Runtime, ctx: StageContext, *, model: str, ckpt: str, tasks: Sequence[Task], k: int,
                    config: InferenceConfig, seed: int, verify: bool, cache_dir: Path) -> list[dict]:
    """`k` samples per task from the served `model`; one record per sample, ordered by task, then index.

    With `verify` every sample gets the task verifier's verdict (`passed`, `flags`); a sample cut
    off at the token cap fails without being run. Finished chunks of `CHUNK_TASKS` tasks are kept
    in `cache_dir` (a directory of the stage's work directory) and not requested again. Raises
    `StageFailure` when more than `MAX_FAILED_FRACTION` of a chunk's requests fail (nothing of
    that chunk is kept).
    """
    chunks = [list(tasks[i:i + CHUNK_TASKS]) for i in range(0, len(tasks), CHUNK_TASKS)]

    async def main() -> list[dict]:
        client = Sampler(ctx, rt.client_factory(model))
        sem = asyncio.Semaphore(rt.verify_concurrency)

        async def one(task: Task, i: int) -> dict | None:
            try:
                full = await client.sample(task=task, config=config, ckpt=ckpt,
                                           seed=derive_seed(seed, task.task_id, "rollout", i))
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - counted below; a refused charge is raised after the chunk
                return None
            att, passed, flags = full.attempt, None, ()
            if verify:
                verdict = await verify_sample(rt, task, att, sem)
                passed, flags = verdict.passed, verdict.flags
            return _sample_record(task.task_id, i, answer=att.text, reasoning=full.reasoning,
                                  out_tokens=att.out_tokens, max_tokens=config.max_tokens,
                                  finish_reason=full.finish_reason, passed=passed, flags=flags, source="sampled")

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
    """The STUDENT stage's samples of the items' tasks as rollout samples (up to `k` per task, in
    sampling order), or None unless every task has at least one sample that is on-policy for
    `adapter_hash`: a single request at `config` to a checkpoint with exactly that adapter (None:
    the base model). With `need_verdicts` a sample without a stored verdict also means None.
    """
    ckpt_adapter: dict[str, str | None] = {}

    def on_policy(att: Attempt | None) -> bool:
        if att is None or att.role != Role.student or att.config != config or att.n_api_calls != 1:
            return False
        if att.ckpt not in ckpt_adapter:
            try:
                ckpt_adapter[att.ckpt] = rt.lineage.checkpoint(att.ckpt).adapter_hash
            except Exception:  # noqa: BLE001 - not a checkpoint of this lineage
                ckpt_adapter[att.ckpt] = "?"
        return ckpt_adapter[att.ckpt] == adapter_hash

    chosen: list[tuple[Item, list[Attempt]]] = []
    for item in items:
        usable = [a for a in (rt.registry.get(Attempt, aid) for aid in item.student_attempt_ids) if on_policy(a)]
        if not usable:
            return None
        chosen.append((item, usable[:k]))
    verdicts = rt.verdict_index(gen)
    extra = rt.extras.load(gen, [a.attempt_id for _, atts in chosen for a in atts])
    out: list[dict] = []
    for item, atts in chosen:
        for i, att in enumerate(atts):
            v, e = verdicts.get(att.attempt_id), extra.get(att.attempt_id, {})
            if v is None and need_verdicts:
                return None
            out.append(_sample_record(item.task.task_id, i, answer=att.text, reasoning=e.get("reasoning"),
                                      out_tokens=att.out_tokens, max_tokens=config.max_tokens,
                                      finish_reason=e.get("finish_reason"), passed=None if v is None else v.passed,
                                      flags=() if v is None else v.flags, source="student_stage"))
    return out


# ---------------------------------------------------------------- training records

def _usable(sample: dict) -> bool:
    return bool(sample["answer"] or sample["reasoning"])


def opsd_rollouts(items: Sequence[Item], samples: Sequence[dict], *, effort: str | float,
                  round_no: int, privileged_reasoning: bool = False) -> list[Rollout]:
    """One `Rollout` per sample that produced any text. A sample cut off at the token cap is
    kept as an incomplete rollout: the student did write those tokens."""
    by_task = {it.task.task_id: it for it in items}
    out = []
    for s in samples:
        item = by_task.get(s["task_id"])
        if item is None or not _usable(s):
            continue
        prompt = item.task.prompt
        out.append(Rollout(
            messages=({"role": "user", "content": prompt},),
            teacher_messages=tuple(teacher_messages(prompt, item.answer,
                                                    item.reasoning if privileged_reasoning else None)),
            answer=s["answer"], reasoning=s["reasoning"], complete=bool(s["complete"]), reasoning_effort=effort,
            id=f"{item.exp_id}:r{round_no}:{s['index']}"))
    return out


def grpo_reward(passed: bool, out_tokens: int, b_std: int, lambda_len: float) -> float:
    """R = 1[verified] * (1 - lambda_len * tokens / B_std) (PLAN §4.7 item 5), never below 0."""
    if not passed:
        return 0.0
    return max(0.0, 1.0 - lambda_len * out_tokens / b_std)


def grpo_rollouts(items: Sequence[Item], samples: Sequence[dict], *, effort: str | float, round_no: int,
                  b_std: int, lambda_len: float) -> list[dict]:
    """Lines for `rsi.train.grpo.train_grpo`: the samples of one task form one group."""
    by_task = {it.task.task_id: it for it in items}
    out = []
    for s in samples:
        item = by_task.get(s["task_id"])
        if item is None or not _usable(s):
            continue
        if s["passed"] is None:
            raise ValueError(f"sample {s['index']} of task {s['task_id']} has no verdict; GRPO needs one")
        out.append({"id": f"{item.exp_id}:r{round_no}:{s['index']}", "group": item.task.task_id,
                    "messages": [{"role": "user", "content": item.task.prompt}], "answer": s["answer"],
                    "reasoning": s["reasoning"], "complete": bool(s["complete"]), "reasoning_effort": effort,
                    "reward": grpo_reward(bool(s["passed"]), int(s["out_tokens"]), b_std, lambda_len)})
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
