"""The target domain's held-out sets on the training side (dev instruction 1/2, step 4).

With a target domain (`domain:` of the run config, docs/DOMAINS.md) TRAIN picks and stops its
rounds on the domain's `train_dev` role and META compares strategies on its `meta_dev` role; the
procedural dev and meta_dev splits measure general ability, not the specialised target.

A set is made once per stage execution and frozen in a file (`build_tasks`: the tasks with their
answers, under the stage's work directory; training-side evaluation material, never trained on):

- the operator's evaluation items of that role (benchmark sources whose roles include it), turned
  into tasks exactly as the eval box turns the gate items (`DomainFamily.eval_task`);
- tasks the proposer writes from that role's own materials through the profile's family
  (`material_role`), validated by the family like every task, `n_calls` proposal calls. The
  proposer's requests are not stored (no attempt record, nothing a later stage could read).

Every task is marked `verifier_spec.held_out = <role>`. Models answer at the standard inference
config through the task's family (the function-calling loop for a procedure task, with the tool-call
cap of `with_tool_calls`) and the family's verifier scores the answer (`evaluate`); a result is an
`ItemResult` whose `domain` is the task's skill, so `summary` gives the accuracy per skill beside the
total. Nothing of it is stored in the registry.
"""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rsi.eval.harness import ItemResult
from rsi.orchestrator.budget import BudgetExceeded
from rsi.orchestrator.stages import StageContext, StageFailure
from rsi.pipeline.runtime import RecordingClient, Runtime, family_for, verify_text, with_tool_calls
from rsi.store.schemas import InferenceConfig, Role, Task, derive_seed

ROLES = ("train_dev", "meta_dev")
MAX_FAILED_FRACTION = 0.1


def _family(profile: Any) -> Any:
    from rsi.curriculum.families.domain_common import ProfileView
    from rsi.domain.bench import _evaluating_family

    return _evaluating_family(ProfileView.of(profile))


def build_tasks(rt: Runtime, ctx: StageContext, role: str, *, n_calls: int, proposer_ckpt: str, path: Path,
                seed: int, inference: InferenceConfig | None = None) -> dict:
    """Make the held-out set of `role` and write it to `path` (JSONL of tasks); kept when `path` exists
    (a resumed stage measures on the same set). `inference`: the proposal calls' (default the standard
    config's effort and output cap). Returns the counts: operator items, proposals, tasks per skill, the
    operator items that could not become tasks (by reason)."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if path.is_file():
        tasks = load_tasks(path)
        return {"role": role, "n_tasks": len(tasks), "reused": True, "skills": _per_skill(tasks)}
    dom = rt.domain()
    if dom is None:
        raise StageFailure("a domain held-out set needs a target domain (domain: of the run config)")
    profile, manifest = dom
    fam = _family(profile)
    mats = rt.domain_materials(role)
    context = [m for m in mats if m.kind != "benchmark"]
    tasks: list[Task] = []
    dropped: Counter[str] = Counter()
    for m in sorted((m for m in mats if m.kind == "benchmark"), key=lambda m: m.id):
        task = fam.eval_task(profile, m, context)
        if isinstance(task, str):
            dropped[task] += 1
        else:
            tasks.append(task)
    n_operator = len(tasks)
    proposed = 0
    usable = [m for m in mats if m.kind != "benchmark"]
    if n_calls > 0 and usable:
        rt.ensure_served([proposer_ckpt])
        inference = inference or InferenceConfig(reasoning_effort=rt.standard.reasoning_effort,
                                                 max_tokens=rt.standard.max_tokens)

        async def ask():
            client = RecordingClient(rt, ctx, rt.client_factory(rt.model_name(proposer_ckpt)), store=False)
            try:
                return await fam.propose(client, n_calls, gen=ctx.gen, ckpt=proposer_ckpt, seed=seed, difficulty=0.5,
                                         state_dir=path.parent / f"{role}_proposals", inference=inference,
                                         profile=profile, manifest=manifest, materials=usable, material_role=role)
            finally:
                await client.aclose()

        batch = asyncio.run(ask())
        tasks += batch.tasks
        proposed = len(batch.tasks)
    marked = [t.model_copy(update={"verifier_spec": {**t.verifier_spec, "held_out": role}}) for t in tasks]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(t.model_dump_json() + "\n" for t in marked), encoding="utf-8")
    tmp.replace(path)
    return {"role": role, "n_tasks": len(marked), "operator_items": n_operator, "proposed": proposed,
            "dropped": dict(sorted(dropped.items())), "skills": _per_skill(marked), "reused": False}


def load_tasks(path: Path) -> list[Task]:
    return [Task.model_validate_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _per_skill(tasks: Sequence[Task]) -> dict[str, int]:
    return dict(sorted(Counter(str(t.verifier_spec.get("skill") or "-") for t in tasks).items()))


def evaluate(rt: Runtime, ctx: StageContext | None, *, model: str, ckpt: str, tasks: Sequence[Task],
             seeds: Sequence[int], wrap: Callable[[Any], Any] | None = None) -> list[ItemResult]:
    """Every (task, seed) answered by the served `model` at the standard config through the task's
    family, scored by its verifier. The client: a `RecordingClient` of the stage `ctx` that stores
    nothing, or without a stage the runtime's plain client; `wrap` puts a wrapper around it (META's
    metered client). `StageFailure` when more than a tenth of the requests failed."""
    config = rt.standard

    async def main() -> list[ItemResult]:
        raw = (RecordingClient(rt, ctx, rt.client_factory(model), store=False) if ctx is not None
               else rt.client_factory(model))
        cl = wrap(raw) if wrap is not None else raw
        sem = asyncio.Semaphore(max(1, rt.max_concurrency))

        async def one(task: Task, seed: int) -> ItemResult:
            cfg = with_tool_calls(rt, task, config)
            skill = str(task.verifier_spec.get("skill") or "-")
            base = dict(task_id=task.task_id, domain=skill, cluster=str(task.verifier_spec.get("operator_item")
                                                                       or task.task_id),
                        difficulty=None, ckpt=ckpt, seed=seed)
            try:
                async with sem:
                    att = await family_for(task).attempt(cl, task, config=cfg, seed=derive_seed(seed, task.task_id),
                                                         ckpt=ckpt, role=Role.student, level=0)
            except (asyncio.CancelledError, StageFailure, BudgetExceeded):
                raise
            except Exception as e:  # noqa: BLE001 - one bad request must not sink the measurement
                return ItemResult(**base, correct=False, out_tokens=0, wall_s=0.0, failed=True,
                                  error=f"{type(e).__name__}: {e}"[:300])
            truncated = att.out_tokens >= cfg.max_tokens
            v = await asyncio.to_thread(verify_text, rt, task, att.text, att.attempt_id, att.tool_calls)
            flags = tuple(v.flags)
            return ItemResult(**base, correct=v.passed and not truncated, out_tokens=att.out_tokens, wall_s=att.wall_s,
                              truncated=truncated, format_violation=bool({"no_answer", "parse_error"} & set(flags)),
                              n_api_calls=att.n_api_calls, n_tool_calls=len(att.tool_calls), flags=flags)

        try:
            return list(await asyncio.gather(*[one(t, s) for t in tasks for s in seeds]))
        finally:
            if (close := getattr(raw, "aclose", None)) is not None:
                await close()

    res = asyncio.run(main())
    failed = sum(r.failed for r in res)
    if res and failed > MAX_FAILED_FRACTION * len(res):
        raise StageFailure(f"{failed} of {len(res)} requests of the domain held-out measurement to {model!r} failed, "
                           f"e.g. {next(r.error for r in res if r.failed)!r}; rerun to measure again")
    return res


def summary(results: Sequence[ItemResult]) -> dict:
    """Accuracy over all (task, seed) cells and per skill, with counts and mean tokens."""
    n = max(len(results), 1)
    by: dict[str, list[bool]] = {}
    for r in results:
        by.setdefault(r.domain, []).append(r.correct)
    return {"accuracy": round(sum(r.correct for r in results) / n, 6), "n": len(results),
            "correct": sum(r.correct for r in results), "failed": sum(r.failed for r in results),
            "truncated": sum(r.truncated for r in results),
            "mean_tokens": round(sum(r.out_tokens for r in results) / n, 2),
            "accuracy_by_skill": {d: round(sum(v) / len(v), 6) for d, v in sorted(by.items())}}


def dump(results: Sequence[ItemResult]) -> str:
    import dataclasses

    return "".join(json.dumps(dataclasses.asdict(r), sort_keys=True) + "\n" for r in results)
