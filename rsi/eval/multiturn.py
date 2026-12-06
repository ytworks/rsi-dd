"""Multi-turn evaluation suites: tool use and self-revision at a fixed budget (docs/PLAN.md §4.9).

The standard gate asks once per item, so every one of its results costs exactly one API call and
"LLM API calls until solved" cannot change between generations there. These suites can show it:
a model that now solves alone what it needed several round trips for, or one that regressed on a
task that needs several turns. Every (item, inference seed) gives one `ItemResult` whose
`correct`, `n_api_calls`, `out_tokens`, `wall_s` (and `n_tool_calls`) cover EVERY model call of
the episode, so the four measures of the requirement (accuracy, API calls, generated tokens, time)
come from the same items under the same inference conditions (`rsi.eval.compare` reports them).

The items are frozen procedural problems that the model under training never took part in:

``tool_use``  questions about a simulated company (`rsi.verify.toolsim`), generated here from a
              world seed by one of `TOOL_TEMPLATES`, with the answer computed here from the world.
              The model answers through the tool-use family's function-calling loop
              (`ToolUseFamily.attempt`, verified by `ToolUseFamily.verify_attempt`): at most
              `config.max_tool_calls` tool calls, and the turns share `config.max_tokens`.
              Generator `TOOL_EVAL_VERSION`; do not edit a template after it was used, add one.
``revision``  problems of the procedural holdout generator (`rsi.eval.holdout_gen`). After a wrong,
              unparsable or truncated answer the model is told so in the words of the teacher
              ladder's revision request (`rsi.teacher.ladder.failure_feedback`, which shows flags,
              never the expected answer) and answers again, as the ladder's level 3 does: the task,
              the previous answer, the feedback. At most `max_turns` calls, each with the standard
              config; the episode stops at the first correct answer. Turn 0 is exactly the standard
              gate's request (same task id, seed and config).

Budget (`budget()`): what bounds an episode, written next to every result so that two result
sets can be checked to come from the same conditions.
"""
from __future__ import annotations

import asyncio
import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from rsi.eval.harness import ItemResult, Solver, evaluate, score
from rsi.eval.holdout_gen import GENERATOR_VERSION
from rsi.store.schemas import (
    Attempt,
    InferenceConfig,
    Role,
    Task,
    Verdict,
    content_hash,
    derive_seed,
)

TOOL_EVAL_VERSION = "tooleval-v1"
SUITES = ("standard", "revision", "tool_use")
DEFAULT_REVISION_TURNS = 3
REVISION_VERIFIER = "holdout.exact"
TOOL_DOMAIN = "tool_use"
N_DIFFICULTIES = 3
MAX_TRIES = 200


# ================================================================ tool-use items

def _structure(world: Any) -> dict[str, Any]:
    """What a question can be about, read back from the world's files and keys."""
    inv: dict[str, dict[str, tuple[int, int]]] = {}
    staff: dict[str, list[tuple[str, str, int]]] = {}
    docs: list[dict[str, Any]] = []
    for path, text in sorted(world.files.items()):
        if path.startswith("/inventory/"):
            rows = [r.split(",") for r in text.splitlines()[1:] if r.strip()]
            inv[path[len("/inventory/"):-len(".csv")]] = {r[0]: (int(r[1]), int(r[2])) for r in rows}
        elif path.startswith("/staff/"):
            rows = [r.split(";") for r in text.splitlines()[1:] if r.strip()]
            staff[path[len("/staff/"):-len(".txt")]] = [(r[0], r[1], int(r[2])) for r in rows]
        elif path in world.titles:
            m = re.match(r"(.+): (.+) at (.+)$", world.titles[path])
            units = re.search(r"(\d+) (?:damaged )?units of", text)
            person = re.search(r"(?:by|Auditor:) ([A-Z][a-z]+)\.\s*$", text.strip())
            if m and units and person:
                docs.append({"path": path, "kind": m.group(1).lower(), "item": m.group(2), "warehouse": m.group(3),
                             "units": int(units.group(1)), "person": person.group(1)})
    return {"inv": inv, "staff": staff, "docs": docs, "kv": dict(world.kv)}


def _unique_max(values: dict[str, int]) -> str | None:
    if not values:
        return None
    top = max(values.values())
    best = [k for k, v in values.items() if v == top]
    return best[0] if len(best) == 1 else None


def _multi_items(s: dict) -> list[str]:
    """Items stocked by at least two warehouses."""
    count: dict[str, int] = defaultdict(int)
    for stock in s["inv"].values():
        for item in stock:
            count[item] += 1
    return sorted(i for i, n in count.items() if n >= 2)


Question = tuple[str, Any]  # (question, expected answer)


def _t_stock(s: dict, r: random.Random, d: int) -> Question | None:
    inv = s["inv"]
    if d == 0:
        w = r.choice(sorted(inv))
        item = r.choice(sorted(inv[w]))
        return f"How many units of {item} does the {w} warehouse hold?", inv[w][item][0]
    items = _multi_items(s)
    if not items:
        return None
    item = r.choice(items)
    lines = [stock[item] for stock in inv.values() if item in stock]
    if d == 1:
        return f"How many units of {item} are held in all warehouses together?", sum(q for q, _ in lines)
    return (f"What is the total value in cents of all {item} units over every warehouse (quantity times unit "
            "price, summed over the warehouses)?"), sum(q * p for q, p in lines)


def _t_value(s: dict, r: random.Random, d: int) -> Question | None:
    inv = s["inv"]
    value = {w: sum(q * p for q, p in stock.values()) for w, stock in inv.items()}
    if d < 2:
        w = r.choice(sorted(inv))
        if d == 0:
            return (f"What is the stock value in cents of the {w} warehouse, i.e. the sum of quantity times unit "
                    "price over its items?"), value[w]
        tax = int(s["kv"]["config:tax_percent"])
        return (f"What is the stock value in cents of the {w} warehouse (the sum of quantity times unit price over "
                "its items) including tax at the percentage stored under config:tax_percent, rounded down to a "
                "whole cent?"), value[w] * (100 + tax) // 100
    best = _unique_max(value)
    if best is None:
        return None
    return ("Which warehouse has the highest stock value (the sum of quantity times unit price over its items)? "
            "Answer with its name as it appears in its file path."), best


def _t_lookup(s: dict, r: random.Random, d: int) -> Question | None:
    inv, kv = s["inv"], s["kv"]
    if d == 0:
        w = r.choice(sorted(inv))
        return f"In which city is the {w} warehouse?", kv[f"warehouse:{w}:city"]
    if d == 1:
        items = _multi_items(s)
        if not items:
            return None
        item = r.choice(items)
        w = _unique_max({w: stock[item][0] for w, stock in inv.items() if item in stock})
        if w is None:
            return None
        return f"In which city is the warehouse that holds the most units of {item}?", kv[f"warehouse:{w}:city"]
    w = r.choice(sorted(inv))
    item = _unique_max({i: q for i, (q, _) in inv[w].items()})
    if item is None:
        return None
    return (f"Who supplies the item of which the {w} warehouse holds the most units?",
            kv[f"item:{item}:supplier"])


def _t_staff(s: dict, r: random.Random, d: int) -> Question | None:
    staff = s["staff"]
    t = r.choice(sorted(staff))
    if d == 0:
        return f"How many members does team {t} have?", len(staff[t])
    if d == 1:
        year = r.choice(sorted({y for _, _, y in staff[t]}))
        return (f"How many members of team {t} joined in {year} or later?",
                sum(y >= year for _, _, y in staff[t]))
    role = r.choice(sorted({role for members in staff.values() for _, role, _ in members}))
    return (f"How many people across all teams have the role {role}?",
            sum(role == x for members in staff.values() for _, x, _ in members))


def _t_docs(s: dict, r: random.Random, d: int) -> Question | None:
    docs = s["docs"]
    if not docs:
        return None
    if d < 2:
        doc = r.choice(docs)
        same = [x for x in docs if (x["kind"], x["item"], x["warehouse"]) == (doc["kind"], doc["item"], doc["warehouse"])]
        if len(same) != 1:
            return None
        about = f"the {doc['kind']} about {doc['item']} at the {doc['warehouse']} warehouse"
        if d == 0:
            return f"According to {about}, how many units were involved?", doc["units"]
        return (f"Who is named in {about} (the person who checked, signed for or audited it)? Answer with the name "
                "only."), doc["person"]
    kinds = sorted({x["kind"] for x in docs if sum(y["kind"] == x["kind"] for y in docs) >= 2})
    if not kinds:
        return None
    kind = r.choice(kinds)
    return (f"How many units do all the {kind}s in /docs mention in total?",
            sum(x["units"] for x in docs if x["kind"] == kind))


def _t_reorder(s: dict, r: random.Random, d: int) -> Question | None:
    inv = s["inv"]
    level = int(s["kv"]["config:reorder_level"])
    rule = "a quantity below the reorder level stored under config:reorder_level"
    if d == 2:
        return (f"How many stock lines over all warehouses (one line per warehouse and item) have {rule}?",
                sum(q < level for stock in inv.values() for q, _ in stock.values()))
    w = r.choice(sorted(inv))
    low = sorted(i for i, (q, _) in inv[w].items() if q < level)
    if d == 0:
        return f"How many items of the {w} warehouse have {rule}?", len(low)
    if not low:
        return None
    return f"Which items of the {w} warehouse have {rule}? List them in alphabetical order.", low


TOOL_TEMPLATES: dict[str, Callable[[dict, random.Random, int], Question | None]] = {
    "tool.stock": _t_stock,
    "tool.value": _t_value,
    "tool.lookup": _t_lookup,
    "tool.staff": _t_staff,
    "tool.docs": _t_docs,
    "tool.reorder": _t_reorder,
}


def tool_tasks(split: str, seed: int, n_per_template: int, templates: Sequence[str] | None = None) -> list[Task]:
    """`n_per_template` tool-use questions from every template, difficulty levels cycled. Deterministic in
    (split, seed); a question is in a world of its own, drawn from that seed. `split` only names the stream."""
    from rsi.curriculum.families import (
        tool_use as fam,  # task format and prompt of the tool-use family
    )
    from rsi.verify import toolsim

    if n_per_template < 0:
        raise ValueError("n_per_template must be >= 0")
    names = list(templates) if templates is not None else list(TOOL_TEMPLATES)
    unknown = set(names) - set(TOOL_TEMPLATES)
    if unknown:
        raise ValueError(f"unknown tool templates {sorted(unknown)}")
    tasks: list[Task] = []
    for tpl in names:
        rng = random.Random(derive_seed(TOOL_EVAL_VERSION, split, seed, tpl))
        seen: set[str] = set()
        for i in range(n_per_template):
            d = i % N_DIFFICULTIES
            for _ in range(MAX_TRIES):
                wseed = rng.randrange(1 << 31)
                world = toolsim.World(wseed)
                q = TOOL_TEMPLATES[tpl](_structure(world), rng, d)
                if q is None:
                    continue
                question, expected = q
                kind = fam.answer_type(expected)
                key = f"{wseed}|{question}"
                if kind is not None and key not in seen:
                    break
            else:
                raise RuntimeError(f"tool template {tpl} difficulty {d}: no valid question in {MAX_TRIES} worlds")
            seen.add(key)
            spec = {"type": fam.TYPE, "version": fam.VERSION,
                    "world": {"seed": wseed, "value_seed": wseed, "generator": toolsim.VERSION},
                    "answer_type": kind, "expected": list(expected) if kind == "list" else expected,
                    "template": tpl, "difficulty": d, "generator": TOOL_EVAL_VERSION}
            tasks.append(Task(task_id=f"tooleval-{content_hash([TOOL_EVAL_VERSION, tpl, wseed, question])}", gen=0,
                              domain=TOOL_DOMAIN, kind=tpl, prompt=fam.task_prompt(question, kind),
                              verifier_spec=spec, proposer_ckpt=TOOL_EVAL_VERSION, seed=seed))
    return tasks


# ================================================================ episodes

def _base(task: Task, ckpt: str, seed: int) -> dict:
    spec = task.verifier_spec
    return {"task_id": task.task_id, "domain": task.domain, "cluster": str(spec.get("template", task.kind)),
            "difficulty": spec.get("difficulty"), "ckpt": ckpt, "seed": seed}


def _failed(task: Task, ckpt: str, seed: int, e: BaseException, calls: int, tokens: int, wall: float) -> ItemResult:
    return ItemResult(**_base(task, ckpt, seed), correct=False, out_tokens=tokens, wall_s=wall, failed=True,
                      error=f"{type(e).__name__}: {e}"[:300], n_api_calls=max(calls, 1))


def revision_feedback(flag: str, attempt_id: str = "") -> str:
    """The revision request after a failed turn, from the teacher ladder's fixed table."""
    from rsi.teacher.ladder import failure_feedback

    return failure_feedback(Verdict(attempt_id=attempt_id or "eval", passed=False, verifier_id=REVISION_VERIFIER,
                                    verifier_version=GENERATOR_VERSION, evidence_hash=content_hash([flag]),
                                    flags=(flag,)))


async def revision_episode(solver: Solver, task: Task, config: InferenceConfig, seed: int, ckpt: str,
                           max_turns: int = DEFAULT_REVISION_TURNS) -> ItemResult:
    """Solve, and after every failed answer revise it with the verifier's verdict, at most `max_turns` calls."""
    spec = task.verifier_spec
    calls = tokens = 0
    wall = 0.0
    prev: Attempt | None = None
    flag = ""
    for turn in range(max_turns):
        messages = None if prev is None else [
            {"role": "user", "content": task.prompt},
            {"role": "assistant", "content": prev.text or "(no answer)"},
            {"role": "user", "content": revision_feedback(flag, prev.attempt_id)},
        ]
        try:
            att = await solver.complete(
                task_id=task.task_id if turn == 0 else f"{task.task_id}/revision{turn}", prompt=task.prompt,
                config=config, seed=seed if turn == 0 else derive_seed(seed, task.task_id, "revision", turn),
                role=Role.student, level=0, ckpt=ckpt, messages=messages)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - one bad request must not sink the run
            return _failed(task, ckpt, seed, e, calls + 1, tokens, wall)
        calls += 1
        tokens += att.out_tokens
        wall += att.wall_s
        truncated = att.out_tokens >= config.max_tokens
        correct, violation = score(att.text, spec)
        if correct and not truncated:
            return ItemResult(**_base(task, ckpt, seed), correct=True, out_tokens=tokens, wall_s=wall,
                              n_api_calls=calls)
        flag = "truncated" if truncated else "parse_error" if violation else "wrong_answer"
        prev = att
    return ItemResult(**_base(task, ckpt, seed), correct=False, out_tokens=tokens, wall_s=wall,
                      truncated=flag == "truncated", format_violation=flag == "parse_error", n_api_calls=calls)


async def tool_episode(solver: Solver, task: Task, config: InferenceConfig, seed: int, ckpt: str) -> ItemResult:
    """One function-calling episode of the tool-use family, verified with its trace."""
    from rsi.curriculum.families.tool_use import ToolUseFamily

    fam = ToolUseFamily()
    try:
        att = await fam.attempt(solver, task, config=config, seed=seed, ckpt=ckpt)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        return _failed(task, ckpt, seed, e, 1, 0, 0.0)
    verdict = fam.verify_attempt(task, att)
    truncated = not att.text and att.out_tokens >= config.max_tokens
    unparsed = bool({"no_answer", "parse_error"} & set(verdict.flags)) and not truncated
    return ItemResult(**_base(task, ckpt, seed), correct=verdict.passed, out_tokens=att.out_tokens, wall_s=att.wall_s,
                      truncated=truncated and not verdict.passed, format_violation=unparsed and not verdict.passed,
                      n_api_calls=max(att.n_api_calls, 1), n_tool_calls=len(att.tool_calls))


def suite_config(suite: str, standard: InferenceConfig, max_tool_calls: int) -> InferenceConfig:
    """The inference config of every request of a suite: the standard config, with tool calls for tool use."""
    if suite == "tool_use":
        if max_tool_calls < 1:
            raise ValueError("the tool-use suite needs max_tool_calls >= 1")
        return standard.model_copy(update={"max_tool_calls": max_tool_calls})
    return standard


def budget(suite: str, standard: InferenceConfig, *, max_turns: int = DEFAULT_REVISION_TURNS,
           max_tool_calls: int = 0) -> dict:
    """What bounds one episode of a suite (part of the provenance of its results)."""
    cfg = suite_config(suite, standard, max_tool_calls).model_dump(mode="json")
    if suite == "standard":
        return {"suite": suite, "request": cfg, "max_api_calls": 1, "max_tokens_per_episode": standard.max_tokens}
    if suite == "revision":
        return {"suite": suite, "request": cfg, "max_api_calls": max_turns,
                "max_tokens_per_episode": max_turns * standard.max_tokens}
    if suite == "tool_use":
        return {"suite": suite, "request": cfg, "max_api_calls": max_tool_calls + 1, "max_tool_calls": max_tool_calls,
                "max_tokens_per_episode": standard.max_tokens, "tools": "rsi.verify.toolsim"}
    raise ValueError(f"unknown suite {suite!r}; one of {SUITES}")


async def evaluate_suite(solver: Solver, suite: str, tasks: list[Task], standard: InferenceConfig, seeds: list[int],
                         ckpt: str, *, concurrency: int = 256, max_turns: int = DEFAULT_REVISION_TURNS,
                         max_tool_calls: int = 0) -> list[ItemResult]:
    """Every (task, seed) of a suite; results ordered by task, then seed. `standard` is the standard config;
    a suite derives its request config from it (`suite_config`)."""
    if suite == "standard":
        return await evaluate(solver, tasks, standard, seeds, ckpt, concurrency=concurrency)
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; one of {SUITES}")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and distinct")
    if len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("duplicate task_id")
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")
    cfg = suite_config(suite, standard, max_tool_calls)
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(task: Task, seed: int) -> ItemResult:
        async with sem:
            if suite == "revision":
                return await revision_episode(solver, task, cfg, seed, ckpt, max_turns)
            return await tool_episode(solver, task, cfg, seed, ckpt)

    return list(await asyncio.gather(*[one(t, s) for t in tasks for s in seeds]))


def stratified(tasks: Sequence[Task], per_domain: int) -> list[Task]:
    """At most `per_domain` tasks of every domain, taken round-robin over its templates (in the order
    the templates first appear), so a small subset still covers every template."""
    by: dict[str, dict[str, list[Task]]] = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        by[t.domain][str(t.verifier_spec.get("template", t.kind))].append(t)
    out: list[Task] = []
    for templates in by.values():
        queues = list(templates.values())
        taken = 0
        for i in range(max((len(q) for q in queues), default=0)):
            for q in queues:
                if i < len(q) and taken < per_domain:
                    out.append(q[i])
                    taken += 1
    return out
