"""Bounded choices for the proposer and META. Only the train split supplies targets."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from statistics import mean

from rsi.store.schemas import derive_seed

from . import syllabus
from .common import SKILLS, digest, dumps
from .tasks import MedChemFamily, MedChemScorer, unique
from .train import Example

_CHOICES = {
    "structure": "0 transcribe, 1 reassemble fragments where possible",
    "rationale": "0 compare observations, 1 include structural differences and at level 2 cross-check two pairs",
    "ranking": "0 order candidates, 1 select a constrained subset. Level 0 displays the measurements",
    "prediction": "0 estimate a value, 1 classify relative to a threshold",
    "analogue": "0 match drawing IDs to structure records, 1 check local matched pairs",
    "evidence": "0 interval bounds, 1 reporting limits. At level 2 compare conditions with 0 exact or 1 censored values",
    "tradeoff": "0 use a row as reference, 1 use a midpoint, both under a second objective",
    "physchem": "0 fold change, 1 ionization. At level 2 choose 0 partition or 1 elimination",
}


@dataclass(frozen=True)
class Strategy:
    lr: float = 1e-4
    teacher: int = 4
    difficulty: int = 1
    retention: float = 0.2
    opsd: bool = False
    revision: bool = False
    focus: str = "adaptive"
    select: str = "frontier"
    schedule: str = "adaptive"

    @classmethod
    def choices(cls):
        return {
            "lr": [0.00003, 0.00005, 0.0001],
            "teacher": [4, 8],
            "difficulty": [0, 1, 2],
            "retention": [0.1, 0.2, 0.3],
            "opsd": [False, True],
            "revision": [False, True],
            "focus": ["adaptive", *SKILLS],
            "select": ["frontier", "balanced"],
            "schedule": ["adaptive", "uniform"],
        }

    @classmethod
    def parse(cls, text):
        data = json.loads(text)
        space = cls.choices()
        if (
            not isinstance(data, dict)
            or set(data) != set(space)
            or any(
                type(v) is not type(space[k][0]) or v not in space[k]
                for k, v in data.items()
            )
        ):
            raise ValueError("invalid strategy")
        if data["revision"] and not data["opsd"]:
            raise ValueError("revision feedback needs distillation")
        return cls(**data)


def proposal_task(task, text):
    return task.model_copy(
        update={
            "kind": "medchem_plan",
            "prompt": text,
            "task_id": digest([task.task_id, text]),
        }
    )


def planner_prompt(draft, slot, score, difficulty):
    return proposal_task(
        draft,
        "Design a new retrospective "
        + draft.verifier_spec["family"]
        + " question for these drawings. "
        "Choose the more informative target by zero-based image index, difficulty 0/1/2 and "
        f"variant 0 or 1 ({_CHOICES[slot.family]}). "
        'Return only JSON with integer values for "target", "difficulty" and "variant". '
        f"Suggested practice: {slot.topic}. Current score {score:.2f}, requested difficulty {difficulty}.",
    )


def _complete(reply):
    return (
        reply.get("finish_reason", "stop") == "stop"
        and not reply.get("truncated")
        and not reply.get("tool_calls")
    )


def decode_plan(draft, reply):
    if not _complete(reply):
        raise ValueError
    plan = json.loads(reply["answer"], object_pairs_hook=unique)
    if not isinstance(plan, dict) or set(plan) != {
        "target",
        "difficulty",
        "variant",
    }:
        raise ValueError
    idx, level, var = (plan[k] for k in ("target", "difficulty", "variant"))
    if (
        any(type(i) is not int for i in (idx, level, var))
        or not 0 <= idx < len(draft.image_refs)
        or level not in (0, 1, 2)
        or var not in (0, 1)
    ):
        raise ValueError
    target = draft.verifier_spec["draw"][idx]
    return plan, target, level, var


def generation_tokens(collection):
    """Logical token cost including cache hits on shared trial inputs."""
    return (
        collection["tokens"]
        + collection["planning"]["tokens"]
        + collection.get("distillation", {}).get("tokens", 0)
    )


class MedChemCurriculum:
    def __init__(self, cfg, records, fleet):
        self.cfg, self.records, self.fleet = cfg, records, fleet
        self.on_sample = None
        self.plan_usage = {}
        self.proposals = {}
        self.frontier = set()
        self.coverage = set()
        self.family, self.scorer = MedChemFamily(), MedChemScorer()

    def propose(
        self, key, gen, strategy, weak, n, check, *, trial=False, offset=0, history=()
    ):
        seed = derive_seed(self.cfg["seed"], "trial" if trial else "main", gen)
        if trial:
            # The first trial forecasts G2 from G1.
            offset = max(0, gen - 2) * self.cfg["meta_tasks"]
        elif gen == 0:
            offset = -n
        count = min(len(self.records), n)
        cases = syllabus.window(
            self.records,
            count,
            offset,
            derive_seed(self.cfg["seed"], "trial-order" if trial else "main-order"),
            gen,
        )
        self.estimates = syllabus.signals(weak, history)
        slots = syllabus.schedule(
            count,
            gen,
            strategy,
            self.estimates,
            seed,
            panels=any(c.get("panel") for c in cases),
        )
        cases = syllabus.assign(cases, slots, gen)
        queries, planned = [], []
        tasks = [None] * count
        self.coverage.clear()
        for i, (case, slot) in enumerate(zip(cases, slots, strict=True)):
            sub = derive_seed(seed, i)
            skill, extended = slot.skill, slot.extended
            if slot.purpose != "planner":
                task = self.family.make(
                    case,
                    skill,
                    sub,
                    gen=gen,
                    parent=key,
                    difficulty=1 + slot.form // 2,
                    variant=slot.form % 2,
                    extended=extended,
                )
                tasks[i] = task
                if slot.purpose == "anchor":
                    self.coverage.add(task.task_id)
                continue
            draft = self.family.make(
                case,
                skill,
                sub,
                gen=gen,
                parent=key,
                difficulty=strategy.difficulty,
                extended=extended,
            )
            task = planner_prompt(draft, slot, weak[skill], strategy.difficulty)
            queries.append((task, sub, ""))
            planned.append((i, case, slot, sub, draft))
        proposals = self.fleet.ask(key, queries, check)
        self.plan_usage = {
            "requests": len(queries),
            "calls": sum(x.get("calls", 1) for x in proposals),
            "tokens": sum(x["tokens"] for x in proposals),
        }
        self.proposals.clear()
        self.frontier.clear()
        for (i, case, slot, sub, draft), reply, query in zip(
            planned, proposals, queries, strict=True
        ):
            try:
                _, target, level, var = decode_plan(draft, reply)
            except (KeyError, ValueError, TypeError, RecursionError):
                target, level, var = None, 1 + slot.form // 2, slot.form % 2
            tasks[i] = self.family.make(
                case,
                slot.skill,
                sub,
                gen=gen,
                parent=key,
                difficulty=level,
                variant=var,
                target_smiles=target,
                extended=slot.extended,
            )
            if target is not None:
                self.proposals[tasks[i].task_id] = Example(query[0], reply["answer"])
        self.slots = {t.task_id: s for t, s in zip(tasks, slots, strict=True)}
        self.stage = syllabus.phase(gen)
        return tasks

    def collect(self, key, tasks, strategy, check):
        """Stop at a verified solution. Measure the first draw before adaptive sampling."""
        cfg = self.cfg
        student = cfg["student_samples"]
        adaptive = cfg["sampling"] == "adaptive"
        results = [[] for _ in tasks]

        def eligible(i):
            batch = results[i]
            if any(v.passed for v, _ in batch):
                return False
            if not adaptive:
                return True
            spec = tasks[i].verifier_spec
            if (
                spec["family"] == "prediction"
                and "value" in spec["expected"]
                and any(v.component_scores.get("prediction", 0) > 0 for v, _ in batch)
            ):
                # Do not search for equality after a numerical prediction.
                return False
            return len(batch) < 2 or (
                not batch[0][1].get("truncated")
                and batch[-1][1]["answer"] != batch[-2][1]["answer"]
            )

        def sample(indexes, start, stop):
            if self.on_sample:
                phase = "追加解答" if start else "初回解答"
                self.on_sample(f"{phase}・検証 {len(indexes)} 問 × {stop - start} 回")
            requests = [
                (tasks[i], derive_seed(tasks[i].seed, "sample", j), "")
                for i in indexes
                for j in range(start, stop)
            ]
            answers = self.fleet.ask(key, requests, check)
            if len(answers) != len(requests):
                raise ValueError("incomplete training response batch")
            for pos, reply in enumerate(answers):
                i = indexes[pos // (stop - start)]
                answer = reply["answer"] if _complete(reply) else ""
                verdict = self.scorer.score(tasks[i].verifier_spec, answer)
                if verdict.passed and (
                    "<|" in dumps(json.loads(answer))
                    or "<|" in (reply.get("reasoning") or "")
                ):
                    raise ValueError("special token in training turn")
                results[i].append((verdict, reply))

        start = 0
        ladder = (
            ([1, 2] if adaptive else [])
            + [student]
            + [student + n for n in cfg["teacher_samples"] if n <= strategy.teacher]
        )
        for stop in sorted(set(ladder)):
            active = [i for i in range(len(tasks)) if eligible(i)]
            if not active:
                break
            sample(active, start, stop)
            start = stop
        retries = [
            batch[1]
            for batch in results
            if len(batch) > 1 and batch[0][1].get("truncated")
        ]
        self.frontier.clear()
        examples = []
        correct = 0
        per_topic = defaultdict(list)
        self.recovered = set()
        max_credit = []
        for task, batch in zip(tasks, results, strict=True):
            first = batch[0][0]
            verified = [x for x in batch if x[0].passed]
            primary = task.verifier_spec["skills"][0]
            recovered = bool(verified) and not first.passed
            per_topic[task.verifier_spec["topic"]].append(
                (
                    first.component_scores[primary],
                    recovered,
                    sum(r["tokens"] for _, r in batch),
                )
            )
            if recovered:
                self.recovered.add(task.task_id)
            if verified:
                correct += 1
                _, r = min(verified, key=lambda x: x[1]["tokens"])
                ex = Example(task, r["answer"], r.get("reasoning"))
            else:
                ex = Example(task, dumps(task.verifier_spec["expected"]))
            if not self.scorer.score(task.verifier_spec, ex.answer).passed:
                raise ValueError("non-reproducible training label")
            if verified and not first.passed and task.task_id in self.proposals:
                self.frontier.add(task.task_id)
            examples.append((ex, first.credit))
            max_credit.append(max(x[0].credit for x in batch))
        total = sum(map(len, results))
        ceiling = len(tasks) * (student + strategy.teacher)
        return examples, {
            "stage": self.stage,
            "reminders": 0,
            "topic_substitutions": sum(
                self.slots[t.task_id].topic != t.verifier_spec["topic"] for t in tasks
            ),
            "by_topic": {
                topic: {
                    "n": len(items),
                    "first_primary": mean(x[0] for x in items),
                    "recovered": sum(x[1] for x in items),
                    "tokens": sum(x[2] for x in items),
                }
                for topic, items in per_topic.items()
            },
            "student": mean(x[1] for x in examples),
            "first_pass": mean(batch[0][0].passed for batch in results),
            "first_truncated": sum(bool(b[0][1].get("truncated")) for b in results),
            "truncation_retries": {
                "effort": cfg["effort"],
                "requests": len(retries),
                "verified": sum(v.passed for v, _ in retries),
                "tokens": sum(r["tokens"] for _, r in retries),
            },
            "teacher": mean(max_credit),
            "planning": self.plan_usage,
            "coverage_tasks": len(self.coverage),
            "proposal_valid": len(self.proposals) / max(1, self.plan_usage["requests"]),
            "proposal_frontier": len(self.frontier)
            / max(1, self.plan_usage["requests"]),
            "corrected": 0,
            "revision_tasks": 0,
            "verified": correct / len(tasks),
            "reference_labels": len(tasks) - correct,
            "requests": total,
            "max_requests": ceiling,
            "first_pass_stops": sum(len(b) == 1 and b[0][0].passed for b in results),
            "tokens": sum(r["tokens"] for b in results for _, r in b),
            "calls": sum(r.get("calls", 1) for b in results for _, r in b),
            "tasks": len(tasks),
        }

    def select(self, examples, strategy, limit):
        """Reserve coverage, retention and guided practice before budgeting auxiliaries."""
        adaptive = strategy.schedule == "adaptive"

        def review(task):
            slot = self.slots[task.task_id]
            return (
                slot.purpose == "review" and slot.topic == task.verifier_spec["topic"]
            )

        def priority(item):
            ex, credit = item
            task = ex.task
            topic = task.verifier_spec["topic"]
            weight = 0.0
            if adaptive:
                weight = self.estimates[topic]["priority"]
                weight += task.verifier_spec["skills"][0] == strategy.focus
                weight += 0.6 * review(task)
            if strategy.select == "frontier":
                weight += (1 - abs(0.4 - credit)) + 0.5 * (
                    task.task_id in self.recovered
                )
            return weight

        anchors = [(x, p) for x, p in examples if x.task.task_id in self.coverage]
        if not examples or limit < max(1, len(anchors)):
            raise ValueError("insufficient room for required training examples")
        rest = sorted(
            ((x, p) for x, p in examples if x.task.task_id not in self.coverage),
            key=priority,
            reverse=True,
        )
        known = [x for x, p in rest if p >= 0.95]
        fresh = [x for x, p in rest if p < 0.95]
        already = sum(p >= 0.95 for _, p in anchors)
        room = limit - len(anchors)
        keep = min(
            len(known),
            max(0, room - int(bool(fresh))),
            max(0, round(strategy.retention * limit) - already),
        )
        if adaptive:
            # Give a scheduled review preference within its own quota. Keep
            # at least one such example if the available quota permits.
            for bucket in (fresh, known):
                for i, ex in enumerate(bucket):
                    if review(ex.task):
                        bucket.insert(0, bucket.pop(i))
                        break
        # Keep at least one active problem even in a 12-example META update.
        minimum_new = min(len(fresh), max(1, room // 2), room - keep)
        aux_room = room - keep - minimum_new
        candidates = [x for x, _ in rest] + [x for x, _ in anchors]
        plans = [
            self.proposals[x.task.task_id]
            for x in candidates
            if x.task.task_id in self.frontier
        ]
        auxiliary = plans[: min(limit // 10, aux_room)]
        # Preserve ordered preferences and prevent the late insertion of auxiliary
        # tasks from ejecting all retention examples.
        core = [x for x, _ in anchors] + known[:keep]
        core += (fresh + known[keep:])[: limit - len(core) - len(auxiliary)]
        assigned = Counter(x.task.verifier_spec["topic"] for x in core)
        self.selection = {
            "selected_topics": dict(assigned),
            "primary_examples": len(core),
            "auxiliary": len(auxiliary),
            "retention_minimum": keep + already,
            "retained": already + max(keep, len(core) - len(anchors) - len(fresh)),
            "matched_reviews": sum(review(x.task) for x in core),
            "by_purpose": dict(
                Counter(self.slots[x.task.task_id].purpose for x in core)
            ),
        }
        # Interleave families across optimizer steps; shuffle within each family.
        rng = random.Random(derive_seed(self.cfg["seed"], "mix", core[0].task.gen))
        groups = defaultdict(list)
        for ex in core:
            groups[ex.task.verifier_spec["family"]].append(ex)
        for ex in auxiliary:
            groups[ex.task.kind].append(ex)
        ordered = []
        for group in groups.values():
            rng.shuffle(group)
            shift = rng.random()
            ordered.extend(((i + shift) / len(group), ex) for i, ex in enumerate(group))
        return [ex for _, ex in sorted(ordered, key=lambda pair: pair[0])]

    def strategies(self, key, gen, incumbent, weak, check, *, previous=None):
        seed = derive_seed(self.cfg["seed"], "meta", gen)
        rng = random.Random(seed)
        # Keep historical strategy fields readable without proposing further
        # updates conditioned on a privileged or verifier-generated prompt.
        space = Strategy.choices() | {"opsd": [False], "revision": [False]}
        incumbent = replace(incumbent, opsd=False, revision=False)
        baseline = Strategy(**{k: rng.choice(v) for k, v in space.items()})
        # Share training-side aggregate results only. Gate/holdout material never
        # becomes part of the model's prompt, even if a stored report gains fields.
        prior = [
            {
                "strategy": asdict(Strategy(**trial["strategy"])),
                "dev_credit": round(trial["score"]["credit"], 4),
                "generation_tokens": generation_tokens(trial["collection"]),
            }
            for _, trial in sorted((previous or {}).get("trials", {}).items())
        ]
        draft = self.family.make(self.records[0], "structure", seed)
        task = proposal_task(
            draft,
            "Improve the training strategy for these tasks. Use exactly one value per "
            "key from the approved space. Return JSON only. Choices: "
            + dumps(space)
            + ". Current: "
            + dumps(asdict(incumbent))
            + ". Component scores: "
            + dumps(weak)
            + ". Last trials on training-side development cases: "
            + dumps(prior)
            + ". Prefer higher verified credit, then fewer generated tokens.",
        )
        reply = self.fleet.ask(key, [(task, seed, "")], check)[0]
        try:
            proposed = Strategy.parse(reply["answer"]) if _complete(reply) else None
        except (ValueError, TypeError, RecursionError):
            proposed = None
        # Include the single-factor ablation even if a generated proposal is invalid.
        arms = {
            "incumbent": incumbent,
            "schedule": replace(
                incumbent,
                schedule="uniform" if incumbent.schedule == "adaptive" else "adaptive",
            ),
            "random": baseline,
        }
        if proposed is not None and not proposed.opsd and not proposed.revision:
            arms["proposed"] = proposed
        # Identical arms are not independent comparisons. Keep the incumbent first.
        unique = {}
        for label, plan in arms.items():
            if plan not in unique.values():
                unique[label] = plan
        return unique
