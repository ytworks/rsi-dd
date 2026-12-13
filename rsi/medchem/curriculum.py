"""Bounded choices for the proposer and META. Only the train split supplies targets."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, replace
from statistics import mean

from rsi.store.schemas import derive_seed

from .common import SKILLS, digest, dumps
from .tasks import MedChemFamily, MedChemScorer
from .train import Example


@dataclass(frozen=True)
class Strategy:
    lr: float = 1e-4
    teacher: int = 4
    difficulty: int = 1
    retention: float = 0.2
    opsd: bool = False
    focus: str = "adaptive"
    select: str = "frontier"

    @classmethod
    def choices(cls):
        return {
            "lr": [0.00003, 0.00005, 0.0001],
            "teacher": [4, 8],
            "difficulty": [0, 1, 2],
            "retention": [0.1, 0.2, 0.3],
            "opsd": [False, True],
            "focus": ["adaptive", *SKILLS],
            "select": ["frontier", "balanced"],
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
        return cls(**data)


def proposal_task(task, text):
    return task.model_copy(
        update={"prompt": text, "task_id": digest([task.task_id, text])}
    )


class MedChemCurriculum:
    def __init__(self, cfg, records, fleet):
        self.cfg, self.records, self.fleet = cfg, records, fleet
        self.proposals = {}
        self.frontier = set()
        self.family, self.scorer = MedChemFamily(), MedChemScorer()

    def propose(self, key, gen, strategy, weak, n, check, *, trial=False):
        seed = derive_seed(self.cfg["seed"], "trial" if trial else "main", gen)
        rng = random.Random(seed)
        # Rotate across unique series before reusing a case with a different mask.
        order = list(self.records)
        random.Random(self.cfg["seed"]).shuffle(order)
        count = min(len(order), n)
        weights = [
            0.15 + max(0.0, 1.0 - weak[s]) + 0.5 * (s == strategy.focus) for s in SKILLS
        ]
        examples, queries = [], []
        for i in range(count):
            case = order[((gen - 1) * n + i) % len(order)]
            skill = SKILLS[i] if i < 4 else rng.choices(SKILLS, weights)[0]
            sub = derive_seed(seed, i)
            draft = self.family.make(
                case, skill, sub, gen=gen, parent=key, difficulty=strategy.difficulty
            )
            task = proposal_task(
                draft,
                "Design a new retrospective " + skill + " question for these drawings. "
                "Choose the more informative target by zero-based image index, difficulty 0/1/2 and "
                "variant 0 (direct) or 1 (fragment assembly, structural comparison, constrained set or classification). "
                'Return only JSON with integer values like {"target":0,"difficulty":1,"variant":1}. '
                f"Current score {weak[skill]:.2f}, requested difficulty {strategy.difficulty}.",
            )
            queries.append((task, sub, ""))
            examples.append((case, skill, sub, draft))
        proposals = self.fleet.ask(key, queries, check)
        tasks = []
        self.proposals.clear()
        self.frontier.clear()
        for (case, skill, sub, draft), reply, query in zip(
            examples, proposals, queries, strict=True
        ):
            try:
                plan = json.loads(reply["answer"])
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
            except (KeyError, ValueError, TypeError, RecursionError):
                target, level, var = None, strategy.difficulty, sub % 2
            tasks.append(
                self.family.make(
                    case,
                    skill,
                    sub,
                    gen=gen,
                    parent=key,
                    difficulty=level,
                    variant=var,
                    target_smiles=target,
                )
            )
            if target is not None:
                self.proposals[tasks[-1].task_id] = Example(query[0], dumps(plan))
        return tasks

    def collect(self, key, tasks, strategy, check, *, trial=False):
        cfg = self.cfg
        student = 1 if trial else cfg["student_samples"]
        results = [[] for _ in tasks]

        def sample(indexes, start, stop, revision=False):
            requests = []
            for i in indexes:
                t = tasks[i]
                extra = ""
                if revision:
                    verdict, reply, _ = max(results[i], key=lambda x: x[0].credit)
                    extra = (
                        "\nRevise this attempt: "
                        + reply["answer"][:2000]
                        + "\nReview: "
                        + ", ".join(verdict.flags)
                    )
                requests.extend(
                    (t, derive_seed(t.seed, start, j), extra)
                    for j in range(start, stop)
                )
            answers = iter(self.fleet.ask(key, requests, check))
            for i in indexes:
                for _ in range(start, stop):
                    r = next(answers)
                    verdict = self.scorer.score(tasks[i].verifier_spec, r["answer"])
                    results[i].append((verdict, r, revision))

        sample(range(len(tasks)), 0, student)

        def pending():
            return [
                i for i, rs in enumerate(results) if not any(v.passed for v, _, _ in rs)
            ]

        previous = 0
        for stop in cfg["teacher_samples"]:
            if stop > strategy.teacher:
                break
            sample(pending(), student + previous, student + stop)
            previous = stop
        for j in range(cfg["teacher_revisions"]):
            sample(pending(), student + previous + j, student + previous + j + 1, True)
        examples, means = [], []
        for task, res in zip(tasks, results, strict=True):
            p = mean(v.credit for v, _, _ in res[:student])
            verified = [x for x in res if x[0].passed]
            # Never imitate an incorrect numeric value or feedback-conditioned reasoning.
            if verified:
                _, r, rev = min(verified, key=lambda x: x[1]["tokens"])
                ex = Example(task, r["answer"], None if rev else r.get("reasoning"))
            else:
                ex = Example(task, dumps(task.verifier_spec["expected"]))
            if not self.scorer.score(task.verifier_spec, ex.answer).passed:
                raise ValueError("non-reproducible training label")
            if verified and p < 0.95 and task.task_id in self.proposals:
                self.frontier.add(task.task_id)
            examples.append((ex, p))
            means.append((p, max(x[0].credit for x in res), bool(verified), len(res)))
        return examples, {
            "student": mean(x[0] for x in means),
            "teacher": mean(x[1] for x in means),
            "proposal_valid": len(self.proposals) / len(tasks),
            "proposal_frontier": len(self.frontier) / len(tasks),
            "corrected": sum(
                any(v.passed and rev for v, r, rev in res) for res in results
            ),
            "verified": mean(x[2] for x in means),
            "requests": sum(x[3] for x in means),
            "tasks": len(tasks),
        }

    def select(self, examples, strategy, limit):
        # Interleave primary skills, retaining counterexamples and already mastered cases.
        if strategy.select == "frontier":
            examples = sorted(examples, key=lambda p: abs(0.4 - p[1]))
        known = [x for x, p in examples if p >= 0.95]
        new = [x for x, p in examples if p < 0.95]
        keep = min(len(known), round(strategy.retention * limit))
        take = max(0, limit - keep)
        queues = [
            [x for x in new if x.task.verifier_spec["skills"][0] == s] for s in SKILLS
        ]
        ordered = [
            q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)
        ]
        selected = (ordered[:take] + known)[:limit]
        # Spend at most one in ten SFT examples on reproducing proposals
        # that were challenging for the student but independently solved.
        plans = [
            self.proposals[x.task.task_id]
            for x in selected
            if x.task.task_id in self.frontier
        ][: limit // 10]
        return selected[: limit - len(plans)] + plans

    def rollouts(self, key, examples, check):
        requests = [(x.task, derive_seed(x.task.seed, "opsd"), "") for x in examples]
        replies = self.fleet.ask(key, requests, check)
        return [
            Example(x.task, r["answer"], r.get("reasoning"), x.answer, r["ids"])
            for x, r in zip(examples, replies, strict=True)
            if r.get("ids") and r["answer"] and not r["truncated"]
        ]

    def strategies(self, key, gen, incumbent, weak, check):
        seed = derive_seed(self.cfg["seed"], "meta", gen)
        rng = random.Random(seed)
        space = Strategy.choices()
        baseline = Strategy(**{k: rng.choice(v) for k, v in space.items()})
        draft = self.family.make(self.records[0], "structure", seed)
        task = proposal_task(
            draft,
            "Improve the training strategy for these tasks. Use exactly one value per "
            "key from the approved space. Return a JSON object, no prose. Choices: "
            + dumps(space)
            + ". Current: "
            + dumps(asdict(incumbent))
            + ". Component scores: "
            + dumps(weak),
        )
        reply = self.fleet.ask(key, [(task, seed, "")], check)[0]
        try:
            proposed = Strategy.parse(reply["answer"])
        except (ValueError, TypeError, RecursionError):
            proposed = None
        # Include the single-factor ablation even if a generated proposal is invalid.
        arms = {
            "incumbent": incumbent,
            "random": baseline,
            "distillation": replace(incumbent, opsd=not incumbent.opsd),
        }
        if proposed is not None:
            arms["proposed"] = proposed
        return arms
