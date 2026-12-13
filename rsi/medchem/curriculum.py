"""Bounded choices for the proposer and META. Only the train split supplies targets."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, replace
from statistics import mean

from rsi.store.schemas import derive_seed

from .common import EXTENDED, SKILLS, digest, dumps
from .tasks import MedChemFamily, MedChemScorer
from .train import Example

_CHOICES = {
    "analogue": "match drawing IDs to structure records or check local matched pairs",
    "evidence": "bound differences or audit censored comparisons and conditions",
    "tradeoff": "compare a reference axis at a row or a midpoint under a second objective",
    "physchem": "interpret fold changes, idealized ionization, partition or elimination",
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


def revision_feedback(answer, verdict):
    # Untrusted prior text must not introduce template tokens into a training sequence.
    prior = dumps(answer[:1600]).replace("<", r"\u003c")
    assessment = (
        "passed" if verdict.passed else "failed checks " + ", ".join(verdict.flags)
    )
    return (
        "\nPrevious answer (quoted data): "
        + prior
        + "\nVerification: "
        + assessment
        + ". Review the evidence and return a complete corrected JSON object only."
    )


def proposal_task(task, text):
    return task.model_copy(
        update={
            "kind": "medchem_plan",
            "prompt": text,
            "task_id": digest([task.task_id, text]),
        }
    )


class MedChemCurriculum:
    def __init__(self, cfg, records, fleet):
        self.cfg, self.records, self.fleet = cfg, records, fleet
        self.plan_usage = {}
        self.proposals = {}
        self.revisions = {}
        self.frontier = set()
        self.coverage = set()
        self.family, self.scorer = MedChemFamily(), MedChemScorer()

    def propose(self, key, gen, strategy, weak, n, check, *, trial=False, offset=0):
        seed = derive_seed(self.cfg["seed"], "trial" if trial else "main", gen)
        rng = random.Random(seed)
        # Rotate across unique series before reusing a case with a different mask.
        order = list(self.records)
        random.Random(
            derive_seed(self.cfg["seed"], "trial-order" if trial else "main-order")
        ).shuffle(order)
        if trial:
            offset = (gen - 1) * self.cfg["meta_tasks"]
        elif gen == 0:
            offset = -n
        count = min(len(order), n)
        weights = [
            0.15 + max(0.0, 1.0 - weak[s]) + 0.5 * (s == strategy.focus) for s in SKILLS
        ]
        queries = []
        planned = []
        tasks = [None] * count
        self.coverage.clear()
        for i in range(count):
            case = order[(offset + i) % len(order)]
            sub = derive_seed(seed, i)
            # A planner that always emits the same JSON should not be able
            # to starve a skill or format. No extra LLM call for these slots.
            block, slot = divmod(i, 16)
            if block < count // 16 and slot < 2 * len(SKILLS):
                form = (gen - 1 + block + slot) % 4
                task = self.family.make(
                    case,
                    SKILLS[slot % len(SKILLS)],
                    sub,
                    gen=gen,
                    parent=key,
                    difficulty=1 + form // 2,
                    variant=form % 2,
                    extended=slot >= len(SKILLS),
                )
                tasks[i] = task
                self.coverage.add(task.task_id)
                continue
            if i < len(SKILLS):
                skill = SKILLS[i]
            elif strategy.focus in SKILLS and slot in (8, 10, 12):
                skill = strategy.focus
            else:
                skill = rng.choices(SKILLS, weights)[0]
            # Give both formats a chance even when one has a very low score.
            ext = EXTENDED[skill]
            basic = weak.get("families", {}).get(skill, weak[skill])
            specific = weak.get("families", {}).get(ext, weak[skill])
            extended = rng.random() < 0.5 + 0.3 * (basic - specific)
            draft = self.family.make(
                case,
                skill,
                sub,
                gen=gen,
                parent=key,
                difficulty=strategy.difficulty,
                extended=extended,
            )
            form_hint = (
                _CHOICES[ext]
                if extended
                else "direct answer or fragment assembly, structural comparison, constrained set or classification"
            )
            task = proposal_task(
                draft,
                "Design a new retrospective "
                + draft.verifier_spec["family"]
                + " question for these drawings. "
                "Choose the more informative target by zero-based image index, difficulty 0/1/2 and "
                f"variant 0 or 1 ({form_hint}). "
                'Return only JSON with integer values like {"target":0,"difficulty":1,"variant":1}. '
                f"Current score {weak[skill]:.2f}, requested difficulty {strategy.difficulty}.",
            )
            queries.append((task, sub, ""))
            planned.append((i, case, skill, sub, draft))
        proposals = self.fleet.ask(key, queries, check)
        self.plan_usage = {
            "requests": len(queries),
            "calls": sum(x.get("calls", 1) for x in proposals),
            "tokens": sum(x["tokens"] for x in proposals),
        }
        self.proposals.clear()
        self.revisions.clear()
        self.frontier.clear()
        for (i, case, skill, sub, draft), reply, query in zip(
            planned, proposals, queries, strict=True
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
            tasks[i] = self.family.make(
                case,
                skill,
                sub,
                gen=gen,
                parent=key,
                difficulty=level,
                variant=var,
                target_smiles=target,
                extended=draft.verifier_spec["family"] == EXTENDED[skill],
            )
            if target is not None:
                self.proposals[tasks[i].task_id] = Example(query[0], dumps(plan))
        return tasks

    def collect(self, key, tasks, strategy, check):
        """Stop at a verified solution. Measure the first draw before adaptive sampling."""
        cfg = self.cfg
        student = cfg["student_samples"]
        adaptive = cfg["sampling"] == "adaptive"
        results = [[] for _ in tasks]
        revisions = {}

        # A hidden continuous assay value is not recoverable by equality search.
        # Once a well-formed numerical prediction exists, use the train label.
        def eligible(i, *, revision=False):
            batch = results[i]
            if any(v.passed for v, _, _ in batch):
                return False
            if not adaptive:
                return True
            spec = tasks[i].verifier_spec
            if (
                spec["family"] == "prediction"
                and "value" in spec["expected"]
                and any(
                    v.component_scores.get("prediction", 0) > 0 for v, _, _ in batch
                )
            ):
                return False
            if not revision and len(batch) >= 2:
                # Repetition (including repeated truncation) needs feedback, not more copies.
                return batch[-1][1]["answer"] != batch[-2][1]["answer"]
            return True

        def sample(indexes, start, stop, *, revision=False):
            if not indexes:
                return
            requests = []
            for i in indexes:
                task = tasks[i]
                extra = ""
                if revision:
                    verdict, reply, _ = max(results[i], key=lambda x: x[0].credit)
                    extra = revision_feedback(reply["answer"], verdict)
                requests.extend(
                    (task, derive_seed(task.seed, "sample", j), extra)
                    for j in range(start, stop)
                )
            answers = self.fleet.ask(key, requests, check)
            if len(answers) != len(requests):
                raise ValueError("incomplete training response batch")
            for pos, (_, _, extra) in enumerate(requests):
                i = indexes[pos // (stop - start)]
                r = answers[pos]
                verdict = self.scorer.score(tasks[i].verifier_spec, r["answer"])
                results[i].append((verdict, r, revision))
                if verdict.passed and revision:
                    # The failed answer and flags are prompt-only. Never train a failed turn.
                    prompt = tasks[i].prompt + extra
                    revision_task = tasks[i].model_copy(
                        update={
                            "prompt": prompt,
                            "task_id": digest([tasks[i].task_id, prompt]),
                            "kind": "medchem_revision",
                        }
                    )
                    revisions[tasks[i].task_id] = Example(revision_task, r["answer"])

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
        for j in range(cfg["teacher_revisions"]):
            active = [i for i in range(len(tasks)) if eligible(i, revision=True)]
            if not active:
                break
            j0 = student + strategy.teacher + j
            sample(active, j0, j0 + 1, revision=True)
        self.revisions = revisions
        self.frontier.clear()
        examples = []
        correct = 0
        max_credit = []
        for task, batch in zip(tasks, results, strict=True):
            first = batch[0][0]
            verified = [x for x in batch if x[0].passed]
            if verified:
                correct += 1
                _, r, rev = min(verified, key=lambda x: x[1]["tokens"])
                # Do not let long, unchecked reasoning dominate the verified answer.
                trace = (
                    r.get("reasoning")
                    if not rev and r["tokens"] <= cfg["trace_token_cap"]
                    else None
                )
                if trace and "<|" in trace:
                    trace = None
                ex = Example(task, r["answer"], trace)
            else:
                ex = Example(task, dumps(task.verifier_spec["expected"]))
            if not self.scorer.score(task.verifier_spec, ex.answer).passed:
                raise ValueError("non-reproducible training label")
            if verified and not first.passed and task.task_id in self.proposals:
                self.frontier.add(task.task_id)
            examples.append((ex, first.credit))
            max_credit.append(max(x[0].credit for x in batch))
        total = sum(map(len, results))
        ceiling = len(tasks) * (student + strategy.teacher + cfg["teacher_revisions"])
        return examples, {
            "student": mean(x[1] for x in examples),
            "first_pass": mean(batch[0][0].passed for batch in results),
            "teacher": mean(max_credit),
            "planning": self.plan_usage,
            "coverage_tasks": len(self.coverage),
            "proposal_valid": len(self.proposals) / max(1, self.plan_usage["requests"]),
            "proposal_frontier": len(self.frontier)
            / max(1, self.plan_usage["requests"]),
            "corrected": len(revisions),
            "revision_tasks": sum(any(rev for _, _, rev in b) for b in results),
            "verified": correct / len(tasks),
            "reference_labels": len(tasks) - correct,
            "requests": total,
            "max_requests": ceiling,
            "first_pass_stops": sum(len(b) == 1 and b[0][0].passed for b in results),
            "tokens": sum(r["tokens"] for b in results for _, r, _ in b),
            "calls": sum(r.get("calls", 1) for b in results for _, r, _ in b),
            "tasks": len(tasks),
        }

    def select(self, examples, strategy, limit):
        # Interleave primary skills, retaining counterexamples and already mastered cases.
        reserved = [(x, p) for x, p in examples if x.task.task_id in self.coverage][
            :limit
        ]
        examples = [(x, p) for x, p in examples if x.task.task_id not in self.coverage]
        if strategy.select == "frontier":
            examples = sorted(examples, key=lambda p: abs(0.4 - p[1]))
        known = [x for x, p in examples if p >= 0.95]
        new = [x for x, p in examples if p < 0.95]
        retained = sum(p >= 0.95 for _, p in reserved)
        keep = min(len(known), max(0, round(strategy.retention * limit) - retained))
        take = max(0, limit - len(reserved) - keep)
        queues = [
            [x for x in new if x.task.verifier_spec["skills"][0] == s] for s in SKILLS
        ]
        ordered = [
            q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)
        ]
        selected = ([x for x, _ in reserved] + ordered[:take] + known)[:limit]
        # Spend at most one in ten SFT examples on reproducing proposals
        # that were challenging for the student but independently solved.
        plans = [
            self.proposals[x.task.task_id]
            for x in selected
            if x.task.task_id in self.frontier
        ][: limit // 10]
        revisions = [
            self.revisions[x.task.task_id]
            for x in selected
            if x.task.task_id in self.revisions
        ][: limit // 10]
        # Mix auxiliary tasks across optimizer steps, instead of ending on a planner-only step.
        batch = selected[: limit - len(plans) - len(revisions)] + plans + revisions
        random.Random(
            derive_seed(self.cfg["seed"], "mix", selected[0].task.gen)
        ).shuffle(batch)
        return batch

    def rollouts(self, key, examples, check, *, revision=False):
        # Distill a fresh single-turn policy only, without planner turns or failed-context prompts.
        examples = [x for x in examples if x.task.kind == "medchem"]
        requests = [(x.task, derive_seed(x.task.seed, "opsd"), "") for x in examples]
        replies = self.fleet.ask(key, requests, check)
        out = []
        for x, r in zip(examples, replies, strict=True):
            if not r.get("ids") or not r["answer"] or r["truncated"]:
                continue
            feedback = None
            if revision:
                verdict = self.scorer.score(x.task.verifier_spec, r["answer"])
                feedback = revision_feedback(r["answer"], verdict)
            out.append(
                Example(
                    x.task,
                    r["answer"],
                    r.get("reasoning"),
                    None if revision else x.answer,
                    r["ids"],
                    feedback=feedback,
                )
            )
        return out

    def strategies(self, key, gen, incumbent, weak, check, *, previous=None):
        seed = derive_seed(self.cfg["seed"], "meta", gen)
        rng = random.Random(seed)
        space = Strategy.choices()
        baseline = Strategy(**{k: rng.choice(v) for k, v in space.items()})
        if not baseline.opsd:
            baseline = replace(baseline, revision=False)
        # Share training-side aggregate results only. Gate/holdout material never
        # becomes part of the model's prompt, even if a stored report gains fields.
        prior = [
            {
                "strategy": asdict(Strategy(**trial["strategy"])),
                "dev_credit": round(trial["score"]["credit"], 4),
                "generation_tokens": trial["collection"]["tokens"],
            }
            for trial in (previous or {}).get("trials", {}).values()
        ]
        draft = self.family.make(self.records[0], "structure", seed)
        task = proposal_task(
            draft,
            "Improve the training strategy for these tasks. Use exactly one value per "
            "key from the approved space. revision=true requires opsd=true. Return JSON only. Choices: "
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
            proposed = Strategy.parse(reply["answer"])
        except (ValueError, TypeError, RecursionError):
            proposed = None
        # Include the single-factor ablation even if a generated proposal is invalid.
        arms = {
            "incumbent": incumbent,
            "random": baseline,
            "sft": replace(incumbent, opsd=False, revision=False),
            "reference": replace(incumbent, opsd=True, revision=False),
            "revision": replace(incumbent, opsd=True, revision=True),
        }
        if proposed is not None:
            arms["proposed"] = proposed
        # Identical arms are not independent comparisons. Keep the incumbent first.
        unique = {}
        for label, plan in arms.items():
            if plan not in unique.values():
                unique[label] = plan
        return unique
