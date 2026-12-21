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
from .tasks import MedChemFamily, MedChemScorer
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


def correction_task(task, prior):
    """Recreate the exact repair prompt from a locally regraded failed answer."""
    if not isinstance(prior, str):
        raise TypeError("invalid previous answer")
    verdict = MedChemScorer().score(task.verifier_spec, prior)
    if verdict.passed:
        raise ValueError("a passing answer is not a correction context")
    prompt = task.prompt + revision_feedback(prior, verdict)
    return task.model_copy(
        update={
            "kind": "medchem_revision",
            "prompt": prompt,
            "task_id": digest([task.task_id, prompt]),
        }
    )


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


def decode_plan(draft, reply):
    if reply.get("truncated"):
        raise ValueError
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
        self.revisions = {}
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
        self.revisions.clear()
        self.frontier.clear()
        for (i, case, slot, sub, draft), reply, query in zip(
            planned, proposals, queries, strict=True
        ):
            try:
                plan, target, level, var = decode_plan(draft, reply)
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
                self.proposals[tasks[i].task_id] = Example(query[0], dumps(plan))
        self.slots = {t.task_id: s for t, s in zip(tasks, slots, strict=True)}
        self.stage = syllabus.phase(gen)
        return tasks

    def collect(self, key, tasks, strategy, check):
        """Stop at a verified solution. Measure the first draw before adaptive sampling."""
        cfg = self.cfg
        student = cfg["student_samples"]
        adaptive = cfg["sampling"] == "adaptive"
        results = [[] for _ in tasks]
        revisions = {}
        hints = set()
        retries = set()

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
                if i in retries:
                    # An incomplete first response gets one shorter retry,
                    # then feedback. Don't expand into more blind draws.
                    return False
                # Repetition (including repeated truncation) needs feedback, not more copies.
                return batch[-1][1]["answer"] != batch[-2][1]["answer"]
            return True

        def sample(indexes, start, stop, *, revision=False, reminder=False):
            if not indexes:
                return
            if self.on_sample:
                phase = "再考" if revision else "追加解答" if start else "初回解答"
                self.on_sample(f"{phase}・検証 {len(indexes)} 問 × {stop - start} 回")
            requests = []
            for i in indexes:
                task = tasks[i]
                extra = ""
                if (
                    adaptive
                    and not revision
                    and start == 1
                    and results[i][0][1].get("truncated")
                ):
                    retries.add(i)
                    # Change only the inference request. Single-turn SFT and
                    # OPSD always use the original question and standard effort.
                    task = task.model_copy(update={"kind": "medchem_retry"})
                if revision:
                    verdict, reply, _ = max(results[i], key=lambda x: x[0].credit)
                    extra = revision_feedback(reply["answer"], verdict)
                    if reminder:
                        extra += (
                            "\nMethod reminder: "
                            + syllabus.REMINDERS[task.verifier_spec["topic"]]
                        )
                        hints.add(i)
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
                verdict = self.scorer.score(
                    tasks[i].verifier_spec, "" if r.get("truncated") else r["answer"]
                )
                if requests[pos][0].kind == "medchem_retry":
                    # Do not copy a trace conditioned on another effort level.
                    r = dict(r, reasoning=None)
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
            # Fade assistance without adding requests. The recorded first draw
            # and the examples for single-turn inference are always unaided.
            remind = (self.stage, j) in {("foundation", 0), ("integration", 1)}
            sample(active, j0, j0 + 1, revision=True, reminder=remind)
        self.revisions = revisions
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
                    sum(r["tokens"] for _, r, _ in batch),
                )
            )
            if recovered:
                self.recovered.add(task.task_id)
            if verified:
                correct += 1
                _, r, rev = min(verified, key=lambda x: x[1]["tokens"])
                # Retain the complete selected turn, never a clipped prefix.
                trace = None if rev else r.get("reasoning")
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
            "stage": self.stage,
            "reminders": len(hints),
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
                "effort": cfg["retry_effort"],
                "requests": len(retries),
                "verified": sum(results[i][1][0].passed for i in retries),
                "tokens": sum(results[i][1][1]["tokens"] for i in retries),
            },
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
        revisions = [
            self.revisions[x.task.task_id]
            for x in candidates
            if x.task.task_id in self.revisions
        ]
        auxiliary = []
        for j in range(limit // 10):
            for pool in (revisions, plans):
                if j < len(pool) and len(auxiliary) < aux_room:
                    auxiliary.append(pool[j])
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

    def rollouts(self, key, examples, check, *, revision=False):
        # Distill a fresh single-turn policy only, without planner turns or failed-context prompts.
        examples = [x for x in examples if x.task.kind == "medchem"]
        requests = [(x.task, derive_seed(x.task.seed, "opsd"), "") for x in examples]
        replies = self.fleet.ask(key, requests, check)
        self.rollout_usage = {
            "requests": len(requests),
            "calls": sum(r.get("calls", 1) for r in replies),
            "tokens": sum(r["tokens"] for r in replies),
        }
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
                "generation_tokens": generation_tokens(trial["collection"]),
            }
            for _, trial in sorted((previous or {}).get("trials", {}).items())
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
            proposed = (
                None if reply.get("truncated") else Strategy.parse(reply["answer"])
            )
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
