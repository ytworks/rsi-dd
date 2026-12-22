"""Interface and shared machinery of the task families (docs/PLAN.md §4.3).

A family turns model text into tasks whose answer is decided by a machine:

``propose``   n model calls -> parsed -> deduplicated -> validated -> ``Task`` records
``attempt``   one sample of an answer (a multi-turn loop for families that need one)
``verify``    deterministic verdict from ``Task.verifier_spec`` and the answer text
``feedback``  failure evidence that may be shown to the model

Only ``Task.prompt`` is ever shown to the model. ``Task.verifier_spec`` holds what
verification needs, which usually includes the expected answer.

``ProposalFamily`` implements the proposal loop once. The order of the checks is the one of
``rsi.curriculum.proposer``: request failed, truncated, parse, exact duplicate, near duplicate
(token n-gram Jaccard), validation; acceptance is decided in call order, so a batch is a
deterministic function of the model outputs and of the stored state.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from rsi.curriculum.proposer import jaccard, ngram_set
from rsi.store.schemas import (
    Attempt,
    InferenceConfig,
    Role,
    Task,
    Verdict,
    content_hash,
    derive_seed,
)
from rsi.verify.sandbox import SandboxUnavailable

ACCEPTED = "accepted"


@dataclass(frozen=True)
class FamilyBatch:
    """Result of one ``propose`` call.

    ``records`` has one dict per requested call, in call order, with the keys
    ``family, index, status, attempt_id, out_tokens, program_hash, redundancy, task_ids, flags``
    (``status`` is ``"accepted"`` or the rejection reason; ``program_hash`` is the hash of the
    normalised proposal used for deduplication; ``attempt_id`` is None when no reply exists).
    ``rejections`` counts the records that are not accepted by reason, and ``n_calls`` is the
    number of calls requested (``len(records)``).
    """
    tasks: list[Task]
    records: list[dict]
    rejections: dict[str, int]
    n_calls: int


@runtime_checkable
class TaskFamily(Protocol):
    name: str                      # "azr", "bugfix", "logic_z3", "math_sympy", "tool_use", "lean"
    domain: str                    # value written to Task.domain
    kinds: tuple[str, ...]         # values of Task.kind this family owns (globally unique)

    async def propose(self, client: Any, n_calls: int, *, gen: int, ckpt: str, seed: int, difficulty: float,
                      state_dir: Path, inference: InferenceConfig, capability_hint: str = "") -> FamilyBatch: ...

    async def attempt(self, client: Any, task: Task, *, config: InferenceConfig, seed: int, ckpt: str,
                      role: Role = Role.student, level: int = 0,
                      messages: list[dict] | None = None) -> Attempt: ...

    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "") -> Verdict: ...

    def feedback(self, verdict: Verdict) -> str: ...


# --- small helpers -----------------------------------------------------------

def clamp01(x: float) -> float:
    return min(1.0, max(0.0, float(x)))


def make_record(family: str, index: int, status: str, attempt: Attempt | None = None, *, key: str | None = None,
                redundancy: float = 0.0, task_ids: Iterable[str] = (), flags: Iterable[str] = ()) -> dict:
    return {
        "family": family, "index": index, "status": status,
        "attempt_id": attempt.attempt_id if attempt is not None else None,
        "out_tokens": attempt.out_tokens if attempt is not None else None,
        "program_hash": key, "redundancy": round(float(redundancy), 6),
        "task_ids": list(task_ids), "flags": list(flags),
    }


def count_rejections(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(r["status"] for r in records if r["status"] != ACCEPTED).items()))


def make_verdict(attempt_id: str, verifier_id: str, version: str, passed: bool, evidence: Any,
                 flags: Iterable[str] = ()) -> Verdict:
    return Verdict(attempt_id=attempt_id, passed=passed, verifier_id=verifier_id, verifier_version=version,
                   evidence_hash=content_hash(evidence), flags=tuple(dict.fromkeys(flags)))


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def fenced_blocks(text: str) -> list[tuple[str, str]]:
    """``(language tag, body)`` of every closed fenced block, in order."""
    return [(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(text)]


def json_objects(text: str, max_chars: int = 200_000, max_failures: int = 400) -> list[Any]:
    """Every top-level JSON object found in ``text`` (fenced or bare), in order.

    Tolerates prose around the objects. Nothing is evaluated: ``json.JSONDecoder.raw_decode``
    is tried at each ``{``; the search stops after ``max_failures`` braces that start no object,
    which bounds the work on text made of braces.
    """
    if len(text) > max_chars:
        return []
    out: list[Any] = []
    dec = json.JSONDecoder()
    i = failures = 0
    while True:
        i = text.find("{", i)
        if i < 0 or failures > max_failures:
            return out
        try:
            obj, end = dec.raw_decode(text, i)
        except (ValueError, RecursionError):
            failures += 1
            i += 1
            continue
        if isinstance(obj, dict):
            out.append(obj)
        i = end


def final_answer(text: str) -> str | None:
    """The answer a solver gave: what follows the last ``Answer:`` lead-in, else the last non-empty line.

    Markdown dressing (bold, backticks) around the value is removed. None if there is no usable line.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("```")]
    if not lines:
        return None
    pick = next((ln for ln in reversed(lines) if _ANSWER_LEAD.match(_undress(ln))), lines[-1])
    s = _ANSWER_LEAD.sub("", _undress(pick))
    s = _undress(s)
    return s or None


_ANSWER_LEAD = re.compile(r"^(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:=]\s*", re.IGNORECASE)


def _undress(s: str) -> str:
    s = s.strip()
    for _ in range(3):
        if len(s) > 4 and s.startswith("**") and s.endswith("**"):
            s = s[2:-2].strip()
        elif len(s) > 1 and s.startswith("`") and s.endswith("`"):
            s = s.strip("`").strip()
        else:
            break
    # "**Answer:** 42" -> "Answer: 42"
    return re.sub(r"^\*\*([^*]{1,40})\*\*", r"\1", s).strip()


# --- feedback ----------------------------------------------------------------

FLAG_TEXT: dict[str, str] = {
    "wrong_answer": "The answer was checked and is wrong (at least one check, possibly one not shown to you, failed).",
    "runtime_error": "Running your answer raised an exception.",
    "load_error": "Your code could not be loaded: it raised while being defined, or does not define the required "
                  "function.",
    "syntax_error": "Your code is not valid Python.",
    "timeout": "Running your answer exceeded the time limit.",
    "sandbox_crash": "Running your answer crashed the interpreter or exceeded a resource limit.",
    "protocol_violation": "Your code interfered with the test harness.",
    "unsupported_output_type": "The returned value is not a plain built-in value (int, str, list, dict, ...).",
    "nondeterministic": "The result changed between two runs; it must be deterministic.",
    "parse_error": "The final line could not be parsed in the required answer format.",
    "no_answer": "No final answer was found; end with the answer in the required format.",
    "no_code": "No complete Python code block defining the required function was found in your answer.",
    "code_too_long": "Your code is too long.",
    "undecided": "The checker could not establish that your answer equals the expected one; give it in a "
                 "simpler closed form.",
    "worker_crash": "The checker could not evaluate your answer; give it in a simpler form.",
    "truncated": "Your answer was cut off at the length limit before it finished; be more concise.",
    "invalid_input": "The arguments you gave could not be run.",
}
PREFIX_TEXT: dict[str, str] = {
    "forbidden_import": "Your code imports a module that is not allowed: {}.",
    "forbidden_name": "Your code uses a name that is not allowed: {}.",
    "forbidden_attr": "Your code uses an attribute that is not allowed: {}.",
    "killed": "Running your answer was stopped: {}.",
}
_SAFE_FLAG = re.compile(r"^[a-z][a-z_]{0,39}$")
_SAFE_DETAIL = re.compile(r"^[A-Za-z_][A-Za-z_.:]{0,39}$")


def feedback_text(verdict: Verdict, extra: Mapping[str, str] | None = None,
                  prefixes: Mapping[str, str] | None = None) -> str:
    """Revision instruction built from ``verdict.flags`` through fixed tables.

    A flag outside the tables is shown only if it is a bare lowercase identifier (no digits,
    no punctuation), so a verifier that put data into a flag could not leak a value this way.
    """
    table = {**FLAG_TEXT, **(extra or {})}
    pre = {**PREFIX_TEXT, **(prefixes or {})}
    lines: list[str] = []
    for flag in verdict.flags:
        head, _, detail = flag.partition(":")
        if flag in table:
            lines.append(table[flag])
        elif head in pre and _SAFE_DETAIL.match(detail):
            lines.append(pre[head].format(detail))
        elif _SAFE_FLAG.match(flag):
            lines.append(f"The verifier rejected the answer (check failed: {flag}).")
    if not lines:
        lines.append("The verifier rejected the answer.")
    body = "\n".join(f"- {ln}" for ln in dict.fromkeys(lines))
    return (
        "Your previous answer was checked by an automatic verifier and did not pass.\n"
        f"{body}\n\n"
        "Find the mistake, correct it, and give a complete new answer in exactly the format the task asks for."
    )


# --- state kept between generations ------------------------------------------

class FamilyState:
    """One JSON file ``<state_dir>/<family>.json`` holding the entries a family accepted so far.

    The file keeps the ``propose`` calls in the order they first finished (``calls``, a list of
    ``[gen, seed]``) and tags every entry with the call that added it. A call sees the entries of
    the calls *before* it (``visible``) and replaces its own when it finishes (``commit``). So
    re-running a call - after an interruption, or much later as a replay - starts from exactly
    the state its first run saw, whatever was added since. Entries tagged with a negative
    generation are seed data and visible to every call.
    """
    VERSION = 1

    def __init__(self, path: Path, entries: list[dict], calls: list[tuple[int, int]] | None = None):
        self.path = path
        self.entries = entries
        self.calls: list[tuple[int, int]] = list(calls) if calls is not None else []
        for e in entries:                       # a file without the call list: order of first appearance
            tag = (e.get("gen"), e.get("seed"))
            if tag not in self.calls:
                self.calls.append(tag)

    @classmethod
    def load(cls, state_dir: Path | str, name: str) -> FamilyState:
        path = Path(state_dir) / f"{name}.json"
        if not path.exists():
            return cls(path, [])
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            entries = data["entries"]
            if data.get("version") != cls.VERSION or not isinstance(entries, list):
                raise ValueError("unsupported layout")
            calls = [(int(g), int(s)) for g, s in data.get("calls", [])]
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"family state file {path} is unreadable ({e}); move it away to start empty") from e
        return cls(path, entries, calls)

    def visible(self, gen: int, seed: int) -> list[dict]:
        """Entries of the calls that finished before ``(gen, seed)`` first did (all others' if it never did)."""
        tag = (gen, seed)
        earlier = set(self.calls[:self.calls.index(tag)] if tag in self.calls else self.calls)
        return [e for e in self.entries
                if (e.get("gen"), e.get("seed")) != tag
                and ((e.get("gen"), e.get("seed")) in earlier or (e.get("gen") or 0) < 0)]

    def commit(self, gen: int, seed: int, new: Sequence[dict]) -> None:
        tag = (gen, seed)
        if tag not in self.calls:
            self.calls.append(tag)
        kept = [e for e in self.entries if (e.get("gen"), e.get("seed")) != tag]
        order = {c: i for i, c in enumerate(self.calls)}
        # entries stay grouped in call order (the sort is stable), so a later call's view keeps its order too
        self.entries = sorted(kept + [{**e, "gen": gen, "seed": seed} for e in new],
                              key=lambda e: order[(e["gen"], e["seed"])])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        blob = json.dumps({"version": self.VERSION, "calls": [list(c) for c in self.calls],
                           "entries": self.entries}, ensure_ascii=False, sort_keys=True)
        fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(blob)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


class DedupIndex:
    """Exact (hash) and near (n-gram Jaccard) duplicate lookup over state entries."""

    def __init__(self, entries: Iterable[Mapping[str, Any]] = (), ngram: int = 4):
        self.ngram = ngram
        self.keys: set[str] = set()
        self.grams: list[frozenset] = []
        self.examples: list[Any] = []
        for e in entries:
            self.add(e["key"], ngram_set(e.get("text", ""), ngram), e.get("example"))

    def add(self, key: str, grams: frozenset, example: Any = None) -> None:
        self.keys.add(key)
        self.grams.append(grams)
        if example is not None:
            self.examples.append(example)

    def similarity(self, grams: frozenset) -> float:
        return max((jaccard(grams, g) for g in self.grams), default=0.0)

    def sample_examples(self, k: int, rng: random.Random) -> list[Any]:
        return rng.sample(self.examples, min(k, len(self.examples)))


# --- the shared proposal loop ------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """A parsed proposal. ``key_text`` is the normalised text deduplication runs on."""
    key_text: str
    payload: Any


@dataclass(frozen=True)
class Reject:
    reason: str                       # becomes the record status, e.g. "invalid:unsat"
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Built:
    tasks: list[Task]
    example: Any = None               # JSON value stored in the state and shown to later proposal calls
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProposalContext:
    """What ``ProposalFamily.build`` needs besides the parsed proposal."""
    gen: int
    ckpt: str
    seed: int                         # seed of the model call that produced the proposal
    index: int
    difficulty: float
    novelty: float


class BaseFamily:
    """Defaults shared by every family: single-call ``attempt`` and table-driven ``feedback``."""
    name: str = ""
    domain: str = ""
    kinds: tuple[str, ...] = ()
    flag_text: ClassVar[Mapping[str, str]] = {}       # family-specific flag -> sentence shown to the model
    prefix_text: ClassVar[Mapping[str, str]] = {}     # "head" of "head:detail" flags -> sentence with "{}"

    async def attempt(self, client: Any, task: Task, *, config: InferenceConfig, seed: int, ckpt: str,
                      role: Role = Role.student, level: int = 0,
                      messages: list[dict] | None = None) -> Attempt:
        return await client.complete(task_id=task.task_id, prompt=task.prompt, config=config, seed=seed,
                                     role=role, level=level, ckpt=ckpt, messages=messages)

    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "") -> Verdict:
        raise NotImplementedError

    def verify_attempt(self, task: Task, attempt: Attempt) -> Verdict:
        """Verdict for a whole ``Attempt``. Families whose verdict also depends on the tool trace override it."""
        return self.verify(task, attempt.text, attempt_id=attempt.attempt_id)

    def feedback(self, verdict: Verdict) -> str:
        return feedback_text(verdict, self.flag_text, self.prefix_text)

    def _spec(self, task: Task, expected_type: str) -> dict[str, Any]:
        spec = task.verifier_spec
        if spec.get("type") != expected_type:
            raise ValueError(f"task {task.task_id}: not a {expected_type} verifier spec ({spec.get('type')!r})")
        return spec


class ProposalFamily(BaseFamily):
    """Template for families whose proposal is one model call judged on its own.

    Subclasses implement ``build_prompt``, ``parse`` and ``build`` (validation + task
    construction; blocking, it runs in a worker thread).
    """
    proposer_role: Role = Role.teacher    # proposals come from the high-compute side, as for AZR
    max_similarity: float = 0.85
    ngram: int = 4
    n_examples: int = 2
    validate_concurrency: int = 8
    max_reply_chars: int = 60_000

    # -- hooks ---------------------------------------------------------------
    def unavailable(self) -> str | None:
        """A rejection reason if the family cannot work in this environment, else None."""
        return None

    def build_prompt(self, *, difficulty: float, capability_hint: str, examples: Sequence[Any],
                     call_seed: int) -> str:
        raise NotImplementedError

    def parse(self, text: str, *, call_seed: int) -> Candidate | str:
        """The parsed proposal, or the reason it cannot be used."""
        raise NotImplementedError

    def build(self, cand: Candidate, ctx: ProposalContext) -> Built | Reject:
        raise NotImplementedError

    # -- loop ----------------------------------------------------------------
    def call_seed(self, seed: int, gen: int, index: int) -> int:
        return derive_seed(seed, self.name, "propose", gen, index)

    async def propose(self, client: Any, n_calls: int, *, gen: int, ckpt: str, seed: int, difficulty: float,
                      state_dir: Path, inference: InferenceConfig, capability_hint: str = "") -> FamilyBatch:
        if n_calls < 0:
            raise ValueError("n_calls must be >= 0")
        why = self.unavailable()
        if why is not None:
            records = [make_record(self.name, i, why) for i in range(n_calls)]
            return FamilyBatch([], records, count_rejections(records), n_calls)
        d = clamp01(difficulty)
        state = FamilyState.load(state_dir, self.name)
        index = DedupIndex(state.visible(gen, seed), self.ngram)

        async def call(i: int) -> Attempt:
            cs = self.call_seed(seed, gen, i)
            examples = index.sample_examples(self.n_examples, random.Random(derive_seed(cs, "examples")))
            prompt = self.build_prompt(difficulty=d, capability_hint=capability_hint, examples=examples,
                                       call_seed=cs)
            return await client.complete(task_id=f"propose-{self.name}-g{gen}-s{seed}-{i}", prompt=prompt,
                                         config=inference, seed=cs, role=self.proposer_role, level=0, ckpt=ckpt)

        raw = await asyncio.gather(*[call(i) for i in range(n_calls)], return_exceptions=True)

        records: dict[int, dict] = {}
        pending: list[tuple[int, Attempt, Candidate, str, frozenset, float]] = []
        seen: set[str] = set()
        for i, att in enumerate(raw):
            if isinstance(att, asyncio.CancelledError):
                raise att
            if isinstance(att, BaseException):
                records[i] = make_record(self.name, i, "request_failed")
                continue
            if att.out_tokens >= inference.max_tokens:
                records[i] = make_record(self.name, i, "truncated", att)
                continue
            if len(att.text) > self.max_reply_chars:
                records[i] = make_record(self.name, i, "parse:too_long", att)
                continue
            cand = self.parse(att.text, call_seed=att.seed)
            if isinstance(cand, str):
                records[i] = make_record(self.name, i, f"parse:{cand}", att)
                continue
            key = content_hash(cand.key_text)
            grams = ngram_set(cand.key_text, self.ngram)
            if key in index.keys or key in seen:
                records[i] = make_record(self.name, i, "duplicate", att, key=key, redundancy=1.0)
                continue
            seen.add(key)
            sim = index.similarity(grams)
            if sim > self.max_similarity:
                records[i] = make_record(self.name, i, "near_duplicate", att, key=key, redundancy=sim)
                continue
            pending.append((i, att, cand, key, grams, sim))

        sem = asyncio.Semaphore(max(1, self.validate_concurrency))

        async def run_build(i: int, att: Attempt, cand: Candidate, sim: float) -> Built | Reject:
            ctx = ProposalContext(gen=gen, ckpt=ckpt, seed=att.seed, index=i, difficulty=d,
                                  novelty=round(1.0 - sim, 6))
            async with sem:
                return await asyncio.to_thread(self.build, cand, ctx)

        built = await asyncio.gather(*[run_build(i, att, cand, sim) for i, att, cand, _, _, sim in pending],
                                     return_exceptions=True)

        tasks: list[Task] = []
        new_entries: list[dict] = []
        accepted_grams: list[frozenset] = []
        for (i, att, cand, key, grams, sim), res in zip(pending, built):
            if isinstance(res, (SandboxUnavailable, asyncio.CancelledError, NotImplementedError)):
                raise res
            if isinstance(res, BaseException):
                records[i] = make_record(self.name, i, "invalid:validator_error", att, key=key, redundancy=sim,
                                         flags=(type(res).__name__,))
                continue
            if isinstance(res, Reject):
                records[i] = make_record(self.name, i, res.reason, att, key=key, redundancy=sim, flags=res.flags)
                continue
            batch_sim = max([sim, *(jaccard(grams, g) for g in accepted_grams)])
            if batch_sim > self.max_similarity:
                records[i] = make_record(self.name, i, "near_duplicate", att, key=key, redundancy=batch_sim,
                                         flags=res.flags)
                continue
            novelty = round(1.0 - batch_sim, 6)
            new = [t if t.novelty == novelty else t.model_copy(update={"novelty": novelty}) for t in res.tasks]
            accepted_grams.append(grams)
            tasks.extend(new)
            new_entries.append({"key": key, "text": cand.key_text, "example": res.example})
            records[i] = make_record(self.name, i, ACCEPTED, att, key=key, redundancy=batch_sim,
                                     task_ids=[t.task_id for t in new], flags=res.flags)

        state.commit(gen, seed, new_entries)
        ordered = [records[i] for i in range(n_calls)]
        return FamilyBatch(tasks, ordered, count_rejections(ordered), n_calls)


_DIFFICULTY_WORDS: tuple[tuple[float, str], ...] = (
    (0.2, "very easy"), (0.4, "easy"), (0.6, "medium"), (0.8, "hard"), (1.01, "very hard"),
)


def difficulty_word(difficulty: float) -> str:
    d = clamp01(difficulty)
    return next(word for bound, word in _DIFFICULTY_WORDS if d < bound)


def scale(difficulty: float, lo: int, hi: int) -> int:
    """Integer between ``lo`` (difficulty 0) and ``hi`` (difficulty 1)."""
    return lo + round(clamp01(difficulty) * (hi - lo))
