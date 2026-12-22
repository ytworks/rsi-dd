"""Task proposer: the model writes programs, we validate and deduplicate (docs/PLAN.md §4.3).

One model call is one proposal: a function ``f``, several calls to it and a
one-sentence description. ``propose`` issues ``n`` calls, each conditioned on a
few reference programs sampled from the buffer, a difficulty knob in [0, 1]
and a free-text capability hint. Every proposal then goes through:

1. defensive parsing (``parse_proposal``),
2. exact-duplicate check on the AST-normalised hash (docstrings dropped, bound
   names renamed in order of appearance),
3. near-duplicate check: Jaccard similarity of token n-grams of the normalised
   source against the buffer and against proposals accepted earlier in the batch,
4. sandbox validation (``azr_tasks.validate_program``); outputs come from execution.

Acceptance is decided in call order, so a batch is a deterministic function of
the model outputs. ``propose`` does not modify the buffer: add
``batch.references`` (or a subset that survived the frontier filter) yourself.

Task kinds: every accepted program gives one task of each kind in ``config.kinds``.
With ``config.kind_weights`` the mix is weighted: a kind with the largest weight is
derived from every program, a kind with weight w from a share w / w_max of them
(drawn per proposal from the seed), a kind with weight 0 never.
"""
from __future__ import annotations

import ast
import asyncio
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from rsi.curriculum import azr_tasks
from rsi.curriculum.azr_tasks import ENTRY_POINT, KINDS, ValidatedProgram
from rsi.store.schemas import (
    Attempt,
    InferenceConfig,
    Role,
    Task,
    content_hash,
    derive_seed,
)
from rsi.verify import _canon
from rsi.verify.sandbox import DEFAULT_LIMITS, SandboxLimits, SandboxUnavailable


class CompletionClient(Protocol):
    async def complete(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                       role: Role = Role.student, level: int = 0, ckpt: str = "",
                       messages: list[dict] | None = None, tools: list[dict] | None = None) -> Attempt: ...


# --- normalisation and similarity --------------------------------------------

class _Renamer(ast.NodeTransformer):
    def __init__(self, bound: set[str]):
        self.bound = bound
        self.names: dict[str, str] = {}

    def _new(self, name: str) -> str:
        if name not in self.bound:
            return name
        return self.names.setdefault(name, f"v{len(self.names)}")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._new(node.name)
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._new(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._new(node.id)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        self.generic_visit(node)
        if node.value is None:
            return node
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]


def normalized_source(program: str) -> str | None:
    """Canonical source: no comments/docstrings/annotations, bound names renamed v0, v1, ...

    Returns None if the program does not parse.
    """
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    _strip_docstrings(tree)
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
    tree = _Renamer(bound).visit(tree)
    ast.fix_missing_locations(tree)
    try:
        return ast.unparse(tree)
    except (RecursionError, ValueError):
        return None


def program_hash(program: str) -> str | None:
    norm = normalized_source(program)
    return None if norm is None else content_hash(norm)


_TOKEN = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|\S")


def ngram_set(text: str, n: int = 4) -> frozenset[tuple[str, ...]]:
    toks = _TOKEN.findall(text)
    if len(toks) < n:
        return frozenset({tuple(toks)}) if toks else frozenset()
    return frozenset(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# --- reference buffer --------------------------------------------------------

@dataclass(frozen=True)
class Reference:
    """A validated program kept as conditioning material and for deduplication."""
    ref_id: str                                   # AST-normalised hash
    program: str
    examples: tuple[tuple[str, str], ...] = ()    # (rendered call, rendered output)
    description: str = ""
    difficulty: float | None = None

    @classmethod
    def from_program(cls, vp: ValidatedProgram, difficulty: float | None = None) -> Reference:
        h = program_hash(vp.program)
        if h is None:
            raise ValueError("program does not parse")
        ex = tuple((azr_tasks.render_call(a, vp.entry_point), azr_tasks.render(o)) for a, o in vp.pairs)
        return cls(h, vp.program, ex, vp.description, difficulty)


class TripleBuffer:
    """Insertion-ordered set of references, keyed by normalised hash."""

    def __init__(self, refs: Iterable[Reference] = (), *, ngram: int = 4):
        self.ngram = ngram
        self._refs: dict[str, Reference] = {}
        self._grams: dict[str, frozenset] = {}
        for r in refs:
            self.add(r)

    def __len__(self) -> int:
        return len(self._refs)

    def __contains__(self, ref_id: object) -> bool:
        return ref_id in self._refs

    def __iter__(self):
        return iter(self._refs.values())

    def add(self, ref: Reference) -> bool:
        """False if a program with the same normalised hash is already present."""
        if ref.ref_id in self._refs:
            return False
        self._refs[ref.ref_id] = ref
        self._grams[ref.ref_id] = ngram_set(normalized_source(ref.program) or ref.program, self.ngram)
        return True

    def extend(self, refs: Iterable[Reference]) -> int:
        return sum(self.add(r) for r in refs)

    def sample(self, k: int, rng: random.Random) -> list[Reference]:
        refs = list(self._refs.values())
        return rng.sample(refs, min(k, len(refs)))

    def similarity(self, grams: frozenset) -> float:
        """Largest n-gram Jaccard similarity to any stored program (0 for an empty buffer)."""
        return max((jaccard(grams, g) for g in self._grams.values()), default=0.0)

    def to_json(self) -> str:
        return json.dumps({"ngram": self.ngram, "refs": [
            {"ref_id": r.ref_id, "program": r.program, "examples": [list(e) for e in r.examples],
             "description": r.description, "difficulty": r.difficulty}
            for r in self._refs.values()]}, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> TripleBuffer:
        data = json.loads(text)
        return cls((Reference(d["ref_id"], d["program"], tuple(tuple(e) for e in d["examples"]),
                              d.get("description", ""), d.get("difficulty")) for d in data["refs"]),
                   ngram=int(data.get("ngram", 4)))


# Shown when the buffer is empty (generation 0), as in Absolute Zero's identity seed.
SEED_REFERENCES: tuple[Reference, ...] = (
    Reference("seed-identity", "def f(x):\n    return x\n", (("f(3)", "3"), ("f('ab')", "'ab'")),
              "Returns its argument unchanged.", 0.0),
    Reference("seed-pairs", "def f(xs, k):\n    return [a + b for a, b in zip(xs, xs[k:])]\n",
              (("f([1, 2, 3, 4], 1)", "[3, 5, 7]"), ("f([5, 0, 5], 2)", "[10]")),
              "Adds each element to the one k positions later.", 0.2),
)


# --- prompt ------------------------------------------------------------------

_DIFFICULTY_TEXT: tuple[tuple[float, str], ...] = (
    (0.2, "very easy: a few lines, one simple idea, traceable at a glance"),
    (0.4, "easy: a short loop or comprehension with one twist"),
    (0.6, "medium: two or three interacting steps (state carried across a loop, nested data, "
          "string or integer manipulation with edge cases)"),
    (0.8, "hard: an algorithm that needs careful step-by-step tracing (recursion, dynamic programming, "
          "simulation, non-obvious invariants)"),
    (1.01, "very hard: several interacting mechanisms where a careful solver still makes mistakes, "
           "but still short and fast to run"),
)


def difficulty_text(difficulty: float) -> str:
    d = min(1.0, max(0.0, float(difficulty)))
    return next(text for bound, text in _DIFFICULTY_TEXT if d < bound)


def build_prompt(refs: Sequence[Reference], *, difficulty: float, capability_hint: str = "",
                 n_inputs: int = 6, entry_point: str = ENTRY_POINT, style_block: str = "") -> str:
    """The proposal prompt. ``style_block`` (default empty: nothing is added) is an opt-in block of
    examples of the format and style the solver is meant to get better at
    (``rsi.eval.benchmarks.target.style_block``); it goes after the capability hint."""
    d = min(1.0, max(0.0, float(difficulty)))
    parts = [
        "You are writing practice problems for yourself: small deterministic Python functions whose "
        "behaviour is checked by running them.\n\n"
        f"Write ONE new function named `{entry_point}` and {n_inputs} different calls to it.\n\n"
        "Rules:\n"
        "- Pure and deterministic: the result depends only on the arguments. No randomness, time, I/O, "
        "printing or global state. Pure standard-library helpers (math, itertools, collections, re, "
        "functools) are fine; os, sys, random, time and similar are not.\n"
        "- Arguments and return values are plain Python literals (int, float, bool, str, None, list, "
        "tuple, dict, set).\n"
        "- Every call returns without raising, runs in well under a second and returns a short value.\n"
        "- The calls exercise different behaviours of the function and give different results.\n"
        "- The function must differ in idea from the reference examples, not be a renaming or a small edit.\n\n"
        f"Target difficulty: {d:.2f} on a scale from 0 to 1 ({difficulty_text(d)}).",
    ]
    if capability_hint.strip():
        parts.append(f"\nWhat is known about the solver: {capability_hint.strip()}")
    if style_block.strip():
        parts.append(f"\n\n{style_block.strip()}")
    if refs:
        parts.append("\n\nReference examples (for the format, and so you do not repeat them):")
        for i, r in enumerate(refs, 1):
            ex = "\n".join(f"{c} -> {o}" for c, o in r.examples[:2])
            parts.append(f"\n\nExample {i}:\n```python\n{r.program.rstrip()}\n```\n{ex}"
                         + (f"\nDescription: {r.description}" if r.description else ""))
    parts.append(
        "\n\nReply in exactly this format and nothing after it:\n"
        "### Program\n"
        f"```python\ndef {entry_point}(...):\n    ...\n```\n"
        "### Inputs\n"
        f"{entry_point}(...)\n"
        f"(one call per line, {n_inputs} lines, literal arguments only, no results)\n"
        "### Description\n"
        f"One sentence saying what `{entry_point}` computes."
    )
    return "".join(parts)


# --- parsing -----------------------------------------------------------------

@dataclass(frozen=True)
class ParsedProposal:
    program: str
    inputs: tuple[tuple[Any, ...], ...]
    description: str = ""


_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)]|>>>|>)\s*")
_DESC = re.compile(r"^[#*\s>-]*description[*\s]*:?[*\s]*(.*)$", re.IGNORECASE)
_CODE_START = re.compile(r"^(?:def |import |from |@|class )")


def _bare_program(text: str, entry_point: str) -> tuple[int, int, str] | None:
    """Unfenced program: the longest run of lines from the first code-looking line that parses."""
    lines = text.splitlines(keepends=True)[:400]
    start = next((i for i, ln in enumerate(lines) if _CODE_START.match(ln)), None)
    if start is None:
        return None
    offset = sum(len(ln) for ln in lines[:start])
    for end in range(len(lines), start, -1):
        code = "".join(lines[start:end])
        if azr_tasks.defines_function(code, entry_point):
            # stop before trailing lines that merely happen to parse (e.g. the calls)
            tree = ast.parse(code)
            last = max(n.end_lineno or 0 for n in tree.body
                       if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assign)))
            code = "".join(lines[start:start + last])
            return offset, offset + len(code), code
    return None


def parse_proposal(text: str, entry_point: str = ENTRY_POINT) -> ParsedProposal | str:
    """Parse a proposal, or return the reason it cannot be used.

    Tolerates missing headers, prose, bullets/backticks around calls, results
    appended to calls (``f(1) -> 2``), calls inside their own code fence and an
    unfenced program. A bare definition of ``f`` is required.
    """
    span = next(((s, e, c) for s, e, c in azr_tasks.code_blocks(text)
                 if azr_tasks.defines_function(c, entry_point)), None)
    if span is None:
        if "```" in text and not azr_tasks.code_blocks(text):
            return "unclosed_code_block"
        span = _bare_program(text, entry_point)
    if span is None:
        return "no_program"
    start, end, program = span
    rest = text[:start] + "\n" + text[end:]

    call_start = re.compile(rf"{re.escape(entry_point)}\s*\(")
    inputs: list[tuple[Any, ...]] = []
    seen: set[str] = set()
    description = ""
    lines = rest.splitlines()
    for i, raw in enumerate(lines):
        line = _BULLET.sub("", raw).strip().strip("`").strip()
        if not line:
            continue
        m = _DESC.match(raw)
        if m and not description:
            tail = m.group(1).strip()
            if not tail:
                tail = next((ln.strip() for ln in lines[i + 1:] if ln.strip() and not ln.strip().startswith("```")), "")
            description = " ".join(tail.strip("*_` ").split())[:300]
            continue
        args = azr_tasks.find_call(line, entry_point) if call_start.match(line) else None
        if args is None:
            continue
        enc = _canon.encode(list(args))
        key = content_hash(enc)
        if _canon.has_opaque(enc) or key in seen:
            continue
        seen.add(key)
        inputs.append(args)
    if not inputs:
        return "no_inputs"
    return ParsedProposal(program.strip("\n") + "\n", tuple(inputs), description)


# --- proposing ---------------------------------------------------------------

@dataclass(frozen=True)
class ProposerConfig:
    inference: InferenceConfig = InferenceConfig(reasoning_effort=0.7, max_tokens=4096)
    n_refs: int = 3
    capability_hint: str = ""
    kinds: tuple[str, ...] = KINDS
    n_inputs: int = 6            # calls requested from the model
    max_inputs: int = 8          # calls validated at most
    n_hidden: int = 2            # induction: pairs held back
    min_visible: int = 2         # induction: pairs shown at least
    max_similarity: float = 0.85  # reject above this n-gram Jaccard similarity
    ngram: int = 4
    limits: SandboxLimits = DEFAULT_LIMITS
    validate_concurrency: int = 8
    role: Role = Role.teacher    # proposals are generated by the high-compute side
    kind_weights: dict[str, float] | None = None   # relative weight of each kind in the task mix; None = all equal
    style_block: str = ""        # opt-in examples of format and style (build_prompt); "" adds nothing


def proposal_kinds(kinds: Sequence[str], weights: dict[str, float] | None, seed: int) -> tuple[str, ...]:
    """Kinds of task derived from one proposal under ``weights`` (see the module docstring)."""
    if weights is None:
        return tuple(kinds)
    unknown = set(weights) - set(KINDS)
    if unknown:
        raise ValueError(f"unknown task kinds in kind_weights: {sorted(unknown)}")
    w = {k: float(weights.get(k, 0.0)) for k in kinds}
    top = max(w.values(), default=0.0)
    if top <= 0 or min(w.values()) < 0:
        raise ValueError("kind_weights needs a positive weight for at least one kind and no negative weight")
    return tuple(k for k in kinds
                 if w[k] >= top or random.Random(derive_seed(seed, "kind", k)).random() < w[k] / top)


@dataclass(frozen=True)
class ProposalRecord:
    """What happened to one model call; the unit the proposer reward is attached to."""
    index: int
    status: str                       # "accepted" or the rejection reason
    attempt: Attempt | None = None
    program_hash: str | None = None
    redundancy: float = 0.0           # max n-gram similarity to buffer / earlier accepted proposals
    task_ids: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()       # sandbox flags, also for inputs dropped from an accepted proposal


@dataclass(frozen=True)
class ProposalBatch:
    tasks: tuple[Task, ...]
    references: tuple[Reference, ...]
    records: tuple[ProposalRecord, ...]
    rejections: dict[str, int] = field(default_factory=dict)

    @property
    def n_proposed(self) -> int:
        return len(self.records)

    @property
    def n_accepted(self) -> int:
        return len(self.references)

    @property
    def valid_rate(self) -> float:
        return self.n_accepted / self.n_proposed if self.records else 0.0


def _reason(flags: Sequence[str]) -> str:
    return "invalid:" + (flags[0].split(":")[0] if flags else "unknown")


async def propose(
    client: CompletionClient,
    n: int,
    *,
    gen: int,
    ckpt: str,
    seed: int,
    buffer: TripleBuffer,
    difficulty: float,
    config: ProposerConfig | InferenceConfig | None = None,
) -> ProposalBatch:
    """Ask the model for ``n`` proposals and return the tasks derived from the accepted ones.

    ``config`` may be a bare ``InferenceConfig`` (other settings default).
    Failed requests are counted as rejections, never raised; ``SandboxUnavailable`` propagates.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    cfg = (ProposerConfig() if config is None
           else ProposerConfig(inference=config) if isinstance(config, InferenceConfig) else config)

    ref_sets: list[list[Reference]] = []
    for i in range(n):
        rng = random.Random(derive_seed(seed, "refs", gen, i))
        ref_sets.append(buffer.sample(cfg.n_refs, rng) or list(SEED_REFERENCES[: max(cfg.n_refs, 1)]))

    async def call(i: int) -> Attempt:
        prompt = build_prompt(ref_sets[i], difficulty=difficulty, capability_hint=cfg.capability_hint,
                              n_inputs=cfg.n_inputs, style_block=cfg.style_block)
        return await client.complete(
            task_id=f"propose-g{gen}-s{seed}-{i}", prompt=prompt, config=cfg.inference,
            seed=derive_seed(seed, "propose", gen, i), role=cfg.role, level=0, ckpt=ckpt,
        )

    raw = await asyncio.gather(*[call(i) for i in range(n)], return_exceptions=True)

    # Cheap filters first, in call order.
    records: dict[int, ProposalRecord] = {}
    pending: list[tuple[int, Attempt, ParsedProposal, str, frozenset, float]] = []
    seen_hashes: set[str] = set()
    for i, att in enumerate(raw):
        if isinstance(att, asyncio.CancelledError):
            raise att
        if isinstance(att, BaseException):
            records[i] = ProposalRecord(i, "request_failed")
            continue
        if att.out_tokens >= cfg.inference.max_tokens:
            records[i] = ProposalRecord(i, "truncated", att)
            continue
        parsed = parse_proposal(att.text)
        if isinstance(parsed, str):
            records[i] = ProposalRecord(i, f"parse:{parsed}", att)
            continue
        norm = normalized_source(parsed.program)
        if norm is None:
            records[i] = ProposalRecord(i, "parse:no_program", att)
            continue
        h = content_hash(norm)
        grams = ngram_set(norm, cfg.ngram)
        sim = buffer.similarity(grams)
        if h in buffer or h in seen_hashes:
            records[i] = ProposalRecord(i, "duplicate", att, h, 1.0)
            continue
        seen_hashes.add(h)
        if sim > cfg.max_similarity:
            records[i] = ProposalRecord(i, "near_duplicate", att, h, sim)
            continue
        pending.append((i, att, parsed, h, grams, sim))

    # Sandbox validation, concurrently; results are consumed in call order below.
    sem = asyncio.Semaphore(max(1, cfg.validate_concurrency))

    async def validate(p: ParsedProposal) -> azr_tasks.ProgramCheck:
        async with sem:
            return await asyncio.to_thread(
                azr_tasks.validate_program, p.program, p.inputs, description=p.description,
                limits=cfg.limits, max_inputs=cfg.max_inputs)

    checks = await asyncio.gather(*[validate(p[2]) for p in pending], return_exceptions=True)

    tasks: list[Task] = []
    references: list[Reference] = []
    accepted_grams: list[frozenset] = []
    for (i, att, _parsed, h, grams, sim), chk in zip(pending, checks):
        if isinstance(chk, (SandboxUnavailable, asyncio.CancelledError)):
            raise chk
        if isinstance(chk, BaseException):
            records[i] = ProposalRecord(i, "invalid:validator_error", att, h, sim)
            continue
        if chk.program is None:
            records[i] = ProposalRecord(i, _reason(chk.flags), att, h, sim, flags=chk.flags)
            continue
        sim = max([sim, *(jaccard(grams, g) for g in accepted_grams)])
        if sim > cfg.max_similarity:
            records[i] = ProposalRecord(i, "near_duplicate", att, h, sim, flags=chk.flags)
            continue
        new = azr_tasks.derive_tasks(
            chk.program, gen=gen, proposer_ckpt=ckpt, seed=att.seed,
            kinds=proposal_kinds(cfg.kinds, cfg.kind_weights, att.seed),
            n_hidden=cfg.n_hidden, min_visible=cfg.min_visible, novelty=round(1.0 - sim, 6),
            est_difficulty=min(1.0, max(0.0, float(difficulty))),
            parent_ids=tuple(r.ref_id for r in ref_sets[i]),
        )
        accepted_grams.append(grams)
        references.append(Reference.from_program(chk.program, difficulty))
        tasks.extend(new)
        records[i] = ProposalRecord(i, "accepted", att, h, sim, tuple(t.task_id for t in new), chk.flags)

    ordered = tuple(records[i] for i in range(n))
    rejections = Counter(r.status for r in ordered if r.status != "accepted")
    return ProposalBatch(tuple(tasks), tuple(references), ordered, dict(sorted(rejections.items())))
