"""Absolute-Zero-style code tasks (docs/PLAN.md §4.3).

The model proposes a program ``f`` and inputs for it as text. Nothing the
model says about the outputs is used: a ``(program, input)`` pair is valid only
if it passes ``run_program_input`` (static policy, runs without error, plain
built-in return value, same value in two runs), and the output stored in the
task is the one the sandbox produced.

From validated pairs three kinds of ``Task`` are derived:

deduction   program + input shown; the answer is the output.
            Verified by comparing the parsed literal with the stored output.
abduction   program + output shown; the answer is any input giving that output.
            Verified by running the program on the proposed input.
induction   some input/output pairs + a description shown; the answer is a program.
            Verified with ``check_hidden_tests`` on the shown *and* held-back pairs.

``Task.verifier_spec`` holds everything ``verify`` needs (values in the
type-tagged ``_canon`` encoding, which survives JSON). The spec of a deduction
or induction task contains the expected values, so a spec must never be shown
to the model; only ``Task.prompt`` is.

Values cross the text boundary as Python literals. Model text is only ever
parsed with ``ast.literal_eval`` here; code runs in the sandbox.
"""
from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from rsi.store.schemas import Task, Verdict, content_hash
from rsi.verify import _canon
from rsi.verify.exec_check import HiddenCase, check_hidden_tests, run_program_input
from rsi.verify.sandbox import DEFAULT_LIMITS, SandboxLimits

DOMAIN = "code"
DEDUCTION, ABDUCTION, INDUCTION = "deduction", "abduction", "induction"
KINDS: tuple[str, ...] = (DEDUCTION, ABDUCTION, INDUCTION)
ENTRY_POINT = "f"
VERSION = "1.0.0"
TRIPLE_ID = "azr.triple"

MAX_PROGRAM_CHARS = 4000
MAX_VALUE_CHARS = 600      # rendered length of one input tuple or one output
MAX_ANSWER_CHARS = 20_000  # longest answer line / literal we try to parse

_PARSE_ERRORS = (ValueError, SyntaxError, TypeError, RecursionError, MemoryError)


# --- values as text ----------------------------------------------------------

def render(v: Any) -> str:
    """Python literal for a plain value (sets as ``{...}`` / ``set()``, never ``frozenset(...)``)."""
    t = type(v)
    if t in (set, frozenset):
        return "{" + ", ".join(sorted(render(x) for x in v)) + "}" if v else "set()"
    if t is list:
        return "[" + ", ".join(render(x) for x in v) + "]"
    if t is tuple:
        return "(" + ", ".join(render(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if t is dict:
        return "{" + ", ".join(f"{render(k)}: {render(x)}" for k, x in v.items()) + "}"
    return repr(v)


def render_call(args: Sequence[Any], entry_point: str = ENTRY_POINT) -> str:
    return f"{entry_point}({', '.join(render(a) for a in args)})"


def parse_literal(text: str) -> tuple[bool, Any]:
    """``(True, value)`` if ``text`` is a Python literal, else ``(False, None)``."""
    if len(text) > MAX_ANSWER_CHARS:
        return False, None
    try:
        return True, ast.literal_eval(text.strip())
    except _PARSE_ERRORS:
        return False, None


def parse_call(text: str, entry_point: str = ENTRY_POINT) -> tuple[Any, ...] | None:
    """Arguments of ``entry_point(<literals>)``; None unless the text is exactly such a call."""
    if len(text) > MAX_ANSWER_CHARS:
        return None
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except _PARSE_ERRORS:
        return None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == entry_point and not node.keywords):
        return None
    args = []
    for a in node.args:
        if isinstance(a, ast.Starred):
            return None
        try:
            args.append(ast.literal_eval(a))
        except _PARSE_ERRORS:
            return None
    return tuple(args)


def find_call(line: str, entry_point: str = ENTRY_POINT) -> tuple[Any, ...] | None:
    """Like ``parse_call`` but tolerates text around the call (``- f(1, 2) -> 3``)."""
    m = re.search(rf"(?<![\w.]){re.escape(entry_point)}\s*\(", line)
    if m is None or len(line) > MAX_ANSWER_CHARS:
        return None
    rest = line[m.start():]
    ends = [i for i, ch in enumerate(rest) if ch == ")"]
    for end in reversed(ends[-40:]):
        args = parse_call(rest[: end + 1], entry_point)
        if args is not None:
            return args
    return None


_LEAD = re.compile(r"^(?:the\s+)?(?:final\s+)?(?:answer|output|result|returns?|call|input)(?:\s+is)?\s*[:=]\s*",
                   re.IGNORECASE)


def answer_line(text: str) -> str | None:
    """Last non-empty line that is not a code fence, without markdown dressing or an ``Answer:`` lead-in."""
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("```")]
    if not lines:
        return None
    s = lines[-1]
    if s.startswith("**") and s.endswith("**") and len(s) > 4:
        s = s[2:-2].strip()
    s = _LEAD.sub("", s)
    if s.startswith("**") and s.endswith("**") and len(s) > 4:
        s = s[2:-2].strip()
    if len(s) > 1 and s.startswith("`") and s.endswith("`"):
        s = s.strip("`").strip()
    return s or None


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def code_blocks(text: str) -> list[tuple[int, int, str]]:
    """``(start, end, code)`` of every closed fenced block, in order."""
    return [(m.start(), m.end(), m.group(2)) for m in _FENCE.finditer(text)]


def defines_function(code: str, name: str) -> bool:
    try:
        tree = ast.parse(code)
    except _PARSE_ERRORS:
        return False
    return any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body)


def extract_program(text: str, entry_point: str = ENTRY_POINT) -> str | None:
    """The last fenced block defining ``entry_point``; the whole text if it is bare code doing so."""
    for _, _, code in reversed(code_blocks(text)):
        if defines_function(code, entry_point):
            return code
    if "```" not in text and defines_function(text, entry_point):
        return text
    return None


# --- validation --------------------------------------------------------------

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _verdict(attempt_id: str, verifier_id: str, passed: bool, evidence: dict[str, Any],
             flags: Iterable[str] = ()) -> Verdict:
    return Verdict(
        attempt_id=attempt_id, passed=passed, verifier_id=verifier_id, verifier_version=VERSION,
        evidence_hash=content_hash(evidence), flags=tuple(dict.fromkeys(flags)),
    )


def presentable(value: Any, max_chars: int = MAX_VALUE_CHARS) -> bool:
    """True if ``value`` can be shown as a short literal that parses back to an equal value.

    Rules out NaN/inf, nested sets, unsupported types and oversized values, i.e.
    everything for which a textual answer could not be checked.
    """
    enc = _canon.encode(value)
    if _canon.has_opaque(enc):
        return False
    text = render(value)
    if len(text) > max_chars:
        return False
    ok, back = parse_literal(text)
    return ok and _canon.equal(_canon.encode(back), enc)


@dataclass(frozen=True)
class Triple:
    program: str
    args: tuple[Any, ...]
    output: Any
    entry_point: str = ENTRY_POINT


@dataclass(frozen=True)
class TripleCheck:
    verdict: Verdict
    triple: Triple | None = None

    @property
    def valid(self) -> bool:
        return self.triple is not None


def validate_triple(
    program: str,
    args: Sequence[Any],
    *,
    entry_point: str = ENTRY_POINT,
    limits: SandboxLimits = DEFAULT_LIMITS,
    attempt_id: str = "",
) -> TripleCheck:
    """Validate a proposed ``(program, input)`` and compute the output by execution."""
    args = tuple(args)
    evidence: dict[str, Any] = {"program": _sha(program), "entry_point": entry_point}
    if len(program) > MAX_PROGRAM_CHARS:
        return TripleCheck(_verdict(attempt_id, TRIPLE_ID, False, evidence, ["program_too_long"]))
    if not presentable(args, MAX_VALUE_CHARS):
        return TripleCheck(_verdict(attempt_id, TRIPLE_ID, False, evidence, ["unpresentable_input"]))
    out = run_program_input(attempt_id, program, args, entry_point=entry_point, limits=limits)
    if not out.verdict.passed:
        return TripleCheck(out.verdict)
    if not presentable(out.output, MAX_VALUE_CHARS):
        evidence["run"] = out.verdict.evidence_hash
        return TripleCheck(_verdict(attempt_id, TRIPLE_ID, False, evidence, ["unpresentable_output"]))
    return TripleCheck(out.verdict, Triple(program, args, out.output, entry_point))


@dataclass(frozen=True)
class ValidatedProgram:
    """A program with one or more validated (input, output) pairs."""
    program: str
    pairs: tuple[tuple[tuple[Any, ...], Any], ...]
    description: str = ""
    entry_point: str = ENTRY_POINT

    def triple(self, i: int = 0) -> Triple:
        args, out = self.pairs[i]
        return Triple(self.program, args, out, self.entry_point)


@dataclass(frozen=True)
class ProgramCheck:
    program: ValidatedProgram | None
    flags: tuple[str, ...]            # why inputs (or the whole program) were rejected
    n_inputs: int = 0

    @property
    def valid(self) -> bool:
        return self.program is not None


# A failure with one of these flags is a property of the program, not of one input.
_PROGRAM_LEVEL = ("nondeterministic", "load_error", "syntax_error", "code_too_long", "program_too_long",
                  "forbidden_")


def validate_program(
    program: str,
    inputs: Sequence[Sequence[Any]],
    *,
    description: str = "",
    entry_point: str = ENTRY_POINT,
    limits: SandboxLimits = DEFAULT_LIMITS,
    max_inputs: int = 8,
) -> ProgramCheck:
    """Validate ``program`` on each input. Inputs that raise or time out are dropped;
    a nondeterministic or policy-violating program is rejected as a whole."""
    program = program.strip("\n") + "\n"
    seen: set[str] = set()
    uniq: list[tuple[Any, ...]] = []
    for a in inputs:
        key = content_hash(_canon.encode(list(a)))
        if key not in seen:
            seen.add(key)
            uniq.append(tuple(a))
    uniq = uniq[:max_inputs]
    if not uniq:
        return ProgramCheck(None, ("no_inputs",))
    pairs: list[tuple[tuple[Any, ...], Any]] = []
    flags: list[str] = []
    for args in uniq:
        chk = validate_triple(program, args, entry_point=entry_point, limits=limits)
        if chk.triple is not None:
            pairs.append((args, chk.triple.output))
            continue
        flags.extend(chk.verdict.flags)
        if any(f.startswith(_PROGRAM_LEVEL) for f in chk.verdict.flags):
            return ProgramCheck(None, tuple(dict.fromkeys(flags)), len(uniq))
    uniq_flags = tuple(dict.fromkeys(flags))
    if not pairs:
        return ProgramCheck(None, uniq_flags or ("no_valid_input",), len(uniq))
    return ProgramCheck(ValidatedProgram(program, tuple(pairs), description, entry_point), uniq_flags, len(uniq))


# --- tasks -------------------------------------------------------------------

def _task(kind: str, prompt: str, spec: dict[str, Any], *, gen: int, proposer_ckpt: str, seed: int,
          novelty: float | None, est_difficulty: float | None, parent_ids: Sequence[str]) -> Task:
    spec = {"type": f"azr.{kind}", "version": VERSION, **spec}
    return Task(
        task_id="azr-" + content_hash({"kind": kind, "spec": spec}),
        gen=gen, domain=DOMAIN, kind=kind, prompt=prompt, verifier_spec=spec,
        proposer_ckpt=proposer_ckpt, seed=seed, novelty=novelty, est_difficulty=est_difficulty,
        parent_ids=tuple(parent_ids),
    )


def deduction_prompt(program: str, args: Sequence[Any], entry_point: str = ENTRY_POINT) -> str:
    return (
        "You are given a Python function and a call to it. Work out the value the call returns.\n\n"
        f"```python\n{program.rstrip()}\n```\n\n"
        f"Call: {render_call(args, entry_point)}\n\n"
        "Answer with only the Python literal of the returned value on the last line "
        "(for example `[1, 2]`, `'ab'` or `True`)."
    )


def abduction_prompt(program: str, output: Any, entry_point: str = ENTRY_POINT) -> str:
    return (
        f"You are given a Python function and a value it returned. Find arguments for which "
        f"`{entry_point}` returns exactly this value. Any arguments that work are accepted.\n\n"
        f"```python\n{program.rstrip()}\n```\n\n"
        f"Returned value: {render(output)}\n\n"
        f"Answer with only the call on the last line, written as `{entry_point}(...)` with literal arguments."
    )


def induction_prompt(visible: Sequence[tuple[Sequence[Any], Any]], description: str,
                     entry_point: str = ENTRY_POINT) -> str:
    shown = "\n".join(f"{render_call(a, entry_point)} -> {render(o)}" for a, o in visible)
    desc = f"Description: {description.strip()}\n\n" if description.strip() else ""
    return (
        f"A hidden Python function `{entry_point}` produced the examples below. Write `{entry_point}` so that it "
        "reproduces them and also gives the right result on further inputs that are not shown.\n\n"
        f"{desc}Examples:\n{shown}\n\n"
        "Use only pure standard-library computation: no input, printing, files, randomness or time. "
        f"Finish with the complete definition of `{entry_point}` in a single ```python code block."
    )


def deduction_task(triple: Triple, *, gen: int, proposer_ckpt: str, seed: int, novelty: float | None = None,
                   est_difficulty: float | None = None, parent_ids: Sequence[str] = ()) -> Task:
    spec = {"program": triple.program, "entry_point": triple.entry_point,
            "args": _canon.encode(list(triple.args)), "expected": _canon.encode(triple.output)}
    return _task(DEDUCTION, deduction_prompt(triple.program, triple.args, triple.entry_point), spec, gen=gen,
                 proposer_ckpt=proposer_ckpt, seed=seed, novelty=novelty, est_difficulty=est_difficulty,
                 parent_ids=parent_ids)


def abduction_task(triple: Triple, *, gen: int, proposer_ckpt: str, seed: int, novelty: float | None = None,
                   est_difficulty: float | None = None, parent_ids: Sequence[str] = ()) -> Task:
    """The proposer's own input is not stored: any input producing the output is correct."""
    spec = {"program": triple.program, "entry_point": triple.entry_point,
            "expected": _canon.encode(triple.output)}
    return _task(ABDUCTION, abduction_prompt(triple.program, triple.output, triple.entry_point), spec, gen=gen,
                 proposer_ckpt=proposer_ckpt, seed=seed, novelty=novelty, est_difficulty=est_difficulty,
                 parent_ids=parent_ids)


def induction_task(program: ValidatedProgram, *, n_hidden: int = 2, min_visible: int = 2, gen: int,
                   proposer_ckpt: str, seed: int, novelty: float | None = None,
                   est_difficulty: float | None = None, parent_ids: Sequence[str] = ()) -> Task:
    """The last ``n_hidden`` pairs are held back; the rest are shown."""
    if n_hidden < 1 or min_visible < 1:
        raise ValueError("induction needs at least one hidden and one visible pair")
    if len(program.pairs) < n_hidden + min_visible:
        raise ValueError(f"induction needs {n_hidden + min_visible} pairs, got {len(program.pairs)}")
    visible, hidden = program.pairs[:-n_hidden], program.pairs[-n_hidden:]

    def enc(pairs: Sequence[tuple[Sequence[Any], Any]]) -> list[list[Any]]:
        return [[_canon.encode(list(a)), _canon.encode(o)] for a, o in pairs]

    spec = {"entry_point": program.entry_point, "visible": enc(visible), "hidden": enc(hidden),
            "description": program.description, "reference": _sha(program.program)}
    return _task(INDUCTION, induction_prompt(visible, program.description, program.entry_point), spec, gen=gen,
                 proposer_ckpt=proposer_ckpt, seed=seed, novelty=novelty, est_difficulty=est_difficulty,
                 parent_ids=parent_ids)


def derive_tasks(program: ValidatedProgram, *, gen: int, proposer_ckpt: str, seed: int,
                 kinds: Sequence[str] = KINDS, n_hidden: int = 2, min_visible: int = 2,
                 novelty: float | None = None, est_difficulty: float | None = None,
                 parent_ids: Sequence[str] = ()) -> list[Task]:
    """Tasks of the requested kinds. Induction is skipped when there are too few pairs.

    Deduction uses the first pair and abduction the last one, so within one
    program the two tasks do not answer each other when there are several pairs.
    """
    meta = dict(gen=gen, proposer_ckpt=proposer_ckpt, seed=seed, novelty=novelty,
                est_difficulty=est_difficulty, parent_ids=parent_ids)
    unknown = set(kinds) - set(KINDS)
    if unknown:
        raise ValueError(f"unknown task kinds: {sorted(unknown)}")
    tasks: list[Task] = []
    if DEDUCTION in kinds:
        tasks.append(deduction_task(program.triple(0), **meta))
    if ABDUCTION in kinds:
        tasks.append(abduction_task(program.triple(len(program.pairs) - 1), **meta))
    if INDUCTION in kinds and len(program.pairs) >= n_hidden + min_visible:
        tasks.append(induction_task(program, n_hidden=n_hidden, min_visible=min_visible, **meta))
    return tasks


# --- verification ------------------------------------------------------------

def _verify_deduction(spec: dict[str, Any], text: str, attempt_id: str) -> Verdict:
    vid = "azr.deduction"
    line = answer_line(text)
    evidence: dict[str, Any] = {"expected": content_hash(spec["expected"]), "answer": _sha(line or "")}
    ok, value = parse_literal(line) if line is not None else (False, None)
    if not ok:
        return _verdict(attempt_id, vid, False, evidence, ["parse_error"])
    got = _canon.encode(value)
    if _canon.has_opaque(got):
        return _verdict(attempt_id, vid, False, evidence, ["parse_error"])
    passed = _canon.equal(got, spec["expected"])
    return _verdict(attempt_id, vid, passed, evidence, () if passed else ["wrong_answer"])


def _verify_abduction(spec: dict[str, Any], text: str, attempt_id: str, limits: SandboxLimits) -> Verdict:
    vid = "azr.abduction"
    entry = spec["entry_point"]
    line = answer_line(text)
    evidence: dict[str, Any] = {"program": _sha(spec["program"]), "expected": content_hash(spec["expected"]),
                                "answer": _sha(line or "")}
    args = find_call(line, entry) if line is not None else None
    if args is None and line is not None:
        ok, value = parse_literal(line)      # a bare literal is read as the single argument
        args = (value,) if ok else None
    if args is None or _canon.has_opaque(_canon.encode(list(args))):
        return _verdict(attempt_id, vid, False, evidence, ["parse_error"])
    out = run_program_input(attempt_id, spec["program"], args, entry_point=entry, limits=limits)
    evidence["run"] = out.verdict.evidence_hash
    if not out.verdict.passed:
        return _verdict(attempt_id, vid, False, evidence, out.verdict.flags or ("invalid_input",))
    passed = _canon.equal(_canon.encode(out.output), spec["expected"])
    return _verdict(attempt_id, vid, passed, evidence, () if passed else ["wrong_answer"])


def _verify_induction(spec: dict[str, Any], text: str, attempt_id: str, limits: SandboxLimits) -> Verdict:
    entry = spec["entry_point"]
    code = extract_program(text, entry)
    if code is None:
        return _verdict(attempt_id, "azr.induction", False, {"answer": _sha(text)}, ["no_code"])
    cases = [HiddenCase(tuple(_canon.decode(a)), _canon.decode(o)) for a, o in spec["visible"] + spec["hidden"]]
    return check_hidden_tests(attempt_id, code, entry, cases, limits=limits)


def verify(task: Task, attempt_text: str, *, attempt_id: str = "",
           limits: SandboxLimits = DEFAULT_LIMITS) -> Verdict:
    """Verify an answer to an AZR task using only ``task.verifier_spec``.

    Flags never contain expected values, so they are safe to show to the model.
    """
    spec = task.verifier_spec
    kind = str(spec.get("type", ""))
    if kind == "azr.deduction":
        return _verify_deduction(spec, attempt_text, attempt_id)
    if kind == "azr.abduction":
        return _verify_abduction(spec, attempt_text, attempt_id, limits)
    if kind == "azr.induction":
        return _verify_induction(spec, attempt_text, attempt_id, limits)
    raise ValueError(f"task {task.task_id}: not an AZR verifier spec ({kind!r})")
