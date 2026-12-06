"""Bug-fixing tasks (docs/PLAN.md §4.3 "バグ修正", §4.5).

The model writes a correct function ``solve``, a specification and tests
(``assert solve(<literals>) == <literal>``). A proposal becomes a task only if

1. the function passes the static policy and its own tests (a test the function fails means
   that either is wrong, so the proposal is dropped),
2. the function is deterministic (two runs with different hash seeds agree),
3. the tests kill at least ``min_mutation_score`` (0.6) of the function's mutants.

The task shows one mutant that fails at least one test, the specification and *one* failing
example. Hidden from the solver: the other tests and the differential cases, i.e. the reference
function's outputs on further inputs generated from the test inputs. A fix passes when it
returns the expected value on all of them (``exec_check.check_hidden_tests``: only inputs
enter the sandbox, the comparison happens outside).

Test lines are data, not code: a line that is not literally ``solve(<literals>) == <literal>``
(``assert True``, ``assert solve(1) == solve(1)``, ``... or True``) is discarded, so a test
cannot be written to pass for every function. Tests that are valid but do not discriminate
fail the mutation-score threshold.

Difficulty knob: the prompt asks for a more intricate function, and among the usable mutants
the one failing the fewest tests (the subtlest bug) is chosen as difficulty grows.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from rsi.curriculum import azr_tasks
from rsi.curriculum.families.base import (
    Built,
    Candidate,
    ProposalContext,
    ProposalFamily,
    Reject,
    difficulty_word,
    fenced_blocks,
    make_verdict,
    scale,
)
from rsi.curriculum.proposer import normalized_source
from rsi.store.schemas import Task, Verdict, content_hash, derive_seed
from rsi.verify import _canon
from rsi.verify.exec_check import HiddenCase, check_hidden_tests
from rsi.verify.mutation import (
    DEFAULT_MIN_SCORE,
    MutantOutcome,
    failing_tests,
    mutation_score,
    run_plan,
)
from rsi.verify.sandbox import DEFAULT_LIMITS, SandboxLimits
from rsi.verify.static import DEFAULT_POLICY, SAFE_MODULES, StaticPolicy, static_check

KIND = "bugfix"
TYPE = "bugfix.repair"
VERIFIER_ID = "bugfix.repair"
VERSION = "1.0.0"
ENTRY_POINT = "solve"

MAX_DESCRIPTION_CHARS = 400
MAX_HIDDEN_VALUE_CHARS = 2_000     # encoded size of one differential output

REFERENCE_POLICY = StaticPolicy(max_chars=azr_tasks.MAX_PROGRAM_CHARS, max_lines=150, max_nodes=2_500,
                                allowed_modules=SAFE_MODULES, definitions_only=True,
                                required_functions=(ENTRY_POINT,))

_PARSE_ERRORS = (ValueError, SyntaxError, TypeError, RecursionError, MemoryError)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


# --- parsing -----------------------------------------------------------------

@dataclass(frozen=True)
class ParsedBugfix:
    program: str
    tests: tuple[tuple[tuple[Any, ...], Any], ...]    # (args, expected as claimed by the model)
    description: str
    n_unusable: int = 0                               # test-looking lines that were discarded


_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)]|>>>|>)\s*")
_ARROW = re.compile(r"\s*(?:->|=>|→|returns)\s*")
_DESC = re.compile(r"^[#*\s>-]*(?:description|specification|spec)[*\s]*:?[*\s]*(.*)$", re.IGNORECASE)


def parse_test(line: str, entry_point: str = ENTRY_POINT) -> tuple[tuple[Any, ...], Any] | None:
    """``(args, expected)`` if the line is exactly ``[assert] entry(<literals>) == <literal>``, else None.

    ``->`` / ``=>`` / ``returns`` are accepted in place of ``==``, and the two sides may be
    swapped. Anything else, in particular any comparison that does not pin the returned value
    to a literal, is not a test.
    """
    s = _BULLET.sub("", line).strip().strip("`").strip()
    if len(s) > azr_tasks.MAX_ANSWER_CHARS or entry_point not in s:
        return None
    if s.startswith("assert ") or s.startswith("assert("):
        s = s[6:].strip()
    if "==" not in s:
        s = _ARROW.sub(" == ", s, count=1)
    try:
        tree = ast.parse(s)
    except _PARSE_ERRORS:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        return None
    node = tree.body[0].value
    if isinstance(node, ast.Tuple) and len(node.elts) == 2:     # assert f(x) == y, "message"
        node = node.elts[0]
    if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)):
        return None
    left, right = node.left, node.comparators[0]
    if not isinstance(left, ast.Call):
        left, right = right, left
    if not (isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == entry_point
            and not left.keywords and not any(isinstance(a, ast.Starred) for a in left.args)):
        return None
    try:
        args = tuple(ast.literal_eval(a) for a in left.args)
        expected = ast.literal_eval(right)
    except _PARSE_ERRORS:
        return None
    return args, expected


def _split_asserts(code: str) -> tuple[str, list[str]]:
    """Module-level ``assert`` statements of ``code`` taken out: ``(code without them, one line per assert)``."""
    tree = ast.parse(code)
    asserts = [n for n in tree.body if isinstance(n, ast.Assert)]
    if not asserts:
        return code, []
    lines = code.splitlines(keepends=True)
    drop: set[int] = set()
    out = []
    for n in asserts:
        span = range(n.lineno - 1, n.end_lineno or n.lineno)
        drop.update(span)
        out.append(" ".join(lines[i].strip() for i in span))
    return "".join(ln for i, ln in enumerate(lines) if i not in drop), out


def parse_proposal(text: str, entry_point: str = ENTRY_POINT) -> ParsedBugfix | str:
    """Parse a proposal, or return the reason it cannot be used.

    Tolerates prose, bullets and backticks around the tests, tests inside their own code fence
    and tests written as ``assert`` statements below the function in the same block.
    """
    block = next((code for _, code in fenced_blocks(text) if azr_tasks.defines_function(code, entry_point)), None)
    if block is None:
        if "```" in text and not fenced_blocks(text):
            return "unclosed_code_block"
        return "no_program"
    program, inline_tests = _split_asserts(block)
    rest = text.replace(block, "\n" + "\n".join(inline_tests) + "\n", 1)
    tests: list[tuple[tuple[Any, ...], Any]] = []
    seen: set[str] = set()
    n_unusable = 0
    description = ""
    lines = rest.splitlines()
    call = re.compile(rf"(?<![\w.]){re.escape(entry_point)}\s*\(")
    for i, raw in enumerate(lines):
        line = _BULLET.sub("", raw).strip().strip("`").strip()
        if not line or line.startswith("```"):
            continue
        m = _DESC.match(raw)
        if m and not description and not call.search(raw):
            tail = m.group(1).strip()
            if not tail:
                tail = next((ln.strip() for ln in lines[i + 1:] if ln.strip() and not ln.strip().startswith("```")
                             and not ln.strip().startswith("#")), "")
            description = " ".join(tail.strip("*_` ").split())[:MAX_DESCRIPTION_CHARS]
            continue
        looks_like_test = line.startswith("assert") or call.match(line) is not None
        if not looks_like_test:
            continue
        test = parse_test(line, entry_point)
        if test is None:
            n_unusable += 1
            continue
        args, expected = test
        if not azr_tasks.presentable(args) or not azr_tasks.presentable(expected):
            n_unusable += 1
            continue
        key = content_hash(_canon.encode(list(args)))
        if key in seen:
            continue
        seen.add(key)
        tests.append((args, expected))
    if not tests:
        return "no_tests"
    if not description:
        return "no_description"
    return ParsedBugfix(program.strip("\n") + "\n", tuple(tests), description, n_unusable)


# --- additional inputs for differential testing ------------------------------

def _mutate_value(v: Any, rng: random.Random, depth: int = 0) -> Any:
    t = type(v)
    if t is bool:
        return not v
    if t is int:
        if abs(v) > 10 ** 6:
            return rng.choice([v + 1, v - 1, 0])
        return rng.choice([v + 1, v - 1, -v, v * 2, 0, 1, v + rng.randint(-5, 5), rng.randint(-10, 10)])
    if t is float:
        return rng.choice([v + 1.0, -v, 0.0, v * 2, v / 2])
    if t is str:
        if not v:
            return rng.choice(["a", " ", "ab"])
        i = rng.randrange(len(v))
        return rng.choice([
            "", v[::-1], v[:i] + v[i + 1:], v[:i] + v[i] + v[i:], v.upper() if v != v.upper() else v.lower(),
            v[:i] + rng.choice(v) + v[i + 1:], v + v[:1], "".join(rng.sample(v, len(v))),
        ])
    if t is list:
        if not v:
            return [0] if depth else rng.choice([[0], [1, 1], ["a"]])
        i = rng.randrange(len(v))
        options = [[], v[:i] + v[i + 1:], v[:i] + [v[i]] + v[i:], v[::-1], rng.sample(v, len(v)),
                   v[:i] + [_mutate_value(v[i], rng, depth + 1)] + v[i + 1:],
                   v + [_mutate_value(v[i], rng, depth + 1)]]
        if len(v) <= 20:
            options.append(v + v)
        return rng.choice(options)
    if t is tuple:
        if not v:
            return v
        i = rng.randrange(len(v))
        return v[:i] + (_mutate_value(v[i], rng, depth + 1),) + v[i + 1:]
    if t is dict:
        if not v:
            return v
        k = rng.choice(list(v))
        dropped = {a: b for a, b in v.items() if a != k}
        return rng.choice([dropped, {**v, k: _mutate_value(v[k], rng, depth + 1)}, {}])
    if t in (set, frozenset):
        items = sorted(v, key=repr)
        if not items:
            return v
        x = rng.choice(items)
        new = set(v)
        new.discard(x)
        grown = set(v)
        try:
            grown.add(_mutate_value(x, rng, depth + 1))
        except TypeError:
            pass
        return t(rng.choice([new, grown]))
    return v


def generate_inputs(base: Sequence[Sequence[Any]], n: int, seed: int) -> list[tuple[Any, ...]]:
    """Up to ``n`` new argument tuples derived from ``base`` by small edits and by recombination.

    Deterministic for a given seed. The result contains no element of ``base`` and no duplicates;
    every tuple can be rendered as a short literal. Whether the function accepts an input is for
    the caller to find out by running the reference on it.
    """
    base = [tuple(a) for a in base]
    if not base or n <= 0:
        return []
    rng = random.Random(derive_seed(seed, "bugfix-inputs"))
    seen = {content_hash(_canon.encode(list(a))) for a in base}
    out: list[tuple[Any, ...]] = []
    for _ in range(n * 25):
        if len(out) >= n:
            break
        args = list(rng.choice(base))
        if not args:
            break
        if rng.random() < 0.25:                       # recombine with another test of the same shape
            other = rng.choice(base)
            if len(other) == len(args):
                i = rng.randrange(len(args))
                if type(other[i]) is type(args[i]):
                    args[i] = other[i]
        for i in rng.sample(range(len(args)), k=1 if len(args) == 1 or rng.random() < 0.7 else 2):
            try:
                args[i] = _mutate_value(args[i], rng)
            except (TypeError, ValueError, OverflowError):
                pass
        cand = tuple(args)
        key = content_hash(_canon.encode(list(cand)))
        if key in seen or not azr_tasks.presentable(cand):
            continue
        seen.add(key)
        out.append(cand)
    return out


# --- prompts -----------------------------------------------------------------

_DIFFICULTY_TEXT: tuple[tuple[float, str], ...] = (
    (0.2, "a few lines with one simple idea"),
    (0.4, "a short loop or comprehension with one edge case that matters"),
    (0.6, "two or three interacting steps: state carried across a loop, nested data, boundary conditions"),
    (0.8, "an algorithm whose details matter: recursion, dynamic programming, two pointers, careful indexing"),
    (1.01, "several interacting mechanisms where a one-token mistake changes the result only on rare inputs"),
)


def build_prompt(*, difficulty: float, capability_hint: str = "", examples: Sequence[Any] = (),
                 n_tests: int = 8, entry_point: str = ENTRY_POINT) -> str:
    text = next(t for bound, t in _DIFFICULTY_TEXT if difficulty < bound)
    parts = [
        "You are writing bug-fixing exercises for yourself. Write ONE correct Python function named "
        f"`{entry_point}`, tests for it, and its specification. Later a single small mistake will be planted in "
        "the function and a solver must repair it, so everything you write is checked by running it.\n\n"
        "Rules:\n"
        "- Pure and deterministic: the result depends only on the arguments. No randomness, time, I/O, printing "
        "or global state. Only these imports are allowed: math, itertools, functools, collections, re, string, "
        "heapq, bisect, fractions.\n"
        "- Arguments and return values are plain Python literals (int, float, bool, str, None, list, tuple, "
        "dict, set). Every call returns quickly, without raising, and returns a short value.\n"
        f"- Tests: {n_tests} lines of the form `assert {entry_point}(<literal arguments>) == <literal value>`, "
        "nothing else on the line. The value must be exactly what the function returns; a proposal whose "
        "function fails one of its own tests is discarded.\n"
        "- The tests must be strong. A copy of the function with one flipped comparison, one off-by-one, one "
        "wrong operator or one missing statement must fail at least one test. Cover every branch and loop: "
        "empty and single-element inputs, boundaries, ties, negative numbers, and typical cases with distinct "
        "values. Proposals with weak tests are discarded.\n"
        "- The function must be new, not one of the examples below with small edits.\n\n"
        f"Target difficulty: {difficulty:.2f} on a scale from 0 to 1 ({difficulty_word(difficulty)}: {text}).",
    ]
    if capability_hint.strip():
        parts.append(f"\nWhat is known about the solver: {capability_hint.strip()}")
    shown = [e for e in examples if isinstance(e, dict) and e.get("description")]
    if shown:
        parts.append("\n\nFunctions that already exist (do not repeat them):")
        for e in shown:
            parts.append(f"\n- {e['description']}")
    parts.append(
        "\n\nReply in exactly this format and nothing after it:\n"
        "### Function\n"
        f"```python\ndef {entry_point}(...):\n    ...\n```\n"
        "### Tests\n"
        f"assert {entry_point}(...) == ...\n"
        f"(one test per line, {n_tests} lines)\n"
        "### Description\n"
        f"One or two sentences that specify exactly what `{entry_point}` returns, precise enough to repair a "
        "broken copy."
    )
    return "".join(parts)


def task_prompt(buggy: str, description: str, example: str, entry_point: str = ENTRY_POINT) -> str:
    return (
        f"The Python function `{entry_point}` below is meant to satisfy this specification:\n\n"
        f"{description.strip()}\n\n"
        f"It contains a bug. {example}\n\n"
        f"```python\n{buggy.rstrip()}\n```\n\n"
        "Find the bug and fix it. Change only what is needed: keep the name, the parameters and the behaviour "
        "on inputs that already work. The corrected function is checked on further inputs that are not shown.\n\n"
        "Finish with the complete corrected program in a single ```python code block."
    )


def _example_sentence(args: Sequence[Any], expected: Any, record: dict[str, Any], entry_point: str) -> str:
    call = azr_tasks.render_call(args, entry_point)
    want = azr_tasks.render(expected)
    if not record["ok"]:
        got = f"raises `{record['error']}`" if re.fullmatch(r"[A-Za-z_]\w{0,60}", record["error"]) \
            else "raises an exception"
    else:
        try:
            value = _canon.decode(record["value"])
            got = f"returns `{azr_tasks.render(value)}`" if azr_tasks.presentable(value) else "returns a wrong value"
        except ValueError:
            got = "returns a wrong value"
    return f"For example, `{call}` {got}, but the correct result is `{want}`."


# --- the family --------------------------------------------------------------

class BugfixFamily(ProposalFamily):
    name = "bugfix"
    domain = "bugfix"
    kinds = (KIND,)
    flag_text: ClassVar[Mapping[str, str]] = {
        "too_many_lines": "Your code is too long.",
        "too_many_nodes": "Your code is too long.",
    }

    def __init__(self, *, min_mutation_score: float = DEFAULT_MIN_SCORE, min_tests: int = 4, max_tests: int = 12,
                 n_tests: int = 8, max_mutants: int = 40, n_differential: int = 12, min_differential: int = 2,
                 limits: SandboxLimits = DEFAULT_LIMITS, per_program_s: float = 2.0):
        self.min_mutation_score = min_mutation_score
        self.min_tests = min_tests
        self.max_tests = max_tests
        self.n_tests = n_tests
        self.max_mutants = max_mutants
        self.n_differential = n_differential
        self.min_differential = min_differential
        self.limits = limits
        self.per_program_s = per_program_s

    # -- proposal ------------------------------------------------------------
    def build_prompt(self, *, difficulty: float, capability_hint: str, examples: Sequence[Any],
                     call_seed: int) -> str:
        return build_prompt(difficulty=difficulty, capability_hint=capability_hint, examples=examples,
                            n_tests=max(self.n_tests, scale(difficulty, self.n_tests, self.max_tests)))

    def parse(self, text: str, *, call_seed: int) -> Candidate | str:
        parsed = parse_proposal(text)
        if isinstance(parsed, str):
            return parsed
        norm = normalized_source(parsed.program)
        if norm is None:
            return "no_program"
        return Candidate(norm, parsed)

    def build(self, cand: Candidate, ctx: ProposalContext) -> Built | Reject:
        p: ParsedBugfix = cand.payload
        notes = (f"unusable_tests={p.n_unusable}",) if p.n_unusable else ()
        flags = static_check(p.program, REFERENCE_POLICY)
        if flags:
            return Reject("invalid:" + flags[0].split(":")[0], flags + notes)
        tests = p.tests[:self.max_tests]
        if len(tests) < self.min_tests:
            return Reject("invalid:too_few_tests", (f"usable_tests={len(tests)}",) + notes)
        n = len(tests)
        cases = [HiddenCase(args, expected) for args, expected in tests]
        expected = [_canon.encode(e) for _, e in tests]
        fuzz = generate_inputs([a for a, _ in tests], self.n_differential * 2, ctx.seed)

        rep = mutation_score(p.program, cases, entry_point=ENTRY_POINT, max_mutants=self.max_mutants,
                             seed=ctx.seed, extra_inputs=fuzz, limits=self.limits,
                             per_program_s=self.per_program_s, hash_seed=1)
        if rep.flags:
            return Reject("invalid:" + rep.flags[0].split(":")[0], rep.flags + notes)
        score_note = f"mutation_score={rep.score:.2f}"
        if rep.score < self.min_mutation_score:
            return Reject("invalid:weak_tests", (score_note, f"mutants={rep.n_mutants}") + notes)

        usable = [o for o in rep.outcomes if o.killed and o.reason in ("wrong_answer", "runtime_error") and o.failing]
        if not usable:
            return Reject("invalid:no_usable_mutant", (score_note,) + notes)
        # obvious bugs (many failing tests) first, subtle ones last; difficulty picks along that order
        usable.sort(key=lambda o: (-len(o.failing), o.mutant.mutant_id))
        chosen: MutantOutcome = usable[round(ctx.difficulty * (len(usable) - 1))]

        # Second run with another hash seed: the reference (tests and extra inputs) and the chosen
        # mutant (tests) must behave exactly as in the first run.
        inputs = [a for a, _ in tests] + fuzz
        plan = [(0, list(range(n))), (1, list(range(n)))] + [(0, [n + j]) for j in range(len(fuzz))]
        again = run_plan([p.program, chosen.mutant.source], ENTRY_POINT, inputs, plan, limits=self.limits,
                         per_program_s=self.per_program_s, hash_seed=2)
        if again.flags:
            return Reject("invalid:" + again.flags[0].split(":")[0], again.flags + notes)
        ref2, mut2 = again.runs[0], again.runs[1]
        if ref2.status != "ok" or tuple(ref2.results) != tuple(rep.reference_results):
            return Reject("invalid:nondeterministic", notes)
        if mut2.status != "ok" or tuple(mut2.results) != tuple(chosen.results):
            return Reject("invalid:nondeterministic_mutant", notes)

        differential: list[list[Any]] = []
        for args, first, run in zip(fuzz, rep.extra_results, again.runs[2:]):
            second = run.results[0] if run.status == "ok" else None
            if first is None or second is None or not first["ok"] or first != second:
                continue
            value = first["value"]
            if _canon.has_opaque(value) or len(json.dumps(value)) > MAX_HIDDEN_VALUE_CHARS:
                continue
            differential.append([_canon.encode(list(args)), value])
            if len(differential) >= self.n_differential:
                break
        if len(differential) < self.min_differential:
            return Reject("invalid:too_few_differential_cases", (f"differential={len(differential)}",) + notes)

        failing, _ = failing_tests(chosen.results, expected)
        shown = min(failing, key=lambda i: (len(azr_tasks.render_call(tests[i][0])) + len(azr_tasks.render(tests[i][1])), i))
        example = _example_sentence(tests[shown][0], tests[shown][1], chosen.results[shown], ENTRY_POINT)
        m = chosen.mutant
        spec = {
            "type": TYPE, "version": VERSION, "entry_point": ENTRY_POINT,
            "tests": [[_canon.encode(list(a)), e] for (a, _), e in zip(tests, expected)],
            "differential": differential, "visible": [shown],
            "reference": _sha(p.program), "reference_program": p.program, "buggy": _sha(m.source),
            "mutation": {"mutant_id": m.mutant_id, "operator": m.operator, "lineno": m.lineno, "detail": m.detail,
                         "score": round(rep.score, 6), "n_mutants": rep.n_mutants, "n_killed": rep.n_killed,
                         "n_failing_tests": len(failing)},
        }
        task = Task(
            task_id="bugfix-" + content_hash({"kind": KIND, "spec": spec}), gen=ctx.gen, domain=self.domain,
            kind=KIND, prompt=task_prompt(m.source, p.description, example), verifier_spec=spec,
            proposer_ckpt=ctx.ckpt, seed=ctx.seed, novelty=ctx.novelty, est_difficulty=ctx.difficulty,
        )
        return Built([task], {"description": p.description},
                     (score_note, f"mutants={rep.n_mutants}", f"operator={m.operator}") + notes)

    # -- answers -------------------------------------------------------------
    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "") -> Verdict:
        spec = self._spec(task, TYPE)
        entry = spec["entry_point"]
        code = azr_tasks.extract_program(attempt_text, entry)
        if code is None:
            return make_verdict(attempt_id, VERIFIER_ID, VERSION, False, {"answer": _sha(attempt_text)}, ["no_code"])
        flags = static_check(code, DEFAULT_POLICY)
        if flags:
            return make_verdict(attempt_id, VERIFIER_ID, VERSION, False,
                                {"code": _sha(code), "static": list(flags)}, flags)
        cases = [HiddenCase(tuple(_canon.decode(a)), _canon.decode(o))
                 for a, o in spec["tests"] + spec["differential"]]
        return check_hidden_tests(attempt_id, code, entry, cases, limits=self.limits)
