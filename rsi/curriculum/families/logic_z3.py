"""Constraint puzzles decided by Z3 (docs/PLAN.md §4.3 "論理").

The model proposes a puzzle as one JSON object: a story, variables with sorts, constraints in
the language of ``rsi.verify.z3_check`` and optionally the variable whose value is asked.

    {"story": "...", "vars": {"a": "int", "p": "bool"}, "constraints": [[">", "a", 3], ...], "ask": "a"}

A proposal becomes a task only if (``_z3_worker``, a killable subprocess)

- the spec is well formed and within the size limits, every variable is used, no constraint
  holds under every assignment (always-true comparisons) and none hands out the asked value;
- Z3 finds a solution within the time limit and ``check_assignment`` accepts that solution
  (so unsatisfiable puzzles and puzzles Z3 cannot decide are rejected);
- for a puzzle with ``ask``: adding "the asked variable differs from the value found" is
  unsatisfiable, i.e. the value is the same in every solution (ambiguous puzzles are rejected).

Two kinds of task result:

``logic_assignment``  give any satisfying assignment; verified with ``check_assignment``.
``logic_value``       give the value of the asked variable; verified by exact comparison.

The story is model-written and unchecked, so the task prompt always contains the formal
statement rendered from the spec and says that it is authoritative. With that, the answer is
determined by what the solver is shown, whatever the story says.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, ClassVar

from rsi.curriculum.families.base import (
    Built,
    Candidate,
    ProposalContext,
    ProposalFamily,
    Reject,
    difficulty_word,
    final_answer,
    json_objects,
    make_verdict,
    scale,
)
from rsi.store.schemas import Task, Verdict, content_hash, derive_seed
from rsi.verify import z3_check

ASSIGNMENT, VALUE = "logic_assignment", "logic_value"
TYPE_ASSIGNMENT, TYPE_VALUE = "logic.assignment", "logic.value"
VALUE_VERIFIER_ID = "logic.z3_value"
VERSION = "1.0.0"

MAX_VARS = 24
MAX_CONSTRAINTS = 48
MAX_NODES = 2_000
MAX_ABS_INT = 10 ** 9
MAX_STORY_CHARS = 1_500
MIN_STORY_CHARS = 20

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
_SORTS = ("int", "real", "bool")
_SORT_WORDS = {"int": "integer", "real": "real number", "bool": "boolean (true or false)"}
_COMPARE = ("==", "!=", "<", "<=", ">", ">=")

# Z3's Python API shares one global context; verdicts are computed one at a time.
_Z3_LOCK = threading.Lock()


# --- spec helpers ------------------------------------------------------------

def _walk(e: Any):
    yield e
    if type(e) is list:
        for x in e[1:]:
            yield from _walk(x)


def used_variables(spec: dict[str, Any]) -> set[str]:
    names = set(spec["vars"])
    return {e for c in spec["constraints"] for e in _walk(c) if type(e) is str and e in names}


def shape_error(spec: dict[str, Any]) -> str | None:
    """Cheap structural problems, found without Z3 (None = none)."""
    sorts, constraints = spec["vars"], spec["constraints"]
    if not 1 <= len(sorts) <= MAX_VARS or not 1 <= len(constraints) <= MAX_CONSTRAINTS:
        return "too_large"
    if any(not isinstance(n, str) or not _NAME.match(n) or s not in _SORTS for n, s in sorts.items()):
        return "bad_variable"
    n_nodes = 0
    for c in constraints:
        for e in _walk(c):
            n_nodes += 1
            if n_nodes > MAX_NODES:
                return "too_large"
            if type(e) is int and abs(e) > MAX_ABS_INT:
                return "too_large"
            if type(e) is dict and (set(e) != {"real"} or not isinstance(e["real"], str) or len(e["real"]) > 40):
                return "bad_literal"
            if type(e) is float:
                return "bad_literal"
    if set(sorts) - used_variables(spec):
        return "unused_variable"
    return None


def _is_literal(e: Any) -> bool:
    return type(e) in (int, bool) or (type(e) is dict and set(e) == {"real"})


def states_answer(spec: dict[str, Any], ask: str) -> bool:
    """True if a top-level constraint (also inside a top-level ``and``) equates ``ask`` with a literal."""
    def direct(c: Any) -> bool:
        if type(c) is not list or not c:
            return False
        if c[0] == "and":
            return any(direct(x) for x in c[1:])
        if c[0] == "==" and len(c) == 3:
            return (c[1] == ask and _is_literal(c[2])) or (c[2] == ask and _is_literal(c[1]))
        if ask in spec["vars"] and spec["vars"][ask] == "bool":
            return c == ask or c == ["not", ask]
        return False
    return any(direct(c) or c == ask for c in spec["constraints"])


def normalized_spec(spec: dict[str, Any], ask: str | None) -> str:
    """Canonical text for deduplication: variables renamed in order of first use."""
    names: dict[str, str] = {}

    def rename(e: Any) -> Any:
        if type(e) is str and e in spec["vars"]:
            return names.setdefault(e, f"v{len(names)}")
        if type(e) is list:
            return [e[0], *(rename(x) for x in e[1:])] if e else e
        return e

    constraints = [rename(c) for c in spec["constraints"]]
    for n in spec["vars"]:
        names.setdefault(n, f"v{len(names)}")
    return json.dumps({"vars": sorted((names[n], s) for n, s in spec["vars"].items()), "constraints": constraints,
                       "ask": names.get(ask) if ask else None}, sort_keys=True)


# --- rendering ---------------------------------------------------------------

def render_expr(e: Any, _top: bool = True) -> str:
    """Infix text of a well-formed expression; nested operations are parenthesised."""
    if type(e) is bool:
        return "true" if e else "false"
    if type(e) is int:
        return str(e) if e >= 0 or _top else f"({e})"
    if type(e) is str:
        return e
    if type(e) is dict:
        v = e["real"]
        return v if _top or re.fullmatch(r"\d+(\.\d+)?", v) else f"({v})"
    op, args = e[0], e[1:]
    r = [render_expr(a, False) for a in args]
    if op in ("+", "*", "and", "or"):
        if len(r) == 1:
            return r[0]
        s = f" {op} ".join(r)
    elif op == "-":
        s = f"-{r[0]}" if len(r) == 1 else f"{r[0]} - {r[1]}"
    elif op in ("/", "div", "mod", "xor") or op in _COMPARE:
        s = f"{r[0]} {op} {r[1]}"
    elif op == "=>":
        s = f"{r[0]} implies {r[1]}"
    elif op == "not":
        s = f"not {r[0]}"
    elif op == "abs":
        return f"abs({render_expr(args[0])})"
    elif op == "distinct":
        return "distinct(" + ", ".join(render_expr(a) for a in args) + ")"
    elif op == "ite":
        return f"(if {render_expr(args[0])} then {render_expr(args[1])} else {render_expr(args[2])})"
    else:
        raise ValueError(f"unknown operator: {op!r}")
    return s if _top else f"({s})"


_NOTATION = (
    "Notation: `div` and `mod` are integer division and remainder with 0 <= (x mod y) < |y|; `/` is exact "
    "division; `implies` and `xor` are logical; `distinct(...)` means all pairwise different; "
    "`(if c then x else y)` picks x when c holds. A division or remainder by zero makes a constraint false."
)


def formal_statement(spec: dict[str, Any]) -> str:
    by_sort: dict[str, list[str]] = {}
    for name, sort in spec["vars"].items():
        by_sort.setdefault(sort, []).append(name)
    decl = "\n".join(f"- {', '.join(names)}: {_SORT_WORDS[sort]}" for sort, names in by_sort.items())
    cons = "\n".join(f"{i}. {render_expr(c)}" for i, c in enumerate(spec["constraints"], 1))
    return f"Variables:\n{decl}\n\nConstraints (all must hold):\n{cons}\n\n{_NOTATION}"


def _example_assignment(spec: dict[str, Any]) -> str:
    sample = {"int": 0, "real": "1/2", "bool": True}
    return json.dumps({n: sample[s] for n, s in list(spec["vars"].items())[:3]})


def task_prompt(spec: dict[str, Any], story: str, ask: str | None) -> str:
    head = (f"{story.strip()}\n\n" if story.strip() else "") + (
        "The puzzle is defined exactly by the formal statement below; where the description above differs "
        "from it, the formal statement is what counts.\n\n" + formal_statement(spec) + "\n\n")
    if ask is None:
        return head + (
            "Find values for all variables such that every constraint holds. Any such assignment is accepted.\n\n"
            "Answer with one JSON object on the last line that gives a value to every variable, in the style of "
            f"`{_example_assignment(spec)}`: integers as JSON numbers, reals as integers or strings such as "
            '"3/4", booleans as true/false.'
        )
    form = {"int": "an integer", "real": "an integer or a fraction such as 3/4", "bool": "true or false"}
    return head + (
        f"In every assignment that satisfies all constraints, `{ask}` has the same value. Work out that value.\n\n"
        f"Give it on the last line in the form `Answer: <value>` ({form[spec['vars'][ask]]})."
    )


# --- solving (subprocess) ----------------------------------------------------

def _worker_limits() -> None:  # pragma: no cover - runs in the child
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def analyse_puzzle(spec: dict[str, Any], ask: str | None, *, timeout_ms: int = 2_000,
                   hard_timeout_s: float = 15.0) -> dict[str, Any]:
    """Result of ``_z3_worker.analyse`` (see there), or ``{"status": "timeout" | "worker_crash"}``."""
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "PYTHONPATH", "LANG", "LC_ALL")}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "rsi.curriculum.families._z3_worker"],
            input=json.dumps({"spec": spec, "ask": ask, "timeout_ms": timeout_ms}).encode(),
            capture_output=True, timeout=hard_timeout_s, env=env, preexec_fn=_worker_limits, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    if proc.returncode != 0:
        return {"status": "worker_crash"}
    try:
        out = json.loads(proc.stdout)
        if not isinstance(out, dict) or not isinstance(out.get("status"), str):
            raise ValueError
    except ValueError:
        return {"status": "worker_crash"}
    return out


# --- proposals ---------------------------------------------------------------

@dataclass(frozen=True)
class ParsedPuzzle:
    spec: dict[str, Any]          # {"vars": ..., "constraints": ...}
    story: str
    ask: str | None


def parse_proposal(text: str) -> ParsedPuzzle | str:
    """Parse a proposal, or return the reason it cannot be used."""
    objs = [o for o in json_objects(text) if "vars" in o and "constraints" in o]
    if not objs:
        return "no_json"
    obj = objs[-1]
    sorts, constraints = obj["vars"], obj["constraints"]
    if not isinstance(sorts, dict) or not isinstance(constraints, list) or not sorts or not constraints:
        return "bad_spec"
    story = obj.get("story")
    if not isinstance(story, str) or len(story.strip()) < MIN_STORY_CHARS:
        return "no_story"
    ask = obj.get("ask", obj.get("query"))
    if ask is not None and not (isinstance(ask, str) and ask in sorts):
        return "bad_ask"
    story = " ".join(story.split())[:MAX_STORY_CHARS]
    return ParsedPuzzle({"vars": sorts, "constraints": constraints}, story, ask)


def build_prompt(*, difficulty: float, capability_hint: str = "", examples: Sequence[Any] = (),
                 want_value: bool = True) -> str:
    n_vars = (scale(difficulty, 2, 5), scale(difficulty, 3, 8))
    n_cons = (scale(difficulty, 2, 6), scale(difficulty, 4, 12))
    kind = (
        'Set "ask" to the name of one variable whose value is the same in EVERY solution, although no '
        "constraint states it directly; the solver must deduce that value. If more than one value is possible "
        "the puzzle is discarded."
        if want_value else
        'Set "ask" to null: the solver must find any assignment that satisfies all constraints.'
    )
    parts = [
        "You are writing logic puzzles for yourself. Each puzzle is a set of constraints over integer, real and "
        "boolean variables; a solver (Z3) decides whether it is solvable, so only solvable, well-formed puzzles "
        "are kept.\n\n"
        "Write ONE new puzzle as a single JSON object with these keys:\n"
        '- "story": two to five sentences that tell the puzzle in plain language (who or what the variables '
        "are, and every constraint in words).\n"
        '- "vars": an object mapping each variable name to "int", "real" or "bool".\n'
        '- "constraints": a list of expressions that must all hold.\n'
        '- "ask": see below.\n\n'
        "Expressions: true / false; an integer; {\"real\": \"3/4\"} for a rational number; a variable name; or "
        "[operator, argument, ...] with the operators\n"
        '  "+", "*" (one or more numbers), "-" (negation or subtraction), "/" (exact division),\n'
        '  "div", "mod" (integers), "abs", "==", "!=", "<", "<=", ">", ">=", "distinct" (two or more),\n'
        '  "and", "or" (one or more booleans), "not", "xor", "=>" (implies), "ite" (condition, then, else).\n'
        'Example: [">=", ["+", "x", ["*", 2, "y"]], 7] means x + 2*y >= 7.\n\n'
        "Rules:\n"
        f"- Use {n_vars[0]} to {n_vars[1]} variables and {n_cons[0]} to {n_cons[1]} constraints; every variable "
        "must occur in a constraint.\n"
        "- The puzzle must have a solution, and no constraint may be true regardless of the variables.\n"
        "- Keep numbers small (bounds for every integer help the solver).\n"
        f"- {kind}\n"
        "- The puzzle must differ in idea from the examples below.\n\n"
        f"Target difficulty: {difficulty:.2f} on a scale from 0 to 1 ({difficulty_word(difficulty)}): harder "
        "puzzles need several constraints to be combined before any value is forced.",
    ]
    if capability_hint.strip():
        parts.append(f"\nWhat is known about the solver: {capability_hint.strip()}")
    shown = [e for e in examples if isinstance(e, dict) and e.get("story")]
    if shown:
        parts.append("\n\nPuzzles that already exist (do not repeat them):")
        for e in shown:
            parts.append(f"\n- {e['story'][:300]}")
    parts.append("\n\nReply with the JSON object only.")
    return "".join(parts)


# --- answers -----------------------------------------------------------------

_LEAD_NAME = re.compile(r"^[A-Za-z_]\w{0,31}\s*=\s*")
_INT = re.compile(r"^[-+]?\d{1,400}$")
_RATIONAL = re.compile(r"^[-+]?\d{1,400}(\s*/\s*\d{1,400}|\.\d{1,400})?$")


def parse_value(text: str, sort: str) -> tuple[bool, Any]:
    """``(True, value)`` for an answer of the given sort (int -> int, real -> Fraction, bool -> bool)."""
    s = _LEAD_NAME.sub("", text.strip()).strip().rstrip(".").strip()
    if sort == "bool":
        low = s.lower()
        return (True, low == "true") if low in ("true", "false") else (False, None)
    if sort == "int":
        return (True, int(s)) if _INT.match(s) else (False, None)
    if not _RATIONAL.match(s):
        return False, None
    try:
        return True, Fraction(s.replace(" ", ""))
    except (ValueError, ZeroDivisionError):
        return False, None


def _expected_value(sort: str, stored: Any) -> Any:
    return Fraction(stored) if sort == "real" else stored


# --- the family --------------------------------------------------------------

class LogicZ3Family(ProposalFamily):
    name = "logic_z3"
    domain = "logic"
    kinds = (ASSIGNMENT, VALUE)
    flag_text: ClassVar[Mapping[str, str]] = {
        "malformed_assignment": "The answer is not a JSON object that maps variables to values.",
        "unknown_variable": "The assignment contains a variable that the puzzle does not have.",
        "missing_variable": "The assignment does not give a value to every variable.",
        "type_error": "A value has the wrong type for its variable (integers as JSON numbers, reals as integers "
                      "or strings such as \"3/4\", booleans as true/false).",
        "constraint_violated": "The assignment violates at least one constraint.",
        "division_by_zero": "Under the assignment a division or remainder has a zero divisor.",
        "unknown": "The checker could not evaluate a constraint under the assignment.",
        "parse_error": "The last line could not be read in the required answer format.",
    }

    def __init__(self, *, timeout_ms: int = 2_000, hard_timeout_s: float = 15.0, verify_timeout_ms: int = 2_000):
        self.timeout_ms = timeout_ms
        self.hard_timeout_s = hard_timeout_s
        self.verify_timeout_ms = verify_timeout_ms

    # -- proposal ------------------------------------------------------------
    def build_prompt(self, *, difficulty: float, capability_hint: str, examples: Sequence[Any],
                     call_seed: int) -> str:
        return build_prompt(difficulty=difficulty, capability_hint=capability_hint, examples=examples,
                            want_value=derive_seed(call_seed, "ask") % 2 == 0)

    def parse(self, text: str, *, call_seed: int) -> Candidate | str:
        parsed = parse_proposal(text)
        if isinstance(parsed, str):
            return parsed
        try:
            key = normalized_spec(parsed.spec, parsed.ask)
        except (TypeError, ValueError, RecursionError):
            return "bad_spec"
        return Candidate(key, parsed)

    def build(self, cand: Candidate, ctx: ProposalContext) -> Built | Reject:
        p: ParsedPuzzle = cand.payload
        try:
            problem = shape_error(p.spec)
        except (TypeError, RecursionError):
            problem = "bad_spec"
        if problem:
            return Reject(f"invalid:{problem}")
        if p.ask is not None and states_answer(p.spec, p.ask):
            return Reject("invalid:answer_stated")
        res = analyse_puzzle(p.spec, p.ask, timeout_ms=self.timeout_ms, hard_timeout_s=self.hard_timeout_s)
        status = res["status"]
        if status != "sat":
            return Reject(f"invalid:{status}", tuple(str(f) for f in res.get("flags", ())))
        if res.get("tautologies"):
            return Reject("invalid:always_true_constraint", (f"constraints={res['tautologies']}",))
        if p.ask is not None and res.get("unique") != "unique":
            return Reject("invalid:ambiguous" if res.get("unique") == "ambiguous" else "invalid:uniqueness_unknown")

        kind = ASSIGNMENT if p.ask is None else VALUE
        spec: dict[str, Any] = {"type": TYPE_ASSIGNMENT if p.ask is None else TYPE_VALUE, "version": VERSION,
                                "spec": p.spec}
        if p.ask is not None:
            spec.update(ask=p.ask, sort=p.spec["vars"][p.ask], expected=res["witness"][p.ask])
        task = Task(
            task_id="logic-" + content_hash({"kind": kind, "spec": spec}), gen=ctx.gen, domain=self.domain, kind=kind,
            prompt=task_prompt(p.spec, p.story, p.ask), verifier_spec=spec, proposer_ckpt=ctx.ckpt, seed=ctx.seed,
            novelty=ctx.novelty, est_difficulty=ctx.difficulty,
        )
        return Built([task], {"story": p.story})

    # -- answers -------------------------------------------------------------
    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "") -> Verdict:
        spec = task.verifier_spec
        kind = spec.get("type")
        if kind == TYPE_ASSIGNMENT:
            objs = json_objects(attempt_text[-20_000:])
            if not objs:
                return make_verdict(attempt_id, z3_check.VERIFIER_ID, z3_check.VERSION, False,
                                    {"spec": content_hash(spec["spec"]), "answer": None}, ["parse_error"])
            with _Z3_LOCK:
                return z3_check.check_assignment(attempt_id, spec["spec"], objs[-1],
                                                 timeout_ms=self.verify_timeout_ms)
        if kind == TYPE_VALUE:
            line = final_answer(attempt_text)
            evidence = {"spec": content_hash(spec["spec"]), "ask": spec["ask"], "answer": line}
            ok, value = parse_value(line, spec["sort"]) if line is not None and len(line) <= 1_000 else (False, None)
            if not ok:
                return make_verdict(attempt_id, VALUE_VERIFIER_ID, VERSION, False, evidence, ["parse_error"])
            passed = type(value) is type(_expected_value(spec["sort"], spec["expected"])) \
                and value == _expected_value(spec["sort"], spec["expected"])
            return make_verdict(attempt_id, VALUE_VERIFIER_ID, VERSION, passed, evidence,
                                () if passed else ["wrong_answer"])
        raise ValueError(f"task {task.task_id}: not a logic verifier spec ({kind!r})")
