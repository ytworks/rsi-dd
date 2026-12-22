"""Benchmark formats that need no code: a JSON-lines data file in, ``BenchItem``s and a scorer out.

One JSON object per line. Every format takes ``id`` plus its own fields:

``exact``            ``prompt``, ``answer`` (an integer, a number, a short string, or a list of accepted ones)
``multiple_choice``  ``question``, ``choices`` (2-26 texts), ``answer`` (0-based index, letter, or the choice text)
``code_tests``       ``prompt``, ``tests`` (``{"input", "output"}`` objects or ``[input, output]`` pairs) and,
                     for function problems, ``entry_point``; optional ``solution`` and ``time_limit_s``
``sympy``            ``prompt``, ``answer`` (an expression; compared by ``rsi.verify.sympy_check``)

and the optional fields ``cluster`` (bootstrap cluster and unit of the role split; default: the
id), ``category`` (alias ``domain``), ``difficulty`` (an integer, or easy / medium / hard) and
``release_date`` (ISO date). Unknown fields are errors unless the option ``extra_fields`` is
``"ignore"``. Options are the per-benchmark settings of a format (``DEFAULT_OPTIONS``).

Validation is strict and reports every broken line at once (``FormatError.problems``), each as
``line N (id 'x'): field 'y': what is wrong``. Messages name fields and types and never repeat
an answer.

Answers and tests go to ``BenchItem.payload`` and nowhere else. Code written by a model is
executed only by ``sandbox_exec.run_calls`` / ``run_stdin``: only test inputs enter the sandbox
and every comparison happens here. Nothing in this module calls a model.
"""
from __future__ import annotations

import functools
import json
import keyword
import math
import os
import re
import string
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from rsi.eval.benchmarks import _wire
from rsi.eval.benchmarks.base import BenchItem, Score, as_texts
from rsi.eval.benchmarks.extract import extract_code, extract_final_int
from rsi.eval.benchmarks.gpqa import permutation
from rsi.eval.benchmarks.livecodebench import stdout_matches
from rsi.eval.benchmarks.roles import RoleError, iso_date
from rsi.eval.benchmarks.sandbox_exec import MEMORY_MB, Phase, run_calls, run_stdin
from rsi.eval.harness import _clean, _last_boxed, extract_int
from rsi.verify import sympy_check

MAX_ID_CHARS = 128
MAX_LABEL_CHARS = 64
MAX_TEXT_CHARS = 200_000
MAX_CHOICES = 26
MAX_TESTS = 2000
MAX_PROBLEMS_SHOWN = 20
COMMON_FIELDS: tuple[str, ...] = ("id", "cluster", "category", "domain", "difficulty", "release_date")
_DIFFICULTY_NAMES = {"easy": 1, "medium": 2, "hard": 3}
_NO_ANSWER = Score(False, format_violation=True, flags=("no_answer",))


class FormatError(ValueError):
    """A data file, a record or an option that does not fit its format. ``problems`` lists every finding."""

    def __init__(self, problems: Sequence[str], source: str = ""):
        self.problems = list(problems)
        self.source = source
        shown = self.problems[:MAX_PROBLEMS_SHOWN]
        more = len(self.problems) - len(shown)
        head = f"{source}: " if source else ""
        body = "\n".join(f"  {p}" for p in shown) + (f"\n  ... and {more} more" if more > 0 else "")
        super().__init__(f"{head}{len(self.problems)} problem(s)\n{body}")


class _RowError(ValueError):
    """What is wrong with one record (the caller adds the line number and the id)."""


# --- fields shared by every format ---------------------------------------------

def _type_name(v: Any) -> str:
    return {bool: "a boolean", int: "an integer", float: "a number", str: "a string", list: "a list",
            dict: "an object", type(None): "null"}.get(type(v), type(v).__name__)


def _text(row: Mapping[str, Any], key: str) -> str:
    v = row.get(key)
    if not isinstance(v, str) or not v.strip():
        raise _RowError(f"field {key!r} must be a non-empty string, got {_type_name(v)}")
    if len(v) > MAX_TEXT_CHARS:
        raise _RowError(f"field {key!r} is longer than {MAX_TEXT_CHARS} characters")
    return v


def _label(row: Mapping[str, Any], key: str, max_chars: int = MAX_LABEL_CHARS) -> str | None:
    v = row.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (str, int)):
        raise _RowError(f"field {key!r} must be a short string, got {_type_name(v)}")
    s = str(v).strip()
    if not s or len(s) > max_chars or any(ch in s for ch in "\n\r\t") or not s.isprintable():
        raise _RowError(f"field {key!r} must be a single line of 1 to {max_chars} printable characters")
    return s


def native_id(row: Mapping[str, Any]) -> str:
    v = row.get("id")
    if isinstance(v, bool) or not isinstance(v, (str, int)):
        raise _RowError(f"field 'id' must be a string or an integer, got {_type_name(v)}")
    s = str(v)
    if not s or len(s) > MAX_ID_CHARS or not s.isprintable() or any(ch.isspace() for ch in s):
        raise _RowError(f"field 'id' must be 1 to {MAX_ID_CHARS} printable characters without spaces")
    return s


def _difficulty(row: Mapping[str, Any]) -> tuple[int | None, str | None]:
    v = row.get("difficulty")
    if v is None:
        return None, None
    if isinstance(v, str) and v.strip().lower() in _DIFFICULTY_NAMES:
        name = v.strip().lower()
        return _DIFFICULTY_NAMES[name], name
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise _RowError("field 'difficulty' must be a non-negative integer or one of easy / medium / hard")
    return v, str(v)


def _common(row: Mapping[str, Any], ident: str) -> tuple[str, int | None, dict[str, Any]]:
    """(cluster, difficulty, meta) from the optional fields."""
    cluster = _label(row, "cluster", MAX_ID_CHARS) or ident
    category, domain = _label(row, "category"), _label(row, "domain")
    if category is not None and domain is not None and category != domain:
        raise _RowError("fields 'category' and 'domain' are two names of one thing: give one, or the same value")
    difficulty, difficulty_label = _difficulty(row)
    meta: dict[str, Any] = {}
    if category or domain:
        meta["category"] = category or domain
    if difficulty_label is not None:
        meta["difficulty"] = difficulty_label
    if row.get("release_date") is not None:
        try:
            meta["release_date"] = iso_date(row["release_date"], "field 'release_date'")
        except RoleError as e:
            raise _RowError(str(e)) from None
    return cluster, difficulty, meta


def _with_instruction(prompt: str, instruction: str) -> str:
    return f"{prompt.strip()}\n\n{instruction.strip()}\n" if instruction.strip() else f"{prompt.strip()}\n"


@functools.lru_cache(maxsize=64)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


def regex_capture(pattern: str, text: str) -> str | None:
    """What the last match of ``pattern`` in ``text`` captured: its first group, or the match without groups."""
    last = None
    for last in _compiled(pattern).finditer(text):
        pass
    if last is None:
        return None
    got = last.group(1) if last.re.groups else last.group(0)
    return got if got is not None and got.strip() else None


def final_region(text: str) -> str | None:
    """Where a response states its answer: the last ``\\boxed{...}``, else the last line with content."""
    boxed = _last_boxed(text)
    if boxed is not None:
        return boxed
    lines = [ln for ln in text.splitlines() if any(ch.isalnum() for ch in ln)]
    return lines[-1] if lines else None


# --- options ---------------------------------------------------------------------

def _is_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _check_common_options(o: Mapping[str, Any]) -> list[str]:
    out = []
    if o["extra_fields"] not in ("error", "ignore"):
        out.append("option 'extra_fields' must be \"error\" or \"ignore\"")
    if o["instruction"] is not None and not isinstance(o["instruction"], str):
        out.append("option 'instruction' must be a string (\"\" for none) or null for the default")
    return out


def _check_regex(o: Mapping[str, Any]) -> list[str]:
    pattern = o["answer_regex"]
    if pattern is None:
        return []
    if not isinstance(pattern, str) or not pattern:
        return ["option 'answer_regex' must be a non-empty regular expression or null"]
    try:
        re.compile(pattern)
    except re.error as e:
        return [f"option 'answer_regex' is not a valid regular expression: {e}"]
    return []


# --- exact -------------------------------------------------------------------------

EXACT_KINDS: tuple[str, ...] = ("integer", "number", "string")
_ANSWER_LEAD = re.compile(r"^(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:=]?\s*", re.IGNORECASE)
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")
_INT_TEXT = re.compile(r"\s*[-+]?\d+\s*\Z")
EXACT_INSTRUCTION = "Finish your response with the final answer on its own last line, in the form 'Answer: <answer>'."


@dataclass(frozen=True)
class ExactAnswer:
    kind: str  # integer | number | string
    accepted: tuple[Any, ...]  # ints, floats or normalised strings: any of them is correct
    tolerance: float = 0.0  # number: |got - expected| <= tolerance + rel_tolerance * |expected|
    rel_tolerance: float = 0.0
    regex: str | None = None
    case_sensitive: bool = False
    written: str = ""  # the first accepted answer as the data file wrote it (self-check only)


def norm_str(s: str, case_sensitive: bool = False) -> str:
    """Short-string answers are compared after this: markup, an 'Answer:' lead-in, spacing and case removed."""
    out = " ".join(_ANSWER_LEAD.sub("", _clean(s)).rstrip(".").split())
    return out if case_sensitive else out.casefold()


def extract_number(region: str) -> float | None:
    """The last number of ``region``: a decimal, scientific notation or a fraction ``p/q``."""
    found = _NUMBER.findall(_clean(region))
    if not found:
        return None
    num, _, den = found[-1].partition("/")
    try:
        value = float(num) / float(den) if den else float(num)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _as_int(v: Any) -> int:
    if isinstance(v, bool):
        raise _RowError("field 'answer' must be an integer, got a boolean")
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v == int(v):
        return int(v)
    if isinstance(v, str) and _INT_TEXT.match(v):
        return int(v)
    raise _RowError(f"field 'answer' must be an integer (answer_type is integer), got {_type_name(v)}")


def _as_number(v: Any) -> float:
    if _is_number(v):
        return float(v)
    if isinstance(v, str):
        try:
            out = float(Fraction(v.strip()))
        except (ValueError, ZeroDivisionError, OverflowError):
            out = math.nan
        if math.isfinite(out):
            return out
    raise _RowError(f"field 'answer' must be a finite number (answer_type is number), got {_type_name(v)}")


def _exact_payload(raw: Any, o: Mapping[str, Any]) -> ExactAnswer:
    values = raw if isinstance(raw, list) else [raw]
    if not values:
        raise _RowError("field 'answer' must not be an empty list")
    if any(isinstance(v, bool) or not isinstance(v, (int, float, str)) for v in values):
        raise _RowError("field 'answer' must be an integer, a number, a string, or a list of those")
    kind = o["answer_type"]
    if kind == "auto":
        kinds = {"string" if isinstance(v, str) else "integer" if isinstance(v, int) else "number" for v in values}
        if "string" in kinds and len(kinds) > 1:
            raise _RowError("field 'answer' mixes numbers and strings: set the option 'answer_type'")
        kind = "string" if "string" in kinds else "number" if "number" in kinds else "integer"
    written = str(values[0])
    if kind == "integer":
        return ExactAnswer("integer", tuple(_as_int(v) for v in values), regex=o["answer_regex"], written=written)
    if kind == "number":
        return ExactAnswer("number", tuple(_as_number(v) for v in values), tolerance=float(o["tolerance"]),
                           rel_tolerance=float(o["rel_tolerance"]), regex=o["answer_regex"], written=written)
    accepted = tuple(norm_str(str(v), o["case_sensitive"]) for v in values)
    if not all(accepted):
        raise _RowError("field 'answer' is empty after normalisation (markup, 'Answer:' and spacing removed)")
    return ExactAnswer("string", accepted, regex=o["answer_regex"], case_sensitive=o["case_sensitive"],
                       written=written)


def _parse_exact(row: Mapping[str, Any], ident: str, name: str, o: Mapping[str, Any], seed: int | None):
    prompt = _text(row, "prompt")
    if "answer" not in row:
        raise _RowError("field 'answer' is missing")
    payload = _exact_payload(row["answer"], o)
    instruction = EXACT_INSTRUCTION if o["instruction"] is None else o["instruction"]
    return _with_instruction(prompt, instruction), prompt, payload, {"answer_type": payload.kind}


def score_exact(item: BenchItem, attempt_text: str | Sequence[str]) -> Score:
    p: ExactAnswer = item.payload
    text = as_texts(attempt_text)[0]
    region = None
    if p.regex is not None:
        region = regex_capture(p.regex, text)
        if region is None:
            return _NO_ANSWER
    if p.kind == "integer":
        got_i = extract_int(region) if region is not None else extract_final_int(text)
        return _NO_ANSWER if got_i is None else Score(got_i in p.accepted)
    region = region if region is not None else final_region(text)
    if region is None:
        return _NO_ANSWER
    if p.kind == "number":
        got_f = extract_number(region)
        if got_f is None:
            return _NO_ANSWER
        return Score(any(abs(got_f - e) <= p.tolerance + p.rel_tolerance * abs(e) for e in p.accepted))
    got_s = norm_str(region, p.case_sensitive)
    return _NO_ANSWER if not got_s else Score(got_s in p.accepted)


def _check_exact_options(o: Mapping[str, Any]) -> list[str]:
    out = _check_regex(o)
    if o["answer_type"] not in ("auto", *EXACT_KINDS):
        out.append(f"option 'answer_type' must be one of auto, {', '.join(EXACT_KINDS)}")
    for key in ("tolerance", "rel_tolerance"):
        if not _is_number(o[key]) or o[key] < 0:
            out.append(f"option {key!r} must be a number >= 0")
    if not isinstance(o["case_sensitive"], bool):
        out.append("option 'case_sensitive' must be true or false")
    return out


# --- multiple choice -----------------------------------------------------------------

@dataclass(frozen=True)
class Choice:
    letter: str  # of the correct option, after shuffling
    n: int


def mc_prompt(question: str, options: Sequence[str], instruction: str | None = None) -> str:
    letters = string.ascii_uppercase[:len(options)]
    lines = "\n".join(f"{letter}) {text}" for letter, text in zip(letters, options))
    if instruction is None:
        instruction = ("Answer the following multiple choice question. The last line of your response should be "
                       "of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of "
                       f"{letters}. Think step by step before answering.")
    head = f"{instruction.strip()}\n\n" if instruction.strip() else ""
    return f"{head}{question.strip()}\n\n{lines}\n"


@functools.lru_cache(maxsize=MAX_CHOICES)
def _choice_patterns(n: int) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    cls = f"[A-{string.ascii_uppercase[n - 1]}]"
    # "Answer: C", "the answer is (C)", "Answer: $\\boxed{C}$". The letter must be upper case and stand alone.
    answer = re.compile(r"(?i:answer)(?:\s+(?i:is)\s*:?|\s*[:=])\s*\$?\\?\(?\s*(?:\\boxed\{|\\text\{)*\s*("
                        + cls + r")\b")
    boxed = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?(" + cls + r")\)?\s*\}?\s*\}")
    bare = re.compile(r"^\(?(" + cls + r")\)?[.)]?$")
    return answer, boxed, bare


def extract_choice(text: str, n: int) -> str | None:
    """The chosen letter among the first ``n``: the last 'Answer: X', else a boxed letter, else a bare last line."""
    answer, boxed, bare = _choice_patterns(n)
    plain = text.replace("*", "").replace("`", "")
    found = answer.findall(plain)
    if found:
        return found[-1]
    found = boxed.findall(plain)
    if found:
        return found[-1]
    lines = [ln.strip() for ln in plain.splitlines() if ln.strip()]
    if lines:
        m = bare.match(lines[-1])
        if m:
            return m.group(1)
    return None


def _correct_index(raw: Any, choices: Sequence[str]) -> int:
    n = len(choices)
    if isinstance(raw, int) and not isinstance(raw, bool):
        if not 0 <= raw < n:
            raise _RowError(f"field 'answer' is the 0-based index of the correct choice and must be 0..{n - 1}")
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        by_text = [i for i, c in enumerate(choices) if c == s]
        by_letter = string.ascii_uppercase.index(s) if len(s) == 1 and s in string.ascii_uppercase[:n] else None
        if by_letter is not None and by_text and by_text[0] != by_letter:
            raise _RowError("field 'answer' is ambiguous (it is both a letter and the text of another choice): "
                            "give the 0-based index instead")
        if by_letter is not None:
            return by_letter
        if len(by_text) == 1:
            return by_text[0]
    raise _RowError("field 'answer' must be the 0-based index, the letter (A, B, ...) or the exact text of the "
                    "correct choice")


def _parse_mc(row: Mapping[str, Any], ident: str, name: str, o: Mapping[str, Any], seed: int | None):
    question = _text(row, "question")
    raw = row.get("choices")
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_CHOICES:
        raise _RowError(f"field 'choices' must be a list of 2 to {MAX_CHOICES} texts")
    choices = []
    for c in raw:
        if isinstance(c, bool) or not isinstance(c, (str, int, float)) or not str(c).strip():
            raise _RowError("field 'choices' must hold non-empty texts (or numbers)")
        choices.append(str(c).strip())
    if len(set(choices)) != len(choices):
        raise _RowError("field 'choices' holds the same text twice")
    if "answer" not in row:
        raise _RowError("field 'answer' is missing")
    correct = _correct_index(row["answer"], choices)
    shuffle_seed = o["shuffle_seed"] if seed is None else seed
    order = permutation(f"{name}-shuffle:{shuffle_seed}:{ident}", len(choices)) if o["shuffle"] else list(
        range(len(choices)))
    shuffled = [choices[i] for i in order]
    payload = Choice(string.ascii_uppercase[order.index(correct)], len(choices))
    meta = {"n_choices": len(choices), **({"shuffle_seed": shuffle_seed} if o["shuffle"] else {})}
    return mc_prompt(question, shuffled, o["instruction"]), "\n".join([question, *choices]), payload, meta


def score_mc(item: BenchItem, attempt_text: str | Sequence[str]) -> Score:
    p: Choice = item.payload
    got = extract_choice(as_texts(attempt_text)[0], p.n)
    return _NO_ANSWER if got is None else Score(got == p.letter)


def _check_mc_options(o: Mapping[str, Any]) -> list[str]:
    out = []
    if not isinstance(o["shuffle"], bool):
        out.append("option 'shuffle' must be true or false")
    if isinstance(o["shuffle_seed"], bool) or not isinstance(o["shuffle_seed"], int):
        out.append("option 'shuffle_seed' must be an integer")
    return out


# --- code with tests -----------------------------------------------------------------

FUNCTION_INSTRUCTION = ("Write a Python function named `{entry_point}` that solves the problem. Reply with a "
                        "self-contained implementation in a single ```python code block. Only the Python standard "
                        "library is available.")
STDIN_INSTRUCTION = ("Write a Python program that reads its input from standard input and prints the answer to "
                     "standard output. Reply with the complete program in a single ```python code block. Only the "
                     "Python standard library is available.")


@dataclass(frozen=True)
class CodeTests:
    entry_point: str | None  # None: a program that reads stdin and prints
    inputs: tuple[Any, ...]  # function: one list of positional arguments per test; stdin: one string per test
    outputs: tuple[Any, ...]  # function: expected return values (JSON data); stdin: expected output text
    time_limit_s: float
    float_tolerance: float
    memory_mb: int
    solution: str | None = field(default=None, repr=False)  # reference solution of the data file: self-check only


def values_match(got: Any, expected: Any, tolerance: float = 0.0) -> bool:
    """Whether a returned value equals an expected one that came from JSON.

    Python ``==``, except that a tuple may stand where JSON has a list, a dict key that is not
    a string is compared by its ``str``, and floats are compared within ``tolerance``
    (absolute) or a relative 1e-9. Anything that is not plain data equals nothing.
    """
    if isinstance(got, _wire.Opaque):
        return False
    if isinstance(expected, list):
        return (isinstance(got, (list, tuple)) and len(got) == len(expected)
                and all(values_match(g, e, tolerance) for g, e in zip(got, expected)))
    if isinstance(expected, dict):
        if not isinstance(got, dict) or len(got) != len(expected):
            return False
        keyed = {k if isinstance(k, str) else str(k): v for k, v in got.items()}
        return (len(keyed) == len(got) and keyed.keys() == expected.keys()
                and all(values_match(keyed[k], v, tolerance) for k, v in expected.items()))
    if isinstance(expected, float) or isinstance(got, float):
        if not isinstance(got, (int, float)) or not isinstance(expected, (int, float)):
            return False
        return math.isclose(got, expected, rel_tol=1e-9, abs_tol=tolerance)
    try:
        return bool(got == expected)
    except Exception:  # noqa: BLE001 - a comparison that raises is a mismatch
        return False


def _tests(raw: Any, functional: bool) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_TESTS:
        raise _RowError(f"field 'tests' must be a list of 1 to {MAX_TESTS} tests")
    inputs, outputs = [], []
    for k, t in enumerate(raw):
        if isinstance(t, dict) and set(t) == {"input", "output"}:
            inp, out = t["input"], t["output"]
        elif isinstance(t, list) and len(t) == 2:
            inp, out = t
        else:
            raise _RowError(f"field 'tests', test {k}: must be {{\"input\": ..., \"output\": ...}} or "
                            "[input, output]")
        if functional and not isinstance(inp, list):
            raise _RowError(f"field 'tests', test {k}: with an entry_point the input is the list of positional "
                            f"arguments, got {_type_name(inp)}")
        if not functional and not (isinstance(inp, str) and isinstance(out, str)):
            raise _RowError(f"field 'tests', test {k}: without an entry_point input and output are the texts of "
                            "stdin and stdout; give an entry_point for function tests")
        inputs.append(inp)
        outputs.append(out)
    return tuple(inputs), tuple(outputs)


def _parse_code(row: Mapping[str, Any], ident: str, name: str, o: Mapping[str, Any], seed: int | None):
    prompt = _text(row, "prompt")
    entry = row.get("entry_point")
    if entry is not None and (not isinstance(entry, str) or not entry.isidentifier() or keyword.iskeyword(entry)):
        raise _RowError("field 'entry_point' must be the name of the function to call (a Python identifier)")
    if "tests" not in row:
        raise _RowError("field 'tests' is missing")
    inputs, outputs = _tests(row["tests"], entry is not None)
    limit = row.get("time_limit_s", o["time_limit_s"])
    if not _is_number(limit) or limit <= 0:
        raise _RowError("field 'time_limit_s' must be a number of seconds > 0")
    solution = row.get("solution")
    if solution is not None and (not isinstance(solution, str) or not solution.strip()):
        raise _RowError("field 'solution' must be the source of a reference solution (a non-empty string)")
    payload = CodeTests(entry, inputs, outputs, float(limit), float(o["float_tolerance"]), int(o["memory_mb"]),
                        solution)
    instruction = o["instruction"]
    if instruction is None:
        instruction = FUNCTION_INSTRUCTION if entry else STDIN_INSTRUCTION
    instruction = instruction.replace("{entry_point}", entry or "")
    meta = {"test_type": "function" if entry else "stdin", "n_tests": len(inputs)}
    return _with_instruction(prompt, instruction), prompt, payload, meta


def run_tests(p: CodeTests, code: str) -> Score:
    """Run ``code`` against the tests in the sandbox and compare outside it. Passes iff every test passes."""
    n, limit = len(p.inputs), p.time_limit_s
    verdicts: list[str | None] = [None] * n  # "ok" | failure kind | None (not run)
    load_error: str | None = None
    if p.entry_point is None:
        longest = max(len(out.encode("utf-8", "surrogatepass")) for out in p.outputs)
        run: Any = run_stdin(code, list(p.inputs), time_limit_s=limit, out_cap=2 * longest + 65536,
                             memory_mb=p.memory_mb)
        for i, rec in enumerate(run.results):
            if rec is None:
                continue
            if rec["timeout"]:
                verdicts[i] = "timeout"
            elif rec["rc"] != 0:
                verdicts[i] = "runtime_error"
            elif rec["trunc"] or not stdout_matches(rec["out"], p.outputs[i]):
                verdicts[i] = "wrong_answer"
            else:
                verdicts[i] = "ok"
    else:
        cases = [_wire.encode(list(args)) for args in p.inputs]
        run = run_calls(code, p.entry_point, cases, time_limits=limit,
                        phases=[Phase(0, n, (limit + 1.0) * n + 5.0, fail_fast=True)], memory_mb=p.memory_mb)
        load_error = run.load_error
        for i, rec in enumerate(run.results):
            if rec is None:
                continue
            if not rec["ok"]:
                verdicts[i] = "timeout" if rec["err"] in ("timeout", "budget") else "runtime_error"
            elif "v" in rec:
                try:
                    value = _wire.decode(rec["v"])
                except (TypeError, ValueError, KeyError, IndexError, RecursionError):
                    value = _wire.Opaque("undecodable")
                verdicts[i] = "ok" if values_match(value, p.outputs[i], p.float_tolerance) else "wrong_answer"
            else:  # a value too large to transfer arrives as a digest that is equal exactly when == holds
                same = rec.get("h") is not None and rec["h"] == _wire.digest(p.outputs[i])
                verdicts[i] = "ok" if same else "wrong_answer"
    passed = [v == "ok" for v in verdicts]
    first_fail = next((v for v in verdicts if v not in (None, "ok")), None)
    flags = list(run.flags) + ([first_fail] if first_fail else [])
    detail = {"n_tests": n, "n_passed": sum(passed), "test_type": "function" if p.entry_point else "stdin",
              "sandbox_wall_s": round(run.wall_s, 3)}
    if load_error:
        detail["load_error"] = load_error
    return Score(all(passed) and not run.flags, flags=tuple(dict.fromkeys(flags)), detail=detail)


def score_code(item: BenchItem, attempt_text: str | Sequence[str]) -> Score:
    p: CodeTests = item.payload
    code = extract_code(as_texts(attempt_text)[0], must_define=p.entry_point)
    if code is None:
        return Score(False, format_violation=True, flags=("no_code",))
    return run_tests(p, code)


def _check_code_options(o: Mapping[str, Any]) -> list[str]:
    out = []
    if not _is_number(o["time_limit_s"]) or o["time_limit_s"] <= 0:
        out.append("option 'time_limit_s' must be a number of seconds > 0")
    if not _is_number(o["float_tolerance"]) or o["float_tolerance"] < 0:
        out.append("option 'float_tolerance' must be a number >= 0")
    if isinstance(o["memory_mb"], bool) or not isinstance(o["memory_mb"], int) or o["memory_mb"] < 64:
        out.append("option 'memory_mb' must be an integer >= 64")
    return out


# --- symbolic answers ------------------------------------------------------------------

SYMPY_INSTRUCTION = ("Finish your response with the final answer on its own line in the form "
                     "\\boxed{<expression>}.")
_EXPR_LEAD = re.compile(r"^[\s*_`>#-]*(?:the\s+)?(?:final\s+)?answer(?:\s+is)?[\s*_`]*[:=]?[\s*_`]*", re.IGNORECASE)


@dataclass(frozen=True)
class SympyAnswer:
    expected: str
    timeout_s: float
    regex: str | None = None


def extract_final_expr(text: str) -> str | None:
    """The answer expression of a response: the last ``\\boxed{...}``, else the last line without its lead-in."""
    boxed = _last_boxed(text)
    if boxed is not None:
        return boxed.strip() or None
    lines = [ln for ln in text.splitlines() if any(ch.isalnum() for ch in ln)]
    if not lines:
        return None
    return _EXPR_LEAD.sub("", lines[-1].strip()).rstrip("*`_ \t") or None


def _parse_sympy(row: Mapping[str, Any], ident: str, name: str, o: Mapping[str, Any], seed: int | None):
    prompt = _text(row, "prompt")
    if ("answer" in row) == ("expected" in row):
        raise _RowError("give the expected expression in exactly one of the fields 'answer' and 'expected'")
    raw = row["answer"] if "answer" in row else row["expected"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)) or (isinstance(raw, str) and not raw.strip()):
        raise _RowError("the expected expression must be a non-empty string or a number")
    expected = raw if isinstance(raw, str) else repr(raw)
    try:
        src = sympy_check.normalize(expected)
        sympy_check.to_fraction(sympy_check.parse(src), src)
    except sympy_check.AnswerParseError as e:
        raise _RowError(f"the expected expression cannot be read by the checker ({e}); allowed: numbers, "
                        f"names, + - * / ** and the functions {', '.join(sympy_check.FUNCTIONS)}") from None
    instruction = SYMPY_INSTRUCTION if o["instruction"] is None else o["instruction"]
    payload = SympyAnswer(expected, float(o["timeout_s"]), o["answer_regex"])
    return _with_instruction(prompt, instruction), prompt, payload, {}


def score_sympy(item: BenchItem, attempt_text: str | Sequence[str]) -> Score:
    p: SympyAnswer = item.payload
    text = as_texts(attempt_text)[0]
    answer = regex_capture(p.regex, text) if p.regex is not None else extract_final_expr(text)
    if answer is None:
        return _NO_ANSWER
    verdict = sympy_check.check_answer(item.item_id, answer, p.expected, timeout_s=p.timeout_s)
    return Score(verdict.passed, format_violation="parse_error" in verdict.flags, flags=tuple(verdict.flags))


def _check_sympy_options(o: Mapping[str, Any]) -> list[str]:
    out = _check_regex(o)
    if not _is_number(o["timeout_s"]) or o["timeout_s"] <= 0:
        out.append("option 'timeout_s' must be a number of seconds > 0")
    return out


# --- registry of formats ---------------------------------------------------------------

@dataclass(frozen=True)
class Format:
    name: str
    required: tuple[str, ...]  # fields besides `id`; `answer` of sympy may be spelled `expected`
    optional: tuple[str, ...]  # fields besides the common ones
    defaults: Mapping[str, Any]  # option name -> default: the options this format accepts
    check_options: Callable[[Mapping[str, Any]], list[str]]
    parse: Callable[..., tuple[str, str, Any, dict[str, Any]]]  # -> (prompt, source text, payload, meta)
    score: Callable[[BenchItem, str | Sequence[str]], Score]
    uses_sandbox: bool = False


_COMMON_OPTIONS: dict[str, Any] = {"extra_fields": "error", "instruction": None}

FORMATS: dict[str, Format] = {f.name: f for f in (
    Format("exact", ("prompt", "answer"), (),
           {**_COMMON_OPTIONS, "answer_type": "auto", "tolerance": 1e-6, "rel_tolerance": 0.0,
            "answer_regex": None, "case_sensitive": False},
           _check_exact_options, _parse_exact, score_exact),
    Format("multiple_choice", ("question", "choices", "answer"), (),
           {**_COMMON_OPTIONS, "shuffle": True, "shuffle_seed": 0},
           _check_mc_options, _parse_mc, score_mc),
    Format("code_tests", ("prompt", "tests"), ("entry_point", "solution", "time_limit_s"),
           {**_COMMON_OPTIONS, "time_limit_s": 6.0, "float_tolerance": 1e-6, "memory_mb": MEMORY_MB},
           _check_code_options, _parse_code, score_code, uses_sandbox=True),
    Format("sympy", ("prompt", "answer"), ("expected",),
           {**_COMMON_OPTIONS, "timeout_s": 10.0, "answer_regex": None},
           _check_sympy_options, _parse_sympy, score_sympy),
)}
DEFAULT_OPTIONS: dict[str, dict[str, Any]] = {name: dict(f.defaults) for name, f in FORMATS.items()}


def get_format(fmt: str) -> Format:
    if fmt not in FORMATS:
        raise FormatError([f"unknown format {fmt!r}; formats: {', '.join(FORMATS)}"])
    return FORMATS[fmt]


def validate_options(fmt: str, options: Mapping[str, Any] | None) -> dict[str, Any]:
    """The format's options with defaults filled in. Unknown names and wrong types are errors."""
    f = get_format(fmt)
    if options is not None and not isinstance(options, Mapping):
        raise FormatError([f"options of format {fmt!r} must be a mapping, got {_type_name(options)}"])
    raw = dict(options or {})
    unknown = sorted(set(raw) - set(f.defaults))
    if unknown:
        raise FormatError([f"format {fmt!r}: unknown option(s) {unknown}; allowed: {sorted(f.defaults)}"])
    out = {**f.defaults, **raw}
    problems = _check_common_options(out) + f.check_options(out)
    if problems:
        raise FormatError([f"format {fmt!r}: {p}" for p in problems])
    return out


# --- loading -----------------------------------------------------------------------------

def parse_rows(name: str, fmt: str, rows: Iterable[tuple[int, Any]], options: Mapping[str, Any] | None = None, *,
               seed: int | None = None, source: str = "") -> list[BenchItem]:
    """Items from (line number, record) pairs. Raises one ``FormatError`` naming every broken record.

    ``seed`` overrides the option order of ``multiple_choice`` (its ``shuffle_seed`` option).
    """
    f = get_format(fmt)
    o = validate_options(fmt, options)
    allowed = set(COMMON_FIELDS) | set(f.required) | set(f.optional)
    items: list[BenchItem] = []
    problems: list[str] = []
    first_line: dict[str, int] = {}
    for line, row in rows:
        ident = None
        try:
            if not isinstance(row, dict):
                raise _RowError(f"a record must be a JSON object, got {_type_name(row)}")
            ident = native_id(row)
            extra = sorted(set(row) - allowed)
            if extra and o["extra_fields"] == "error":
                raise _RowError(f"unknown field(s) {extra}; fields of format {fmt!r}: {sorted(allowed)} "
                                "(set the option extra_fields: ignore to allow others)")
            if ident in first_line:
                raise _RowError(f"duplicate id (first used on line {first_line[ident]})")
            first_line[ident] = line
            cluster, difficulty, meta = _common(row, ident)
            prompt, source_text, payload, extra_meta = f.parse(row, ident, name, o, seed)
            items.append(BenchItem(
                item_id=f"{name}/{ident}", benchmark=name, cluster=cluster, prompt=prompt, source_text=source_text,
                payload=payload, meta={"format": fmt, **meta, **extra_meta}, difficulty=difficulty,
            ))
        except _RowError as e:
            problems.append(f"line {line}{'' if ident is None else f' (id {ident!r})'}: {e}")
    if not problems and not items:
        problems.append("no records")
    if problems:
        raise FormatError(problems, source)
    return items


def read_jsonl(path: str | os.PathLike[str]) -> list[tuple[int, Any]]:
    """(line number, parsed JSON) of every non-empty line."""
    rows: list[tuple[int, Any]] = []
    problems: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue
            try:
                rows.append((line, json.loads(raw)))
            except ValueError as e:
                problems.append(f"line {line}: not valid JSON ({e})")
    if problems:
        raise FormatError(problems, os.fspath(path))
    return rows


def load_file(name: str, fmt: str, path: str | os.PathLike[str], options: Mapping[str, Any] | None = None, *,
              seed: int | None = None) -> list[BenchItem]:
    """The items of a JSON-lines data file in format ``fmt``."""
    return parse_rows(name, fmt, read_jsonl(path), options, seed=seed, source=os.fspath(path))


# --- inspection without a model ------------------------------------------------------------

def describe(item: BenchItem) -> dict[str, Any]:
    """What a person checking a data file may see of an item: its labels and the shape of its answer, no answer."""
    p = item.payload
    if isinstance(p, ExactAnswer):
        answer = f"{p.kind}" + (f", {len(p.accepted)} accepted" if len(p.accepted) > 1 else "")
    elif isinstance(p, Choice):
        answer = f"one of {p.n} choices"
    elif isinstance(p, CodeTests):
        answer = f"{len(p.inputs)} test(s), " + (f"function {p.entry_point}" if p.entry_point else "stdin/stdout")
    elif isinstance(p, SympyAnswer):
        answer = "expression"
    else:
        answer = type(p).__name__
    return {"id": item.item_id, "cluster": item.cluster, "category": item.meta.get("category"),
            "difficulty": item.meta.get("difficulty"), "release_date": item.meta.get("release_date"),
            "prompt_chars": len(item.prompt), "answer": answer}


def reference_response(item: BenchItem) -> str | None:
    """A response that must score as correct: the data file's own answer, written the way the prompt asks.

    None when the item has no reference (``code_tests`` without a ``solution``).
    """
    p = item.payload
    if isinstance(p, ExactAnswer):
        return f"Answer: {p.written}"
    if isinstance(p, Choice):
        return f"Answer: {p.letter}"
    if isinstance(p, SympyAnswer):
        return f"\\boxed{{{p.expected}}}"
    if isinstance(p, CodeTests):
        return None if p.solution is None else f"```python\n{p.solution.rstrip()}\n```\n"
    return None


@dataclass(frozen=True)
class SelfCheck:
    checked: int
    failed: tuple[str, ...]  # ids of items whose own answer did not score as correct
    skipped: int  # items without a reference, or beyond `limit`


def self_check(items: Sequence[BenchItem], score: Callable[[BenchItem, str | Sequence[str]], Score], *,
               limit: int | None = None) -> SelfCheck:
    """Score every item's own answer with its scorer. A failure means the data or an option is wrong
    (an ``answer_regex`` that does not match 'Answer: ...', a reference solution that fails its tests).

    ``limit`` bounds the number of items checked, for formats whose scorer runs the sandbox.
    """
    checked, failed, skipped = 0, [], 0
    for it in items:
        response = reference_response(it)
        if response is None or (limit is not None and checked >= limit):
            skipped += 1
            continue
        checked += 1
        if not score(it, response).correct:
            failed.append(it.item_id)
    return SelfCheck(checked, tuple(failed), skipped)
