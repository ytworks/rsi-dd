"""Rule-based failure taxonomy (docs/PLAN.md §4.2).

A failed attempt gets one primary class and every class whose rule fired:

    repetition_loop     the output repeats itself (token n-grams; see `repetition`)
    truncated           the output reached the token cap (or the server said "length")
    tool_call_failure   a tool call was malformed, failed or the tool budget ran out
    timeout             running the answer exceeded a time limit
    policy_violation    forbidden imports / names, interference with the harness
    runtime_error       the answer raised, crashed or was killed; `detail` is the error class
    format_violation    the answer could not be read in the required format
    wrong_answer        the answer was read and checked, and is wrong
    other               the verifier failed it with flags none of the rules know

The inputs are the verifier's flags and attempt metadata (token count, cap, finish reason,
tool calls, the text itself). What the model says about its own answer is never interpreted:
the text is only measured for repetition. The primary class is the first that fired in the
order above, i.e. the earliest cause: an answer that loops until the cap is a loop, not a
truncation, and a truncated answer was never checked, so it is not "wrong".
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

REPETITION_LOOP = "repetition_loop"
TRUNCATED = "truncated"
TOOL_CALL_FAILURE = "tool_call_failure"
TIMEOUT = "timeout"
POLICY_VIOLATION = "policy_violation"
RUNTIME_ERROR = "runtime_error"
FORMAT_VIOLATION = "format_violation"
WRONG_ANSWER = "wrong_answer"
OTHER = "other"

# Priority order of the primary class.
CLASSES: tuple[str, ...] = (REPETITION_LOOP, TRUNCATED, TOOL_CALL_FAILURE, TIMEOUT, POLICY_VIOLATION,
                            RUNTIME_ERROR, FORMAT_VIOLATION, WRONG_ANSWER, OTHER)

# Flags of the verifiers in rsi.verify and rsi.curriculum (exact names, or the part before ":").
_TIMEOUT_FLAGS = frozenset({"timeout", "wall_timeout", "cpu_limit"})
_POLICY_FLAGS = frozenset({"forbidden_import", "forbidden_name", "forbidden_attr", "protocol_violation",
                           "tampering", "hash_mismatch"})
_RUNTIME_FLAGS = frozenset({"runtime_error", "load_error", "sandbox_crash", "worker_crash", "nondeterministic",
                            "division_by_zero", "type_error", "memory_limit", "output_limit", "killed"})
_FORMAT_FLAGS = frozenset({"parse_error", "no_code", "no_answer", "syntax_error", "unsupported_output_type",
                           "malformed_assignment", "unknown_variable", "missing_variable", "code_too_long",
                           "program_too_long", "invalid_input", "unpresentable_input", "unpresentable_output"})
_WRONG_FLAGS = frozenset({"wrong_answer", "constraint_violated", "undecided", "unknown"})

# Fallback for flags of verifiers written later: the first matching word decides.
_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (TOOL_CALL_FAILURE, ("tool",)),
    (TIMEOUT, ("timeout", "timed_out", "time_limit")),
    (POLICY_VIOLATION, ("forbidden", "tamper", "violation")),
    (FORMAT_VIOLATION, ("parse", "syntax", "format", "malformed", "missing", "unparsable", "no_")),
    (RUNTIME_ERROR, ("error", "crash", "exception", "killed", "limit")),
    (WRONG_ANSWER, ("wrong", "mismatch", "incorrect", "violated", "failed", "unequal")),
)


def flag_class(flag: str) -> tuple[str, str]:
    """(class, detail) of one verifier flag. The detail names the specific error where the flag has one."""
    if flag == "truncated":
        return TRUNCATED, ""
    head, _, tail = flag.partition(":")
    if head == "killed":  # killed:<wall_timeout | cpu_limit | memory_limit | output_limit | signal:NAME>
        return (TIMEOUT, tail) if tail in _TIMEOUT_FLAGS else (RUNTIME_ERROR, tail or "killed")
    if "tool" in head:
        return TOOL_CALL_FAILURE, flag
    if head in _TIMEOUT_FLAGS:
        return TIMEOUT, head
    if head in _POLICY_FLAGS:
        return POLICY_VIOLATION, flag
    if head in _RUNTIME_FLAGS:
        return RUNTIME_ERROR, tail or head  # "runtime_error:ZeroDivisionError" -> the exception class
    if head in _FORMAT_FLAGS:
        return FORMAT_VIOLATION, head
    if head in _WRONG_FLAGS:
        return WRONG_ANSWER, ""
    for cls, words in _WORDS:
        if any(w in head for w in words):
            return cls, flag
    return OTHER, flag


# --- repetition ----------------------------------------------------------------

_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class RepetitionConfig:
    ngram: int = 4               # size of the word n-grams
    min_ngrams: int = 100        # texts with fewer n-grams are never a loop by the duplicate rule
    max_duplicate_ratio: float = 0.5   # share of n-grams that repeat an earlier one, at or above which it is a loop
    max_period: int = 64         # longest period (in words) looked for at the end of the text
    min_repeats: int = 3         # the tail must hold this many full periods ...
    min_tail: int = 24           # ... and span at least this many words
    max_words: int = 200_000     # only the last words are examined (bounds the cost)


@dataclass(frozen=True)
class Repetition:
    n_words: int
    duplicate_ratio: float       # 1 - distinct n-grams / n-grams (0 when the text is too short)
    tail_period: int             # period of the repeating tail in words, 0 if none
    tail_repeats: float          # how many periods the tail holds
    is_loop: bool


def repetition(text: str, config: RepetitionConfig = RepetitionConfig()) -> Repetition:
    """Measure repetition in `text` by word n-grams and by a periodic tail.

    Two rules, either one makes it a loop: (1) at least `max_duplicate_ratio` of the n-grams
    repeat an earlier n-gram (the model went round in circles somewhere); (2) the text ends in
    a block that repeats with a period of up to `max_period` words at least `min_repeats` times
    over at least `min_tail` words (the model was stuck when the output ended).
    """
    words = _WORD.findall(text)[-config.max_words:]
    n = len(words)
    ratio = 0.0
    total = n - config.ngram + 1
    if total >= config.min_ngrams:
        grams = Counter(tuple(words[i:i + config.ngram]) for i in range(total))
        ratio = 1.0 - len(grams) / total
    period, repeats = 0, 0.0
    for p in range(1, min(config.max_period, n // config.min_repeats) + 1):
        i = n - 1
        while i - p >= 0 and words[i] == words[i - p]:
            i -= 1
        span = (n - 1 - i) + p  # words covered by the periodic tail
        if span >= p * config.min_repeats and span >= config.min_tail:
            period, repeats = p, span / p
            break
    return Repetition(n, round(ratio, 6), period, round(repeats, 3),
                      (total >= config.min_ngrams and ratio >= config.max_duplicate_ratio) or period > 0)


# --- classification ------------------------------------------------------------

@dataclass(frozen=True)
class Failure:
    primary: str
    classes: tuple[str, ...]     # every class whose rule fired, in priority order
    detail: str = ""             # error class / forbidden name / tool flag of the primary class, when known


def classify(*, passed: bool, flags: Sequence[str], out_tokens: int, max_tokens: int,
             text: str = "", reasoning: str = "", reasoning_loop: bool = False,
             finish_reason: str | None = None, tool_calls: Sequence[object] = (), max_tool_calls: int = 0,
             config: RepetitionConfig = RepetitionConfig()) -> Failure | None:
    """Class of one attempt, or None if it passed. Pure rules; see the module docstring.

    `text` is the answer and `reasoning` the thinking text that came with it; both are only
    measured for repetition. `reasoning_loop` passes that measurement in when the caller has
    made it already (the thinking text can be large and is stored apart from the attempt).
    """
    if passed:
        return None
    fired: dict[str, str] = {}
    if (reasoning_loop or repetition(text, config).is_loop
            or (reasoning and repetition(reasoning, config).is_loop)):
        fired[REPETITION_LOOP] = ""
    if out_tokens >= max_tokens or finish_reason == "length" or "truncated" in flags:
        fired[TRUNCATED] = ""
    if finish_reason == "tool_calls" or (max_tool_calls and len(tool_calls) > max_tool_calls):
        fired[TOOL_CALL_FAILURE] = "tool_budget"  # the conversation ended while the model still asked for a tool
    for flag in flags:
        cls, detail = flag_class(flag)
        if cls != TRUNCATED and (cls not in fired or not fired[cls]):
            fired[cls] = detail
    if not fired:
        fired[OTHER] = ""
    order = tuple(c for c in CLASSES if c in fired)
    return Failure(order[0], order, fired[order[0]])


def tally(failures: Iterable[Failure]) -> dict[str, int]:
    """Count of primary classes, every class present (0 if none), in priority order."""
    counts = Counter(f.primary for f in failures)
    return {c: counts.get(c, 0) for c in CLASSES}
