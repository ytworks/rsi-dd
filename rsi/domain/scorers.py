"""Registry of domain scorers (docs/DOMAINS.md).

A domain profile names its scorer by id (``scorer: doc_grounded``); the implementation is code the
operator registered here, so neither the profile nor the model can change how an answer is scored or
what promotion needs. A scorer verifies ONE answer against a task's ``verifier_spec``
deterministically and returns a ``rsi.store.schemas.Verdict`` whose ``flags`` say why it failed
(``wrong_source``, ``asserted_without_evidence``, ``forbidden_tool`` ...).

    from rsi.domain.scorers import SCORERS, register_scorer

    class DocGrounded:
        id, version = "doc_grounded", "1"
        def score(self, verifier_spec, answer, *, attempt_id="", tool_calls=()): ...
        def check_profile(self, profile):   # optional: what this scorer needs of a profile
            return [] if profile.io.answer_contract else ["doc_grounded needs io.answer_contract"]

    register_scorer(DocGrounded())

Where implementations live: the bundled scorers below this registry (registered when this module is
imported) or a module listed in ``rsi.domain.registry.BUILTIN_MODULES``; the operator's in a module
named in ``$RSI_DOMAIN_PLUGINS``. ``rsi.domain.registry.ensure_loaded`` imports those before a profile
is checked. A ``check_profile`` may return problems or raise ``ValueError``.
"""
from __future__ import annotations

import math
import re
import threading
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, Protocol, runtime_checkable

from rsi.store.schemas import Verdict

__all__ = ["SCORERS", "Scorer", "ScorerError", "get_scorer", "register_scorer", "unregister_scorer"]

_ID = re.compile(r"[a-z0-9_]{1,64}\Z")


class ScorerError(ValueError):
    """A scorer that cannot be registered or is not registered."""


@runtime_checkable
class Scorer(Protocol):
    id: str
    version: str

    def score(self, verifier_spec: Mapping[str, Any], answer: str, *, attempt_id: str = "",
              tool_calls: Sequence[Mapping[str, Any]] = ()) -> Verdict:
        """Deterministic verdict of one answer (and, where the domain uses tools, its tool calls)."""
        ...


SCORERS: dict[str, Scorer] = {}
_LOCK = threading.Lock()


def register_scorer(scorer: Scorer, *, replace: bool = False) -> Scorer:
    """Add a scorer under ``scorer.id``. An id already in use is an error unless ``replace``."""
    sid = getattr(scorer, "id", None)
    if not isinstance(sid, str) or not _ID.match(sid):
        raise ScorerError(f"a scorer needs an id of a-z, 0-9 and '_' (at most 64), got {sid!r}")
    if not isinstance(getattr(scorer, "version", None), str) or not scorer.version:
        raise ScorerError(f"scorer {sid!r}: 'version' must be a non-empty string")
    if not callable(getattr(scorer, "score", None)):
        raise ScorerError(f"scorer {sid!r}: 'score' must be callable")
    with _LOCK:
        if sid in SCORERS and SCORERS[sid] is not scorer and not replace:
            raise ScorerError(f"scorer {sid!r} is already registered; pass replace=True to replace it")
        SCORERS[sid] = scorer
    return scorer


def unregister_scorer(sid: str) -> None:
    with _LOCK:
        if SCORERS.pop(sid, None) is None:
            raise ScorerError(f"no scorer {sid!r} is registered")


def get_scorer(sid: str) -> Scorer:
    from rsi.domain.registry import ensure_loaded

    ensure_loaded()
    try:
        return SCORERS[sid]
    except KeyError:
        raise ScorerError(f"unknown scorer {sid!r}; registered: {sorted(SCORERS) or 'none'}") from None


# =====================================================================================================
# Bundled scorers (dev instruction 1/2, step 3): ``doc_grounded`` (knowledge type) and ``struct_schema``
# (procedural type). Deterministic only; no model judges anything. The task families ``doc_qa`` and
# ``struct_transform`` (rsi.curriculum.families) build the ``verifier_spec`` these read.
#
# ``doc_grounded``: the answer gives a value AND cites a source id, the source version and an evidence
#   span (a verbatim quote). It passes iff the value equals the reference after language-aware
#   normalisation (``normalize_value``: NFKC, case, width, spacing for Japanese, digit grouping, simple
#   kanji numerals), the cited source and version are the reference's, the quote occurs in that document
#   version and overlaps the reference evidence span there. When the reference is an abstention (the
#   evidence is insufficient) only an abstention passes: asserting a value fails (``should_abstain``);
#   abstaining on an answerable question fails too (``unwarranted_abstention``).
# ``struct_schema``: the answer's final JSON value must validate against the task's JSON Schema (the
#   profile's; value constraints are schema keywords: enum, minimum, pattern, ...; ``schema_check``) and
#   equal the reference output (computed by the task's reference program in the sandbox when the task
#   was made). When the task fixes a procedure, the tool trace must contain the required calls in order,
#   none of the forbidden ones, no tool outside the allowed set and no rejected call, and replaying the
#   trace on the task's initial state (``rsi.verify.toolsim.RecordStore``) must reach the reference
#   final state. A correct output reached through a forbidden procedure fails.
#
# Flags name failed checks only, never an expected value; ``FLAG_TEXT`` holds the sentences a family's
# ``feedback`` may show.
# =====================================================================================================

import json
import unicodedata
from decimal import Decimal, InvalidOperation

from rsi.domain import schema_check
from rsi.store.schemas import content_hash
from rsi.verify import toolsim


def score_answer(verifier_spec: Mapping[str, Any], answer: str, *, attempt_id: str = "",
                 tool_calls: Sequence[Mapping[str, Any]] = ()) -> Verdict:
    """Verdict of the scorer the spec names (``scorer``). A spec made under another version of that
    scorer (``scorer_version``) is refused: its rules may differ."""
    scorer = get_scorer(str(verifier_spec.get("scorer")))
    if verifier_spec.get("scorer_version") != scorer.version:
        raise ScorerError(f"the task was made for scorer {scorer.id} {verifier_spec.get('scorer_version')!r}, "
                          f"this is {scorer.version!r}")
    return scorer.score(verifier_spec, answer, attempt_id=attempt_id, tool_calls=tool_calls or ())


def _verdict(attempt_id: str, scorer: Any, passed: bool, evidence: Any, flags: Sequence[str]) -> Verdict:
    return Verdict(attempt_id=attempt_id, passed=passed, verifier_id=f"domain.{scorer.id}",
                   verifier_version=scorer.version, evidence_hash=content_hash(evidence),
                   flags=tuple(dict.fromkeys(flags)))


FLAG_TEXT: dict[str, str] = {
    # doc_grounded
    "no_answer": "No answer was found. End with the answer in the required format.",
    "parse_error": "The answer could not be read in the required format.",
    "wrong_answer": "The answer value is wrong.",
    "missing_citation": "The answer must cite the source id, the source version and a verbatim evidence quote.",
    "wrong_source": "The cited source is not the one that answers the question.",
    "wrong_version": "The cited version of the source is not the one that answers the question.",
    "evidence_not_found": "The evidence quote does not occur verbatim in the cited document version.",
    "evidence_mismatch": "The evidence quote is not the passage that supports the answer.",
    "evidence_too_short": "The evidence quote is too short to identify a passage.",
    "evidence_too_long": "The evidence quote is too long; quote only the passage that supports the answer.",
    "should_abstain": "The material given does not contain enough evidence for an answer; the required reply "
                      "was to abstain.",
    "unwarranted_abstention": "The material does contain the answer; do not abstain.",
    # struct_schema
    "schema_violation": "The output does not satisfy the required JSON Schema.",
    "rejected_tool_call": "A tool call was not valid (unknown tool, or missing, unknown or wrongly typed "
                          "arguments).",
    "tool_not_allowed": "A tool outside the allowed set was called.",
    "forbidden_tool": "A tool that this task forbids was called.",
    "missing_required_call": "The required tool calls were not all made, in the required order.",
    "wrong_final_state": "The final state of the records is not the required one.",
    "trace_mismatch": "The recorded tool results do not match a replay of the calls.",
}
PREFIX_TEXT: dict[str, str] = {"forbidden_tool": "The task forbids the tool {}."}


# --- language-aware normalisation --------------------------------------------------------------------

CJK_LANGUAGES = frozenset({"ja", "zh", "ko"})
DEFAULT_ABSTAIN: dict[str, tuple[str, ...]] = {
    "ja": ("保留", "不明", "回答不能", "根拠不足", "判断できない", "わからない"),
    "en": ("unknown", "abstain", "insufficient evidence", "cannot be determined", "not stated"),
}
_EDGE = "「」『』【】〈〉《》()（）[]［］\"'`“”‘’*_ "
_TRAIL = "。．.、，,!！?？:：;；"
_KANJI_DIGITS = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_KANJI_UNITS = {"十": 10, "百": 100, "千": 1000}
_KANJI_NUM = re.compile(r"[〇零一二三四五六七八九十百千]+")
_NUM_UNIT = re.compile(r"^([-+]?\d+(?:\.\d+)?)(.*)$")


def _kanji_to_int(s: str) -> int | None:
    """Value of a simple kanji numeral below 10000 (十五, 二百三, 二〇二六), else None."""
    if all(c in _KANJI_DIGITS for c in s):
        return int("".join(str(_KANJI_DIGITS[c]) for c in s))
    total, digit = 0, None
    for c in s:
        if c in _KANJI_DIGITS:
            if digit is not None:
                return None
            digit = _KANJI_DIGITS[c]
        else:
            total += (1 if digit is None else digit) * _KANJI_UNITS[c]
            digit = None
    return total + (digit or 0)


def normalize_value(value: Any, language: str = "en") -> str:
    """Comparable form of an answer value.

    NFKC (full-width letters and digits, half-width kana), case folded, quotes and brackets at the
    edges and trailing punctuation removed, digit grouping removed (1,000 -> 1000). For Japanese (and
    the other CJK languages) every space is removed, a trailing です / である is dropped and simple
    kanji numerals become digits (十五日 -> 15日); otherwise runs of spaces become one.
    """
    s = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    cjk = language in CJK_LANGUAGES
    for _ in range(3):
        s = s.strip(_EDGE).rstrip(_TRAIL).strip()
        if cjk:
            for tail in ("です", "である", "となります", "になります"):
                if s.endswith(tail) and len(s) > len(tail):
                    s = s[:-len(tail)].rstrip()
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    if cjk:
        s = re.sub(r"\s+", "", s)
        s = _KANJI_NUM.sub(lambda m: str(v) if (v := _kanji_to_int(m.group())) is not None else m.group(), s)
    else:
        s = re.sub(r"\s+", " ", s)
    return s


def values_match(answer: Any, reference: Any, language: str = "en") -> bool:
    """Equal after normalisation, or the same number with the same unit (5.0日 == 5日)."""
    a, b = normalize_value(answer, language), normalize_value(reference, language)
    if not a or not b:
        return False
    if a == b:
        return True
    ma, mb = _NUM_UNIT.match(a), _NUM_UNIT.match(b)
    if ma and mb and ma.group(2).strip() == mb.group(2).strip():
        try:
            return Decimal(ma.group(1)) == Decimal(mb.group(1))
        except InvalidOperation:
            return False
    return False


def abstain_tokens(language: str, configured: Any = None) -> tuple[str, ...]:
    """The profile's abstention words (``io.abstain``: a word or a list) else the language's default."""
    if isinstance(configured, str) and configured.strip():
        return (configured.strip(),)
    if isinstance(configured, (list, tuple)) and any(isinstance(t, str) and t.strip() for t in configured):
        return tuple(t.strip() for t in configured if isinstance(t, str) and t.strip())
    return DEFAULT_ABSTAIN.get(language, DEFAULT_ABSTAIN["en"])


def is_abstention(answer: Any, tokens: Sequence[str], language: str = "en") -> bool:
    """True if the answer is one of the abstention words, alone or followed by a non-word character."""
    a = normalize_value(answer, language)
    for t in tokens:
        n = normalize_value(t, language)
        if n and (a == n or (a.startswith(n) and not a[len(n):len(n) + 1].isalnum())):
            return True
    return False


# --- locating a quote in a document -------------------------------------------------------------------

def _norm_map(text: str) -> tuple[str, list[int]]:
    """``text`` NFKC-normalised, case folded and without whitespace, with each char's original index."""
    chars: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).casefold():
            if not c.isspace():
                chars.append(c)
                idx.append(i)
    return "".join(chars), idx


def normalized_length(text: str) -> int:
    return len(_norm_map(text)[0])


def find_spans(document: str, quote: str, *, max_hits: int = 50) -> list[tuple[int, int]]:
    """Every place where ``quote`` occurs in ``document`` as ``[start, end)`` offsets of the original
    text. The match ignores whitespace, width and case (NFKC); nothing else is fuzzy."""
    q = _norm_map(quote.strip().strip("「」『』\"“”'"))[0]
    if not q:
        return []
    doc, idx = _norm_map(document)
    out: list[tuple[int, int]] = []
    i = doc.find(q)
    while i >= 0 and len(out) < max_hits:
        out.append((idx[i], idx[i + len(q) - 1] + 1))
        i = doc.find(q, i + 1)
    return out


# --- parsing answers -------------------------------------------------------------------------------------

_KEYS = {
    "value": ("answer", "value", "回答", "答え", "値"),
    "source_id": ("source_id", "source", "document", "doc_id", "出典id", "出典", "資料id", "資料"),
    "version": ("version", "source_version", "版", "バージョン", "改版"),
    "evidence": ("evidence", "quote", "span", "根拠", "引用", "根拠箇所"),
}
_LINE = re.compile(r"^[\s*#>-]*([^:：]{1,20}?)\s*\**\s*[:：]\s*(.*)$")
_OPEN = re.compile(r"[\[{]")


def _decode_values(text: str, max_failures: int = 400) -> list[Any]:
    """Top-level JSON objects and arrays in ``text`` (fenced or bare), in order."""
    if len(text) > 400_000:
        return []
    out: list[Any] = []
    dec = json.JSONDecoder()
    i = failures = 0
    while failures <= max_failures:
        m = _OPEN.search(text, i)
        if m is None:
            break
        try:
            obj, end = dec.raw_decode(text, m.start())
        except (ValueError, RecursionError):
            failures += 1
            i = m.start() + 1
            continue
        out.append(obj)
        i = end
    return out


def _pick(obj: Mapping[str, Any], names: Sequence[str]) -> Any:
    low = {str(k).strip().casefold(): v for k, v in obj.items()}
    for n in names:
        if n.casefold() in low:
            return low[n.casefold()]
    return None


def parse_citation(text: str) -> dict[str, str | None] | None:
    """``{"value", "source_id", "version", "evidence"}`` of a knowledge answer, else None.

    The last JSON object with an answer key wins; otherwise labelled lines (``回答: ...``, ``出典: ...``,
    ``版: ...``, ``根拠: ...`` or ``Answer:`` / ``Source:`` / ``Version:`` / ``Evidence:``), the last of each.
    """
    def as_text(v: Any) -> str | None:
        if v is None or isinstance(v, (dict, list)):
            return None
        s = str(v).strip()
        return s or None

    tail = text[-40_000:]
    for obj in reversed([o for o in _decode_values(tail) if isinstance(o, dict)]):
        if _pick(obj, _KEYS["value"]) is not None:
            return {k: as_text(_pick(obj, names)) for k, names in _KEYS.items()}
    found: dict[str, str | None] = {}
    for raw in tail.splitlines():
        for seg in re.split(r"\s+[|｜]\s*|\s*[|｜]\s+", raw):      # 回答: … | 出典: … | 根拠: …
            m = _LINE.match(seg)
            if not m:
                continue
            label = m.group(1).strip().strip("*").strip().casefold()
            for k, names in _KEYS.items():
                if label in {n.casefold() for n in names}:
                    found[k] = m.group(2).strip().strip("*`").strip() or None
    if not found.get("value"):
        return None
    out = {k: found.get(k) for k in _KEYS}
    if out["source_id"] and not out["version"]:                  # 出典: proc-001 第2版
        m = _SOURCE_VERSION.match(out["source_id"])
        if m:
            out["source_id"], out["version"] = m.group("id").strip(), next(g for g in m.group("a", "b", "c") if g)
    return out


_SOURCE_VERSION = re.compile(
    r"^(?P<id>.+?)[\s　]*(?:第\s*(?P<a>[^第版\s]+)\s*版|[（(]\s*(?:版|version|ver\.?|v)\s*[:：]?\s*(?P<b>[^)）\s]+)\s*[)）]"
    r"|\s(?:version|ver\.?|rev\.?|v)\s*(?P<c>\S+))\s*$", re.IGNORECASE)
_VERSION_EDGE = re.compile(r"^(?:第|版|version|ver\.?|revision|rev\.?|v)\s*|\s*(?:版|版目)$", re.IGNORECASE)


def normalize_version(version: Any, language: str = "en") -> str:
    """A version label without its dressing: 第2版 / 版2 / v2 / version 2 -> 2."""
    s = normalize_value(version, language)
    for _ in range(2):
        s = _VERSION_EDGE.sub("", s).strip()
    return s


def parse_json_answer(text: str) -> tuple[bool, Any]:
    """``(True, value)`` for the answer's final JSON value: the last fenced ``json`` (or untagged) block
    that parses, else the last top-level JSON object or array in the text."""
    blocks = re.findall(r"```[ \t]*(json|)[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for _, body in reversed(blocks):
        try:
            return True, json.loads(body)
        except (ValueError, RecursionError):
            continue
    values = _decode_values(text[-200_000:])
    if values:
        return True, values[-1]
    return False, None


def json_equal(a: Any, b: Any, float_tol: float = 0.0) -> bool:
    """Equality of JSON values: objects regardless of key order, arrays in order, numbers by value
    (1 == 1.0; within ``float_tol`` relative/absolute when > 0), booleans only equal booleans, strings
    exactly."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(a) in (int, float) and type(b) in (int, float):
        if any(isinstance(x, float) and not math.isfinite(x) for x in (a, b, float_tol)):
            return False
        if float_tol > 0:
            # Both the difference and the scale can overflow a binary float.
            x, y = Fraction(a), Fraction(b)
            return abs(x - y) <= Fraction(float_tol) * max(1, abs(x), abs(y))
        return a == b
    if type(a) is dict and type(b) is dict:
        return a.keys() == b.keys() and all(json_equal(a[k], b[k], float_tol) for k in a)
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(json_equal(x, y, float_tol) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


# --- tool traces ---------------------------------------------------------------------------------------------

def _call_args(record: Mapping[str, Any]) -> Any:
    args = record.get("arguments")
    if isinstance(args, str):
        try:
            return json.loads(args) if args.strip() else {}
        except (ValueError, RecursionError):
            return None
    return {} if args is None else args


def replay_trace(initial: Mapping[str, Any], allowed: Sequence[str],
                 tool_calls: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], bool]:
    """``(final state, consistent)`` of replaying a recorded trace on a fresh ``RecordStore``. Calls
    recorded as rejected never reached the store and are skipped; ``consistent`` is False when a
    replayed call's status differs from the recorded one."""
    store = toolsim.RecordStore(dict(initial), allowed=tuple(allowed))
    consistent = True
    for rec in tool_calls:
        if rec.get("status") == "rejected":
            continue
        if store.call(rec.get("name"), _call_args(rec)).status != rec.get("status"):
            consistent = False
    return store.state(), consistent


def has_subsequence(names: Sequence[str], required: Sequence[str]) -> bool:
    """True if ``required`` occurs in ``names`` in order (not necessarily adjacent)."""
    it = iter(names)
    return all(any(n == r for n in it) for r in required)


# --- the two scorers ---------------------------------------------------------------------------------------------

class DocGroundedScorer:
    """Knowledge answers: value + source id + version + evidence span; an abstention when evidence is missing.

    ``verifier_spec`` keys read: ``language``, ``abstain`` (words), ``answerable``, ``reference``
    (``value``, ``source_id``, ``source_version``, ``span`` = [start, end) in ``document``) and
    ``document`` (the text of the cited document version, or the part of it the task stores).
    """
    id = "doc_grounded"
    version = "1.1.0"
    task_type = "knowledge"
    min_evidence_chars = 4
    max_evidence_factor = 2.5    # a quote may be at most this many times the reference span (normalised) ...
    max_evidence_extra = 40      # ... or the reference span plus this many characters, whichever is longer

    def check_profile(self, profile: Any) -> list[str]:
        get = (lambda o, k: o.get(k)) if isinstance(profile, Mapping) else (lambda o, k: getattr(o, k, None))
        out = [] if get(profile, "language") else ["doc_grounded needs the profile's language (answer normalisation)"]
        io = get(profile, "io")
        contract = (io.get("answer_contract") if isinstance(io, Mapping) else getattr(io, "answer_contract", "")) or ""
        low = contract.casefold()
        if contract and not (any(n.casefold() in low for n in _KEYS["value"])
                             and any(n.casefold() in low for n in _KEYS["source_id"])):
            out.append("doc_grounded reads answers as JSON or labelled parts (回答 / 出典 / 版 / 根拠, answer / "
                       "source / version / evidence); io.answer_contract names no answer and source label")
        return out

    def score(self, verifier_spec: Mapping[str, Any], answer: str, *, attempt_id: str = "",
              tool_calls: Sequence[Mapping[str, Any]] = ()) -> Verdict:
        spec = verifier_spec
        lang = str(spec.get("language") or "en")
        tokens = tuple(spec.get("abstain") or abstain_tokens(lang))
        parsed = parse_citation(answer or "")
        evidence: dict[str, Any] = {"spec": content_hash(dict(spec)), "answer": parsed}
        if parsed is None or not parsed.get("value"):
            return _verdict(attempt_id, self, False, evidence, ["no_answer"])
        value = parsed["value"] or ""
        abstained = is_abstention(value, tokens, lang)
        if not spec.get("answerable", True):
            return _verdict(attempt_id, self, abstained, evidence, [] if abstained else ["should_abstain"])
        if abstained:
            return _verdict(attempt_id, self, False, evidence, ["unwarranted_abstention"])
        ref = spec["reference"]
        flags: list[str] = []
        if not values_match(value, ref["value"], lang):
            flags.append("wrong_answer")
        sid, ver, quote = parsed.get("source_id"), parsed.get("version"), parsed.get("evidence")
        if not sid or not ver or not quote:
            flags.append("missing_citation")
        elif normalize_value(sid, lang) not in {normalize_value(x, lang)
                                                for x in [ref["source_id"], *(ref.get("source_aliases") or ())]}:
            flags.append("wrong_source")
        elif normalize_version(ver, lang) != normalize_version(ref["source_version"], lang):
            flags.append("wrong_version")
        else:
            flags += self.evidence_flags(spec, quote, evidence)
        return _verdict(attempt_id, self, not flags, evidence, flags)

    def evidence_flags(self, spec: Mapping[str, Any], quote: str, evidence: dict[str, Any]) -> list[str]:
        doc = spec["document"]
        start, end = spec["reference"]["span"]
        q_len, ref_len = normalized_length(quote), normalized_length(doc[start:end])
        if q_len < self.min_evidence_chars:
            return ["evidence_too_short"]
        if q_len > max(self.max_evidence_factor * ref_len, ref_len + self.max_evidence_extra):
            return ["evidence_too_long"]
        spans = find_spans(doc, quote)
        evidence["spans"] = spans
        if not spans:
            return ["evidence_not_found"]
        # A quote from the next sentence may start with this one's punctuation.
        # Count only letters/numbers in the shared span. When the reference
        # states the answer literally, the citation must include it as well.
        def words(text: str) -> str:
            return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())

        ref = words(doc[start:end])
        value = words(str(spec["reference"]["value"]))
        overlaps = (words(doc[max(s, start):min(e, end)]) for s, e in spans if s < end and e > start)
        if not ref or not any(len(part) >= min(self.min_evidence_chars, len(ref))
                              and (value not in ref or value in part) for part in overlaps):
            return ["evidence_mismatch"]
        return []


class StructSchemaScorer:
    """Procedural answers: a JSON value that satisfies the schema and equals the reference output; with a
    fixed procedure also the tool trace (order, forbidden, allowed, no rejected call) and the final state.

    ``verifier_spec`` keys read: ``schema``, ``expected``, ``float_tol`` (optional) and ``procedure``
    (None, or ``initial_state``, ``allowed``, ``required_sequence``, ``forbidden``, ``expected_state``).
    """
    id = "struct_schema"
    version = "1.1.0"
    task_type = "procedural"

    def check_profile(self, profile: Any) -> list[str]:
        io = profile.get("io") if isinstance(profile, Mapping) else getattr(profile, "io", None)
        ref = io.get("output_schema") if isinstance(io, Mapping) else getattr(io, "output_schema", None)
        return [] if ref else ["struct_schema needs io.output_schema"]

    def score(self, verifier_spec: Mapping[str, Any], answer: str, *, attempt_id: str = "",
              tool_calls: Sequence[Mapping[str, Any]] = ()) -> Verdict:
        spec = verifier_spec
        flags: list[str] = []
        evidence: dict[str, Any] = {"spec": content_hash(dict(spec))}
        if spec.get("procedure"):
            flags += self.trace_flags(spec["procedure"], tool_calls or (), evidence)
        ok, value = parse_json_answer(answer or "")
        evidence["answer"] = content_hash(value) if ok else None
        if not ok:
            flags.append("no_answer" if not (answer or "").strip() else "parse_error")
            return _verdict(attempt_id, self, False, evidence, flags)
        problems = schema_check.validate(value, spec["schema"])
        evidence["schema_problems"] = problems[:20]
        if problems:
            flags.append("schema_violation")
        if not json_equal(value, spec["expected"], float(spec.get("float_tol") or 0.0)):
            flags.append("wrong_answer")
        return _verdict(attempt_id, self, not flags, evidence, flags)

    def trace_flags(self, proc: Mapping[str, Any], tool_calls: Sequence[Mapping[str, Any]],
                    evidence: dict[str, Any]) -> list[str]:
        flags: list[str] = []
        names = [str(c.get("name")) for c in tool_calls]
        evidence["calls"] = [[n, str(c.get("status"))] for n, c in zip(names, tool_calls)]
        allowed = list(proc.get("allowed") or ())
        if any(c.get("status") == "rejected" for c in tool_calls):
            flags.append("rejected_tool_call")
        if any(n not in allowed for n in names):
            flags.append("tool_not_allowed")
        used = [f for f in proc.get("forbidden") or () if f in names]
        if used:
            flags += ["forbidden_tool", *(f"forbidden_tool:{f}" for f in used)]
        ok_names = [n for n, c in zip(names, tool_calls) if c.get("status") == "ok"]
        if not has_subsequence(ok_names, list(proc.get("required_sequence") or ())):
            flags.append("missing_required_call")
        state, consistent = replay_trace(proc.get("initial_state") or {}, allowed, tool_calls)
        evidence["final_state"] = content_hash(state)
        if not consistent:
            flags.append("trace_mismatch")
        if not json_equal(state, proc["expected_state"]):
            flags.append("wrong_final_state")
        return flags


register_scorer(DocGroundedScorer(), replace=True)
register_scorer(StructSchemaScorer(), replace=True)
