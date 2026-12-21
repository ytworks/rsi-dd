"""Validate a sampled Inkling turn independently of MedChem answer scoring."""

from __future__ import annotations

import json
import math
import operator
import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from rsi.train.data import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
)

# Consume complete numeric literals. A comma followed by a digit is part
# of the number, never punctuation after a shorter claimed measurement.
EVIDENCE_VERSION = 7
_NUMBER_BODY = (
    r"(?:(?:\d{1,3}(?:,\d{3}){1,8}|\d{1,25})(?:\.\d{0,25})?|\.\d{1,25})"
    r"(?:[eE][+−-]?\d{1,3})?"
)
_NUMBER = _NUMBER_BODY + r"(?!\w|[.,]\d|,\s+\d|\.[eE][+−-]?\d)"
_ATTACHED_NUMBER = re.compile(_NUMBER_BODY)
_LINK = r"(?::|≈|≃|~=|~|\bis\b|\bshould\s+be\b|\bmust\s+be\b)\s*(?=[+−(.-]|\d)"
_LABEL = rf"\b(?:E(\d{{1,2}})\s+)?([A-H])\s*(?:=\s*|(?i:{_LINK}))"
# Keep _LABEL frozen for replay. A grammatical assertion must have a
# numerical object. In particular, "A is likely closer to C" has none.
_VERB = r"(?:measured|reported|recorded|observed|given|stated|estimated|expressed|listed|shown|found)"
_VALUE = (
    r"(?:(?:an?|the)\s+)?(?:(?:measured|recorded|observed|reported)\s+)?"
    r"(?:value|measurement|reading|concentration|activity|potency|[A-Z]+\d+)"
)
_FEATURE = r"heavy atoms?|non-hydrogen atoms?|nitrogens?|oxygens?|halogens?"
_ASSERT = (
    r"(?:(?:is|was|has\s+been|had\s+been)\s+)?"
    rf"(?:{_VERB}\s+(?:(?:to\s+be|at|as|of)\s+)?|"
    rf"(?:has|had|shows?|showed|gave|gives?)\s+{_VALUE}\s+(?:of|at|=)\s+|"
    rf"(?:has|had|shows?|showed|gives?)\s+(?!\d+\s+(?:{_FEATURE})\b)|"
    r"(?:is|was|equals?|reads?|returned|yielded|gave|scored|to\s+be)\s+)"
    r"(?:(?:exactly|about|approximately|roughly|around)\s+)?(?=[+−(.-]|\d)"
)
_ASSIGN = rf"(?:=\s*|(?i:{_LINK}|{_ASSERT}))"
_READING = (
    rf"\b(?:E(\d{{1,2}})\s+)?([A-H])\b"
    rf"(?:(?:['’]s)?\s+(?i:{_VALUE}))?\s*{_ASSIGN}"
)
_DIFFERENCE = rf"\b([A-H])\s*[-−]\s*([A-H])\b\s*{_ASSIGN}"
_CONCLUSION = (
    r'(?i:("value"|\b(?:predicted\s+value|final\s+(?:value|answer)|prediction|'
    r"(?:(?:my|our|the)\s+)?(?:(?:best|final|most\s+suitable)\s+)?(?:estimate|prediction)))"
    rf"\s*(?:=\s*(?=[+−(.-]|\d)|{_LINK}))"
)
_MEASUREMENT_START = re.compile(rf"{_READING}|{_DIFFERENCE}|{_CONCLUSION}")
# Scan a whole run once, including line breaks and arbitrary indentation.
# An E starts an evidence ID or label unless it belongs to an exponent.
_MATH_ATOM = r"(?:[\d,\s.*/×÷^()+−-]|(?<=[\d.])[eE](?=[+−-]?\d))"
_MATH = _MATH_ATOM + "+"
_EQUATION = re.compile(_MATH + "(?==)")
_EXPRESSION_RUN = re.compile(rf"(?:{_MATH_ATOM}|=)+")
_CLAIM = re.compile(
    _MEASUREMENT_START.pattern + rf"|(?<![\w.,])(?=[+−(-]|\d|\.\d){_MATH}"
)
_ORDER = re.compile(r"(?=\b([A-H])\s*([<>])\s*([A-H])\b)")
_CHAIN = re.compile(r"\b[A-H](?:\s*[<>]\s*[A-H]\b)+")
_LIST = re.compile(r'"(order|selected)"\s*:\s*(?=\[)')
_COUNT = re.compile(rf"\b([A-H])\s+has\s+(\d{{1,4}})\s+({_FEATURE})\b")
_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "−": operator.sub,
    "*": operator.mul,
    "×": operator.mul,
    "/": operator.truediv,
    "÷": operator.truediv,
}
_TOKEN = re.compile(rf"{_NUMBER}|\*\*|[=+*/×÷−^()-]")
_PRIORITY = {"+": 1, "-": 1, "−": 1, "*": 2, "×": 2, "/": 2, "÷": 2, "^": 4, "**": 4}
_SPACE = re.compile(r"\s*")
_SPLIT_NUMBER = re.compile(r",\s*\d|[eE]\s*[+−-]?\s*\d(?!\d*\s+[A-H]\s*=)")
# The recorded unit is an opaque assay literal. The grammar below describes
# how it can be bound to a value, never a list of known or forbidden units.
_UNIT_WORD = re.compile(
    r"\b(?:units?|(?:(?:measurement|reported|assay)\s+)?scale(?=\s*(?:[=:]|is\b|was\b)))\b",
    re.IGNORECASE,
)
_UNIT_DECLARATION = re.compile(
    rf"""(?:the\s+)?(?:(?:specified|reported|recorded|measurement|assay)\s+)?{_UNIT_WORD.pattern}["']?\s*(?:(?:for (?:this|the) assay|here)\s+)?"""
    r"(?:=|:|(?:is|are|was|were|of)\b)\s*",
    re.IGNORECASE,
)
_UNIT_LINK = re.compile(
    r"(?:(?:which|this|that)\s+(?:is|was)\s+)?"
    r"(?:as\s+)?(?:(?:measured|reported|expressed|recorded|given|stated)\s+)?"
    r"(?:in|as)\s+(?:units?\s+of\s+)?",
    re.IGNORECASE,
)
# Detached unit statements are scoped to the entire assay. Match the
# relation, not a vocabulary of units. Check the object against the source.
_UNIT_RELATION = re.compile(
    rf"\b(?:{_VERB}\s+(?:in|as)|(?:is|are|was|were)\s+in|"
    r"(?:table|data|assay|measurements?|values?|readings?|results?|endpoint|scale|figures?|numbers?|[a-z]+\d+)\s+"
    r"(?:uses?|used|in|reports?\s+in)|(?:uses?|using)\s+units?\s+of)\s+",
    re.IGNORECASE,
)
_DETACHED = re.compile(
    rf"(?:(?:the|this|these|all|our|reported|given)\s+){{0,3}}"
    rf"(?:(?:table|assay|data|readings?|values?|measurements?|results?|[a-z]+\d+)\s+"
    rf"(?:(?:is|are|was|were)\s+)?)?{_UNIT_RELATION.pattern}",
    re.IGNORECASE,
)
_IN_CLAUSE = re.compile(r"(?:^|(?<=[.!?;\n]))[ \t]*(?:in|using)\s+", re.IGNORECASE)
_LOCATION = re.compile(
    r"(?:(?:this|that|the|our|a|an)\s+)?(?:(?:recorded|given|same|source|supplied|provided|original)\s+)?"
    r"(?:table|series|data|dataset|assay|question|prompt|figure|image|example|case|panel|context|reference)\b",
    re.IGNORECASE,
)
_NUMBER_START = re.compile(r"[+−-]?(?:\d|\.\d)")
# An otherwise unbound number can still carry an explicit dimension. This
# recognizes notation only, never converts it or awards evidence for it.
_UNIT_NAME = r"\b(?:pico|nano|micro|milli|centi|deci|kilo)?(?:molar|moles?|grams?|lit(?:er|re)s?)\b"
_DIMENSION = re.compile(
    rf"(?:[%µμ]|[a-zA-Z]+[/·]|[a-z]*[A-Z](?!\w)|[fpnumcdk]?(?:g|l|mol)\b|(?i:{_UNIT_NAME}))"
)
_RECORDED = re.compile(r"Same assay\. Recorded (.*?) \((.+?)\): (.+)\.")
_LABELED_UNIT = re.compile(r"\b[A-H]\s*(\([^()\n]+\)|\[[^\[\]\n]+\])\s*[:=]")
# A leading annotation can be an assay header or an introductory phrase.
# It is checked independently of the numeric suffix. Separate assertions
# are never included in a unit, even when separated by just a newline.
_PREFIX_LINK = re.compile(r"\b(?:in|as|using)\s+", re.IGNORECASE)
_ARTICLE = re.compile(r"(?:this|that|the|a|an|our|my)\s+", re.IGNORECASE)
_STATEMENT_BREAK = re.compile(r"(?:;\s*|\n+|\.\s+)")
_HEADER = re.compile(
    r"(?i:(?:the\s+)?(?:data|assay|observations?|measurements?|readings?|values?|recorded|observed|therefore|so|then|first|next|finally))"
)
_NEXT_CLAIM = re.compile(
    rf"{_MEASUREMENT_START.pattern}|{_COUNT.pattern}|{_ORDER.pattern}"
    r'|(?i:["\']?above["\']?\s*[:=]\s*(?:true|false)\b)|' + _LIST.pattern
)
# Ordinary prose is not itself evidence. It must not introduce a second
# unit or hide a numerical continuation. Other assertions are scanned
# independently, including those after a count or after the last value.
_PROSE = re.compile(r"[A-Za-z ,'\t-]+")
_PROSE_START = re.compile(
    r"(?:[A-I]|(?i:we|it|they|this|these|those|that|the|which|who|from|according|based|"
    r"using|given|because|since|as|in|although|compare|consider|assuming|with|for|by|per))\b"
)
_UNIT_CUE = re.compile(
    rf"(?i:{_UNIT_NAME}|\b(?:units?|or|per|versus)\b|{_PREFIX_LINK.pattern}(?!{_LOCATION.pattern}))|[a-z][A-Z]"
)
_SEPARATOR = re.compile(r"""[\s,;:!?.\]}{"']*""")
_JOIN = re.compile(
    r"(?i:(?:and|but|so|therefore|whereas|while|then|similarly|thus)\b)[,\s]*"
)
_AS_RECORDED = re.compile(
    r"as\s+(?:(?:recorded|reported|measured|observed|shown|given|provided|expected)\b|(?=in\s+the\b))",
    re.IGNORECASE,
)
_SOURCE = re.compile(r"from (?:student|teacher|historical|specialist)\b", re.IGNORECASE)
_LOCAL_SEPARATOR = re.compile(r"[ \t]*(?:,[ \t]*)?")
_CITATION = re.compile(
    rf"(?:(?:as\s+)?{_VERB}\s+(?:in|at|by)|according\s+to|from|per|based\s+on)"
    r"\s+((?:row\s+)?E(\d{1,2}))\b",
    re.IGNORECASE,
)
_WORDS = re.compile(
    r"x(?=\d)|(?:x|plus|minus|times|multiplied|divided|mod|over|to the power)\b"
    r"|\w+\s*\(",
    re.IGNORECASE,
)
_SUPER = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "+-0123456789")
# Internal marker for a sign that was inside a styled numeric fragment.
# Resolve it only after adjacent/nested wrappers have all been stripped.
_SIGN = "\x00"
_EMPHASIS = re.compile(r"(?<![\w)*])(\*\*|__|`)(?=\S)([^\n]{1,256}?)(?<!\s)\1(?!\w)")
_V3_BOX = re.compile(r"\\+(?:boxed|fbox|mathbf|textbf|mathrm)\s*\{([^{}\n]{1,256})\}")
_STYLE = r"\\+(?:display|text|script|scriptscript)style(?![a-zA-Z])"
_BOX = re.compile(
    r"(?:\\+(?:boxed|fbox|mbox|boldsymbol|bm|text(?:bf|rm|it|sf|tt|normal)?"
    r"|math(?:bf|rm|it|sf|tt|normal|cal|bb)"
    r"|(?:textcolor|colorbox)\s*\{[^{}]{1,64}\})\s*\{"
    rf"|\{{\s*{_STYLE}\s*|{_STYLE}\s*\{{)([^{{}}]{{1,256}})\}}"
)
_QUALIFIER = re.compile(
    r"(?<=[\d)])\s*\(\s*(?:(?:estimated|predicted|measured|observed|recorded|final)"
    r"(?:\s+value)?|estimate|prediction|approx(?:imately|\.)?)\s*\)",
    re.IGNORECASE,
)
_FRACTION = re.compile(
    r"\\+(?:[dt]?frac)\s*\{([^{}\n]{1,128})\}\s*\{([^{}\n]{1,128})\}"
)


def _unbox(match):
    # Keep the grouping of expressions such as \boxed{1 + 2} * 10, but a
    # formatted label or sentence must stay visible to the claim scanner.
    body = re.sub(_STYLE, " ", match[1]).strip()
    # A style can cover just the mantissa, thousands group, or exponent.
    # Adding spaces here would turn \text{3}e3 into a certified prefix of 3.
    value = body.replace(_SIGN, "")
    if re.fullmatch(r"[+−-]?(?:[\d.,]+|[\d.,]*[eE][+−-]?\d*)", value):
        return _SIGN + body if body[0] in "+−-" else body
    if re.fullmatch(_MATH, value) and re.search(r"\d", value):
        return f"({body})"
    return f" {body} "


def _claim_text(reasoning, *, v3=False):
    """Normalize common display markup only for checking, never for training."""
    text = _EMPHASIS.sub(r"\2", reasoning).replace("$", " ")
    text = re.sub(r"\\+(?:approx\b|simeq\b)", "≈", text)
    text = re.sub(r"\\+(?:times\b|cdot\b)", "×", text)
    text = re.sub(r"\\+[\[\]()]", " ", text)
    text = re.sub(r"\^\{([+−-]?\d{1,3})\}", r"^\1", text)
    if not v3:
        text = text.replace(_SIGN, "\ufffd")
        text = re.sub(r"\\+(?:[,;:! ]|(?:q?quad|left|right)(?![a-zA-Z]))", " ", text)
    for _ in range(4):
        # Retain grouping and everything outside a box. In particular,
        # \boxed{3} × 1000 must not be read as a prediction of three.
        previous = text
        text = _EMPHASIS.sub(r"\2", text)
        text = _FRACTION.sub(r"((\1)/(\2))", text)
        text = _V3_BOX.sub(r"(\1)", text) if v3 else _BOX.sub(_unbox, text)
        if text == previous:
            break
    if v3:
        return text
    text = re.sub(_STYLE, " ", text)
    # An exponent sign in 3e\text{+0} belongs to the literal. A leading
    # sign in \text{-3},000 belongs to the entire base, including the part
    # outside the wrapper. Never infer precedence from unprocessed markup.
    text = re.sub(rf"(?<=[\d.][eE]){_SIGN}", "", text)
    text = re.sub(
        r"(?<=[\d)])\s*([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: "^" + m[1].translate(_SUPER),
        text,
    )
    return re.sub(rf"{_SIGN}([+−-]{_NUMBER})", r"(\1)", text).replace(_SIGN, "")


def _decimal(literal):
    return Decimal(literal.replace(",", "").replace("−", "-"))


def _literal_end(text, start, unit):
    """Match the complete source spelling. A matching prefix still needs a boundary."""
    for left, right in (("", ""), ("(", ")"), ("[", "]"), ('"', '"'), ("'", "'")):
        literal = left + unit + right
        if text.startswith(literal, start):
            return start + len(literal)
    return None


def _starts_sentence(text, pos):
    """After a sentence boundary, allow new subjects beyond the assay labels."""
    if _PROSE_START.match(text, pos):
        return True
    before = pos - 1
    while before >= 0 and text[before] in " \t":
        before -= 1
    return bool(
        before >= 0
        and text[before] in ".;!?\n"
        and re.match(r"[A-Z][a-z]{2}", text[pos : pos + 3])
    )


def _next_fact(text, pos):
    """An unrelated sentence can close a measurement, punctuation alone cannot."""
    while pos < len(text):
        join = _JOIN.match(text, pos)
        start = join.end() if join else pos
        # The quote can open a JSON field or close a quoted measurement.
        if (
            _NEXT_CLAIM.match(text, start)
            or (start and text[start - 1] == '"' and _NEXT_CLAIM.match(text, start - 1))
            or _EQUATION.match(text, start)
            or _UNIT_DECLARATION.match(text, start)
            or _DETACHED.match(text, start)
        ):
            return True
        # Never accept a prose prefix and silently ignore an appended unit.
        # Check the complete intervening sentence, then examine the next one.
        prose = _PROSE.match(text, start)
        if not prose or not _starts_sentence(text, start):
            return False
        if prose.end() < len(text) and text[prose.end()] not in ".;!?\n":
            # Allow an introductory phrase before another numeric claim.
            # The scanner still checks that claim separately.
            next_claim = _NEXT_CLAIM.search(text, start)
            return bool(
                next_claim
                and next_claim.start() < prose.end()
                and not _UNIT_CUE.search(text, start, next_claim.start())
            )
        if (
            len(prose[0].split()) < 3
            or _UNIT_CUE.search(prose[0])
            or _WORDS.match(prose[0])
        ):
            return False
        pos = _SEPARATOR.match(text, prose.end()).end()
    return True


@dataclass
class _Owner:
    """Track which relation objects belong to a single reading or chain."""

    local: set[int]
    label: str | None = None
    eid: str | None = None

    def bind(self, text, start, unit):
        separator = _LOCAL_SEPARATOR.match(text, start)
        pos = separator.end()
        citation = _CITATION.match(text, pos)
        if citation:
            self.local.add(citation.start(1))
            if not self.label or self.eid and self.eid != citation[2]:
                raise ValueError("conflicting measurement source")
            self.eid = citation[2]
            if not _next_fact(text, _SEPARATOR.match(text, citation.end()).end()):
                raise ValueError("unsupported citation continuation")
            return citation.end()

        # Comma-attached declarations and relative clauses qualify this
        # assertion. A separate sentence can still declare the assay unit.
        intro = _UNIT_DECLARATION.match(text, pos) if "," in separator[0] else None
        if not intro:
            intro = _UNIT_LINK.match(text, pos)
            if (
                not intro
                or _AS_RECORDED.match(text, pos)
                or _LOCATION.match(text, intro.end())
            ):
                return None
        # Record ownership before validation, including for a rejected
        # unit. The global scan must not penalize independent observations.
        self.local.add(intro.end())
        return _annotation_end(text, intro.end(), unit, required=True)


def _annotation_end(text, start, unit, *, required=False, owner=None):
    """Consume a complete annotation, including any text after its first unit.

    Only a known assertion, provenance tag or actual end of input closes a
    measurement. Commas, conjunctions and newlines alone carry no such proof.
    Return the position after the annotation, leaving the next fact to its
    own parser. Never skip operators or a continuation of a decimal literal.
    """
    if _SPLIT_NUMBER.match(text, start):
        raise ValueError("split measurement")
    end = _literal_end(text, start, unit)
    if owner:
        bound = owner.bind(text, end if end is not None else start, unit)
        if bound is not None:
            return bound
    if end is None and not required:
        pos = _SEPARATOR.match(text, start).end()
        if _next_fact(text, pos):
            return start
        qualifier = _AS_RECORDED.match(text, pos)
        if qualifier and _next_fact(
            text, _SEPARATOR.match(text, qualifier.end()).end()
        ):
            return qualifier.end()
        source = _SOURCE.match(text, pos)
        if source and _SEPARATOR.match(text, source.end()).end() == len(text):
            return source.end()
        link = _UNIT_LINK.match(text, pos)
        end = _literal_end(text, link.end() if link else pos, unit)
    if end is None or _SPLIT_NUMBER.match(text, end):
        raise ValueError("unverified measurement unit")
    pos = _SEPARATOR.match(text, end).end()
    if pos == end and pos != len(text):
        raise ValueError("incomplete measurement unit")
    source = _SOURCE.match(text, pos) or _AS_RECORDED.match(text, pos)
    if source:
        pos = _SEPARATOR.match(text, source.end()).end()
    if not _next_fact(text, pos):
        raise ValueError("unverified measurement continuation")
    return end


def _ordinary_phrase(text):
    return (
        _ARTICLE.match(text) and _PROSE.fullmatch(text) and not _UNIT_CUE.search(text)
    )


_FACT_START = re.compile(rf"{_MEASUREMENT_START.pattern}|{_CHAIN.pattern}")


def _headers_valid(text, unit, endpoint):
    """Validate leading units without ever treating a header as an observation.

    Bind bracketed units, detached column headings and leading 'in ...'
    phrases to the following measurement. An unknown heading cannot set
    an implicit unit. Leave earlier independent facts to their own checker.
    """
    for label in _LABELED_UNIT.finditer(text):
        if label[1][1:-1].strip() != unit:
            return False
    previous = 0
    for start in _FACT_START.finditer(text):
        gap = text[previous : start.start()]
        after_value = previous != 0
        previous = start.end()
        # An earlier claim's annotation is checked by _annotation_end.
        # Here only inspect new clauses that introduce the current value.
        parts = _STATEMENT_BREAK.split(gap)
        if after_value:
            parts = parts[1:]
        for part in parts:
            raw = part.strip()
            heading = raw.rstrip(",.:").strip().replace(f"({endpoint})", "").strip()
            if (
                not heading
                or _UNIT_WORD.search(heading)
                or _UNIT_RELATION.search(heading)
            ):
                continue
            if _COUNT.search(heading) or _ORDER.search(heading) or "=" in heading:
                continue
            if _HEADER.fullmatch(heading) or heading == endpoint:
                continue
            link = _PREFIX_LINK.search(heading)
            if link:
                heading = heading[link.end() :].strip()
                if _ordinary_phrase(heading):
                    continue
            elif endpoint and heading.startswith(endpoint):
                heading = heading[len(endpoint) :].strip(" :")
            elif not (
                (raw.endswith(":") and not _ordinary_phrase(heading))
                or any(c in heading for c in "[]()/%µμ·")
                or len(heading.split()) == 1
                and raw.endswith(",")
            ):
                continue
            if _literal_end(heading, 0, unit) != len(heading):
                return False
    return True


def _unit_scope(text, unit, endpoint, attached):
    """Resolve detached declarations before accepting any measurement.

    A local qualifier on a reading does not qualify an independent order
    elsewhere. A declaration about the assay applies to all its claims.
    """
    valid = _headers_valid(text, unit, endpoint)
    explicit = False
    for claim in _UNIT_WORD.finditer(text):
        declaration = _UNIT_DECLARATION.match(text, claim.start())
        if not declaration:
            if text.startswith(unit, claim.start()) and _UNIT_WORD.match(unit):
                continue
            return False, False, False
        try:
            _annotation_end(text, declaration.end(), unit, required=True)
            explicit = True
        except ValueError:
            if declaration.end() not in attached:
                valid = False
    # Search the entire normalized text, not merely the gap between two
    # readings. A structural observation or the end of the table cannot
    # terminate the scope of a later unit declaration.
    for pattern in (_UNIT_RELATION, _IN_CLAUSE):
        for relation in pattern.finditer(text):
            pos = relation.end()
            if (
                pos in attached
                or _LOCATION.match(text, pos)
                or _UNIT_DECLARATION.match(text, pos)
            ):
                continue
            if relation[0].rstrip().lower().endswith(" as") and _NUMBER_START.match(
                text, pos
            ):
                continue  # e.g. "D is measured as 5 nM", parsed as a reading
            try:
                _annotation_end(text, pos, unit, required=True)
            except ValueError:
                valid = False
    return valid, explicit


def _recorded_assay(task):
    (line,) = (
        s for s in task.prompt.splitlines() if s.startswith("Same assay. Recorded ")
    )
    parsed = _RECORDED.fullmatch(line)
    if not parsed:
        raise ValueError("missing observations")
    return parsed


def _calculation(text, pos, *, standalone, unit=None, owner=None):
    """Bounded arithmetic only. Check every equality, never just the first literal."""
    end = pos
    tokens = []
    while True:
        start = _SPACE.match(text, end).end()
        if unit and tokens and _literal_end(text, start, unit) is not None:
            end = _annotation_end(text, start, unit, required=True, owner=owner)
            break
        token = _TOKEN.match(text, start)
        if not token and unit and unit[0].isalpha():
            # Compact forms such as 5nM still require the entire suffix. Never
            # relax the numeric boundary for an unrecognised continuation.
            attached = _ATTACHED_NUMBER.match(text, start)
            if attached and _literal_end(text, attached.end(), unit) is not None:
                token = attached
        if not token:
            # Allow punctuation, units and ordinary prose. An unsupported
            # mathematical continuation must not certify a numeric prefix.
            if unit:
                end = _annotation_end(text, start, unit, owner=owner)
                break
            if _SPLIT_NUMBER.match(text, start) or (
                start < len(text)
                and text[start] not in ",.;:?]}\"'"
                and (not text[start].isalpha() or _WORDS.match(text, start))
            ):
                raise ValueError("unsupported numeric suffix")
            break
        # A new equation may follow a complete number on its own line.
        # Keep consuming any operator or unfinished left-hand side.
        if (
            tokens
            and "\n" in text[end:start]
            and tokens[-1] not in _PRIORITY
            and tokens[-1] not in ("(", "=")
            and (token[0][0].isdigit() or token[0][0] == ".")
            and _EQUATION.match(text, start)
        ):
            break
        if len(tokens) >= 64:
            raise ValueError("calculation too long")
        tokens.append(token[0])
        end = token.end()
    tokens.append("")
    index = 0

    def expression(minimum=1):
        nonlocal index
        token = tokens[index]
        index += 1
        if token == "(":
            value = expression()
            if tokens[index] != ")":
                raise ValueError("incomplete expression")
            index += 1
        elif token in ("+", "-", "−"):
            value = expression(3) * (1 if token == "+" else -1)
        elif token and (token[0].isdigit() or token[0] == "."):
            value = Fraction(_decimal(token))
        else:
            raise ValueError("missing operand")
        while (priority := _PRIORITY.get(tokens[index], 0)) >= minimum:
            op = tokens[index]
            index += 1
            if op in ("^", "**"):
                power = expression(priority)
                bits = max(value.numerator.bit_length(), value.denominator.bit_length())
                if (
                    power.denominator != 1
                    or abs(power) * bits > 4096
                    or value == power == 0
                ):
                    raise ValueError("unsupported power")
                value **= int(power)
            else:
                value = _OPS[op](value, expression(priority + 1))
        return value

    result = expression()
    while tokens[index] == "=":
        index += 1
        other = expression()
        tolerance = abs(result) / 10000 if standalone else 0
        if abs(result - other) > tolerance:
            raise ValueError("inconsistent equality")
    if tokens[index]:
        raise ValueError("incomplete calculation")
    return result, end


@dataclass(frozen=True)
class Quantity:
    eid: str | None
    label: str | None
    left: str | None
    right: str | None
    conclusion: str | None
    value: Fraction | None


@dataclass(frozen=True)
class AssayClaims:
    """One parse for the full trace and the selector-only exercises.

    Keep failures alongside valid claims so a second, correct reading can't
    resurrect a contradicted one. A chain carries one unit for all edges.
    """

    quantities: tuple[Quantity, ...]
    comparisons: tuple[tuple[str, str, str, bool], ...]
    counts: tuple[tuple[str, str, str], ...]
    units_valid: bool
    unit_declared: bool


def _normalize_endpoint_headers(text, endpoint, unit):
    """Bind named column headings even after the last number or comparison."""
    if not endpoint:
        return text
    header = re.compile(
        rf"""(?<!\w){re.escape(endpoint)}(?:\s+(?:values?|measurements?|readings?|results?|concentrations?))?"""
        r"""["']?\s*(?:[:=]\s*|(?=[(\[]))""",
        re.IGNORECASE,
    )

    def normalize(match):
        # "IC50: D = 5" introduces observations; "IC50: nM" is an
        # assay-wide declaration. Use the existing declaration grammar
        # so all consumers check the complete unit and its continuation.
        pos = match.end()
        if _FACT_START.match(text, pos):
            return match[0]
        if _NUMBER_START.match(text, pos):
            # "D IC50 = 5 nM" remains a numeric claim, but numeric scales
            # such as "IC50: 10^-6 M" must not bypass the declaration.
            try:
                _calculation(text, pos, standalone=False, unit=unit)
            except (ArithmeticError, ValueError):
                pass
            else:
                return match[0]
        return "assay uses "

    return header.sub(normalize, text)


def assay_claims(plain, unit, endpoint):
    text = _normalize_endpoint_headers(_QUALIFIER.sub(" ", plain), endpoint, unit)
    quantities = []
    attached = set()
    unbound_conflict = False
    end = 0
    while claim := _CLAIM.search(text, end):
        end = claim.end()
        standalone = not any(claim.groups())
        if standalone and not text.startswith("=", end):
            if (
                _DIMENSION.match(text, end)
                and not _FACT_START.match(text, end)
                and any(c.isdigit() for c in claim[0])
            ):
                try:
                    _annotation_end(text, end, unit, required=True)
                except ValueError:
                    unbound_conflict = True
            continue
        owner = _Owner(attached, claim[2], claim[1])
        try:
            value, end = _calculation(
                text,
                claim.start() if standalone else end,
                standalone=standalone,
                unit=unit,
                owner=owner,
            )
        except (ArithmeticError, ValueError):
            value = None
            # A rejected RHS still belongs to this assertion. Do not read
            # it a second time as an unrelated, unbound quantity.
            run = _EXPRESSION_RUN.match(text, end)
            if run:
                end = run.end()
        quantities.append(Quantity(owner.eid, *claim.groups()[1:], value))

    comparisons = []
    for chain in _CHAIN.finditer(text):
        valid = True
        try:
            _annotation_end(
                text,
                _SPACE.match(text, chain.end()).end(),
                unit,
                owner=_Owner(attached),
            )
        except ValueError:
            valid = False
        comparisons.extend((*pair, valid) for pair in _ORDER.findall(chain[0]))
    units_valid, declared = _unit_scope(text, unit, endpoint, attached)
    return AssayClaims(
        tuple(quantities),
        tuple((a, op, b, valid and units_valid) for a, op, b, valid in comparisons),
        tuple(_COUNT.findall(plain)),
        units_valid and not unbound_conflict,
        declared,
    )


def _consistent_conclusions(spec, reasoning):
    """Validate explicit answer fields separately from supporting observations."""
    from .tasks import rank_score

    final = spec["expected"]
    if "above" in final:
        for claim in re.findall(
            r'\babove\b"?\s*(?:=|:|\bis\b)\s*(true|false)\b', reasoning, re.IGNORECASE
        ):
            if (claim.lower() == "true") != final["above"]:
                return False
    if "order" in final or "selected" in final:
        for claim in _LIST.finditer(reasoning):
            try:
                items, _ = json.JSONDecoder().raw_decode(reasoning, claim.end())
                if rank_score({claim[1]: items}, spec) != 1:
                    return False
            except (KeyError, TypeError, ValueError, RecursionError):
                return False
    return True


def forecast_drawings(task):
    """Bind the ordered pictures to the visible IDs, even after sorted JSON replay."""
    spec = task.verifier_spec
    header, separator, _ = task.prompt.partition(".")
    prefix = "Images in order: "
    labels = header.removeprefix(prefix).split(", ")
    if (
        not separator
        or not header.startswith(prefix)
        or len(labels) != len(spec["values"])
        or set(labels) != set(spec["values"])
    ):
        raise ValueError("invalid forecast image labels")
    return dict(zip(labels, spec["draw"], strict=True))


def forecast_evidence(task, reasoning):
    return forecast_verdict(task, reasoning)[0]


def forecast_verdict(task, reasoning):
    """Structured requests and historical text use separate verification paths."""
    from .structured_evidence import InvalidNarrative, split_turn

    try:
        prose, proof = split_turn(task, reasoning)
    except InvalidNarrative:
        return -1, "narrative_format"
    except (ArithmeticError, KeyError, TypeError, ValueError, RecursionError):
        return -1, "invalid_evidence"
    if proof is not None:
        return proof.support, None
    count = _forecast_text(task, prose)
    return count, "contradiction" if count < 0 else "unsupported" if not count else None


def _forecast_text(task, reasoning):
    """Check explicit local claims only. Never score a guessed hidden value as evidence.

    A negative return denotes a contradiction. Neither units nor free-standing
    arithmetic count as independent support for a forecast.
    """
    from .tasks import feature_counts

    spec = task.verifier_spec
    values = {k: v for k, v in spec["values"].items() if k not in spec["labels"]}
    try:
        drawings = forecast_drawings(task)
        endpoint, unit, _ = _recorded_assay(task).groups()
    except (ValueError, KeyError, TypeError):
        return -1
    # Only visible observations supply evidence. Conclusions about hidden
    # targets must agree with the verified final answer, but earn no credit.
    plain = _claim_text(reasoning)
    if not _consistent_conclusions(spec, plain):
        return -1
    final = spec["expected"]
    ranks = {
        k: i
        for i, group in enumerate(final.get("order", []))
        for k in (group if isinstance(group, list) else [group])
    }
    comparable = values.copy()
    declarations = {}
    if "value" in final:
        comparable[spec["labels"][0]] = final["value"]
    evidence = set()
    claims = assay_claims(plain, unit, endpoint)
    if not claims.units_valid:
        return -1
    for claim in claims.quantities:
        eid, label, value = claim.eid, claim.label, claim.value
        if value is None:
            return -1
        if claim.left:
            a, b = claim.left, claim.right
            # A - B = x is a difference, never a reading of B. It can
            # contradict the trace but adds no independent support.
            if a not in values or b not in values or a == b:
                return -1
            if value != Decimal(str(values[a])) - Decimal(str(values[b])):
                return -1
            continue
        if (
            claim.conclusion
            and "value" in final
            and value != Decimal(str(final["value"]))
        ):
            return -1
        if label is None:
            continue
        if label not in drawings:
            return -1
        if eid and f"E{eid} {label} = " not in task.prompt:
            return -1
        if label in declarations and declarations[label] != value:
            return -1
        declarations[label] = value
        if label in comparable:
            # The prompt renders the same decimal as str(values[label]).
            # A fixed absolute tolerance can silently turn tiny readings into zero.
            if value != Decimal(str(comparable[label])):
                return -1
            if label in values:
                evidence.add(("measurement", label))
        elif (
            "above" in final
            and (value >= Decimal(str(spec["threshold"]))) != final["above"]
        ):
            return -1
    # Explicit candidate estimates must be internally consistent, including
    # with a claimed order or subset. They never earn evidence credit.
    if ranks:
        for left, a in declarations.items():
            for right, b in declarations.items():
                if (
                    left in ranks
                    and right in ranks
                    and ((a > b) != (ranks[left] < ranks[right]))
                ):
                    return -1
    if "selected" in final:
        rule = re.search(
            r'Give "selected", all candidate IDs at or above (\S+) .*?'
            r"(?: and with at most (\d+) non-hydrogen atoms)?, as an array\.",
            task.prompt,
        )
        if not rule:
            return -1
        for label, value in declarations.items():
            if label in values:
                continue
            allowed = rule[2] is None or (
                feature_counts(drawings[label])["heavy_atoms"] <= int(rule[2])
            )
            if (allowed and value >= Decimal(rule[1])) != (label in final["selected"]):
                return -1
    comparable.update(declarations)
    for left, sign, right, valid in claims.comparisons:
        if not valid:
            return -1
        if left in ranks and right in ranks:
            higher, lower = (left, right) if sign == ">" else (right, left)
            if ranks[higher] >= ranks[lower]:
                return -1
        if left in comparable and right in comparable:
            a, b = comparable[left], comparable[right]
            if not (a > b if sign == ">" else a < b):
                return -1
            if left in values and right in values:
                evidence.add(("order", *sorted((left, right))))
    for label, raw, feature in claims.counts:
        key = "heavy_atoms" if "atom" in feature else feature.rstrip("s") + "s"
        if label not in drawings or feature_counts(drawings[label])[key] != int(raw):
            return -1
        evidence.add((key, label))
    return len(evidence)


# Reconstruct historical *counts* only after the current verifier has
# checked the complete trace. The earliest formats omitted the version.
_OLD_ORDER = re.compile(r"\b([A-H])\s*([<>])\s*([A-H])\b")
_OLD_READING = re.compile(
    r"\b(?:E\d{1,2}\s+)?([A-H])\s*(?:=|:|\bis\b)\s*"
    r"([+-]?(?:\d{1,25}(?:\.\d{1,25})?|\.\d{1,25})(?:[eE][+-]?\d{1,3})?)(?!\w|\.\d)"
)
_OLD_DECIMAL = re.compile(
    r"\b(?:E\d{1,2}\s+)?([A-H])\s*(?:=|:|\bis\b)\s*"
    r"([+−-]?(?:(?:\d{1,3}(?:,\d{3}){1,8}|\d{1,25})(?:\.\d{1,25})?|\.\d{1,25})"
    r"(?:[eE][+−-]?\d{1,3})?)(?!\w|[.,]\d)"
)
# Through v4 the right operand of X - Y = n was parsed as a reading
# of Y. v5 consumed that expression without awarding a reading.
_V34_READING = re.compile(_LABEL)
_V5_READING = re.compile(r"\b[A-H]\s*[-−]\s*[A-H]\s*=|" + _LABEL)
# Keep the v6 vocabulary independent of new assertion forms. For example,
# "D had 5 nM" was not a reading in c35d8e3, even when D was visible.
_V6_VALUE = r"(?:(?:an?|the)\s+)?(?:(?:measured|recorded|observed|reported)\s+)?(?:value|measurement|reading|[A-Z]+\d+)"
_V6_ASSIGN = (
    rf"(?:=\s*|(?i:{_LINK}|(?:(?:is|was|has\s+been|had\s+been)\s+)?"
    r"(?:(?:measured|reported|recorded|observed|given|stated|estimated|expressed|listed|shown|found)\s+(?:(?:to\s+be|at|as|of)\s+)?|"
    rf"(?:has|had|shows?|showed|gave|gives?)\s+{_V6_VALUE}\s+(?:of|at|=)\s+|"
    r"(?:is|was|equals?|reads?|returned|yielded|gave|scored|to\s+be)\s+)"
    r"(?:(?:about|approximately|roughly|around)\s+)?(?=[+−(.-]|\d)))"
)
_V6_READING = re.compile(
    rf"\b(?:E(\d{{1,2}})\s+)?([A-H])\b(?:(?:['’]s)?\s+(?i:{_V6_VALUE}))?\s*{_V6_ASSIGN}"
    rf"|\b[A-H]\s*[-−]\s*[A-H]\b\s*{_V6_ASSIGN}"
)
_EARLY_V4_BOX = re.compile(
    r"(?:\\+(?:boxed|fbox|mbox|boldsymbol|bm|text(?:bf|rm|it|sf|tt|normal)?"
    r"|math(?:bf|rm|it|sf|tt|normal|cal|bb))\s*\{"
    rf"|\{{\s*{_STYLE}\s*|{_STYLE}\s*\{{)([^{{}}]{{1,256}})\}}"
)
_V4_FRAGMENT = r"(?:[\d.,]+|[\d.,]*[eE][+−-]?\d*)"
_V4_POWER_AFTER = re.compile(r"\s*(?:\^|\*\*|[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹])")


def _older_v4_text(text, revision):
    """Render one complete v4 dialect before 085aa9b changed command boundaries."""
    early = revision == "e760a6f"
    box = _EARLY_V4_BOX if early else _BOX
    # 8ba59ee joined signed fragments. 33ca259 grouped signs as arithmetic,
    # then 84ff90f grouped only the base of an immediately following power.
    fragment = _V4_FRAGMENT if revision == "33ca259" else r"[+−-]?" + _V4_FRAGMENT

    def unbox(match):
        body = re.sub(_STYLE, " ", match[1]).strip()
        if early and re.fullmatch(_NUMBER, body):
            return f" {body} "
        if not early and re.fullmatch(fragment, body):
            if (
                revision == "84ff90f"
                and body[0] in "+−-"
                and _V4_POWER_AFTER.match(match.string, match.end())
            ):
                return f"({body})"
            return body
        if re.fullmatch(_MATH, body) and re.search(r"\d", body):
            return f"({body})"
        return f" {body} "

    text = _EMPHASIS.sub(r"\2", text).replace("$", " ")
    text = re.sub(r"\\+(?:approx\b|simeq\b)", "≈", text)
    text = re.sub(r"\\+(?:times\b|cdot\b)", "×", text)
    text = re.sub(r"\\+[\[\]()]", " ", text)
    text = re.sub(r"\^\{([+−-]?\d{1,3})\}", r"^\1", text)
    text = re.sub(r"\\+(?:[,;:! ]|(?:q?quad|left|right)\b)", " ", text)
    for _ in range(4):
        previous = text
        text = _EMPHASIS.sub(r"\2", text)
        text = _FRACTION.sub(r"((\1)/(\2))", text)
        text = box.sub(unbox, text)
        if text == previous:
            break
    return re.sub(_STYLE, " ", text)


def _historical_views(version, text):
    """Yield complete (readings, orders/atoms) views of a single stored version."""
    if version == 3:
        # 2025803 and 1a15175 emitted the same stamp. Only the latter
        # stripped emphasis. Neither normalized comparisons or atom counts.
        yield _claim_text(text, v3=True), text
        yield (
            text.replace("$", " ").replace(r"\approx", "≈").replace(r"\times", "×"),
            text,
        )
        return
    plain = _claim_text(text)
    yield plain, plain
    if version == 4 and "\\" in text:
        for revision in ("e760a6f", "8ba59ee", "33ca259", "84ff90f"):
            historical = _older_v4_text(text, revision)
            yield historical, historical


def _historical_count(text, visible, readings, order):
    pairs = {
        tuple(sorted((a, b)))
        for a, _, b in order.findall(text)
        if a in visible and b in visible
    }
    features = {
        (label, "heavy_atoms" if "atom" in feature else feature.rstrip("s"))
        for label, _, feature in _COUNT.findall(text)
    }
    return len(readings) + len(pairs) + len(features)


def evidence_matches(task, turn, count):
    """Authenticate the stored tally without making older rules authorize a trace."""
    saved = turn.get("evidence_count")
    if type(saved) is not int or saved < 1:
        return False
    version = turn.get("evidence_version")
    if "evidence_format" in task.verifier_spec:
        if type(version) is not int or version != EVIDENCE_VERSION:
            return False
        if count is None:
            # A regraded narrative can now be rejected. Authenticate the
            # original fact tally separately before retaining just the final.
            from .structured_evidence import verified_facts

            try:
                proof = verified_facts(task, turn["reasoning"])
            except (ArithmeticError, KeyError, TypeError, ValueError, RecursionError):
                return False
            return proof.support == saved
        return saved == count
    if "evidence_version" in turn:
        if type(version) is not int or version not in (3, 4, 5, 6, EVIDENCE_VERSION):
            return False
        if version == EVIDENCE_VERSION and count is not None:
            return saved == count
    spec = task.verifier_spec
    visible = spec["values"].keys() - set(spec["labels"])
    text = turn["reasoning"]
    if version is not None:
        # When a contradiction prevents the live verifier returning a
        # count, validate the structural tally before salvaging the final.
        # It still cannot authorize the rejected reasoning.
        pattern = {
            3: _V34_READING,
            4: _V34_READING,
            5: _V5_READING,
            6: _V6_READING,
            EVIDENCE_VERSION: _MEASUREMENT_START,
        }[version]
        for numeric, facts in _historical_views(version, text):
            readings = {m[2] for m in pattern.finditer(numeric) if m[2] in visible}
            if saved == _historical_count(facts, visible, readings, _ORDER):
                return True
        return False
    # Two unmarked formats existed. Check each as a whole, including
    # overlapping order chains in the second, without accepting a modern
    # tally as evidence that the legacy row was stored intact.
    for pattern, order in ((_OLD_READING, _OLD_ORDER), (_OLD_DECIMAL, _ORDER)):
        readings = set()
        for label, raw in pattern.findall(text):
            if label not in visible:
                continue
            observed = spec["values"][label]
            if pattern is _OLD_READING:
                if not math.isclose(observed, float(raw), rel_tol=1e-6, abs_tol=1e-9):
                    break
            elif _decimal(raw) != Decimal(str(observed)):
                break
            readings.add(label)
        else:
            if saved == _historical_count(text, visible, readings, order):
                return True
    return False


def verified_turn(proc, ex) -> tuple[list[int], int] | None:
    """Match one thinking block and one text block to the parsed server fields.

    Keep the original tokenization, including whitespace inside each block.
    The server can strip outer whitespace in parsed text and omit the final
    sampling stop ID. Neither a missing end_message nor extra turns are valid.
    The count excludes the thinking header and its closing end_message.
    """
    raw = ex.sampled_ids
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    if any(not isinstance(s, str) or not s.strip() for s in (ex.reasoning, ex.answer)):
        return None

    tok = proc.tokenizer
    model, thinking, text, end, eos = tok.convert_tokens_to_ids(
        [MESSAGE_MODEL, CONTENT_THINKING, CONTENT_TEXT, END_MESSAGE, END_SAMPLING]
    )
    if eos != tok.eos_token_id or len({model, thinking, text, end, eos}) != 5:
        return None
    size = len(tok)
    if any(type(i) is not int or not 0 <= i < size for i in raw):
        return None
    ids = list(raw)
    if ids[-1] != eos:
        ids.append(eos)
    if ids[:2] != [model, thinking] or ids[-2:] != [end, eos]:
        return None
    boundary = ids.index(end, 2)
    if ids[boundary : boundary + 3] != [end, model, text]:
        return None

    # Inkling's reserved and image IDs include added tokens absent from
    # all_special_ids. Neither block may contain any of them.
    special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())

    def matches(tokens, parsed):
        if not tokens or not special.isdisjoint(tokens):
            return False
        decoded = tok.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        # A marker assembled from ordinary tokens is just as ambiguous.
        return (
            "<|" not in decoded
            and "\ufffd" not in decoded
            and decoded.strip() == parsed.strip()
        )

    if not matches(ids[2:boundary], ex.reasoning):
        return None
    if not matches(ids[boundary + 3 : -2], ex.answer):
        return None
    return ids, boundary - 2
