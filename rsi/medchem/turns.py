"""Validate a sampled Inkling turn independently of MedChem answer scoring."""

from __future__ import annotations

import math
import operator
import re

from rsi.train.data import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
)

_NUMBER = r"[+-]?(?:\d{1,25}(?:\.\d{1,25})?|\.\d{1,25})(?:[eE][+-]?\d{1,3})?"
_READING = re.compile(
    rf"\b(?:E(\d{{1,2}})\s+)?([A-H])\s*(?:=|:|\bis\b)\s*({_NUMBER})(?![\w]|\.\d)"
)
_ORDER = re.compile(r"\b([A-H])\s*([<>])\s*([A-H])\b")
_EQUATION = re.compile(
    rf"(?<![\w.])({_NUMBER})\s*([+*/×÷−-])\s*({_NUMBER})\s*=\s*({_NUMBER})(?![\w]|\.\d)"
)
_COUNT = re.compile(
    r"\b([A-H])\s+has\s+(\d{1,4})\s+(heavy atoms?|non-hydrogen atoms?|nitrogens?|oxygens?|halogens?)\b"
)
_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "−": operator.sub,
    "*": operator.mul,
    "×": operator.mul,
    "/": operator.truediv,
    "÷": operator.truediv,
}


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
    """Check explicit local claims only. Never score a guessed hidden value as evidence.

    A negative return denotes a contradiction. Neither units nor free-standing
    arithmetic count as independent support for a forecast.
    """
    from .tasks import feature_counts

    spec = task.verifier_spec
    values = {k: v for k, v in spec["values"].items() if k not in spec["labels"]}
    try:
        drawings = forecast_drawings(task)
    except (ValueError, KeyError, TypeError):
        return -1
    evidence = set()
    for eid, label, raw in _READING.findall(reasoning):
        if eid and f"E{eid} {label} = " not in task.prompt:
            return -1
        if label in values:
            if not math.isclose(values[label], float(raw), rel_tol=1e-6, abs_tol=1e-9):
                return -1
            evidence.add(("measurement", label))
    for left, sign, right in _ORDER.findall(reasoning):
        if left in values and right in values:
            a, b = values[left], values[right]
            if not (a > b if sign == ">" else a < b):
                return -1
            evidence.add(("order", *sorted((left, right))))
    for label, raw, feature in _COUNT.findall(reasoning):
        key = "heavy_atoms" if "atom" in feature else feature.rstrip("s") + "s"
        if label not in drawings or feature_counts(drawings[label])[key] != int(raw):
            return -1
        evidence.add((key, label))
    for left, op, right, answer in _EQUATION.findall(reasoning):
        try:
            value = _OPS[op](float(left), float(right))
        except ZeroDivisionError:
            return -1
        if not math.isfinite(value) or not math.isclose(
            value, float(answer), rel_tol=1e-4, abs_tol=1e-8
        ):
            return -1
    unit = re.search(r"Same assay\. Recorded .*? \((.+?)\): ", task.prompt)
    if unit:
        for claim in re.findall(
            r'\bunits?["\x27]?\s*(?:=|:|is\b)\s*["\x27]?([\w/%µμ-]+)',
            reasoning,
            re.IGNORECASE,
        ):
            if claim != unit[1]:
                return -1
    return len(evidence)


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
