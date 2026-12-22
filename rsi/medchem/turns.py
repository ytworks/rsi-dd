"""Validate the framing of a sampled Inkling turn, independently of scoring.

The v4 learner calls verified_layout for sampled token integrity and
forecast_drawings for immutable panel metadata. The previous claim parser
is restricted to forensic replay of old receipts. No claim, word count or
regular expression is a signal for new training or queue selection.
"""

from __future__ import annotations

from typing import NamedTuple

from rsi.train.data import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
)

EVIDENCE_VERSION = 7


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


class MessageLayout(NamedTuple):
    ids: list[int]
    thinking: int
    answer_start: int


def verified_layout(proc, ex) -> MessageLayout | None:
    """Match an optional thinking block and one text block to the server fields.

    Keep the original tokenization, including whitespace inside each block.
    The server can strip outer whitespace in parsed text and omit the final
    sampling stop ID. Neither a missing end_message nor extra turns are valid.
    An empty or all-whitespace thought block still occupies sampled positions.
    Its closing marker determines the answer offset and its training mass is zero.
    """
    raw = ex.sampled_ids
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    if (
        not isinstance(ex.answer, str)
        or not ex.answer.strip()
        or not isinstance(ex.reasoning, str)
    ):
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
    # vLLM can consume the sampling stop ID. The sampled IDs must stay
    # byte-identical. Never append an unobserved token, even the stop token.
    stop = len(ids) - int(ids[-1] == eos)
    if stop < 4 or ids[stop - 1] != end:
        return None

    # Inkling's reserved and image IDs include added tokens absent from
    # all_special_ids. Neither block may contain any of them.
    special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
    special.update(
        (model, thinking, text, end, eos, getattr(proc, "image_token_id", None))
    )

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
            and (decoded == parsed or decoded.strip() == parsed)
        )

    start = count = 0
    if ids[:2] == [model, thinking]:
        boundary = ids.index(end, 2)
        if boundary == 2:
            if ex.reasoning:
                return None
        elif not matches(ids[2:boundary], ex.reasoning):
            return None
        start = boundary + 1
        if ex.reasoning.strip():
            count = boundary - 2
    elif ex.reasoning:
        return None
    if ids[start : start + 2] != [model, text]:
        return None
    if not matches(ids[start + 2 : stop - 1], ex.answer):
        return None
    return MessageLayout(ids, count, start)


def verified_message(proc, ex) -> tuple[list[int], int] | None:
    layout = verified_layout(proc, ex)
    return (layout.ids, layout.thinking) if layout else None


def verified_turn(proc, ex) -> tuple[list[int], int] | None:
    """Comparisons and distillation require an actual thinking block."""
    turn = verified_message(proc, ex)
    return turn if turn and turn[1] else None


# Historical callers import these names from turns. Load the old text parser
# only on an explicit archive read, never when importing the online solver.
def forecast_verdict(task, reasoning):
    from .legacy_claims import forecast_verdict as read

    return read(task, reasoning)


def forecast_evidence(task, reasoning):
    return forecast_verdict(task, reasoning)[0]


def evidence_matches(task, turn, count):
    from .legacy_claims import evidence_matches as matches

    return matches(task, turn, count)
