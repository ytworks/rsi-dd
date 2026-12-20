"""Validate a sampled Inkling turn independently of MedChem answer scoring."""

from __future__ import annotations

from rsi.train.data import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
)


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
