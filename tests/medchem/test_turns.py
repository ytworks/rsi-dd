"""The SFT boundary must agree with the sampled turn and both server fields."""

import os
from types import SimpleNamespace
from typing import ClassVar

import pytest

from rsi.medchem.turns import verified_turn
from rsi.train.data import (
    CONTENT_INVOKE_TOOL,
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
    render_target,
)


class Tokenizer:
    """Byte tokens plus protocol markers and a reserved, unlisted image ID."""

    markers: ClassVar = {
        MESSAGE_MODEL: 256,
        CONTENT_THINKING: 257,
        CONTENT_TEXT: 258,
        END_MESSAGE: 259,
        END_SAMPLING: 260,
        CONTENT_INVOKE_TOOL: 261,
        "<|unused_200054|>": 262,
    }
    all_special_ids = tuple(range(256, 262))
    eos_token_id = 260

    def __len__(self):
        return 263

    def convert_tokens_to_ids(self, names):
        return [self.markers[name] for name in names]

    def get_added_vocab(self):
        return self.markers

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return bytes(ids).decode(errors="replace")


PROC = SimpleNamespace(tokenizer=Tokenizer())
THOUGHT = list(b" check\n")
ANSWER = list(b' {"x":1} ')
FULL = [256, 257, *THOUGHT, 259, 256, 258, *ANSWER, 259, 260]


def example(ids, reasoning="check", answer='{"x":1}'):
    return SimpleNamespace(sampled_ids=ids, reasoning=reasoning, answer=answer)


@pytest.mark.parametrize("ids", [FULL, FULL[:-1], tuple(FULL)])
def test_verified_turn_retains_exact_sampling_including_omitted_eos(ids):
    before = list(ids)
    result, count = verified_turn(PROC, example(ids))
    assert result == before and count == len(THOUGHT)
    assert result is not ids and list(ids) == before


@pytest.mark.parametrize(
    "ids",
    [
        None,
        [],
        "raw text",
        FULL[1:],
        FULL[:-2],
        FULL[:-3] + [260],
        FULL + [260],
        FULL + FULL,
        FULL[:-1] + FULL,
        FULL + [1],
        [256, 258, *ANSWER, 259, 260],
        [256, 257, 259, 256, 258, *ANSWER, 259, 260],
        [256, 257, *THOUGHT, 259, 256, 258, 259, 260],
        [256, 257, *THOUGHT, 259, 256, 261, *ANSWER, 259, 260],
        [256, 257, *THOUGHT, 259, 256, 257, *THOUGHT, 259, 256, 258, *ANSWER, 259, 260],
        [256, 257, *THOUGHT, 259, 256, 258, *ANSWER, 259, 256, 258, *ANSWER, 259, 260],
        [256, 257, *THOUGHT, 259, 32, 256, 258, *ANSWER, 259, 260],
    ],
)
def test_wrong_layout_or_missing_part(ids):
    assert verified_turn(PROC, example(ids)) is None


@pytest.mark.parametrize(
    "token", [True, 4.0, -1, 263, 262, 256, 257, 258, 259, 260, 261]
)
def test_invalid_id_in_either_body_is_rejected(token):
    for index in (2, len(FULL) - 3):
        assert (
            verified_turn(PROC, example(FULL[:index] + [token] + FULL[index:])) is None
        )


@pytest.mark.parametrize("bad", ["", "   ", None, False, "wrong", "che ck"])
def test_mismatched_parsed_fields(bad):
    assert verified_turn(PROC, example(FULL, reasoning=bad)) is None
    assert verified_turn(PROC, example(FULL, answer=bad)) is None


def test_split_markers_and_lossy_decode_are_rejected_even_if_fields_match():
    for payload in (b"xx<|content_text|>", b"bad\xff", b"\t "):
        ids = [256, 257, *payload, 259, 256, 258, *ANSWER, 259, 260]
        assert (
            verified_turn(
                PROC, example(ids, reasoning=payload.decode(errors="replace"))
            )
            is None
        )
    ids = [256, 257, *THOUGHT, 259, 256, 258, *b'{"x": 1}', 259, 260]
    assert verified_turn(PROC, example(ids)) is None


@pytest.mark.skipif(
    not os.environ.get("RSI_INKLING_PROCESSOR"),
    reason="local Inkling processor not configured",
)
def test_official_processor_preserves_boundary_without_retokenizing():
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        os.environ["RSI_INKLING_PROCESSOR"], local_files_only=True
    )
    tok = proc.tokenizer
    text = "  Compare A and B.\n"
    answer = '{"x":1}'
    target = render_target(answer, text)
    full = tok.encode(target, add_special_tokens=False)
    assert full[:2] == [200001, 200008] and full[-2:] == [200010, 200006]
    verified, count = verified_turn(proc, example(full[:-1], text.strip(), answer))
    assert verified == full[:-1]
    assert count == len(tok.encode(text, add_special_tokens=False))
    assert full[2 + count : 5 + count] == [200010, 200001, 200004]
    assert (
        verified_turn(
            proc, example(full[:2] + [proc.image_token_id] + full[2:], text, answer)
        )
        is None
    )
