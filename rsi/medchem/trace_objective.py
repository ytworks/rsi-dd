"""Separate free reasoning from measured claims without rewriting sampled IDs.

Only the public, verified portion of a trace may become a hard label.
The sampled prose supplies histories for a fact-conditioned local teacher.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from rsi.continuous.experiments import DEFAULT_PROSE_SHARE

from . import field_loss, structured_evidence, train

PROSE_SHARE = DEFAULT_PROSE_SHARE
# Within the remaining proof budget. Increasing JSON length cannot raise it.
SYNTAX_SHARE = 0.10


@dataclass(frozen=True)
class Trace:
    tags: tuple[str, ...]
    hint: str

    @property
    def span(self):
        # Native model/thinking markers occupy the first two slots.
        return (2, 2 + self.tags.count("prose"))

    def distribute(self, weights, share):
        """Redistribute only the existing thinking budget, including its stop."""
        if not 0 <= share < 1:
            raise ValueError("invalid narrative share")
        result = weights.clone()
        thinking = result[2 : 2 + len(self.tags)]
        total = float(thinking.double().sum())
        portions = {
            "prose": share,
            "step": (1 - share) * (1 - SYNTAX_SHARE),
            "protocol": (1 - share) * SYNTAX_SHARE,
        }
        for tag, portion in portions.items():
            positions = [i for i, v in enumerate(self.tags) if v == tag]
            if not positions:
                raise ValueError("missing reasoning component")
            thinking[positions] = total * portion / len(positions)
        return result

    def summary(self, weights, values, mass):
        end = 2 + len(self.tags)
        return field_loss.summarize(self.tags, weights[2:end], values[2:end], mass)

    def teacher(self, proc, example, cfg):
        # Private context is derived exclusively from the reverified public
        # facts. No completed answer, hidden measurement, or prose as a hint.
        private = replace(example, feedback=self.hint)
        return train.encode(proc, private, cfg, True, allow_windows=True)


def _decode(tokenizer, ids):
    return tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def _suffix_offsets(tokenizer, ids, text, boundary):
    """Map the suffix of an arbitrary BPE sample, without canonical retokenization.

    A token crossing the boundary belongs to the untrusted prefix. Byte tokens
    splitting a Unicode character are kept together. Do not infer offsets for
    context-dependent decoders when exact alignment cannot be established.
    """
    end = len(text)
    spans = []
    hi = len(ids)
    while end > boundary and hi:
        lo = hi - 1
        while True:
            chunk = _decode(tokenizer, ids[lo:hi])
            if chunk and "\ufffd" not in chunk and text.endswith(chunk, 0, end):
                break
            if not lo or "\ufffd" not in chunk:
                raise ValueError("unmappable evidence suffix")
            lo -= 1
        start = end - len(chunk)
        if start < boundary:
            break
        spans.extend([(start, end)] * (hi - lo))
        end, hi = start, lo
    if not hi or _decode(tokenizer, ids[:hi]) != text[:end]:
        raise ValueError("ambiguous narrative boundary")
    return hi, reversed(spans)


def _fact_spans(payload, start):
    """Locate verified operation names and values, separate from punctuation."""
    for key, _, lo, hi in field_loss._members(payload):
        if key == "unit":
            yield start + lo, start + hi
        elif key == "facts":
            for _, name, value, end in field_loss._members(payload[lo:hi]):
                _, stop = json.JSONDecoder().raw_decode(payload, lo + name)
                yield start + lo + name, start + stop
                yield start + lo + value, start + lo + end


def layout(proc, ex, thinking):
    """Called only after native turn validation and independent answer grading."""
    ids = ex.sampled_ids[2 : 2 + thinking]
    text = _decode(proc.tokenizer, ids)
    _, proof = structured_evidence.split_turn(ex.task, text)
    if not proof:
        raise ValueError("expected verified observations")
    boundary = text.rstrip().rindex("\n") + 1
    start = len(text.rstrip()) - len(proof.payload)
    hi, offsets = _suffix_offsets(proc.tokenizer, ids, text, boundary)
    facts = tuple(_fact_spans(proof.payload, start))
    tags = ["prose"] * hi
    for lo, end in offsets:
        tags.append("step" if any(lo < b and end > a for a, b in facts) else "protocol")
    tags.append("protocol")  # end_message
    if "step" not in tags or len(tags) != thinking + 1:
        raise ValueError("missing verified fact positions")
    return Trace(
        tuple(tags),
        "\nUse these verified public observations to reason about the drawings and "
        "the series. Check any inconsistent hypothesis against the observations. "
        + proof.payload,
    )
