"""Optional training-only JSON loss. Never rewrite a sampled trajectory."""

from __future__ import annotations

import json
from collections import Counter

# A fixed treatment for the loss experiment, not a fitted optimum.
SYNTAX_SHARE = 0.20
_FIELD = {
    "record": "record",
    "smiles": "structure",
    "unit": "unit",
    "value": "value",
    "graph": "graph",
    "calculation": "calculation",
    "magnitude": "magnitude",
    "abstain": "abstain",
}


def _members(text):
    """Offsets into an already verified object, preserving nested values and escapes."""

    def skip(i):
        while i < len(text) and text[i] in " \t\n\r":
            i += 1
        return i

    decode = json.JSONDecoder().raw_decode
    pos = skip(0)
    if text[pos] != "{":
        raise ValueError("object required")
    while True:
        key_start = skip(pos + 1)
        key, stop = decode(text, key_start)
        colon = skip(stop)
        if text[colon] != ":":
            raise ValueError("expected field delimiter")
        start = skip(colon + 1)
        _, end = decode(text, start)
        yield key, key_start, start, end
        pos = skip(end)
        if text[pos] == "}":
            return
        if text[pos] != ",":
            raise ValueError("expected member delimiter")


def primary_first(ex):
    """Retired recipe switch retained for readers of archived manifests."""
    return ex


def _payload_fields(tokenizer, ids, answer, *, sampled=False):
    text = tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if text != answer and not (sampled and text.strip() == answer):
        raise ValueError("payload mismatch")
    if sampled:
        # Tokenizing decoded text could choose another BPE split. Attribute
        # only when the original pieces give an exact character map.
        pieces = [
            tokenizer.decode(
                [i], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            for i in ids
        ]
        if "".join(pieces) != text:
            raise ValueError("token boundaries do not align to characters")
        offsets = []
        pos = 0
        for piece in pieces:
            offsets.append((pos, pos + len(piece)))
            pos += len(piece)
    else:
        encoding = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        offsets = encoding["offset_mapping"]
        if encoding["input_ids"] != ids or len(offsets) != len(ids):
            raise ValueError("cannot map the target tokenization")

    # Keep arrays (including the empty set) and nested objects together. A BPE
    # token spanning a delimiter and a value belongs to the value exactly once.
    fields = []
    for key, _, start, end in _members(text):
        if text[start] == '"' and end - start > 2:
            start, end = start + 1, end - 1
        fields.append((_FIELD.get(key, "primary"), start, end))
    seen = set()
    result = []
    for lo, hi in offsets:
        if not 0 <= lo < hi <= len(text):
            raise ValueError("invalid token offsets")
        matches = [i for i, (_, a, b) in enumerate(fields) if lo < b and a < hi]
        if len(matches) > 1:
            raise ValueError("token spans two semantic fields")
        seen.update(matches)
        result.append(fields[matches[0]][0] if matches else "syntax")
    if len(seen) != len(fields):
        raise ValueError("unrepresented semantic field")
    return result


def _closing_size(proc, labels):
    eos = getattr(getattr(proc, "tokenizer", None), "eos_token_id", None)
    return 2 if eos is None or int(labels[-1]) == eos else 1


def answer_size(proc, labels, *, cot_conditioned=False):
    """Count the final text tokens without assuming a sampled stop ID."""
    return len(labels) - (4 if cot_conditioned else 2) - _closing_size(proc, labels)


def target_spans(proc, ex, labels, thinking, *, cot_conditioned=False):
    """One disjoint tag per original target ID, including all turn boundaries."""
    tags = ["opening"] * 2
    if thinking:
        tags += ["thinking"] * (thinking + 1) + ["syntax"] * 2
    elif cot_conditioned:
        tags += ["syntax"] * 2
    closing = _closing_size(proc, labels)
    ids = labels[len(tags) : -closing].tolist()
    try:
        payload = _payload_fields(
            proc.tokenizer, ids, ex.answer, sampled=bool(ex.native)
        )
    except (
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        NotImplementedError,
        RuntimeError,
    ):
        # Slow tokenizers and non-canonical sampled splits must keep their
        # original loss and IDs. Never retokenize them as a substitute target.
        payload = ["unmapped"] * len(ids)
    return tags + payload + ["syntax"] * closing


def normalized_weights(
    legacy, tags, *, syntax_share=SYNTAX_SHARE, numeric="balanced", protect=False
):
    """Keep KL and thinking exact, split answer mass between syntax and components."""
    import torch

    if not 0 < syntax_share < 1 or len(legacy) != len(tags):
        raise ValueError("invalid field loss layout")
    if numeric not in ("balanced", "value", "auxiliary"):
        raise ValueError("invalid numeric objective")
    if "unmapped" in tags:
        return legacy
    # In structure practice the graph is auxiliary. In composite forecasts
    # the SMILES is auxiliary. Value and unit jointly form the primary answer.
    aux = {
        "graph" if "graph" in tags else "structure",
        "magnitude",
        "abstain",
        "calculation",
    }
    groups = [
        t
        if t in ("thinking", "opening", "syntax")
        else "auxiliary"
        if t in aux
        else "main"
        for t in tags
    ]
    counts = Counter(groups)
    components = int(bool(counts["main"])) + int(bool(counts["auxiliary"]))
    if not components or not counts["syntax"]:
        return legacy
    start = counts["opening"] + counts["thinking"]
    mass = float(legacy[start:].double().sum())
    semantic = (1 - syntax_share) / components
    result = legacy.clone()
    # A replayed composite graph is decoded after the gold SMILES and can
    # simply be copied from it. Keep the full SMILES budget. Independent
    # image-to-graph tasks have no SMILES and still train the entire graph.
    if protect and "structure" in tags and "graph" in tags:
        labels = Counter(tags[start:])
        shares = {"structure": 1 - syntax_share, "syntax": syntax_share}
    elif protect and "record" in tags and "primary" in tags:
        # Analogue scores are conditional on the first identification.
        # Give it as much semantic mass as all dependent fields together.
        labels = Counter(tags[start:])
        shares = {
            "record": (1 - syntax_share) / 2,
            "primary": (1 - syntax_share) / 2,
            "syntax": syntax_share,
        }
    else:
        shares = None
    if shares is not None:
        if set(labels) - shares.keys() - {"graph"}:
            raise ValueError("unexpected protected target layout")
        result[start:] = torch.tensor(
            [mass * shares.get(tag, 0.0) / labels[tag] for tag in tags[start:]],
            dtype=legacy.dtype,
            device=legacy.device,
        )
        return result
    if numeric != "balanced" and "value" in tags:
        # Component mass is independent of tokenizer length. Preserve KL,
        # the original thinking coefficient and the syntax budget exactly.
        labels = Counter(tags[start:])
        prior = (
            {"value": 6, "unit": 1, "calculation": 1, "magnitude": 1}
            if numeric == "value"
            else {
                "value": 3,
                "unit": 1,
                "calculation": 4,
                "magnitude": 4,
            }
        )
        norm = sum(prior.get(tag, 2) for tag in labels if tag != "syntax")
        result[start:] = torch.tensor(
            [
                mass
                * (
                    syntax_share
                    if tag == "syntax"
                    else (1 - syntax_share) * prior.get(tag, 2) / norm
                )
                / labels[tag]
                for tag in tags[start:]
            ],
            dtype=legacy.dtype,
            device=legacy.device,
        )
        return result
    result[start:] = torch.tensor(
        [
            mass * (syntax_share if g == "syntax" else semantic) / counts[g]
            for g in groups[start:]
        ],
        dtype=legacy.dtype,
        device=legacy.device,
    )
    return result


def summarize(tags, weights, losses, mass):
    """Field-wise effective coefficients and contributions to the batch loss."""
    groups = {}
    for tag, weight, loss in zip(tags, weights, losses, strict=True):
        row = groups.setdefault(tag, {"tokens": 0, "weight": 0.0, "loss": 0.0})
        row["tokens"] += 1
        row["weight"] += mass * weight
        row["loss"] += mass * loss
    return groups
