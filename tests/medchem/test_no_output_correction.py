import json

import pytest

pytest.importorskip("rdkit")
from test_inference import query

from rsi.medchem import evaluation, native_io, stream


@pytest.mark.parametrize(
    "issue", ["fence", "key", "tool", "truncated", "duplicate", "filtered"]
)
def test_invalid_raw_answer_is_never_rescued_by_reasoning(issue):
    t, seed, _ = query(19)
    correct = json.dumps(t.verifier_spec["expected"])
    reply = {
        "answer": correct,
        "reasoning": correct,
        "tokens": 4,
        "seconds": 1,
        "calls": 1,
        "gpu_seconds": 1,
        "truncated": False,
    }
    if issue == "fence":
        reply["answer"] = "```json\n" + correct + "\n```"
    elif issue == "key":
        reply["answer"] = "{}"
    elif issue == "duplicate":
        reply["answer"] = correct[:-1] + "," + correct[1:]
    elif issue == "filtered":
        reply["finish_reason"] = "content_filter"
    elif issue == "tool":
        reply["tool_calls"] = [{"answer": correct}]
    else:
        reply["truncated"] = True
    raw = reply.copy()
    assert native_io.score(t.verifier_spec, reply).credit == 0
    assert not evaluation.score_reply(t, seed, reply)["passed"]
    assert raw == reply


def test_accepted_text_does_not_undergo_canonical_json_serialization():
    t, _, _ = query(13)
    raw = " \n" + json.dumps(t.verifier_spec["expected"], indent=3) + "   "
    assert stream._verified(t, raw).answer == raw
