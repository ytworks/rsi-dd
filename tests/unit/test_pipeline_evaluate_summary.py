"""The gate summary reports all four performance objectives of the original request: accuracy, tokens,
API calls and time until the answer, on the same items and inference conditions."""
from __future__ import annotations

from rsi.eval.harness import ItemResult
from rsi.pipeline.evaluate import summarize


def item(task, correct, tokens, wall, calls=1):
    return ItemResult(task_id=task, domain="d", cluster="c", difficulty=0, ckpt="x", seed=0, correct=correct,
                      out_tokens=tokens, wall_s=wall, n_api_calls=calls)


def test_summary_has_the_four_objectives():
    s = summarize([item("a", True, 100, 2.0), item("b", False, 300, 4.0, calls=3)])
    assert s["accuracy"] == 0.5 and s["mean_tokens"] == 200.0
    assert s["mean_api_calls"] == 2.0 and s["mean_wall_s"] == 3.0


def test_summary_of_nothing_is_zero():
    s = summarize([])
    assert s["n"] == 0 and s["mean_api_calls"] == 0.0 and s["mean_wall_s"] == 0.0
