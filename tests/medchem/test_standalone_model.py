"""A served student model uses the same one-shot wire contract as M0."""

import json

import pytest

pytest.importorskip("rdkit")
from test_inference import answer, intercept, query

from rsi.medchem import evaluation, inference, tasks
from rsi.medchem.common import config, digest


def test_one_draw_per_cell_no_auxiliary_heads_or_model_specific_messages(
    monkeypatch, tmp_path
):
    fleet = inference.Fleet(config(), tmp_path, tmp_path / "cache", evaluation=True)
    t, _, _ = query(11)
    key = digest("student")
    monkeypatch.setattr(fleet, "activate", lambda ckpt: ckpt)
    bodies = []

    async def handler(request):
        data = json.loads(request.content)
        bodies.append(data)
        res = answer(data["seed"])
        return res

    intercept(monkeypatch, handler)
    for model in ("M0", key):
        rows = evaluation.measure(fleet, model, [t], [53, 97], lambda: None)
        assert len(rows) == 2 and not any(r["passed"] for r in rows)
    assert len(bodies) == 4
    assert [b.pop("model") for b in bodies] == ["M0", "M0", key, key]
    assert bodies[:2] == bodies[2:]
    assert all(
        b["messages"] == tasks.messages(t) and b["max_tokens"] is None for b in bodies
    )
    assert all(
        set(b)
        == {"messages", "return_token_ids", "seed", "reasoning_effort", "max_tokens"}
        for b in bodies
    )
