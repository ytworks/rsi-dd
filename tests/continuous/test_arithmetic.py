"""Run the domain-independent controller with no GPUs, models or MedChem data."""

import json

import pytest

from rsi.continuous import arithmetic
from rsi.continuous.ledger import Ledger
from rsi.curriculum.families.math_sympy import parse_proposal, task_prompt
from rsi.verify.sympy_check import check_answer


def test_generated_labels_match_generic_math_verifier():
    # Also runs in the core development image without torch.
    for i in range(20):
        x, y, z, label = arithmetic.example(17, i)
        assert x <= 16 < arithmetic.example(17, i, diagnostic=True)[0]
        proposal = parse_proposal(
            json.dumps(
                {
                    "statement": "Subtract the third operand from the sum of the first two.",
                    "expr": f"({x}) + ({y}) - ({z})",
                }
            )
        )
        assert not isinstance(proposal, str)
        expr = proposal.request["expr"]
        assert expr in task_prompt(proposal.statement, proposal.request)
        assert check_answer("ok", str(label), expr).passed
        assert not check_answer("wrong", str(label + 1), expr).passed


def test_actual_updates_and_exact_resume(tmp_path):
    torch = pytest.importorskip("torch")
    rows = []
    straight = arithmetic.run(tmp_path / "straight", 8, report=rows.append)
    assert [r["generation"] for r in rows] == list(range(1, 9))
    assert straight["step"] == 60
    assert straight["metrics"]["diagnostic_mse"] < rows[0]["diagnostic_mse"]
    assert straight["totals"]["verified"] == straight["step"] * 16
    first = arithmetic.run(tmp_path / "split", 3)
    assert first["completed"] == 3
    split = arithmetic.run(tmp_path / "split", 5)
    assert split["latest"] == straight["latest"]
    assert split["metrics"] == straight["metrics"]
    left, right = [
        arithmetic.ArithmeticProvider(tmp_path / run, 4261, split["latest"])
        for run in ("straight", "split")
    ]
    assert torch.equal(left.model.weight, right.model.weight)
    assert left.optimizer.state[left.model.weight]["step"].item() == 60
    assert torch.equal(
        left.optimizer.state[left.model.weight]["exp_avg"],
        right.optimizer.state[right.model.weight]["exp_avg"],
    )


def test_only_one_training_update_after_snapshot_crash(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    db = Ledger(
        tmp_path / "arithmetic.db", arithmetic.identity(4261), arithmetic.RECIPE
    )
    try:
        state = db.begin("original", 1)
        model = arithmetic.ArithmeticProvider(tmp_path, 4261)
        batch = model.reserve(state, set())
        db.reserve(batch)
        model.update(batch)
        assert db.state()["step"] == 0
    finally:
        db.db.close()
    update = arithmetic.ArithmeticProvider.update
    calls = []

    def count(self, reservation):
        calls.append(reservation["step"])
        return update(self, reservation)

    monkeypatch.setattr(arithmetic.ArithmeticProvider, "update", count)
    result = arithmetic.run(tmp_path, resume=True)
    assert calls == [2, 3, 4]
    assert result["target"] == result["completed"] == 1


def test_unbounded_run_honours_stop_and_resume(tmp_path):
    pytest.importorskip("torch")
    seen = []
    for g in (1, 2):
        state = arithmetic.run(
            tmp_path,
            resume=g == 2,
            stopped=lambda limit=g: len(seen) >= limit,
            report=seen.append,
        )
        assert state["target"] is None and state["completed"] == g
    with pytest.raises(ValueError, match="mismatch"):
        arithmetic.run(tmp_path, 1, seed=0)
