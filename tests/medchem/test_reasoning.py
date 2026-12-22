"""The final JSON is never a target for the choice to skip reasoning."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from rsi.medchem import reasoning as obj
from rsi.medchem import train


def test_kl_reverses_direct_answer_gradient_and_still_teaches_json():
    logits = torch.zeros((5, 4), requires_grad=True)
    labels = torch.tensor([1, 2, 0, 2, 3])
    teacher = torch.eye(4)[[1, 3]]
    before = torch.nn.functional.cross_entropy(logits, labels)
    previous = torch.autograd.grad(before, logits)[0]
    weights = obj.partition(5, 0)
    loss = obj.weighted_loss(logits, labels, weights, teacher).sum()
    loss.backward()
    assert previous[1, 3] > 0 > logits.grad[1, 3]
    assert previous[1, 2] < 0 < logits.grad[1, 2]
    assert previous[2, 0] < 0 and logits.grad[2, 0] < 0
    assert loss.isfinite()


@pytest.mark.parametrize("thinking", [0, 9, 9200])
def test_partition_and_chunked_gradients(thinking):
    n = 89 + thinking
    weights = obj.partition(n, thinking)
    assert weights.sum().item() == pytest.approx(1)
    assert weights[:2].sum().item() == pytest.approx(obj.OPENING)
    if thinking:
        assert weights[2 : thinking + 3].sum().item() == pytest.approx(obj.TRACE)
    labels = torch.arange(n) % 4
    prior = torch.eye(4)[[1, 3]]
    logits = torch.rand((n, 4), requires_grad=True)
    whole = obj.weighted_loss(logits, labels, weights, prior)
    pieces = []
    for start in [0, 1, 64, 8192]:
        if start >= n:
            continue
        end = {0: 1, 1: 64, 64: 8192, 8192: n}[start]
        sl = slice(start, end)
        pieces.append(obj.weighted_loss(logits[sl], labels[sl], weights[sl], prior[sl]))
    assert torch.allclose(whole, torch.cat(pieces))
    assert torch.allclose(
        torch.autograd.grad(whole.sum(), logits)[0],
        torch.autograd.grad(torch.cat(pieces).sum(), logits)[0],
    )


def test_frozen_opening_has_no_answer_or_thinking_input(monkeypatch):
    active = []

    @contextmanager
    def disable():
        active.append(False)
        try:
            yield
        finally:
            active.pop()

    model = SimpleNamespace(disable_adapter=disable, named_parameters=list)
    proc = SimpleNamespace(
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: [1, 2])
    )
    encoded = {
        "ids": torch.tensor([[7, 8, 9, 1, 2, 5, 6, 7]]),
        "labels": torch.tensor([1, 2, 5, 6, 7]),
        "cols": torch.arange(2, 7),
    }

    def positions(m, b, fn, extra):
        assert m is model and active == [False] and not torch.is_grad_enabled()
        assert b["ids"].tolist() == [[7, 8, 9, 1]]
        assert b["cols"].tolist() == [2, 3]
        return fn(torch.zeros(2, 4))

    monkeypatch.setattr(train, "positions", positions)
    prior = obj.opening_policy(model, proc, encoded, 0)
    assert torch.equal(prior, torch.full((2, 4), 0.25))
    assert not active and torch.is_grad_enabled()
    encoded["labels"][1] = 9
    with pytest.raises(ValueError, match="prefix"):
        obj.opening_policy(model, proc, encoded, 0)
