"""CPU-only checks for self-distillation of a sampled prose span."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import reasoning, train
from rsi.train import opsd


class CausalModel(torch.nn.Module):
    """A separate embedding row for the fact available only to the teacher."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(11, 3)
        self.lm_head = torch.nn.Linear(3, 11, bias=False)
        self.calls = []

    def hidden(self, ids):
        return self.embedding(ids).cumsum(1).sin()

    def logits(self, batch):
        return self.lm_head(self.hidden(batch["ids"])[0, batch["cols"]])

    def forward(self, input_ids, logits_to_keep, **kwargs):
        cols = logits_to_keep[0].nonzero().flatten()
        self.calls.append((torch.is_grad_enabled(), input_ids, cols))
        return self.lm_head(self.hidden(input_ids)[logits_to_keep])


def _batch(prompt, n):
    labels = torch.arange(n) % 9
    return {
        "ids": torch.cat((torch.tensor(prompt), labels))[None],
        "labels": labels,
        "cols": torch.arange(n) + len(prompt) - 1,
        "pixel_values": torch.zeros(1),
        "image_grid_thw": torch.ones(1, 3),
    }


@pytest.mark.parametrize("top_k", [3, 256])
@pytest.mark.parametrize(
    "limit, prose", [(1000, (5, 142)), (85, (5, 105)), (17, (2, 3)), (17, (18, 23))]
)
def test_prose_loss_and_gradients_match_unchunked_reference(top_k, limit, prose):
    # Exercise both head checkpointing at 64 rows and paired context windows
    # with unequal prompts, including windows before/after the prose boundary.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(932)
        model = CausalModel()
    n = 179
    student, teacher = _batch([7, 8], n), _batch([7, 8, 10, 10, 8], n)
    weights = reasoning.partition(n, 150)
    prior = torch.eye(11)[[1, 3]]
    pieces = []
    offset = 0
    for a, b in train.training_windows(student, teacher, limit):
        model.calls.clear()
        total, count = reasoning.window_loss(
            model,
            a,
            weights,
            prior,
            offset,
            pieces=pieces,
            teacher=b,
            prose=prose,
            top_k=top_k,
        )
        assert count == len(a["labels"]) and not pieces[-1].requires_grad
        sl = slice(offset, offset + count)
        z = model.logits(a)
        expected = reasoning.weighted_loss(z, a["labels"], weights[sl], prior[sl])
        start, end = max(0, prose[0] - offset), min(count, prose[1] - offset)
        if start < end:
            rows = slice(start, end)
            enabled, ids, cols = model.calls.pop(0)
            assert not enabled and torch.equal(cols, b["cols"][rows])
            assert torch.equal(ids, b["ids"][:, : int(cols[-1]) + 1])
            ref = model.logits(b).detach()[rows]
            expected[rows] = weights[sl][rows] * opsd.kl_topk_tail(z[rows], ref, top_k)
        (student_call,) = model.calls
        assert student_call[0] and torch.equal(student_call[1], a["ids"])
        torch.testing.assert_close(pieces[-1], expected)
        torch.testing.assert_close(total, expected.sum())
        params = tuple(model.parameters())
        actual_grad = torch.autograd.grad(total, params)
        expected_grad = torch.autograd.grad(expected.sum(), params)
        torch.testing.assert_close(actual_grad, expected_grad)
        assert not actual_grad[0][10].count_nonzero()
        offset += count
    assert offset == n


def test_invalid_prose_or_teacher_never_falls_back_to_imitation():
    student, teacher = _batch([7, 8], 12), _batch([7, 10, 8], 12)
    model = CausalModel()
    args = (model, student, reasoning.partition(12, 4), torch.eye(11)[:2], 0)
    for prose in (None, (1, 4), (5, 5), (2, 13), (2, 4.5)):
        with pytest.raises(ValueError, match="span"):
            reasoning.window_loss(*args, teacher=teacher, prose=prose)
    with pytest.raises(ValueError, match="teacher"):
        reasoning.window_loss(*args, prose=(2, 4))
    with pytest.raises(ValueError, match="top_k"):
        reasoning.window_loss(*args, teacher=teacher, prose=(2, 4), top_k=0)
    teacher["labels"][2] += 1
    with pytest.raises(ValueError, match="same rollout"):
        reasoning.window_loss(*args, teacher=teacher, prose=(2, 4))
    assert not model.calls


def test_causal_teacher_requires_matching_history_even_with_identical_labels():
    windows = train.training_windows(_batch([7, 8], 20), _batch([7, 10, 8], 20), 11)
    first, _ = next(windows)
    student, teacher = next(windows)
    model = CausalModel()
    args = (
        model,
        student,
        reasoning.partition(20, 13),
        torch.eye(11)[:2],
        len(first["labels"]),
    )
    with pytest.raises(ValueError, match="causal"):
        shifted = dict(teacher, cols=teacher["cols"] + 1)
        reasoning.window_loss(*args, teacher=shifted, prose=(2, 13))
    teacher["ids"][0, teacher["cols"][0]] += 1
    with pytest.raises(ValueError, match="same rollout"):
        reasoning.window_loss(*args, teacher=teacher, prose=(2, 13))
    assert not model.calls
