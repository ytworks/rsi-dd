"""CPU causal fixture with two distinct policies and chunked language head."""

import contextlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from rsi.medchem import train
from rsi.train import _runtime as rt


class CausalModel(torch.nn.Module):
    def __init__(self, vocab=11):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(932)
            self.embedding = torch.nn.Embedding(vocab, 3)
            self.lm_head = torch.nn.Linear(3, vocab, bias=False)
        self.requires_grad_(False)
        self.student = torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3]))
        self.active = rt.STUDENT_ADAPTER
        self.calls = []

    def set_adapter(self, name):
        self.active = name

    @contextlib.contextmanager
    def disable_adapter(self):
        self.active = None
        try:
            yield
        finally:
            self.active = rt.STUDENT_ADAPTER

    def hidden(self, ids):
        hidden = self.embedding(ids).cumsum(1).sin()
        if self.active == rt.STUDENT_ADAPTER:
            return hidden + self.student
        if self.active == rt.TEACHER_ADAPTER:
            return hidden - 0.25
        return hidden

    def logits(self, batch):
        return self.lm_head(self.hidden(batch["ids"])[0, batch["cols"]])

    def forward(self, input_ids, logits_to_keep, **kwargs):
        cols = logits_to_keep[0].nonzero().flatten()
        self.calls.append((torch.is_grad_enabled(), self.active, input_ids, cols))
        return self.lm_head(self.hidden(input_ids)[logits_to_keep])


def batch(prompt=(7, 8), n=100):
    labels = torch.arange(n) % 9
    return {
        "ids": torch.cat((torch.tensor(prompt), labels))[None],
        "labels": labels,
        "cols": torch.arange(n) + len(prompt) - 1,
        "pixel_values": torch.zeros(1),
        "image_grid_thw": torch.ones(1, 3),
    }


@pytest.mark.parametrize(
    "key", ["labels", "ids", "cols", "pixel_values", "image_grid_thw"]
)
def test_distinct_teaching_input_cannot_shorten_or_change_history(key):
    a, b = batch(), batch()
    b[key].flatten()[0] += 1
    assert len(list(train.training_windows(a, a, 102))) == 1
    with pytest.raises(ValueError, match="same rollout"):
        list(train.training_windows(a, b, 102))
    model = CausalModel()
    with pytest.raises(ValueError, match="same rollout"):
        train.loss(model, a, b)
    assert not model.calls


def test_teacher_cannot_add_hint_by_using_longer_prompt():
    student, teacher = (
        batch(n=12, prompt=(7, 8, 2, 3)),
        batch(n=12, prompt=(7, 8, 2, 3, *([5] * 11))),
    )
    assert len(list(train.training_windows(student, None, 16))) == 1
    with pytest.raises(ValueError, match="same rollout"):
        list(train.training_windows(student, teacher, 16))
