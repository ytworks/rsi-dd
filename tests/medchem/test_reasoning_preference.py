"""Compare streamed gradients to autograd on the exact global pair equation."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
from test_reasoning_kl import CausalModel, batch

from rsi.medchem import outcome_learning as loss
from rsi.train import _runtime as rt


def trace(n, token, credit):
    return {
        "thinking": n,
        "sampled_ids": [1, 2, *([token] * n), 8, 9, 10],
        "credit": credit,
    }


@pytest.mark.parametrize("limit", [16, 85, 260])
@pytest.mark.parametrize("frozen", [False, True])
def test_actual_multisegment_preference_backward_matches_global_derivative(
    limit, frozen
):
    model = CausalModel()
    winner, loser = trace(183, 3, 0.75), trace(47, 5, 0.25)
    a = batch()
    value, windows = loss.backward(
        model, a, winner, loser, limit, 0.2, frozen=frozen, beta=0.7
    )
    assert windows >= 2 and len(model.calls) == windows * 3
    for i in range(windows):
        ref, first, second = [model.calls[i + j * windows] for j in range(3)]
        assert not ref[0] and ref[1] == (rt.TEACHER_ADAPTER if frozen else None)
        assert (
            not first[0] and second[0] and first[1] == second[1] == rt.STUDENT_ADAPTER
        )
        for j in (2, 3):
            assert torch.equal(ref[j], first[j]) and torch.equal(first[j], second[j])
        assert 10 not in ref[2]  # no final answer

    def average(turn):
        return (
            sum(
                model.logits(b).log_softmax(-1).gather(1, b["labels"][:, None]).sum()
                for b in loss.reasoning_windows(a, turn, limit)
            )
            / turn["thinking"]
        )

    with torch.no_grad(), rt.teacher_mode(model, frozen):
        reference = average(winner) - average(loser)
    margin = average(winner) - average(loser) - reference
    want = -0.2 * 0.5 * torch.nn.functional.logsigmoid(0.7 * margin)
    assert value == pytest.approx(want.item(), abs=1e-6)
    (gradient,) = torch.autograd.grad(want, model.student)
    assert gradient.abs().sum() > 0
    torch.testing.assert_close(model.student.grad, gradient, rtol=1e-4, atol=1e-6)


def test_uniform_log_ratios_weight_long_and_short_traces_equally():
    a = batch()
    trial_losses = []
    for n in (1, 40, 100):
        model = CausalModel()
        with torch.no_grad():
            model.embedding.weight.zero_()
        value, _ = loss.backward(model, a, trace(n, 3, 0.7), trace(2, 4, 0.2), 34, 0.4)
        trial_losses.append((value, model.student.grad))
    for value, gradient in trial_losses:
        assert value == pytest.approx(trial_losses[0][0])
        torch.testing.assert_close(gradient, trial_losses[0][1])
