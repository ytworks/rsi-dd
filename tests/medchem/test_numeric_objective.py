"""Native numerical auxiliary losses on CPU, including the production session."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("PIL")
safetensors = pytest.importorskip("safetensors.torch")

from test_learning_objectives import (
    CFG,
    TinyProcessor,
    _audit_session,
    _case,
    _example,
)

from rsi.medchem import numeric_objective as num
from rsi.medchem import reasoning, train
from rsi.medchem.common import digest, dumps
from rsi.medchem.tasks import MedChemFamily


class LowRankBackbone(torch.nn.Module):
    """A tiny causal feature extractor with one trainable rank-one residual."""

    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(3, 128, bias=False).requires_grad_(False)
        self.lora_A = torch.nn.Parameter(torch.tensor([[0.1, 0.3, 0.6]]))
        self.lora_B = torch.nn.Parameter(torch.tensor([[0.1], [0.2], [0.4]]))
        self.seen = []

    def forward(self, input_ids, logits_to_keep, **kwargs):
        self.seen.append(input_ids.tolist())
        x = input_ids.float().unsqueeze(-1).expand(-1, -1, 3).cumsum(dim=1) / 100
        h = x + x @ self.lora_A.T @ self.lora_B.T
        return self.lm_head(h[logits_to_keep])


@pytest.mark.parametrize(
    "family,variant,metrics",
    [
        ("prediction", 0, ("ordinal_loss", "distance_loss")),
        ("prediction", 1, ("classification_loss", "classification_loss")),
        ("ranking", 0, ("ranking_loss", "ranking_loss")),
        ("ranking", 1, ("membership_loss", "set_loss")),
    ],
)
def test_head_reaches_lora_without_prefix_or_inference_state(family, variant, metrics):
    case = _case()
    proc, model = TinyProcessor(), LowRankBackbone()
    source = num.NumericObjective([case, _case("other", 2.5)])
    task = MedChemFamily().make(case, family, 13, gen=10, difficulty=2, variant=variant)
    ex = train.Example(task, dumps(task.verifier_spec["expected"]))
    encoded = train.encode(proc, ex, CFG, allow_windows=True)
    item, status = source.prepare(task, proc, CFG, encoded=encoded)
    assert status == "examples" and item.metrics == metrics
    before = torch.get_rng_state()
    head = num.make_head(model)
    assert torch.equal(before, torch.get_rng_state())
    assert set(model.state_dict()) == {"lora_A", "lora_B", "lm_head.weight"}
    loss = sum(item.loss(model, head)) / 2
    loss.backward()
    assert model.seen == [encoded["ids"][:, : -len(encoded["labels"])].tolist()]
    assert model.lora_A.grad.norm() > 0 and model.lora_B.grad.norm() > 0
    assert head.weight.grad.norm() > 0
    assert model.lm_head.weight.grad is None
    assert not model.lm_head._forward_pre_hooks


def test_ties_keep_equal_scores_and_empty_sets_train_all_negatives():
    scores = torch.tensor([1.0, -1.0, 0.0], requires_grad=True)
    num.ranking_loss(scores, torch.tensor([2.0, 2.0, 2.0])).backward()
    assert scores.grad[0] > 0 > scores.grad[1]
    assert scores.grad.sum().item() == pytest.approx(0, abs=1e-7)
    for labels in ([0.0] * 3, [1.0, 0.0, 1.0]):
        target = torch.tensor(labels)
        for term in range(2):
            logits = torch.zeros(3, requires_grad=True)
            num.selection_loss(logits, target)[term].backward()
            assert torch.equal(logits.grad.sign(), 1 - 2 * target)


def test_training_head_and_moments_resume_but_never_enter_serving_files(
    tmp_path, monkeypatch
):
    case = _case()
    cases = [case, _case("other", 3.1)]
    trainer = _audit_session(tmp_path, monkeypatch, cases)
    mix = [_example(case)]
    for family, variant in (("prediction", 1), ("ranking", 0), ("ranking", 1)):
        task = MedChemFamily().make(case, family, 2, difficulty=1, variant=variant)
        mix.append(train.Example(task, dumps(task.verifier_spec["expected"])))
    key = digest("numeric")
    meta = {
        "loss_profile": reasoning.PROFILE,
        "recipe": {
            "learning_v3": True,
            "native_learning": True,
            "numeric_distance": True,
            "field_loss": True,
        },
    }
    metrics = trainer.train_step(mix, 3e-5, key=key, parent="M0", metadata=meta)
    assert metrics["numeric_distance_examples"] == 4
    assert metrics["numeric_head_grad_norm"] > 0
    for tag in ("ranking_loss", "classification_loss", "set_loss", "membership_loss"):
        assert metrics[tag] > 0
    assert set(
        safetensors.load_file(tmp_path / key / "adapter" / "adapter_model.safetensors")
    ) == {"delta"}
    fresh = _audit_session(tmp_path, monkeypatch, cases)
    assert not torch.equal(fresh.numeric_head.weight, trainer.numeric_head.weight)
    fresh.start(key)
    for name, a in trainer.numeric_head.named_parameters():
        b = fresh.numeric_head.get_parameter(name)
        assert torch.equal(a, b)
        for k in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(
                trainer.optimizer.state[a][k], fresh.optimizer.state[b][k]
            )
