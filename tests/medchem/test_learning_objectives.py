"""No GPU or network. Exercise real causal position selection, AdamW and attribution."""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("PIL")
safetensors = pytest.importorskip("safetensors.torch")

from rsi.medchem import field_loss, numeric_loss, reasoning, session, train
from rsi.medchem.balanced_stream import paired_view
from rsi.medchem.common import digest, dumps, write
from rsi.medchem.gradient_audit import GradientAudit
from rsi.medchem.tasks import MedChemFamily
from rsi.train.data import CONTENT_TEXT, END_MESSAGE, END_SAMPLING, MESSAGE_MODEL


def _case(group="first", hidden=777.0, endpoint="Solubility", unit="mg/L"):
    return {
        "group": group,
        "unit": unit,
        "endpoint": endpoint,
        "compounds": [
            {"smiles": "C", "value": hidden},
            {"smiles": "O", "value": 2.0},
            {"smiles": "N", "value": 3.0},
        ],
    }


def _example(case):
    task = MedChemFamily().make(case, "prediction", 23, target_smiles="C", difficulty=2)
    return train.Example(task, dumps(task.verifier_spec["expected"]))


def test_causal_centers_exclude_self_and_other_endpoints_and_units():
    first, changed = _case(), _case(hidden=999.0)
    second = _case("other", 10.0)
    extra = [_case("log", endpoint="LogP"), _case("other_unit", unit="mM")]
    obj = numeric_loss.NumericObjective([first, second] + extra)
    revised = numeric_loss.NumericObjective([changed, second])
    task, other_task = _example(first).task, _example(changed).task
    centers = obj.centers(task.group_id)
    assert centers == revised.centers(task.group_id)
    assert centers == pytest.approx(torch.tensor([2, 3, 10]).log10().tolist())
    assert obj.targets(task) != revised.targets(other_task)
    assert task.prompt == other_task.prompt and task.task_id == other_task.task_id
    assert not hasattr(obj, "question")  # no alternate model-facing query
    assert numeric_loss.log_value(-1.5, "LogP") == -1.5
    with pytest.raises(ValueError, match="match training source"):
        obj.targets(_example(changed).task)
    with pytest.raises(ValueError, match="training split"):
        obj.targets(_example(_case("other_doc")).task)
    for row in (dict(first, role="gate"), dict(first, split="skills-dev-v1")):
        with pytest.raises(ValueError, match="distinct training"):
            numeric_loss.NumericObjective([row])


def test_distance_and_order_preserve_magnitude_and_have_gradients():
    centers = torch.tensor([-2.0, -0.5, 0.0, 1.0, 2.0])
    point_mass = torch.eye(5)
    for fn in (numeric_loss.ordinal_loss, numeric_loss.distance_loss):
        v = fn(point_mass, centers, -0.5)
        assert v[1] == 0 and 0 < v[2] < v[3] < v[4]
        logits = torch.zeros(5, requires_grad=True)
        fn(logits.softmax(0), centers, -0.5).backward()
        assert logits.grad[1] < 0 < logits.grad[-1]


def test_v3_primary_budgets_are_independent_of_payload_lengths():
    def shares(payload, protected=True):
        tags = ["opening"] * 2 + payload + ["syntax"] * 2
        weights = field_loss.normalized_weights(
            reasoning.partition(len(tags), 0), tags, protect=protected
        ).tolist()
        return {
            tag: sum(w for k, w in zip(tags, weights, strict=True) if k == tag)
            for tag in set(tags)
        }

    tags = ["structure"] * 4 + ["graph"] * 100
    assert shares(tags, False)["structure"] == pytest.approx(0.36)
    assert shares(tags)["structure"] == pytest.approx(0.72)
    assert shares(["graph"] * 20)["graph"] == pytest.approx(0.72)
    assert shares(["record"] + ["primary"] * 150)["record"] == pytest.approx(0.36)
    ex = _example(_case())
    ex.task.verifier_spec["paired_smiles_first"] = True
    assert field_loss.primary_first(ex) is ex
    ex.task.verifier_spec["paired_smiles_first"] = False
    assert field_loss.primary_first(ex) is ex


def test_full_gradient_audit_separates_cancellation_and_optimizer_direction():
    p = torch.nn.Parameter(torch.zeros(1200))
    q = torch.nn.Parameter(torch.ones(40))
    audit = GradientAudit({"p": p, "q": q}, "all")
    p.grad = torch.zeros_like(p)
    for name, x in (("structure", 1), ("prediction", -2), ("structure", 4)):
        p.grad[777] += x
        audit.observe(name)
    assert p.grad[777] == 3 and q.grad is None
    torch.nn.utils.clip_grad_norm_([p, q], 0.5)
    before = [p.detach().clone(), q.detach().clone()]
    torch.optim.AdamW([p, q], lr=0.1).step()
    report = audit.finish(before)
    assert report["coordinates"] == 1240
    assert report["norm"] == pytest.approx(3)
    assert report["post_clip_norm"] == pytest.approx(0.5)
    assert report["parameter_delta_l2"] == pytest.approx(0.1)
    assert report["families"]["structure"]["norm"] == pytest.approx(5)
    assert report["families"]["structure"]["examples"] == 2
    assert report["families"]["prediction"]["descent_cosine"] == pytest.approx(-1)
    assert report["pairs"]["prediction/structure"] == pytest.approx(-1)


class TinyProcessor:
    image_token_id = 127
    special = (MESSAGE_MODEL, CONTENT_TEXT, END_MESSAGE, END_SAMPLING)

    @property
    def tokenizer(self):
        return self

    def __len__(self):
        return 128

    def convert_tokens_to_ids(self, tokens):
        return [self.special.index(k) + 1 for k in tokens]

    def encode(self, text, **kwargs):
        for i, token in enumerate(self.special):
            text = text.replace(token, chr(i + 1))
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"][0]["text"]

    def __call__(self, text, images=None, **kwargs):
        if images is None:
            return {
                "input_ids": self.encode(text),
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }
        return SimpleNamespace(
            input_ids=torch.tensor([[8] + [127] * len(images)]),
            pixel_values=torch.ones((len(images), 1)),
            image_grid_thw=torch.ones((len(images), 3), dtype=torch.long),
        )


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.ones(2))
        self.lm_head = torch.nn.Linear(2, 128, bias=False)
        self.lm_head.requires_grad_(False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.arange(256).reshape(128, 2) / 150)

    def disable_adapter(self):
        return contextlib.nullcontext()

    def forward(self, input_ids, logits_to_keep, **kwargs):
        return self.lm_head(self.delta.expand(input_ids[logits_to_keep].numel(), -1))

    def save_pretrained(self, path, **kw):
        folder = Path(path)
        folder.mkdir()
        safetensors.save_file(
            {"delta": self.delta}, folder / "adapter_model.safetensors"
        )
        write(folder / "adapter_config.json", {"r": 1})


CFG = {"effort": "low", "max_seq_len": 22, "top_k": 16, "rank": 1}


def test_auxiliary_forward_has_no_answer_prefix_and_no_label_aliasing():
    case, proc = _case(), TinyProcessor()
    objective = numeric_loss.NumericObjective([case, _case("other", 10.0)])
    task = _example(case).task
    encoded = train.encode(proc, _example(case), CFG, allow_windows=True)
    exercise, status = objective.prepare(task, proc, CFG, encoded=encoded)
    assert status == "examples"
    assert exercise.batch["ids"].tolist() == [[8, 127, 127, 127]]
    assert exercise.batch["cols"].tolist() == [3]
    assert not hasattr(exercise, "candidates")
    unavailable = numeric_loss.NumericObjective([case])
    assert unavailable.prepare(task, proc, CFG, encoded=encoded) == (
        None,
        "insufficient_centers",
    )
    assert objective.prepare(task, proc, dict(CFG, max_seq_len=3), encoded=encoded) == (
        None,
        "prompt_overflow",
    )
    # Neither digit tokenization nor an extra template call may be required.
    proc.encode = lambda *a, **kw: pytest.fail("retokenized numeric exercise")
    assert objective.prepare(task, proc, CFG, encoded=encoded)[1] == "examples"


@pytest.mark.parametrize("enabled", [True, False])
def test_optimizer_commits_numeric_position_once_across_windows(
    tmp_path, monkeypatch, enabled
):
    def load(self, key, seed):
        self.proc = TinyProcessor()
        return TinyModel(), {}

    monkeypatch.setattr(session.TrainerSession, "_load", load)
    primary = _case()
    trainer = session.TrainerSession(tmp_path, CFG, 42).start()
    trainer.numeric_objective = numeric_loss.NumericObjective(
        [primary, _case("other", 10.0)]
    )
    ex = _example(primary)
    metadata = {
        "loss_profile": reasoning.PROFILE,
        "recipe": {
            "learning_v3": True,
            "numeric_distance": enabled,
            "gradient_audit": True,
            "field_loss": True,
            "numeric_weighting": "value",
        },
    }
    metrics = trainer.train_step(
        [ex], 3e-5, key=digest(1), parent="M0", metadata=metadata
    )
    assert (
        metrics["numeric_distance_examples"] == 1
        if enabled
        else "numeric_distance_examples" not in metrics
    )
    (detail,) = metrics["per_example"]
    fields = detail["fields"]
    assert sum(f["weight"] for f in fields.values()) == pytest.approx(1)
    assert sum(f["loss"] for f in fields.values()) == pytest.approx(metrics["loss"])
    assert sum(f["tokens"] for f in fields.values()) == metrics["tokens"]
    assert metrics["training_windows"] == detail["windows"] > 1
    assert metrics["tokens"] == len(ex.answer) + 4 + int(enabled)
    assert "numeric_distance" not in detail.get("after_omission", {})
    audit = metrics["gradient_audit"]
    assert audit["norm"] == pytest.approx(metrics["grad_norm"])
    assert audit["parameter_delta_l2"] == pytest.approx(metrics["parameter_delta_l2"])
    if enabled:
        assert fields["numeric_distance"]["loss"] == pytest.approx(
            metrics["ordinal_loss"] + metrics["distance_loss"]
        )
        assert fields["numeric_distance"]["weight"] == pytest.approx(
            fields["value"]["weight"] / 3
        )
    else:
        assert "numeric_distance" not in fields
    assert ex.answer not in dumps(metrics)


def _audit_session(root, monkeypatch, cases):
    def load(self, key, seed):
        self.proc = TinyProcessor()
        return TinyModel(), {}

    monkeypatch.setattr(session.TrainerSession, "_load", load)
    trainer = session.TrainerSession(root, CFG, 42).start()
    trainer.numeric_objective = numeric_loss.NumericObjective(cases)
    return trainer


def test_successful_retry_measures_topic_and_all_panel_views(tmp_path, monkeypatch):
    case = _case()
    trainer = _audit_session(tmp_path, monkeypatch, [case])
    task = _example(case).task
    tasks = [paired_view(task, view) for view in ("full", "prediction", "structure")]
    tasks.append(MedChemFamily().make(case, "prediction", 23, variant=1))
    examples = [train.Example(t, dumps(t.verifier_spec["expected"])) for t in tasks]
    original = reasoning.opening_policy
    calls = 0

    def fail_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise torch.cuda.OutOfMemoryError("simulated ordinary window failure")
        return original(*args)

    monkeypatch.setattr(reasoning, "opening_policy", fail_second)
    metrics = trainer.train_step(
        examples,
        3e-5,
        key=digest(1),
        parent="M0",
        metadata={
            "loss_profile": reasoning.PROFILE,
            "recipe": {"learning_v3": True, "gradient_audit": True},
        },
    )
    assert metrics["oom_retry_index"] == 1 and calls == 6
    audit = metrics["gradient_audit"]
    assert audit["norm"] == pytest.approx(metrics["grad_norm"])
    assert audit["families"]["prediction"]["examples"] == 3
    assert audit["families"]["structure"]["examples"] == 1
    assert set(audit["formats"]) == {
        "prediction:estimation:full",
        "prediction:estimation:prediction",
        "structure:transcription:structure",
        "prediction:classification:single",
    }
    assert all(x["examples"] == 1 for x in audit["formats"].values())
    assert len(audit["format_pairs"]) == 6
    assert all(v is not None for v in audit["format_pairs"].values())


@pytest.mark.parametrize("failure", ["prepare", "backward", "both_examples"])
def test_numeric_only_oom_replays_exact_unreserved_batch(
    tmp_path, monkeypatch, failure
):
    cases = [_case(), _case("other", 10.0)]
    examples = [_example(case) for case in cases]
    control = _audit_session(tmp_path / "control", monkeypatch, cases)
    trainer = _audit_session(tmp_path / "replay", monkeypatch, cases)
    affected = {cases[1]["group"]}
    if failure == "both_examples":
        affected.add(cases[0]["group"])
    metadata = {
        "loss_profile": reasoning.PROFILE,
        "recipe": {
            "learning_v3": True,
            "field_loss": True,
            "numeric_distance": True,
            "gradient_audit": True,
        },
        "strategy_probe": {"field": "numeric_distance", "previous": False},
    }
    reference_prepare = control.numeric_objective.prepare
    original = trainer.numeric_objective.prepare
    failed = []

    def skip(task, *args, **kwargs):
        if task.group_id in affected:
            return None, "insufficient_centers"
        return reference_prepare(task, *args, **kwargs)

    def fail(task, *args, **kwargs):
        if task.group_id not in affected:
            return original(task, *args, **kwargs)
        failed.append(task.group_id)
        if failure == "prepare":
            torch.rand(3)
            raise torch.cuda.OutOfMemoryError("simulated auxiliary preparation")

        def loss(model, head):
            # Mimic a failure after accumulating a partial auxiliary gradient.
            (model.delta * torch.rand(2)).sum().backward()
            raise torch.cuda.OutOfMemoryError("simulated auxiliary backpropagation")

        return SimpleNamespace(loss=loss), "examples"

    monkeypatch.setattr(control.numeric_objective, "prepare", skip)
    monkeypatch.setattr(trainer.numeric_objective, "prepare", fail)
    kwargs = {"key": digest(1), "parent": "M0", "metadata": metadata}
    reference = control.train_step(examples, 3e-5, **kwargs)
    rng = torch.get_rng_state()
    metrics = trainer.train_step(examples, 3e-5, **kwargs)
    assert torch.equal(torch.get_rng_state(), rng)
    assert set(failed) == affected and len(failed) == len(affected)
    assert metrics["numeric_distance_oom_fallback"] == len(affected)
    assert metrics.get("numeric_distance_examples", 0) == 2 - len(affected)
    assert metrics.get("strategy_weight_changes", 0) == 2 - len(affected)
    assert trainer.binding["dropped"] == 0 and trainer.step == 1
    for field in ("tokens", "loss", "peft", "grad_norm", "gradient_audit"):
        assert metrics[field] == reference[field]
    for i, case in enumerate(cases):
        actual = metrics["per_example"][i]
        assert actual["fields"] == reference["per_example"][i]["fields"]
        if case["group"] in affected:
            assert actual["numeric_distance"] == "oom_fallback"
            assert "numeric_distance" not in actual["fields"]
