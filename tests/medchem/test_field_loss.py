"""CPU checks for JSON component weighting and training-only attribution."""

import json
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import field_loss as fld
from rsi.medchem import practice, reasoning, session, train
from rsi.medchem.common import dumps
from rsi.medchem.gradient_probe import GradientProbe
from rsi.medchem.tasks import MedChemFamily


class CharTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def __call__(self, text, **kwargs):
        return {
            "input_ids": list(map(ord, text)),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def payload(text, n=0):
    headers = [1, 2] + [9] * n + [3, 1, 4] if n else [1, 4]
    return torch.tensor(headers + list(map(ord, text)) + [3, 5])


def example(answer):
    task = SimpleNamespace(
        kind="medchem", verifier_spec={"skills": ["prediction", "structure"]}
    )
    return train.Example(task, answer)


def test_primary_first_changes_only_direct_compound_answer():
    ex = example('{"smiles":"CC","unit":"nM","value":1.23e-07}')
    changed = fld.primary_first(ex)
    assert changed.answer == '{"unit":"nM","value":1.23e-07,"smiles":"CC"}'
    assert json.loads(changed.answer) == json.loads(ex.answer)
    assert fld.primary_first(changed) is changed
    for untouched in (
        replace(ex, sampled_ids=[3]),
        replace(ex, reasoning="native"),
        replace(ex, privileged="reference"),
        replace(ex, feedback="revision"),
    ):
        assert fld.primary_first(untouched) is untouched


@pytest.mark.parametrize("thinking", [0, 11, 9200])
@pytest.mark.parametrize(
    "text",
    [
        ' {"smiles":"CCC","value":0.0007,"unit":"x"} ',
        '{"order":["B",["A","C"]],"smiles":"C\\\\C"}',
        '{"smiles":"C","selected":[]}',
        '{"above":true,"smiles":"C"}',
    ],
)
def test_token_accounting_and_gradients(thinking, text):
    ex = example(text.strip())
    labels = payload(text, thinking)
    proc = SimpleNamespace(tokenizer=CharTokenizer())
    tags = fld.target_spans(proc, ex, labels, thinking)
    assert len(tags) == len(labels) and "unmapped" not in tags
    legacy = reasoning.partition(len(labels), thinking)
    weights = fld.normalized_weights(legacy, tags)
    rows = fld.summarize(tags, weights.tolist(), weights.tolist(), 0.5)
    assert sum(v["tokens"] for v in rows.values()) == len(labels)
    assert sum(v["weight"] for v in rows.values()) == pytest.approx(0.5)
    assert rows["opening"]["weight"] == pytest.approx(0.05)
    answer_mass = 0.25 if thinking else 0.45
    if thinking:
        assert rows["thinking"]["weight"] == pytest.approx(0.2)
    assert rows["structure"]["weight"] == pytest.approx(0.4 * answer_mass)
    assert rows["syntax"]["weight"] == pytest.approx(0.2 * answer_mass)
    assert sum(
        rows[k]["weight"] for k in ("primary", "unit", "value") if k in rows
    ) == pytest.approx(0.4 * answer_mass)
    # The teacher distribution at the opening stays exactly the same.
    assert torch.equal(weights[:2], legacy[:2])
    if thinking:
        assert torch.equal(weights[2 : 3 + thinking], legacy[2 : 3 + thinking])
    prompt = torch.ones(4, dtype=torch.long)
    encoded = {"ids": torch.cat((prompt, labels))[None], "labels": labels}
    offset = 0
    logits = torch.zeros(len(labels), 4, requires_grad=True)
    prior = torch.eye(4)[:2]
    for window, _ in train.training_windows(encoded, None, 1024):
        part = slice(offset, offset + len(window["labels"]))
        reasoning.weighted_loss(
            logits[part], window["labels"] % 4, weights[part], prior[part]
        ).sum().backward()
        offset = part.stop
    assert offset == len(weights)
    assert torch.allclose(logits.grad.abs().sum(1), 1.5 * weights)


def test_unmappable_tokenization_preserves_legacy_and_boundary_tags():
    class Different(CharTokenizer):
        def __call__(self, *args, **kwargs):
            encoded = super().__call__(*args, **kwargs)
            encoded["input_ids"][0] = 999
            return encoded

    ex = example('{"value":7}')
    ids = payload(ex.answer, 2)
    tags = fld.target_spans(SimpleNamespace(tokenizer=Different()), ex, ids, 2)
    assert tags.count("unmapped") == len(ex.answer)
    assert tags[-2:] == ["syntax", "syntax"]
    weights = reasoning.partition(len(ids), 2)
    assert fld.normalized_weights(weights, tags) is weights


def test_token_crossing_syntax_boundary_keeps_single_value_owner():
    class BPE(CharTokenizer):
        def decode(self, ids, **kwargs):
            return '{"above":true}'

        def __call__(self, *args, **kwargs):
            return {"input_ids": [7, 8], "offset_mapping": [(0, 8), (8, 14)]}

    labels = torch.tensor([1, 4, 7, 8, 3, 5])
    ex = example('{"above":true}')
    tags = fld.target_spans(SimpleNamespace(tokenizer=BPE()), ex, labels, 0)
    assert tags == ["opening", "opening", "syntax", "primary", "syntax", "syntax"]


def test_structure_exercise_rechecks_graph_and_keeps_smiles_primary():
    case = {
        "group": "fixture",
        "unit": "x",
        "endpoint": "synthetic",
        "compounds": [{"smiles": "O", "value": 1}, {"smiles": "C", "value": 2}],
    }
    task = practice.structures(MedChemFamily().make(case, "structure", 7))
    data = task.verifier_spec["expected"]
    ex = train.Example(task, dumps(data))
    ordered = fld.primary_first(session._target(ex))
    assert list(json.loads(ordered.answer)) == ["smiles", "graph"]
    ids = payload(ordered.answer)
    tags = fld.target_spans(SimpleNamespace(tokenizer=CharTokenizer()), ordered, ids, 0)
    assert {"structure", "graph"} <= set(tags)
    weights = fld.normalized_weights(reasoning.partition(len(ids), 0), tags)
    assert sum(
        w for t, w in zip(tags, weights.tolist()) if t == "graph"
    ) == pytest.approx(0.36)
    with pytest.raises(ValueError, match="graph"):
        session._target(replace(ex, answer=dumps(dict(data, graph={}))))


def test_gradient_probe_is_rng_neutral_bounded_and_observes_increments():
    p = torch.nn.Parameter(torch.zeros(2))
    q = torch.nn.Parameter(torch.zeros(10000))
    py_state = random.getstate()
    torch_state = torch.get_rng_state()
    probe = GradientProbe({"p": p, "q": q}, "all", 35)
    for family, gradient in (
        ("ranking", [2.0, 0.0]),
        ("structure", [1.0, 0.0]),
        ("ranking", [1.0, 0.0]),
        ("planner", [1.0, 0.0]),
    ):
        p.grad = torch.tensor(gradient)
        probe.observe(family)
        assert p.grad.tolist() == gradient and q.grad is None
    report = probe.summary()
    assert random.getstate() == py_state and torch.equal(
        torch.get_rng_state(), torch_state
    )
    assert report["coordinates"] == 258 and report["norm"] == 1.0
    assert report["families"]["ranking"] == {"norm": 2.0, "cosine": 1.0}
    assert report["pairs"]["ranking/structure"] == -1.0
    assert report["families"]["planner"]["cosine"] is None
    assert json.loads(dumps(report)) == report


@pytest.mark.parametrize("partner", [False, True])
def test_analogue_order_follows_dependencies_for_direct_targets_only(partner):
    ex = example(
        dumps(
            {
                "record": "R1",
                "size": 4,
                "charge": 0,
                **(
                    {"partners": ["B"], "directions": {"B": "higher"}}
                    if partner
                    else {"second": "B"}
                ),
            }
        )
    )
    ex.task.verifier_spec = {"family": "analogue", "skills": ["structure"]}
    ordered = fld.primary_first(ex)
    assert json.loads(ordered.answer) == json.loads(ex.answer)
    names = list(json.loads(ordered.answer))
    assert names[0] == "record"
    if partner:
        assert names.index("partners") < names.index("directions")
    sampled = replace(ex, reasoning="opaque", sampled_ids=[1, 2, 3])
    assert fld.primary_first(sampled) is sampled
    tags = fld.target_spans(
        SimpleNamespace(tokenizer=CharTokenizer()), ordered, payload(ordered.answer), 0
    )
    assert tags.count("record") == 2


def test_numeric_practice_answer_must_pass_both_checks():
    case = {
        "group": "fixture",
        "unit": "x",
        "endpoint": "synthetic",
        "compounds": [{"smiles": "O", "value": 1}, {"smiles": "C", "value": 2}],
    }
    task = practice.numeric(MedChemFamily().make(case, "prediction", 7))
    data = task.verifier_spec["expected"]
    ex = train.Example(task, dumps(data))
    ordered = fld.primary_first(session._target(ex))
    assert list(json.loads(ordered.answer))[-1] == "magnitude"
    with pytest.raises(ValueError, match="numeric"):
        session._target(replace(ex, answer=dumps(dict(data, magnitude=9))))
