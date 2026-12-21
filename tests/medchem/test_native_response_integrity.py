import pytest

pytest.importorskip("rdkit")
from test_inference import query

from rsi.medchem import native_io
from rsi.medchem.common import config


@pytest.mark.parametrize(
    "field,value",
    [
        ("answer", "{}"),
        ("reasoning", "語"),
        ("ids", [7]),
        ("finish_reason", "length"),
        ("truncated", True),
        ("tool_calls", [{}]),
        ("checkpoint", "other"),
        ("inference_config_hash", "x"),
        ("seed", 8),
        ("question_id", "other"),
    ],
)
def test_exact_completion_receipt(field, value):
    task, seed, _ = query(6)
    q = native_io.question(task, native_io.policy_hash(config(), task.kind))
    row = {
        "answer": "  { }\n",
        "reasoning": r"語 β ∆ δ SMILES Cl[C@@H] 5 \mathrm{nM}.",
        "ids": [2, 7, 11],
        "finish_reason": "stop",
        "truncated": False,
        "tool_calls": [],
    }
    raw = dict(row)
    row.update(native_io.bind(q, "M0", seed, row))
    assert native_io.verify(q, "M0", seed, row) == row
    assert raw.items() <= row.items()
    with pytest.raises(ValueError, match="changed"):
        native_io.verify(q, "M0", seed, dict(row, **{field: value}))


def test_missing_ids_are_missing_even_in_the_stored_record():
    sample = native_io.response("q", "M0", 0, "思考", " 42 ", None)
    assert sample.generated_ids is None and sample.answer == " 42 "
