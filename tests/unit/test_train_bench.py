"""scripts/bench_trainers.py without a GPU: the configuration matrix, the synthetic data, the table
and the diagnostic simulation (the measurements themselves need a GPU and are not run here)."""
import importlib.util
from pathlib import Path

import pytest

from rsi.train import data as D


def _script():
    spec = importlib.util.spec_from_file_location(
        "bench_trainers", Path(__file__).resolve().parents[2] / "scripts" / "bench_trainers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_configuration_changes_one_thing_and_groups_only_equal_models(capsys):
    b = _script()
    assert b.main(["--list"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == len(b.MATRIX) and listed[0].startswith("sft_ref")
    model_keys = ("trainer", "rank", "lora_modules", "lora_layers")
    groups: dict = {}
    for name in b.MATRIX:
        c = b.config(name)
        assert set(c["change"]) <= set(b.REFERENCE) and c["name"] == name
        if c["group"]:
            groups.setdefault(c["group"], []).append(c)
    for members in groups.values():  # a group compares first steps: one model, one set of examples
        assert len(members) >= 2 and len({tuple(str(m[k]) for k in model_keys) for m in members}) == 1
        # the same tokens in the first optimiser step, however they are split
        assert len({m["seq_len"] * m["docs_per_row"] * m["batch_size"] * m["grad_accum"] for m in members}) == 1
    with pytest.raises(SystemExit):
        b.main(["--list", "--configs", "sft_ref,nope"])


def test_synthetic_batches_are_deterministic_and_of_the_configured_shape():
    b = _script()
    cfg = b.config("sft_2048_bs4_accum1")
    micro = b.build_batches(cfg, steps=2, seed=1)
    assert len(micro) == 2 and [len(mb) for mb in micro] == [4, 4]
    e = micro[0][0]
    assert len(e) == 2048 and e.n_prompt == 409 and e.n_target == 2048 - 409
    assert b.build_batches(cfg, steps=2, seed=1) == micro and b.build_batches(cfg, steps=2, seed=2) != micro
    # the packed and the padded configuration see the same examples
    packed, padded = b.build_batches(b.config("sft_1024x4_packed"), 1, 0), b.build_batches(b.config("sft_1024x4_padded"), 1, 0)
    assert packed == padded and len(D.pack_examples(packed[0])) == 4096
    r = b.build_batches(b.config("opsd_ref"), steps=1, seed=0)[0][0]
    assert len(r.teacher_ids) == len(r.student_ids) + 256 and r.n_output == 4096 - 819
    g = b.grpo_rollouts(b.config("grpo_ref"), seed=0)
    assert len(g) == 256 and [x.advantage for x in g[:2]] == [1.0, -1.0]


def test_table_and_diagnostic_simulation_print():
    b = _script()
    rows = [{"name": "sft_ref", "trainer": "sft", "change": {}, "load_s": 20.0, "reuse_s": 0.5, "dloss": "-"},
            {"name": "sft_head_chunk1024", "trainer": "sft", "change": {"head_chunk": 1024}, "dloss": 1e-7,
             "check": {"max_abs_diff": 0.0, "positions": 256}},
            {"name": "sft_1024x4_packed", "trainer": "sft", "change": {"packing": True},
             "check": {"ok": False, "reason": "x"}, "error": "packing refused: x"}]
    t = b.table(rows).splitlines()
    assert t[0].startswith("| name | trainer | change | load_s") and len(t) == 5
    assert "head_chunk=1024" in t[3] and "head ok 0" in t[3] and "pack refused" in t[4]
    sim = b.diagnostic_table(sizes=(50,), samples=(8, 50), rounds=50).splitlines()
    assert sim[0].startswith("| sample | rollouts | rounds | misjudged") and len(sim) == 4
