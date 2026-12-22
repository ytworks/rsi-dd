"""What the evaluator accepts as a candidate adapter (rsi/eval/adapter_check.py)."""
import json
import os
import pickle
import struct
import zipfile

import pytest

from rsi.eval.adapter_check import (
    CONFIG_FILE,
    FILE,
    INKLING2_MINI_ATTN,
    AdapterRejected,
    AdapterSpec,
    admit,
    check_file,
    evaluator_config,
    synthesize,
    verify,
)
from rsi.train.adapter_convert import ATTN_MODULES, convert

SPEC = AdapterSpec(rank=2, layers=2, modules=(("wk_dv", 4, 2), ("wq_du", 4, 6)))


def read(path):
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    return json.loads(raw[8:8 + n]), raw[8 + n:]


def write(path, header, data):
    blob = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)
    return path


@pytest.fixture
def good(tmp_path):
    return synthesize(tmp_path / "cand", SPEC, fill=0.5) / FILE


def test_a_well_formed_adapter_is_accepted(good):
    c = check_file(good, SPEC)
    assert c.n_tensors == 8 and c.size == good.stat().st_size and len(c.sha256) == 64
    assert check_file(good, SPEC) == c  # the hash is of the file's bytes


def test_default_layout_is_inkling2_mini():
    spec = AdapterSpec(rank=16)
    want = spec.expected()
    assert len(want) == 240 and spec.data_bytes == 34996224  # the adapter trained in Phase 0 (docs/compat.md)
    assert want["base_model.model.model.llm.layers.23.attn.wo_ud.lora_A.weight"] == (16, 3072)
    assert want["base_model.model.model.llm.layers.0.attn.wk_dv.lora_B.weight"] == (1024, 16)
    assert {m for m, _, _ in INKLING2_MINI_ATTN} == {v.split(".")[1] for v in ATTN_MODULES.values()}
    assert spec.alpha == 16 and AdapterSpec(rank=16, lora_alpha=32).alpha == 32


def test_the_trainers_adapter_converts_to_the_accepted_layout(tmp_path):
    peft = synthesize(tmp_path / "peft", SPEC, fill=1.0, naming="peft")
    convert(peft, tmp_path / "vllm")
    assert check_file(tmp_path / "vllm" / FILE, SPEC).n_tensors == 8
    with pytest.raises(AdapterRejected, match="unexpected tensor"):
        check_file(peft / FILE, SPEC)  # trainer names are not what is served


@pytest.mark.parametrize("change, reason", [
    (lambda h: h.update({"base_model.model.model.llm.layers.0.mlp.experts.lora_A.weight":
                         {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]}}), "unexpected tensor"),
    (lambda h: h.update(extra={"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}), "unexpected tensor"),
    (lambda h: h.pop("base_model.model.model.llm.layers.1.attn.wq_du.lora_B.weight"), "missing"),
    (lambda h: h["base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight"].update(dtype="F16"), "dtype"),
    (lambda h: h["base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight"].update(shape=[4, 2]), "shape"),
    (lambda h: h["base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight"].update(data_offsets=[0, 8]),
     "data region"),
    (lambda h: h["base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight"].update(code="import os"),
     "malformed tensor entry"),
    (lambda h: h.update(__metadata__={"format": {"nested": 1}}), "__metadata__"),
])
def test_headers_that_are_not_exactly_the_expected_adapter_are_rejected(good, change, reason):
    header, data = read(good)
    change(header)
    with pytest.raises(AdapterRejected, match=reason):
        check_file(write(good, header, data), SPEC)


def test_another_rank_is_rejected(tmp_path):
    other = synthesize(tmp_path / "r4", AdapterSpec(rank=4, layers=2, modules=SPEC.modules)) / FILE
    with pytest.raises(AdapterRejected, match="shape"):
        check_file(other, SPEC)


def test_overlapping_regions_trailing_bytes_and_duplicate_keys_are_rejected(good):
    header, data = read(good)
    names = sorted(header)
    a, b = header[names[0]], header[names[1]]
    size = a["data_offsets"][1] - a["data_offsets"][0]
    if b["data_offsets"][1] - b["data_offsets"][0] == size:
        swapped = dict(header)
        swapped[names[1]] = {**b, "data_offsets": list(a["data_offsets"])}  # two tensors share one region
        with pytest.raises(AdapterRejected, match="overlap or leave a gap"):
            check_file(write(good, swapped, data), SPEC)
    with pytest.raises(AdapterRejected, match="belong to no tensor"):
        check_file(write(good, header, data + b"\0" * 16), SPEC)
    blob = json.dumps(header, separators=(",", ":"))
    dup = (blob[:-1] + "," + json.dumps(names[0]) + ":" + json.dumps(header[names[0]]) + "}").encode()
    good.write_bytes(struct.pack("<Q", len(dup)) + dup + data)
    with pytest.raises(AdapterRejected, match="repeats the key"):
        check_file(good, SPEC)


def test_pickles_zip_archives_and_garbage_are_rejected(tmp_path):
    p = tmp_path / FILE
    p.write_bytes(pickle.dumps({"lora_A": [1.0] * 64}, protocol=4))
    with pytest.raises(AdapterRejected, match="pickle / zip"):
        check_file(p, SPEC)
    with zipfile.ZipFile(p, "w") as z:  # what torch.save writes
        z.writestr("archive/data.pkl", pickle.dumps([1, 2, 3]))
    with pytest.raises(AdapterRejected, match="pickle / zip"):
        check_file(p, SPEC)
    p.write_bytes(b"\x10" + b"\0" * 7 + b"not json at all!")
    with pytest.raises(AdapterRejected, match="not valid JSON"):
        check_file(p, SPEC)
    p.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(AdapterRejected, match="implausible"):
        check_file(p, SPEC)
    p.write_bytes(b"abc")
    with pytest.raises(AdapterRejected, match="too short"):
        check_file(p, SPEC)


def test_size_limit_and_links(good, tmp_path):
    small = AdapterSpec(rank=2, layers=2, modules=SPEC.modules, max_bytes=100)
    with pytest.raises(AdapterRejected, match="the limit is 100"):
        check_file(good, small)
    with pytest.raises(AdapterRejected, match="larger than the limit"):
        admit(good.parent, tmp_path / "serve", small, "base")
    link = tmp_path / "link.safetensors"
    os.symlink(good, link)
    with pytest.raises(AdapterRejected, match="not a link"):
        check_file(link, SPEC)
    assert not any((tmp_path / "serve").iterdir())  # nothing is left behind by a refused admission


def test_admit_copies_the_weights_and_writes_its_own_config(good, tmp_path):
    cand = good.parent
    # everything else in the candidate's directory is hostile and must not be used
    (cand / CONFIG_FILE).write_text(json.dumps({"r": 64, "lora_alpha": 9999, "modules_to_save": ["lm_head"]}))
    (cand / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ 'PWNED' }}"}))
    (cand / "generation_config.json").write_text(json.dumps({"temperature": 0.0}))
    (cand / "adapter_model.bin").write_bytes(pickle.dumps("boom"))
    a = admit(cand, tmp_path / "serve", SPEC, "base/model")
    assert a.dir == tmp_path / "serve" / a.sha256[:16] and a.sha256 == check_file(good, SPEC).sha256
    assert sorted(p.name for p in a.dir.iterdir()) == [CONFIG_FILE, FILE]
    cfg = json.loads((a.dir / CONFIG_FILE).read_text())
    assert cfg == evaluator_config(SPEC, "base/model") and cfg["r"] == 2 and cfg["lora_alpha"] == 2
    assert cfg["target_modules"] == ["wk_dv", "wq_du"] and cfg["modules_to_save"] is None
    assert (a.dir / FILE).read_bytes() == good.read_bytes()
    assert admit(cand, tmp_path / "serve", SPEC, "base/model") == a  # idempotent
    assert admit(good, tmp_path / "serve", SPEC, "base/model") == a  # the file itself is accepted too
    verify(a.dir, a.sha256, SPEC, "base/model")
    assert sorted(p.name for p in (tmp_path / "serve").iterdir()) == [a.sha256[:16]]


def test_a_directory_without_safetensors_is_rejected(tmp_path):
    d = tmp_path / "cand"
    d.mkdir()
    (d / "adapter_model.bin").write_bytes(pickle.dumps("weights"))
    with pytest.raises(AdapterRejected, match="only safetensors is accepted"):
        admit(d, tmp_path / "serve", SPEC, "base")


def test_verify_notices_a_changed_or_extended_admitted_directory(good, tmp_path):
    a = admit(good.parent, tmp_path / "serve", SPEC, "base")
    (a.dir / "tokenizer_config.json").write_text("{}")
    with pytest.raises(AdapterRejected, match="unexpected files"):
        verify(a.dir, a.sha256, SPEC, "base")
    (a.dir / "tokenizer_config.json").unlink()
    os.chmod(a.dir / CONFIG_FILE, 0o644)
    (a.dir / CONFIG_FILE).write_text(json.dumps({**evaluator_config(SPEC, "base"), "lora_alpha": 64}))
    with pytest.raises(AdapterRejected, match="not the evaluator's"):
        verify(a.dir, a.sha256, SPEC, "base")
    (a.dir / CONFIG_FILE).write_text(json.dumps(evaluator_config(SPEC, "base")))
    other = synthesize(tmp_path / "other", SPEC, fill=9.0) / FILE
    os.chmod(a.dir / FILE, 0o644)
    (a.dir / FILE).write_bytes(other.read_bytes())
    with pytest.raises(AdapterRejected, match="no longer has the content"):
        verify(a.dir, a.sha256, SPEC, "base")
    os.chmod(a.dir / FILE, 0o666)
    with pytest.raises(AdapterRejected, match="writable by others"):
        verify(a.dir, a.sha256, SPEC, "base")
