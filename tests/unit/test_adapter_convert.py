import json
import struct

import pytest

from rsi.train.adapter_convert import UnsupportedAdapter, convert, convert_key

P = "base_model.model.model.language_model.layers"


def write_adapter(d, tensors):
    header, data, off = {}, b"", 0
    for name, payload in tensors.items():
        header[name] = {"dtype": "U8", "shape": [len(payload)], "data_offsets": [off, off + len(payload)]}
        data += payload
        off += len(payload)
    blob = json.dumps(header).encode()
    (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + data)
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 16, "target_modules": ["x"]}))


def read_adapter(d):
    raw = (d / "adapter_model.safetensors").read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    body = raw[8 + n:]
    return {k: body[v["data_offsets"][0]:v["data_offsets"][1]] for k, v in header.items()}


def test_key_mapping():
    assert convert_key(f"{P}.3.self_attn.q_proj.linear.lora_A.weight") == \
        "base_model.model.model.llm.layers.3.attn.wq_du.lora_A.weight"
    assert convert_key(f"{P}.11.self_attn.o_proj.gate_proj.lora_B.weight") == \
        "base_model.model.model.llm.layers.11.attn.gate_attn.lora_B.weight"


def test_expert_and_unknown_tensors_are_rejected():
    with pytest.raises(UnsupportedAdapter):
        convert_key(f"{P}.0.mlp.experts.lora_A.weight")
    with pytest.raises(UnsupportedAdapter):
        convert_key("something.else")


def test_convert_preserves_bytes(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    tensors = {
        f"{P}.0.self_attn.k_proj.linear.lora_A.weight": b"abc",
        f"{P}.0.self_attn.k_proj.linear.lora_B.weight": b"defgh",
        f"{P}.1.self_attn.o_proj.linear.lora_A.weight": b"ij",
    }
    write_adapter(src, tensors)
    summary = convert(src, dst)
    got = read_adapter(dst)
    assert summary["tensors"] == 3
    assert got == {convert_key(k): v for k, v in tensors.items()}
    cfg = json.loads((dst / "adapter_config.json").read_text())
    assert cfg["r"] == 16 and "wq_du" in cfg["target_modules"]


def test_convert_fails_whole_adapter_on_expert_tensor(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    write_adapter(src, {f"{P}.0.mlp.experts.lora_A.weight": b"x"})
    with pytest.raises(UnsupportedAdapter):
        convert(src, tmp_path / "dst")
