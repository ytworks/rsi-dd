"""Convert a PEFT LoRA adapter trained through Transformers/Unsloth into the
tensor names vLLM expects for Inkling 2.

Transformers names the attention projections ``self_attn.q_proj.linear`` and so
on; vLLM's Inkling 2 LoRA loader expects the checkpoint's own names
(``model.llm.layers.N.attn.wq_du``). Shapes are identical, so only the
safetensors header is rewritten and tensor bytes are copied unchanged.

Only attention modules are converted. Expert (MoE) adapters use a different
tensor layout on each side and are rejected rather than silently dropped.

    python -m rsi.train.adapter_convert SRC_DIR DST_DIR
"""
from __future__ import annotations

import json
import re
import shutil
import struct
import sys
from pathlib import Path

# Transformers module suffix -> checkpoint module name
ATTN_MODULES = {
    "self_attn.q_proj.linear": "attn.wq_du",
    "self_attn.k_proj.linear": "attn.wk_dv",
    "self_attn.v_proj.linear": "attn.wv_dv",
    "self_attn.o_proj.linear": "attn.wo_ud",
    "self_attn.o_proj.gate_proj": "attn.gate_attn",
}
_KEY = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.(.+)\.(lora_[AB])\.weight$"
)


class UnsupportedAdapter(ValueError):
    pass


def convert_key(key: str) -> str:
    m = _KEY.match(key)
    if not m:
        raise UnsupportedAdapter(f"unrecognised adapter tensor name: {key}")
    layer, module, ab = m.groups()
    if module not in ATTN_MODULES:
        raise UnsupportedAdapter(
            f"module '{module}' (tensor {key}) is not an attention projection; "
            "only attention-only adapters can be served by vLLM this way"
        )
    return f"base_model.model.model.llm.layers.{layer}.{ATTN_MODULES[module]}.{ab}.weight"


def convert(src: str | Path, dst: str | Path) -> dict:
    """Write a vLLM-loadable copy of the adapter in `src` to `dst`. Returns a summary."""
    src, dst = Path(src), Path(dst)
    with open(src / "adapter_model.safetensors", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data_start = 8 + n
        meta = header.pop("__metadata__", None)
        new_header = {convert_key(k): v for k, v in header.items()}
        if len(new_header) != len(header):
            raise UnsupportedAdapter("two adapter tensors map to the same name")
        if meta is not None:
            new_header["__metadata__"] = meta
        blob = json.dumps(new_header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 8)  # safetensors aligns the header to 8 bytes
        dst.mkdir(parents=True, exist_ok=True)
        with open(dst / "adapter_model.safetensors", "wb") as out:
            out.write(struct.pack("<Q", len(blob)))
            out.write(blob)
            f.seek(data_start)
            shutil.copyfileobj(f, out, 16 * 1024 * 1024)

    cfg = json.loads((src / "adapter_config.json").read_text())
    cfg["target_modules"] = sorted({v.split(".")[-1] for v in ATTN_MODULES.values()})
    (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    return {"tensors": len(header), "r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg["target_modules"]}


if __name__ == "__main__":
    print(json.dumps(convert(sys.argv[1], sys.argv[2])))
