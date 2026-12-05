"""Low-rank algebra and adapter files: an edit dW = B @ A is carried as an
attention-only LoRA adapter, and "merging" an accepted edit means composing it with
the parent's adapter into ONE adapter (docs/compat.md: the base weights cannot be
changed; a generation is an adapter).

    parent  dW_p = B_p @ A_p   (rank r_p; the LoRA scale alpha / r is folded into B)
    edit    dW_e = B_e @ A_e   (rank r_e)
    child   dW_p + dW_e = [B_p B_e] @ [A_p; A_e]

The concatenation is exact and is kept while r_p + r_e <= max_rank. Beyond that the
sum is re-compressed to its best rank-`max_rank` approximation (QR of both factors,
SVD of the small core); the discarded share of the Frobenius norm is reported and the
candidate is graded as the truncated adapter, i.e. as what would be served.

The written adapter has the PEFT tensor names of a trained one
(`<key_prefix><module>.lora_{A,B}.weight`), one uniform rank, `lora_alpha == r` (scale
1), float32, and a tensor pair for EVERY module of the layout (zeros where nothing was
edited), so `rsi.train.adapter_convert` and `rsi.train._runtime.load_adapter_weights`
accept it like a trained adapter.

torch is imported inside the functions; the module itself imports in the dev image.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rsi.edit.api import A_SUFFIX, B_SUFFIX, ModuleShape

INKLING_KEY_PREFIX = "base_model.model.model.language_model."
MAX_ADAPTER_RANK = 64  # vLLM is started with --max-lora-rank=64 (docker/compose.yaml)
RANK_TOL = 1e-6  # singular values below RANK_TOL * largest are numerical zeros (float32 inputs)

Factors = Mapping[str, tuple[Any, Any]]  # module id -> (B [out, r], A [r, in])


class AdapterFormatError(ValueError):
    pass


def _torch():
    import torch

    return torch


def svd_factor(B: Any, A: Any, max_rank: int | None = None, rel_tol: float = RANK_TOL) -> tuple[Any, Any, Any]:
    """Canonical factors of the product B @ A, computed without forming it.

    Returns (B', A', s): `s` holds all singular values of B @ A (float64, descending);
    B' = U_k sqrt(S_k) and A' = sqrt(S_k) V_k^T keep the k largest, where k is the number
    of singular values above `rel_tol * s[0]`, at most `max_rank`. B' @ A' is the best
    rank-k approximation of B @ A, and ||B' @ A'||_F = sqrt(sum(s[:k]**2)) holds for the
    returned factors themselves (orthonormal columns), whatever the conditioning of the
    inputs was. A zero product gives factors with zero columns.
    """
    torch = _torch()
    B, A = B.detach().to(torch.float64), A.detach().to(torch.float64)
    if B.dim() != 2 or A.dim() != 2 or B.shape[1] != A.shape[0]:
        raise ValueError(f"incompatible factors: B {tuple(B.shape)}, A {tuple(A.shape)}")
    if B.shape[1] == 0:
        return B, A, torch.zeros(0, dtype=torch.float64)
    qb, rb = torch.linalg.qr(B, mode="reduced")
    qa, ra = torch.linalg.qr(A.T, mode="reduced")
    core = rb @ ra.T
    if not bool(torch.isfinite(core).all()):
        raise FloatingPointError("the product of the factors is not finite")
    u, s, vt = torch.linalg.svd(core, full_matrices=False)
    if not bool(torch.isfinite(s).all()):
        raise FloatingPointError("singular values are not finite")
    k = int((s > rel_tol * s[0]).sum()) if float(s[0]) > 0.0 else 0
    if max_rank is not None:
        k = min(k, max_rank)
    root = s[:k].sqrt()
    return (qb @ u[:, :k]) * root, (root[:, None] * vt[:k]) @ qa.T, s


def lowrank_fro(B: Any, A: Any) -> float:
    """||B @ A||_F, backward-stably and without forming the product."""
    torch = _torch()
    B, A = B.detach().to(torch.float64), A.detach().to(torch.float64)
    if B.shape[1] == 0:
        return 0.0
    rb = torch.linalg.qr(B, mode="r").R
    ra = torch.linalg.qr(A.T, mode="r").R
    return float(torch.linalg.matrix_norm(rb @ ra.T))


def add_lowrank(parent: tuple[Any, Any] | None, edit: tuple[Any, Any] | None, max_rank: int) -> tuple[Any, Any, dict]:
    """Factors of dW_parent + dW_edit with at most `max_rank` columns, and what was done."""
    torch = _torch()
    terms = [t for t in (parent, edit) if t is not None and t[0].shape[1] > 0]
    if not terms:
        raise ValueError("nothing to add")
    B = torch.cat([t[0].to(torch.float64) for t in terms], dim=1)
    A = torch.cat([t[1].to(torch.float64) for t in terms], dim=0)
    info: dict[str, Any] = {"rank_parent": 0 if parent is None else int(parent[0].shape[1]),
                            "rank_edit": 0 if edit is None else int(edit[0].shape[1]),
                            "recompressed": False, "discarded_rel": 0.0}
    if B.shape[1] > max_rank:
        B, A, s = svd_factor(B, A, max_rank)
        total = float(s.square().sum().sqrt())
        info["recompressed"] = True
        info["discarded_rel"] = float(s[max_rank:].square().sum().sqrt()) / total if total > 0 else 0.0
    info["rank"] = int(B.shape[1])
    return B, A, info


def compose(parent: Factors | None, edit: Factors, layout: Sequence[ModuleShape],
            max_rank: int = MAX_ADAPTER_RANK) -> tuple[dict[str, tuple[Any, Any]], dict]:
    """Parent adapter plus edit, per module. Returns (factors, report); modules that end
    up without an update are absent from the factors."""
    shapes = {m.id: m for m in layout}
    parent = dict(parent or {})
    for who, fs in (("parent", parent), ("edit", edit)):
        for mid, (B, A) in fs.items():
            if mid not in shapes:
                raise AdapterFormatError(f"{who} has module {mid}, which is not in the adapter layout")
            if (B.shape[0], A.shape[1]) != (shapes[mid].out_features, shapes[mid].in_features) \
                    or B.shape[1] != A.shape[0]:
                raise AdapterFormatError(f"{who} module {mid}: factors {tuple(B.shape)} x {tuple(A.shape)} do not "
                                         f"fit [{shapes[mid].out_features}, {shapes[mid].in_features}]")
    out: dict[str, tuple[Any, Any]] = {}
    per: dict[str, dict] = {}
    for m in layout:
        p, e = parent.get(m.id), edit.get(m.id)
        if e is None or e[0].shape[1] == 0:
            if p is not None and p[0].shape[1] > 0:
                if p[0].shape[1] > max_rank:
                    raise AdapterFormatError(f"parent module {m.id} already has rank {p[0].shape[1]} > {max_rank}")
                out[m.id] = p
            continue
        B, A, info = add_lowrank(p, e, max_rank)
        out[m.id], per[m.id] = (B, A), info
    report = {"max_rank": max_rank, "modules": per,
              "rank": max((int(B.shape[1]) for B, _ in out.values()), default=0),
              "recompressed": sorted(mid for mid, i in per.items() if i["recompressed"]),
              "max_discarded_rel": max((i["discarded_rel"] for i in per.values()), default=0.0)}
    return out, report


# ------------------------------------------------------------------ adapter files

def _scale(cfg: Mapping[str, Any]) -> float:
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if isinstance(r, bool) or not isinstance(r, int) or r < 1 or not isinstance(alpha, (int, float)):
        raise AdapterFormatError(f"adapter_config needs integer r >= 1 and numeric lora_alpha, got {r!r}, {alpha!r}")
    for field in ("rank_pattern", "alpha_pattern"):
        if cfg.get(field):
            raise AdapterFormatError(f"adapters with {field} are not supported")
    for field in ("use_dora", "use_qalora"):
        if cfg.get(field):
            raise AdapterFormatError(f"adapters with {field} are not supported")
    if cfg.get("bias", "none") != "none" or cfg.get("modules_to_save"):
        raise AdapterFormatError("adapters with trained biases or modules_to_save are not supported")
    return float(alpha) / (r ** 0.5 if cfg.get("use_rslora") else r)


def read_adapter(adapter_dir: str | Path, key_prefix: str = INKLING_KEY_PREFIX) -> tuple[dict[str, tuple[Any, Any]], dict]:
    """Load a PEFT LoRA adapter as {module id: (B * scale, A)} in float64, plus its config.

    Only plain LoRA is accepted (no DoRA, rank patterns, bias, extra saved modules).
    All-zero columns (padding written by `write_adapter`) are dropped.
    """
    torch = _torch()
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = _scale(cfg)
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs: dict[str, dict[str, Any]] = {}
    for key, t in tensors.items():
        for suffix, slot in ((A_SUFFIX, "A"), (B_SUFFIX, "B")):
            if key.startswith(key_prefix) and key.endswith(suffix):
                pairs.setdefault(key[len(key_prefix):-len(suffix)], {})[slot] = t.to(torch.float64)
                break
        else:
            raise AdapterFormatError(f"unexpected adapter tensor {key}")
    out: dict[str, tuple[Any, Any]] = {}
    for mid, p in pairs.items():
        if set(p) != {"A", "B"} or p["A"].dim() != 2 or p["B"].dim() != 2 or p["B"].shape[1] != p["A"].shape[0]:
            raise AdapterFormatError(f"module {mid}: lora_A / lora_B are missing or do not fit")
        B, A = p["B"] * scale, p["A"]
        live = (B.abs().sum(dim=0) > 0) & (A.abs().sum(dim=1) > 0)
        out[mid] = (B[:, live], A[live])
    return out, cfg


def adapter_layout(adapter_dir: str | Path, key_prefix: str = INKLING_KEY_PREFIX) -> list[ModuleShape]:
    """Module shapes of a saved adapter, in tensor-name order (from the file header only)."""
    import struct

    with open(Path(adapter_dir) / "adapter_model.safetensors", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    dims: dict[str, dict[str, int]] = {}
    for key, v in header.items():
        for suffix, slot, axis in ((A_SUFFIX, "in", 1), (B_SUFFIX, "out", 0)):
            if key.startswith(key_prefix) and key.endswith(suffix) and len(v["shape"]) == 2:
                dims.setdefault(key[len(key_prefix):-len(suffix)], {})[slot] = int(v["shape"][axis])
                break
        else:
            raise AdapterFormatError(f"unexpected adapter tensor {key}")
    if any(set(d) != {"in", "out"} for d in dims.values()):
        raise AdapterFormatError("adapter has a lora_A without lora_B or the reverse")
    return [ModuleShape(mid, d["out"], d["in"]) for mid, d in sorted(dims.items())]


def default_target_modules(layout: Sequence[ModuleShape]) -> list[str]:
    """PEFT `target_modules` (matched as name suffixes) covering the layout."""
    import re

    from rsi.train.adapter_convert import ATTN_MODULES

    out = set()
    for m in layout:
        hit = re.fullmatch(r"layers\.\d+\.(.+)", m.id)
        out.add(hit.group(1) if hit and hit.group(1) in ATTN_MODULES else m.id)
    return sorted(out)


def write_adapter(out_dir: str | Path, factors: Factors, layout: Sequence[ModuleShape], *,
                  key_prefix: str = INKLING_KEY_PREFIX, base_model: str = "",
                  parent_config: Mapping[str, Any] | None = None,
                  metadata: Mapping[str, str] | None = None, max_rank: int = MAX_ADAPTER_RANK) -> dict:
    """Write `factors` as a PEFT LoRA adapter covering every module of `layout`.

    The rank is the largest factor width (at least 1), every module is zero-padded to
    it, and `lora_alpha == r`. Returns {"adapter_dir", "rank", "tensors", "sha256", "bytes"}.
    """
    torch = _torch()
    from safetensors.torch import save_file

    from rsi.train._runtime import tensors_sha256

    shapes = {m.id: m for m in layout}
    if len(shapes) != len(layout):
        raise AdapterFormatError("duplicate module id in the layout")
    unknown = sorted(set(factors) - set(shapes))
    if unknown:
        raise AdapterFormatError(f"factors for modules outside the layout: {unknown[:3]}")
    rank = max([1] + [int(B.shape[1]) for B, _ in factors.values()])
    if rank > max_rank:
        raise AdapterFormatError(f"adapter rank {rank} exceeds the maximum {max_rank}")
    tensors: dict[str, Any] = {}
    for m in layout:
        B = torch.zeros(m.out_features, rank, dtype=torch.float32)
        A = torch.zeros(rank, m.in_features, dtype=torch.float32)
        if m.id in factors:
            fb, fa = factors[m.id]
            r = int(fb.shape[1])
            if tuple(fb.shape) != (m.out_features, r) or tuple(fa.shape) != (r, m.in_features):
                raise AdapterFormatError(f"module {m.id}: factors {tuple(fb.shape)} x {tuple(fa.shape)} do not fit")
            B[:, :r], A[:r] = fb.to(torch.float32), fa.to(torch.float32)
        if not bool(torch.isfinite(B).all()) or not bool(torch.isfinite(A).all()):
            raise AdapterFormatError(f"module {m.id}: non-finite values after the cast to float32")
        tensors[f"{key_prefix}{m.id}{A_SUFFIX}"] = A
        tensors[f"{key_prefix}{m.id}{B_SUFFIX}"] = B

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"),
              metadata={"format": "pt", **{str(k): str(v) for k, v in (metadata or {}).items()}})
    if parent_config is not None:
        cfg = dict(parent_config)
    else:
        cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model,
               "target_modules": default_target_modules(layout), "lora_dropout": 0.0, "bias": "none",
               "fan_in_fan_out": False, "inference_mode": True, "init_lora_weights": True,
               "modules_to_save": None}
    cfg.update(r=rank, lora_alpha=rank, use_rslora=False, rank_pattern={}, alpha_pattern={}, inference_mode=True)
    if base_model:
        cfg["base_model_name_or_path"] = base_model
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    return {"adapter_dir": str(out_dir), "rank": rank, "tensors": len(tensors),
            "sha256": tensors_sha256(out_dir),
            "bytes": (out_dir / "adapter_model.safetensors").stat().st_size}
