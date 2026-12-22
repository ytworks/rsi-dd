"""Host-side validation of what an edit program produced. Runs AFTER the sandbox has
exited, on the bytes of the output container; the program has no say in any of it.

Rejected in every mode (`EditRejected`, with a machine-readable reason):

    too_large            the container exceeds the size limit
    malformed_container  not the expected layout: bad header, unknown fields or dtype,
                         overlapping / out-of-range / non-contiguous data ranges, ...
    unknown_module       a tensor for something that is not an editable module
    missing_factor       lora_B without lora_A or the reverse
    bad_shape            factors that do not fit the module ([out, r] and [r, in], r >= 1)
    non_finite           NaN or infinity anywhere (also after the cast to float32)
    zero_weight          the module's current weight has norm 0: no relative norm exists
    numerical_failure    the factorisation did not converge
    no_op                nothing registered, or every update is exactly zero

Caps (`rsi.edit.api.Caps`), per module:

    rank      the numerical rank of B @ A (not merely the width of the factors). Above
              `max_rank`: "reject" discards the candidate (rank_cap), "project" keeps the
              best rank-`max_rank` approximation.
    norm      ||B @ A||_F / ||W||_F, with ||W||_F taken from the host-written manifest.
              Above `max_rel_fro`: "reject" discards the candidate (norm_cap), "project"
              scales the update down onto the limit.

Every accepted edit is re-factorised (`rsi.edit.compose.svd_factor`), so the factors
that go on are orthogonal-times-singular-values whatever the program wrote: badly
scaled or cancelling factors cannot make the measured norm differ from the norm of
what is written. The caps are checked once more on the float32 values that will be
saved, and a violation there is an internal error, not a rejection.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.edit.api import A_SUFFIX, B_SUFFIX, Caps, Manifest
from rsi.edit.compose import lowrank_fro, svd_factor

VALIDATOR_VERSION = "1.0.0"
MAX_HEADER_BYTES = 1 << 20
MAX_CONTAINER_BYTES = 256 << 20
RANK_ENERGY_TOL = 1e-5  # "reject" mode: share of the norm allowed beyond max_rank (float32 noise)
_SAFETY = 1e-6          # projected norms land this far (relative) inside the limit
_POST_TOL = 1e-4        # tolerance of the final check on the float32 factors


class EditRejected(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class ValidatedEdit:
    factors: dict[str, tuple[Any, Any]]  # module id -> (B [out, r], A [r, in]), float32, caps hold
    report: dict[str, Any]


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def _int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def parse_container(raw: bytes, *, max_header_bytes: int = MAX_HEADER_BYTES,
                    max_tensors: int = 4096) -> dict[str, tuple[tuple[int, int], memoryview]]:
    """Strictly parse an output container into {name: ((rows, cols), float32 bytes)}.

    Pure Python; no array library touches the bytes here. Anything that is not exactly
    what the harness writes raises `EditRejected("malformed_container")`.
    """
    def bad(msg: str) -> EditRejected:
        return EditRejected("malformed_container", msg)

    view = memoryview(raw)
    if len(view) < 8:
        raise bad("shorter than the 8-byte length field")
    n = int.from_bytes(view[:8], "little")
    if n > max_header_bytes or 8 + n > len(view):
        raise bad(f"header length {n} is out of range")
    try:
        header = json.loads(bytes(view[8:8 + n]).decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError) as e:
        raise bad(f"header is not valid JSON: {type(e).__name__}") from None
    if not isinstance(header, dict) or len(header) > max_tensors:
        raise bad("header must be an object with a bounded number of tensors")
    data = view[8 + n:]
    out: dict[str, tuple[tuple[int, int], memoryview]] = {}
    spans = []
    for name, e in header.items():
        if not isinstance(e, dict) or set(e) != {"dtype", "shape", "data_offsets"}:
            raise bad(f"tensor {name!r}: unexpected fields")
        shape, offs = e["shape"], e["data_offsets"]
        if e["dtype"] != "F32":
            raise bad(f"tensor {name!r}: dtype must be F32")
        if not isinstance(shape, list) or len(shape) != 2 or not all(_int(d) and 1 <= d <= 1 << 24 for d in shape):
            raise bad(f"tensor {name!r}: shape must be two positive integers")
        if not isinstance(offs, list) or len(offs) != 2 or not all(_int(o) for o in offs):
            raise bad(f"tensor {name!r}: bad data_offsets")
        start, end = offs
        if not 0 <= start <= end <= len(data) or end - start != 4 * shape[0] * shape[1]:
            raise bad(f"tensor {name!r}: data range does not match its shape")
        spans.append((start, end))
        out[name] = ((shape[0], shape[1]), data[start:end])
    pos = 0
    for start, end in sorted(spans):
        if start != pos:
            raise bad("data ranges overlap or leave a gap")
        pos = end
    if pos != len(data):
        raise bad("trailing bytes after the last tensor")
    return out


def _tensor(shape: tuple[int, int], buf: memoryview) -> Any:
    import torch

    return torch.frombuffer(bytearray(buf), dtype=torch.float32).reshape(shape)


def validate_edit(raw: bytes, manifest: Manifest, caps: Caps | None = None, *,
                  max_bytes: int = MAX_CONTAINER_BYTES) -> ValidatedEdit:
    """Turn the bytes of an output container into capped factors, or raise `EditRejected`.

    `caps` defaults to the manifest's (what the program was told). The structural checks
    need no array library; torch is imported only once the layout is known to be sound.
    """
    caps = caps or manifest.caps
    if len(raw) > max_bytes:
        raise EditRejected("too_large", f"{len(raw)} bytes > {max_bytes}")
    tensors = parse_container(raw)
    editable = {m.id: m for m in manifest.modules}
    pairs: dict[str, dict[str, Any]] = {}
    for name, (shape, buf) in tensors.items():
        for suffix, slot in ((B_SUFFIX, "B"), (A_SUFFIX, "A")):
            if name.endswith(suffix) and name[:-len(suffix)] in editable:
                pairs.setdefault(name[:-len(suffix)], {})[slot] = (shape, buf)
                break
        else:
            raise EditRejected("unknown_module", f"tensor {name[:200]!r} does not belong to an editable module")
    if not pairs:
        raise EditRejected("no_op", "the program registered no update")
    for mid in sorted(pairs):
        info, p = editable[mid], pairs[mid]
        if set(p) != {"A", "B"}:
            raise EditRejected("missing_factor", f"{mid}: lora_{'A' if 'B' in p else 'B'} is missing")
        b_shape, a_shape = p["B"][0], p["A"][0]
        if b_shape[0] != info.out_features or a_shape[1] != info.in_features or b_shape[1] != a_shape[0]:
            raise EditRejected("bad_shape", f"{mid}: B {list(b_shape)} and A {list(a_shape)} do not fit "
                                            f"[{info.out_features}, r] and [r, {info.in_features}]")

    import torch

    factors: dict[str, tuple[Any, Any]] = {}
    per: dict[str, dict[str, Any]] = {}
    zero: list[str] = []
    for mid in sorted(pairs):
        info, p = editable[mid], pairs[mid]
        (b_shape, b_buf), (a_shape, a_buf) = p["B"], p["A"]
        B, A = _tensor(b_shape, b_buf), _tensor(a_shape, a_buf)
        if not bool(torch.isfinite(B).all()) or not bool(torch.isfinite(A).all()):
            raise EditRejected("non_finite", f"{mid}: NaN or infinity in the factors")
        try:
            Bc, Ac, s = svd_factor(B, A)
        except (FloatingPointError, RuntimeError) as e:  # torch.linalg.LinAlgError is a RuntimeError
            raise EditRejected("numerical_failure", f"{mid}: {type(e).__name__}: {str(e)[:200]}") from None
        total = float(s.square().sum().sqrt())
        if total == 0.0 or Bc.shape[1] == 0:
            zero.append(mid)
            continue
        if not info.fro_norm > 0:
            raise EditRejected("zero_weight", f"{mid}: the current weight has Frobenius norm 0")
        rec: dict[str, Any] = {"width_in": int(b_shape[1]), "rank_in": int(Bc.shape[1]),
                               "rel_fro_in": total / info.fro_norm, "rank_truncated": False,
                               "discarded_rel": 0.0, "scaled_by": None}
        if Bc.shape[1] > caps.max_rank:
            discarded = float(s[caps.max_rank:].square().sum().sqrt()) / total
            if caps.on_violation == "reject" and discarded > RANK_ENERGY_TOL:
                raise EditRejected("rank_cap", f"{mid}: rank {Bc.shape[1]} > {caps.max_rank} "
                                               f"({discarded:.3g} of the norm lies beyond the cap)")
            Bc, Ac = Bc[:, :caps.max_rank], Ac[:caps.max_rank]
            total = float(s[:caps.max_rank].square().sum().sqrt())
            rec.update(rank_truncated=True, discarded_rel=discarded)
        rel = total / info.fro_norm
        if rel > caps.max_rel_fro:
            if caps.on_violation == "reject":
                raise EditRejected("norm_cap", f"{mid}: ||dW||/||W|| = {rel:.4g} > {caps.max_rel_fro}")
            factor = caps.max_rel_fro * (1.0 - _SAFETY) / rel
            Bc, Ac = Bc * factor ** 0.5, Ac * factor ** 0.5
            rel *= factor
            rec["scaled_by"] = factor
        B32, A32 = Bc.to(torch.float32), Ac.to(torch.float32)
        if not bool(torch.isfinite(B32).all()) or not bool(torch.isfinite(A32).all()):
            raise EditRejected("non_finite", f"{mid}: the update overflows float32")
        final = lowrank_fro(B32, A32) / info.fro_norm
        if B32.shape[1] > caps.max_rank or not final <= caps.max_rel_fro * (1.0 + _POST_TOL):
            raise RuntimeError(f"internal error: caps do not hold for {mid} after enforcement "
                               f"(rank {B32.shape[1]}, rel_fro {final})")
        rec.update(rank=int(B32.shape[1]), rel_fro=final)
        factors[mid], per[mid] = (B32, A32), rec
    if not factors:
        raise EditRejected("no_op", f"every update is exactly zero ({len(zero)} module(s))")
    report = {"validator_version": VALIDATOR_VERSION, "caps": caps.to_dict(), "container_bytes": len(raw),
              "modules": per, "zero_modules": zero,
              "projected": sorted(m for m, r in per.items() if r["rank_truncated"] or r["scaled_by"] is not None),
              "max_rel_fro": max(r["rel_fro"] for r in per.values()),
              "max_rank": max(r["rank"] for r in per.values())}
    return ValidatedEdit(factors, report)


def validate_file(path: str | Path, manifest: Manifest, caps: Caps | None = None, *,
                  max_bytes: int = MAX_CONTAINER_BYTES) -> ValidatedEdit:
    """`validate_edit` on a file, refusing to read one that is too large or not a regular file."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise EditRejected("malformed_container", "the output is not a regular file")
    size = os.path.getsize(path)
    if size > max_bytes:
        raise EditRejected("too_large", f"{size} bytes > {max_bytes}")
    return validate_edit(path.read_bytes(), manifest, caps, max_bytes=max_bytes)
