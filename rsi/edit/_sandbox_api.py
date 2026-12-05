"""The API of an edit program. Inside the sandbox this file is `/sandbox/edit_api.py`:

    import edit_api as E

It must stay self-contained (standard library + numpy, imported lazily): the `rsi`
package does not exist in the sandbox. The public functions and their docstrings
are shown to the model verbatim (`rsi.edit.api.api_reference`), so they are the
documentation. Nothing here is a security boundary: the program runs in the same
process and could bypass every check below; the host validates the output.
"""
from __future__ import annotations

import json as _json
import os as _os

_IN_DIR = "/inputs"
_OUT_PATH = "/out/edit.bin"
_LABELS = ("correct", "incorrect")
_SIDES = ("in", "out")

_manifest = None
_updates: dict = {}  # module id -> list of (B [out, r], A [r, in]) float64 arrays


def _np():
    import numpy

    return numpy


def _load_manifest() -> dict:
    global _manifest
    if _manifest is None:
        with open(_os.path.join(_IN_DIR, "manifest.json")) as f:
            m = _json.load(f)
        m["_by_id"] = {e["id"]: e for e in m["modules"]}
        _manifest = m
    return _manifest


def _entry(module: str) -> dict:
    try:
        return _load_manifest()["_by_id"][module]
    except (KeyError, TypeError):
        raise KeyError(f"unknown module {module!r}; modules() lists the editable ones") from None


def modules() -> list[str]:
    """Ids of the editable modules, in model order. Each is a linear map y = W @ x."""
    return [e["id"] for e in _load_manifest()["modules"]]


def info(module: str) -> dict:
    """Facts about one module: {"id", "out", "in" (W is [out, in]), "fro_norm" (Frobenius
    norm of W), "calls_per_forward" (> 1 for layers inside the loop), "has_acts"}."""
    e = _entry(module)
    return {"id": e["id"], "out": e["out"], "in": e["in"], "fro_norm": e["fro_norm"],
            "calls_per_forward": e.get("calls_per_forward"), "has_acts": e.get("acts") is not None}


def caps() -> dict:
    """Limits applied to your edit after the program ends: {"max_rank": int (per module),
    "max_rel_fro": float (||B @ A||_F / ||W||_F per module), "on_violation": "project" or
    "reject"}. With "project" an edit over a limit is truncated to max_rank by SVD and / or
    scaled down to the norm limit; with "reject" the whole candidate is discarded."""
    return dict(_load_manifest()["caps"])


def review() -> dict:
    """The review set: {"n_correct", "n_incorrect", "pool", "items": {"correct": [...],
    "incorrect": [...]}}. Each item is a dict of metadata (e.g. "domain", "difficulty",
    "truncated"); item k of a label is row k of acts(..., label) for every module."""
    r = _load_manifest()["review"]
    return _json.loads(_json.dumps(r))


def weight(module: str) -> ndarray:  # noqa: F821
    """Current weight W of the module: read-only float32 array of shape [out, in]."""
    e = _entry(module)
    return _np().load(_os.path.join(_IN_DIR, e["weight"]), mmap_mode="r", allow_pickle=False)


def acts(module: str, side: str = "in", label: str = "correct") -> ndarray:  # noqa: F821
    """Activations of the module on the review problems you answered with that label
    ("correct" or "incorrect"): float32 [n_problems, d], one row per problem, pooled over
    the tokens of the problem (and over the calls of a looped layer). side "in" is the
    module's input x (d = in), side "out" its output y = W @ x (d = out)."""
    if side not in _SIDES or label not in _LABELS:
        raise ValueError(f"side must be one of {_SIDES} and label one of {_LABELS}")
    e = _entry(module)
    if e.get("acts") is None:
        raise KeyError(f"no activations were recorded for module {module!r}")
    return _np().load(_os.path.join(_IN_DIR, e["acts"][side][label]), allow_pickle=False)


def contrast(module: str, side: str = "in") -> ndarray:  # noqa: F821
    """mean(acts(module, side, "correct")) - mean(acts(module, side, "incorrect")),
    float64 [d]. Raises ValueError when one of the two groups is empty."""
    c, i = acts(module, side, "correct"), acts(module, side, "incorrect")
    if len(c) == 0 or len(i) == 0:
        raise ValueError("contrast needs at least one correct and one incorrect problem")
    return c.mean(axis=0, dtype="float64") - i.mean(axis=0, dtype="float64")


def _factor(x, shape: tuple, what: str):
    np = _np()
    a = np.asarray(x, dtype="float64")
    want = "x".join("r" if s is None else str(s) for s in shape)
    if a.ndim != 2 or any(s is not None and s != d for s, d in zip(shape, a.shape)):
        raise ValueError(f"{what} must have shape [{want}], got {list(a.shape)}")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{what} is empty")
    if not np.isfinite(a).all():
        raise ValueError(f"{what} contains NaN or infinity")
    return a


def add_update(module: str, B, A) -> None:
    """Add the low-rank term B @ A to the module's weight: W' = W + B @ A, with B of
    shape [out, r] and A of shape [r, in]. Calls for the same module accumulate (their
    ranks add up). This is the only way to change the model."""
    e = _entry(module)
    b = _factor(B, (e["out"], None), "B")
    a = _factor(A, (None, e["in"]), "A")
    if b.shape[1] != a.shape[0]:
        raise ValueError(f"B has {b.shape[1]} columns but A has {a.shape[0]} rows")
    _updates.setdefault(e["id"], []).append((b, a))


def add_rank1(module: str, u, v, scale: float = 1.0) -> None:
    """Add scale * outer(u, v) to the module's weight (u of length out, v of length in):
    afterwards an input x gives the extra output scale * u * dot(v, x)."""
    np = _np()
    u = np.asarray(u, dtype="float64").reshape(-1, 1) * float(scale)
    v = np.asarray(v, dtype="float64").reshape(1, -1)
    add_update(module, u, v)


def clear(module: str | None = None) -> None:
    """Forget the updates registered for one module, or for all of them."""
    if module is None:
        _updates.clear()
    else:
        _updates.pop(_entry(module)["id"], None)


def _stacked(module: str):
    np = _np()
    terms = _updates[module]
    return np.concatenate([b for b, _ in terms], axis=1), np.concatenate([a for _, a in terms], axis=0)


def pending() -> dict:
    """What is registered so far: {module: {"rank": total r, "rel_fro": ||sum of B @ A||_F
    / ||W||_F}}. Compare with caps() before the program ends."""
    np = _np()
    out = {}
    for module in _updates:
        b, a = _stacked(module)
        fro = float(np.sqrt(max(0.0, float(np.sum((b.T @ b) * (a @ a.T))))))
        norm = _entry(module)["fro_norm"]
        out[module] = {"rank": int(b.shape[1]), "rel_fro": fro / norm if norm > 0 else float("inf")}
    return out


def _finish(max_bytes: int) -> int:
    """Write the registered updates to the output container (called by the harness).

    Layout (the safetensors layout): 8-byte little-endian header length, a JSON header
    {name: {"dtype": "F32", "shape": [rows, cols], "data_offsets": [start, end]}}, then
    the float32 data. Names are "<module>.lora_B.weight" and "<module>.lora_A.weight".
    """
    header, blobs, off = {}, [], 0
    for module in sorted(_updates):
        b, a = _stacked(module)
        for name, arr in ((f"{module}.lora_B.weight", b), (f"{module}.lora_A.weight", a)):
            data = _np().ascontiguousarray(arr, dtype="<f4")
            header[name] = {"dtype": "F32", "shape": list(data.shape), "data_offsets": [off, off + data.nbytes]}
            blobs.append(data)
            off += data.nbytes
    head = _json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    total = 8 + len(head) + off
    if total > max_bytes:
        raise ValueError(f"the edit needs {total} bytes, more than the {max_bytes} allowed; "
                         "use fewer modules or a lower rank")
    with open(_OUT_PATH, "r+b") as f:
        f.truncate(0)
        f.write(len(head).to_bytes(8, "little"))
        f.write(head)
        for data in blobs:
            f.write(data.tobytes())
    return len(_updates)
