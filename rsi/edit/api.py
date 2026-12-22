"""What host and sandbox agree on: the layout of the extraction directory, the names
inside the output container, the caps, and the text of the program API.

Extraction directory (written by `rsi.edit.extract`, mounted read-only at /inputs):

    manifest.json                    see `Manifest`
    w0000.npy ...                    float32 [out, in] weight of editable module 0, ...
    a0000_in_correct.npy ...         float32 [n, d] pooled activations, per side and label

Output container (written at /out/edit.bin by the harness, parsed by
`rsi.edit.validate`): safetensors layout with the tensors `<module id>.lora_B.weight`
([out, r]) and `<module id>.lora_A.weight` ([r, in]), float32.

This module is pure Python and imports in the dev image.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1
INPUT_MOUNT = "/inputs"
OUTPUT_PATH = "/out/edit.bin"
MANIFEST_NAME = "manifest.json"
LABELS: tuple[str, ...] = ("correct", "incorrect")
SIDES: tuple[str, ...] = ("in", "out")
B_SUFFIX = ".lora_B.weight"
A_SUFFIX = ".lora_A.weight"
MODULE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,159}")

_HERE = Path(__file__).parent


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class Caps:
    """Limits on one edit, enforced by the host after the program has ended.

    `max_rank`: columns of B (rows of A) per module. `max_rel_fro`: ||B @ A||_F relative
    to the Frobenius norm of the module's current weight. `on_violation`: "project"
    (truncate to `max_rank` by SVD, scale down to the norm limit; both are recorded) or
    "reject" (discard the candidate). Malformed output is rejected in both modes.
    """

    max_rank: int = 64
    max_rel_fro: float = 0.1
    on_violation: str = "project"

    def __post_init__(self) -> None:
        if isinstance(self.max_rank, bool) or not isinstance(self.max_rank, int) or self.max_rank < 1:
            raise ValueError("max_rank must be a positive integer")
        if not 0 < float(self.max_rel_fro) < float("inf"):
            raise ValueError("max_rel_fro must be positive and finite")
        if self.on_violation not in ("project", "reject"):
            raise ValueError("on_violation must be 'project' or 'reject'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Caps:
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown cap fields: {sorted(unknown)}")
        return cls(**d)


@dataclass(frozen=True)
class ModuleShape:
    """One tensor pair of the adapter layout: dW of module `id` is [out, in]."""

    id: str
    out_features: int
    in_features: int


@dataclass(frozen=True)
class ModuleInfo:
    """An editable module as the program sees it."""

    id: str
    index: int
    out_features: int
    in_features: int
    fro_norm: float
    calls_per_forward: int | None
    has_acts: bool
    stats: dict[str, Any] | None = None

    @property
    def shape(self) -> ModuleShape:
        return ModuleShape(self.id, self.out_features, self.in_features)


@dataclass(frozen=True)
class Manifest:
    caps: Caps
    layout: tuple[ModuleShape, ...]  # every module of the served adapter, editable or not
    modules: tuple[ModuleInfo, ...]  # the editable ones
    review: dict[str, Any]
    source: dict[str, Any]
    key_prefix: str  # adapter tensor name = key_prefix + module id + .lora_A.weight
    sha256: str  # of manifest.json

    def module(self, module_id: str) -> ModuleInfo:
        for m in self.modules:
            if m.id == module_id:
                return m
        raise KeyError(module_id)


def weight_file(index: int) -> str:
    return f"w{index:04d}.npy"


def acts_file(index: int, side: str, label: str) -> str:
    if side not in SIDES or label not in LABELS:
        raise ValueError(f"bad side/label: {side!r}/{label!r}")
    return f"a{index:04d}_{side}_{label}.npy"


def check_module_id(module_id: Any) -> str:
    if not isinstance(module_id, str) or not MODULE_ID.fullmatch(module_id) or ".." in module_id:
        raise ManifestError(f"invalid module id: {module_id!r}")
    return module_id


def _dim(x: Any, what: str) -> int:
    if isinstance(x, bool) or not isinstance(x, int) or x < 1:
        raise ManifestError(f"{what} must be a positive integer, got {x!r}")
    return x


def parse_manifest(raw: bytes) -> Manifest:
    """Check and load a manifest.json. Raises `ManifestError` on anything unexpected."""
    try:
        d = json.loads(raw)
    except ValueError as e:
        raise ManifestError(f"manifest is not JSON: {e}") from e
    if not isinstance(d, dict) or d.get("format") != FORMAT_VERSION:
        raise ManifestError(f"unsupported manifest format: {d.get('format') if isinstance(d, dict) else d!r}")
    try:
        caps = Caps.from_dict(d["caps"])
        layout = tuple(ModuleShape(check_module_id(m["id"]), _dim(m["out"], "out"), _dim(m["in"], "in"))
                       for m in d["layout"])
        shapes = {m.id: m for m in layout}
        if len(shapes) != len(layout):
            raise ManifestError("duplicate module id in layout")
        modules = []
        for i, m in enumerate(d["modules"]):
            mid = check_module_id(m["id"])
            if mid not in shapes or (m["out"], m["in"]) != (shapes[mid].out_features, shapes[mid].in_features):
                raise ManifestError(f"editable module {mid} does not match the layout")
            if m["index"] != i or m["weight"] != weight_file(i):
                raise ManifestError(f"module {mid}: unexpected index or weight file")
            fro = m["fro_norm"]
            if isinstance(fro, bool) or not isinstance(fro, (int, float)) or not 0 <= fro < float("inf"):
                raise ManifestError(f"module {mid}: bad fro_norm {fro!r}")
            acts = m.get("acts")
            if acts is not None and acts != {s: {lb: acts_file(i, s, lb) for lb in LABELS} for s in SIDES}:
                raise ManifestError(f"module {mid}: unexpected activation files")
            modules.append(ModuleInfo(mid, i, m["out"], m["in"], float(fro), m.get("calls_per_forward"),
                                      acts is not None, m.get("stats")))
        if len({m.id for m in modules}) != len(modules):
            raise ManifestError("duplicate editable module id")
        review, source, prefix = d["review"], d.get("source", {}), d["key_prefix"]
        if not isinstance(review, dict) or not isinstance(source, dict) or not isinstance(prefix, str):
            raise ManifestError("review/source must be objects and key_prefix a string")
    except (KeyError, TypeError) as e:
        raise ManifestError(f"malformed manifest: {type(e).__name__}: {e}") from e
    except ValueError as e:
        if isinstance(e, ManifestError):
            raise
        raise ManifestError(str(e)) from e
    return Manifest(caps, layout, tuple(modules), review, source, prefix, hashlib.sha256(raw).hexdigest())


def load_manifest(inputs_dir: str | Path) -> Manifest:
    return parse_manifest((Path(inputs_dir) / MANIFEST_NAME).read_bytes())


# --------------------------------------------------------------- sandbox sources

def harness_source() -> str:
    """Source of the trusted-by-convention `/sandbox/main.py`."""
    return (_HERE / "_sandbox_main.py").read_text()


def sandbox_api_source() -> str:
    """Source of `/sandbox/edit_api.py`."""
    return (_HERE / "_sandbox_api.py").read_text()


def api_reference() -> str:
    """The program API as text for the prompt, generated from the public functions of
    `_sandbox_api.py` so that it cannot drift from what the sandbox provides."""
    tree = ast.parse(sandbox_api_source())
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            doc = textwrap.indent(textwrap.dedent(ast.get_docstring(node) or "").strip(), "    ")
            out.append(f"E.{node.name}({ast.unparse(node.args)}){ret}\n{doc}")
    return "\n\n".join(out)


def api_function_names() -> tuple[str, ...]:
    tree = ast.parse(sandbox_api_source())
    return tuple(n.name for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_"))
