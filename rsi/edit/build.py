"""BUILD one candidate: program -> sandbox -> validation -> composition -> adapter.

Runs in the training container but needs no GPU: the sandbox and all linear algebra
are on the CPU. The outcome says how far the candidate got; only `status == "built"`
leaves an adapter to grade. Failures of the candidate (its program raised, ran out
of time, wrote garbage, broke a cap in "reject" mode, changed nothing) are outcomes;
failures of the infrastructure (no sandbox, a parent adapter that does not match the
extraction) are exceptions, so the step can be repeated once they are fixed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rsi.edit import runner
from rsi.edit.api import load_manifest
from rsi.edit.compose import (
    MAX_ADAPTER_RANK,
    AdapterFormatError,
    adapter_layout,
    compose,
    read_adapter,
    write_adapter,
)
from rsi.edit.runner import DEFAULT_LIMITS, EditLimits
from rsi.edit.validate import EditRejected, validate_file

BUILT = "built"
INVALID_EDIT = "invalid_edit"
NO_OP = "no_op"


@dataclass(frozen=True)
class BuildOutcome:
    status: str                         # built | invalid_edit | no_op | a `rsi.edit.runner` failure status
    reason: str = ""                    # validation reason code, for invalid_edit / no_op
    detail: str = ""
    run: dict[str, Any] | None = None           # `RunResult.summary()`
    validation: dict[str, Any] | None = None    # `ValidatedEdit.report`
    composition: dict[str, Any] | None = None   # report of `rsi.edit.compose.compose`
    adapter: dict[str, Any] | None = None       # dirs, sha256, rank of the written adapter

    @property
    def ok(self) -> bool:
        return self.status == BUILT

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_parent(parent_adapter: str | Path | None, manifest: Any) -> tuple[dict | None, dict | None]:
    """Load the parent adapter and make sure it is the one the extraction was made with
    and that it has the manifest's adapter layout. Returns (factors, adapter config)."""
    from rsi.train._runtime import tensors_sha256

    if "parent_adapter_sha256" not in manifest.source:
        raise AdapterFormatError("the extraction does not record which parent adapter it was made with")
    recorded = manifest.source["parent_adapter_sha256"]
    if parent_adapter is None:
        if recorded is not None:
            raise AdapterFormatError("the extraction was made with a parent adapter, but none was given")
        return None, None
    actual = tensors_sha256(parent_adapter)
    if recorded is None:
        raise AdapterFormatError(f"the extraction was made without a parent adapter, but {parent_adapter} was given")
    if recorded != actual:
        raise AdapterFormatError(f"parent adapter {parent_adapter} ({actual[:16]}) is not the one the "
                                 f"extraction was made with ({str(recorded)[:16]})")
    have = adapter_layout(parent_adapter, manifest.key_prefix)
    if sorted(have, key=lambda m: m.id) != sorted(manifest.layout, key=lambda m: m.id):
        raise AdapterFormatError("the parent adapter's modules differ from the extraction's adapter layout")
    return read_adapter(parent_adapter, manifest.key_prefix)


def build_candidate(program: str, inputs_dir: str | Path, work_dir: str | Path, adapter_dir: str | Path, *,
                    parent_adapter: str | Path | None = None, limits: EditLimits = DEFAULT_LIMITS,
                    max_adapter_rank: int = MAX_ADAPTER_RANK, base_model: str = "", convert: bool = True,
                    metadata: dict[str, str] | None = None) -> BuildOutcome:
    """Run `program` and, if its edit survives validation, write the composed adapter to
    `adapter_dir/peft` (PEFT names) and, with `convert`, `adapter_dir/vllm` (vLLM names).

    `work_dir` keeps the program's raw output container (`edit.bin`) for provenance.
    """
    manifest = load_manifest(inputs_dir)
    work_dir, adapter_dir = Path(work_dir), Path(adapter_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    run = runner.run_program(program, inputs_dir, work_dir / "edit.bin", limits)
    if not run.ok:
        return BuildOutcome(run.status, detail=run.stderr[-500:], run=run.summary())
    try:
        edit = validate_file(run.output_path, manifest, max_bytes=limits.max_output_mb << 20)
    except EditRejected as e:
        return BuildOutcome(NO_OP if e.reason == "no_op" else INVALID_EDIT, reason=e.reason, detail=e.detail,
                            run=run.summary())

    parent_factors, parent_cfg = check_parent(parent_adapter, manifest)
    factors, creport = compose(parent_factors, edit.factors, manifest.layout, max_adapter_rank)
    peft_dir = adapter_dir / "peft"
    shutil.rmtree(adapter_dir, ignore_errors=True)
    info = write_adapter(peft_dir, factors, manifest.layout, key_prefix=manifest.key_prefix, base_model=base_model,
                         parent_config=parent_cfg, max_rank=max_adapter_rank,
                         metadata={"rsi_edit": "selfwrite", "manifest_sha256": manifest.sha256, **(metadata or {})})
    adapter = {"peft_dir": str(peft_dir), "sha256": info["sha256"], "rank": info["rank"], "bytes": info["bytes"],
               "tensors": info["tensors"], "edit_container_sha256": _file_sha256(Path(run.output_path)),
               "vllm_dir": None}
    if convert:
        from rsi.train.adapter_convert import convert as to_vllm

        summary = to_vllm(peft_dir, adapter_dir / "vllm")
        (adapter_dir / "vllm" / "convert.json").write_text(json.dumps(summary, sort_keys=True))
        adapter["vllm_dir"] = str(adapter_dir / "vllm")
    return BuildOutcome(BUILT, run=run.summary(), validation=edit.report, composition=creport, adapter=adapter)
