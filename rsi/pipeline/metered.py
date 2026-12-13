"""One training call of TRAIN, metered and resumable (both tracks: `rsi.pipeline.train`,
`rsi.pipeline.trackb`).

Cost. The call is a `rsi.orchestrator.budget.MeteredRun` on the training GPU: the pre-start
check refuses it when the stage or the generation has nothing left (or less than the
estimate), and what it used - its wall time on one GPU - is settled under its own
execution id when it ends: success, divergence or any other exception, or a pass over the
limit. So the ledger holds the GPU seconds of a call that overran, and a rerun with the same
limit is refused instead of training again (review 4810811471).

Reuse. A call that completed writes `<out_dir>/.call.json` (its metrics as stored with the
sub-step, the execution id, the GPU seconds, and a fingerprint of trainer, data and
arguments) before it is settled. When the same call is made again - the sub-step was not
recorded because the settlement raised `BudgetExceeded`, or the process stopped in between -
the recorded result is used: no training, a ledger line with `outcome: reused` and 0 GPU
seconds. A changed input (another fingerprint) trains again.

Resume. While the trainer runs, `rsi.train._runtime.run_loop` keeps a checkpoint of the
optimisation under `<out_dir>/resume/<fingerprint>` (trainable weights, optimiser and schedule position,
RNG states, the step reached); a call made again after an interruption continues from it, and
the ledger line says how many steps were taken over (`steps_reused`) and how many computed
(`steps_recomputed`). The checkpoint is removed once the call's result is recorded.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rsi.orchestrator.budget import MeteredRun, check_start_on, recover_jobs, settle_on
from rsi.orchestrator.stages import StageContext, StageFailure, TrainDiverged

CALL_RECORD = ".call.json"
RESUME_DIR = "resume"
RECORD_VERSION = 1


def _file_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def call_fingerprint(kind: str, data: Path, kw: Mapping[str, Any]) -> str:
    """What makes two training calls the same call: the trainer, the data (path and content) and
    the arguments, including the actual initial and teacher adapter tensors and configuration."""
    weights = {}
    for name in ("init_adapter", "teacher_adapter", "base"):
        if kw.get(name) is None:
            continue
        path = Path(kw[name])
        if path.is_file():
            weights[name] = _file_digest(path)
        elif path.is_dir():
            weights[name] = {p.name: _file_digest(p) for p in sorted(path.iterdir())
                             if p.suffix in {".safetensors", ".bin"} or p.name in {"adapter_config.json", "config.json"}}
    blob = json.dumps({"v": RECORD_VERSION, "kind": kind, "data": str(data), "data_sha256": _file_digest(Path(data)),
                       "weights": weights, "kw": dict(kw)}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _train_detail(m: Mapping[str, Any]) -> dict[str, Any]:
    """What a trainer's metrics say about the job, for the ledger line."""
    out = {k: m.get(k) for k in ("peak_vram_gb", "peak_vram_reserved_gb", "load_s", "train_s", "steps",
                                 "steps_reused", "steps_recomputed", "resumed_from_step")}
    # The numerator counts updated loss positions only. Input and teacher
    # context are useful throughput measurements, never supervision.
    out["train_tokens"] = m.get("label_tokens")
    out["processed_tokens"] = m.get("processed_tokens", m.get("tokens"))
    return {k: v for k, v in out.items() if v is not None}


def train_call(ctx: StageContext, kind: str, fn: Callable[..., Any], data: Path, out_dir: Path,
               kw: Mapping[str, Any], *, slim: Callable[[Mapping[str, Any], Path], dict[str, Any]],
               cleanup: Callable[[], None], est_gpu_s: float = 0.0) -> dict[str, Any]:
    """`fn(data, out_dir, **kw)` on the training GPU, settled and resumable (module docstring).
    Returns `slim(metrics, out_dir)`. A non-finite loss raises `TrainDiverged`, a trainer that
    needs the training image `StageFailure`; both after the call's cost is entered."""
    from rsi.train import _runtime as trt  # torch is imported only inside its functions

    out_dir = Path(out_dir)
    fingerprint = call_fingerprint(kind, data, kw)
    rec_path = out_dir / CALL_RECORD
    rec = None
    if rec_path.is_file():
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
        except ValueError:
            rec = None
    if rec is not None:
        recover_jobs(ctx.budget, ctx.work_dir, completed=rec)
    if rec is not None and rec.get("fingerprint") == fingerprint:
        check_start_on(ctx.budget)  # an execution past its limit stays stopped, even for a free reuse
        settle_on(ctx.budget, None, detail={"kind": kind, "outcome": "reused", "reused_exec_id": rec.get("exec_id"),
                                            "reused_gpu_s": rec.get("gpu_s")})
        shutil.rmtree(out_dir / RESUME_DIR, ignore_errors=True)
        return dict(rec["metrics"])
    with MeteredRun(ctx.budget, ctx.work_dir, kind, est_gpu_s=est_gpu_s) as job:
        try:
            with trt.resumable(out_dir / RESUME_DIR / fingerprint):
                metrics = fn(data, out_dir, **kw)
        except FloatingPointError as e:  # rsi.train._runtime.run_loop: non-finite loss
            raise TrainDiverged(str(e)) from e
        except ModuleNotFoundError as e:
            raise StageFailure(f"TRAIN cannot import {e.name!r}: the {kind} trainer needs the training image "
                               "(scripts/run_generation.sh runs each sub-step in the right container)") from e
        finally:
            cleanup()
        m = slim(metrics, out_dir)
        job.note(**_train_detail(metrics))
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = rec_path.with_name(rec_path.name + ".tmp")
        tmp.write_text(json.dumps({"v": RECORD_VERSION, "fingerprint": fingerprint, "exec_id": job.exec_id,
                                   "kind": kind, "gpu_s": job.so_far(), "metrics": m,
                                   "detail": _train_detail(metrics)}, sort_keys=True),
                       encoding="utf-8")
        tmp.replace(rec_path)
    shutil.rmtree(out_dir / RESUME_DIR, ignore_errors=True)
    return m
