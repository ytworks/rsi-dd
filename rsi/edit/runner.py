"""Run one model-written edit program in the bubblewrap sandbox (`rsi.verify.sandbox`).

Inside, the program sees

    /sandbox/program.py    itself (run as __main__ by /sandbox/main.py, the harness)
    /sandbox/edit_api.py   the API (`rsi.edit._sandbox_api`)
    /inputs                the extraction directory, read-only
    /out/edit.bin          the output container: the only file outside the sandbox it can
                           change, at most `max_output_mb` large
    /tmp                   private scratch tmpfs

and nothing else: no network, no GPU devices, no /proc, no repository, no /data. It
runs on CPU with numpy (and torch, where the image has it) under CPU-time, memory,
task and wall-clock limits. Nothing the run returns is trusted; `rsi.edit.validate`
decides what the output is worth.

Pure Python: imports and runs in the dev image as well (programs there cannot use
numpy, because that image has none).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from rsi.edit import api
from rsi.verify.sandbox import SandboxLimits, run_python

RUNNER_VERSION = "1.0.0"


@dataclass(frozen=True)
class EditLimits:
    cpu_s: int = 600           # CPU seconds per process (threads of one process add up)
    wall_s: float = 900.0
    memory_mb: int = 32768     # address space; memory-mapped weights count
    threads: int = 4           # BLAS / OpenMP threads the harness allows
    tmp_mb: int = 1024
    max_output_mb: int = 256   # output container (and each of stdout / stderr)
    max_log_bytes: int = 200_000  # stdout / stderr returned to the caller

    def sandbox_limits(self) -> SandboxLimits:
        return SandboxLimits(
            cpu_s=self.cpu_s, wall_s=self.wall_s, memory_mb=self.memory_mb,
            max_pids=4 * self.threads + 16, tmp_mb=self.tmp_mb, fsize_mb=self.max_output_mb,
            nofile=1024, max_output_bytes=self.max_log_bytes,
        )


DEFAULT_LIMITS = EditLimits()

# status of a run; only "ok" leaves an output container worth validating
OK = "ok"
PROGRAM_ERROR = "program_error"
TIMEOUT = "timeout"
MEMORY_LIMIT = "memory_limit"
OUTPUT_LIMIT = "output_limit"
KILLED = "killed"
INPUTS_CHANGED = "inputs_changed"


@dataclass(frozen=True)
class RunResult:
    status: str
    output_path: str
    output_bytes: int
    exit_status: int | None
    killed_by: str | None
    wall_s: float
    stdout: str
    stderr: str
    log_truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.status == OK

    def summary(self, tail: int = 2000) -> dict:
        """JSON-able record of the run with the tails of both streams."""
        return {"status": self.status, "exit_status": self.exit_status, "killed_by": self.killed_by,
                "wall_s": round(self.wall_s, 3), "output_bytes": self.output_bytes,
                "stdout_tail": self.stdout[-tail:], "stderr_tail": self.stderr[-tail:],
                "log_truncated": self.log_truncated, "runner_version": RUNNER_VERSION}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_program(program: str, inputs_dir: str | Path, output_path: str | Path,
                limits: EditLimits = DEFAULT_LIMITS, *, hash_seed: int = 0) -> RunResult:
    """Run `program` against the extraction directory and leave its output container at
    `output_path` (created or emptied first). Raises `SandboxUnavailable` when the sandbox
    cannot start; every failure of the program itself is a status of the result."""
    inputs_dir, output_path = Path(inputs_dir), Path(output_path)
    manifest = inputs_dir / api.MANIFEST_NAME
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} is missing: run the extraction first")
    if output_path.is_symlink():
        output_path.unlink()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"")
    os.chmod(output_path, 0o600)
    max_bytes = limits.max_output_mb << 20
    before = _sha256(manifest)

    res = run_python(
        api.harness_source(),
        limits=limits.sandbox_limits(),
        files={"edit_api.py": api.sandbox_api_source(), "program.py": program},
        argv=[str(limits.threads), str(max_bytes)],
        hash_seed=hash_seed,
        ro_binds={api.INPUT_MOUNT: str(inputs_dir)},
        rw_files={api.OUTPUT_PATH: str(output_path)},
    )

    regular = output_path.is_file() and not output_path.is_symlink()
    if regular:
        os.chmod(output_path, 0o600)  # the program owns the file inside its namespace and may have changed the mode
    size = os.path.getsize(output_path) if regular else -1
    if _sha256(manifest) != before:
        status = INPUTS_CHANGED  # cannot happen through a read-only bind; a tripwire, not a defence
    elif res.killed_by == "wall_timeout" or res.timed_out:
        status = TIMEOUT
    elif res.killed_by == "memory_limit":
        status = MEMORY_LIMIT
    elif res.killed_by == "output_limit" or size > max_bytes or size < 0:
        status = OUTPUT_LIMIT
    elif res.killed_by is not None:
        status = KILLED
    elif res.exit_status != 0:
        status = PROGRAM_ERROR
    else:
        status = OK
    return RunResult(status, str(output_path), max(size, 0), res.exit_status, res.killed_by, res.wall_s,
                     res.stdout, res.stderr, res.truncated)
