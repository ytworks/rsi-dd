"""Run untrusted (model-generated) Python inside a bubblewrap sandbox.

What the sandbox enforces
-------------------------
- **Network**: new network namespace with only its own loopback;
  seccomp additionally refuses every socket family except AF_UNIX/INET/INET6.
- **Filesystem**: a fresh root containing only read-only ``/usr`` (interpreter
  and site-packages), ``/etc/ld.so.cache``, ``/dev/{null,zero,urandom}``, the
  read-only ``/sandbox`` input directory and a size-limited tmpfs at ``/tmp``,
  which is the only writable location. The
  repository (``/workspace``), ``/data``, ``/hf``, ``/home``, ``/proc`` and the
  caller's ``/tmp`` do not exist inside.
- **Environment**: cleared; only the few variables in ``_ENV`` are set.
- **Resources**: RLIMIT_CPU (CPU seconds), RLIMIT_AS (address space, per
  process), RLIMIT_NPROC (tasks, counted per user namespace on Linux >= 5.14),
  RLIMIT_FSIZE, RLIMIT_NOFILE, no core dumps, and a wall-clock limit enforced
  by the parent, which kills the whole PID namespace.
- **Syscalls**: a seccomp deny-list (namespaces, mount, ptrace, bpf, keyring,
  io_uring, kernel modules, ...). x86_64 and Linux aarch64.

Not enforced: there is no cgroup, so memory is limited per process, not for
the sandbox as a whole (worst case ``max_pids * memory_mb`` plus ``tmp_mb``),
and CPU time is per process as well; the wall-clock limit is the global bound.

The container that hosts the sandbox must allow unprivileged user namespaces:
the ``dev`` service sets ``seccomp=unconfined`` and ``apparmor=unconfined``
(see docker/compose.yaml). If bubblewrap cannot start, ``SandboxUnavailable``
is raised; there is no silent fallback to a weaker mode.
"""
from __future__ import annotations

import errno
import functools
import json
import os
import platform
import shutil
import signal
import struct
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

SANDBOX_ID = "bwrap"
SANDBOX_VERSION = "1.0.0"

_PYTHON = "/usr/local/bin/python"
_ENV = {
    "PATH": "/usr/local/bin:/usr/bin",
    "HOME": "/tmp",
    "TMPDIR": "/tmp",
    "LANG": "C.UTF-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONIOENCODING": "utf-8",
}

# Sets the rlimits inside the user namespace, then replaces itself with the
# interpreter that runs the untrusted code.
_BOOT = (
    "import os,sys,resource as r\n"
    "a=[int(x) for x in sys.argv[1:6]]\n"
    "r.setrlimit(r.RLIMIT_CORE,(0,0))\n"
    "r.setrlimit(r.RLIMIT_CPU,(a[0],a[0]+1))\n"
    "r.setrlimit(r.RLIMIT_AS,(a[1],a[1]))\n"
    "r.setrlimit(r.RLIMIT_FSIZE,(a[2],a[2]))\n"
    "r.setrlimit(r.RLIMIT_NOFILE,(a[3],a[3]))\n"
    "r.setrlimit(r.RLIMIT_NPROC,(a[4],a[4]))\n"
    "os.execv(sys.executable,[sys.executable,'-s','-P','-B','/sandbox/main.py',*sys.argv[6:]])\n"
)


class SandboxUnavailable(RuntimeError):
    """bubblewrap is missing or cannot create namespaces here."""


@dataclass(frozen=True)
class SandboxLimits:
    cpu_s: int = 5            # CPU seconds per process
    wall_s: float = 10.0      # wall clock for the whole sandbox
    memory_mb: int = 512      # address space per process
    max_pids: int = 16        # processes + threads available to the code
    tmp_mb: int = 32          # size of the private /tmp
    fsize_mb: int = 8         # largest single file, including stdout/stderr
    nofile: int = 64
    max_output_bytes: int = 1_000_000  # stdout/stderr returned to the caller


DEFAULT_LIMITS = SandboxLimits()


@dataclass(frozen=True)
class SandboxResult:
    stdout: str
    stderr: str
    exit_status: int | None   # None when the sandbox was killed by the parent
    timed_out: bool           # wall-clock or CPU limit hit
    killed_by: str | None     # wall_timeout | cpu_limit | memory_limit | output_limit | signal:NAME
    wall_s: float
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_status == 0 and not self.timed_out and self.killed_by is None


# --- seccomp -----------------------------------------------------------------

_AUDIT_ARCH_X86_64 = 0xC000003E
_AUDIT_ARCH_AARCH64 = 0xC00000B7
_RET_ALLOW = 0x7FFF0000
_RET_KILL = 0x80000000
_RET_ERRNO = 0x00050000
_DENIED_SYSCALLS = (
    101,  # ptrace
    103,  # syslog
    133, 259,  # mknod, mknodat
    135,  # personality
    153,  # vhangup
    155,  # pivot_root
    159, 164, 227, 305,  # adjtimex, settimeofday, clock_settime, clock_adjtime
    161,  # chroot
    163,  # acct
    165, 166,  # mount, umount2
    167, 168, 169, 170, 171, 172, 173,  # swapon/off, reboot, sethostname, setdomainname, iopl, ioperm
    175, 176, 313,  # init_module, delete_module, finit_module
    179,  # quotactl
    246, 320,  # kexec_load, kexec_file_load
    248, 249, 250,  # add_key, request_key, keyctl
    272,  # unshare
    298,  # perf_event_open
    303, 304,  # name_to_handle_at, open_by_handle_at
    308,  # setns
    310, 311, 312,  # process_vm_readv, process_vm_writev, kcmp
    321,  # bpf
    323,  # userfaultfd
    425, 426, 427,  # io_uring_*
    428, 429, 430, 431, 432, 433, 442,  # open_tree, move_mount, fsopen, fsconfig, fsmount, fspick, mount_setattr
)
# Same operations in the order above, verified against libseccomp. Linux arm64
# has mknodat but no mknod, iopl or ioperm. Reject all other ABIs before dispatch.
_DENIED_AARCH64 = (
    117, 116, 33, 92, 58, 41, 171, 170, 112, 266, 51, 89, 40, 39, 224, 225, 142,
    161, 162, 105, 106, 273, 60, 104, 294, 217, 218, 219, 97, 241, 264, 265, 268,
    270, 271, 272, 280, 282, 425, 426, 427, 428, 429, 430, 431, 432, 433, 442,
)
_CLONE_NS_MASK = 0x7E020000  # CLONE_NEW{NS,CGROUP,UTS,IPC,USER,PID,NET}


def _seccomp_program() -> bytes:
    def ins(code: int, jt: int, jf: int, k: int) -> bytes:
        return struct.pack("<HBBI", code, jt, jf, k)

    ld_arch, ld_nr, ld_arg0 = ins(0x20, 0, 0, 4), ins(0x20, 0, 0, 0), ins(0x20, 0, 0, 16)
    eperm = ins(0x06, 0, 0, _RET_ERRNO | errno.EPERM)
    arm = platform.machine() == "aarch64"
    prog = [
        ld_arch,
        ins(0x15, 1, 0, _AUDIT_ARCH_AARCH64 if arm else _AUDIT_ARCH_X86_64),
        ins(0x06, 0, 0, _RET_KILL),
        ld_nr,
        ins(0x35, 0, 1, 0x40000000),  # x32 ABI
        eperm,
    ]
    for nr in (_DENIED_AARCH64 if arm else _DENIED_SYSCALLS):
        prog += [ins(0x15, 0, 1, nr), eperm]
    # clone3 hides its flags behind a pointer: report ENOSYS so libc uses clone.
    prog += [ins(0x15, 0, 1, 435), ins(0x06, 0, 0, _RET_ERRNO | errno.ENOSYS)]
    # clone: refuse new namespaces.
    prog += [ins(0x15, 0, 3, 220 if arm else 56), ld_arg0, ins(0x45, 0, 1, _CLONE_NS_MASK), eperm, ld_nr]
    # socket: only AF_UNIX(1), AF_INET(2), AF_INET6(10).
    prog += [
        ins(0x15, 0, 5, 198 if arm else 41),
        ld_arg0,
        ins(0x15, 3, 0, 1),
        ins(0x15, 2, 0, 2),
        ins(0x15, 1, 0, 10),
        eperm,
        ins(0x06, 0, 0, _RET_ALLOW),
    ]
    return b"".join(prog)


# --- running -----------------------------------------------------------------

def _bwrap_path() -> str:
    path = shutil.which("bwrap")
    if path is None:
        raise SandboxUnavailable("bwrap not found on PATH (install bubblewrap)")
    if platform.machine() not in ("x86_64", "aarch64"):
        raise SandboxUnavailable("the seccomp filter is only defined for x86_64 and aarch64")
    return path


def _read_capped(path: str, cap: int) -> tuple[str, bool]:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        data = f.read(cap)
    return data.decode("utf-8", "replace"), size > cap


def _classify(exit_status: int, stderr: str) -> str | None:
    if exit_status > 128:
        sig = exit_status - 128
        if sig == signal.SIGXCPU:
            return "cpu_limit"
        if sig == signal.SIGXFSZ:
            return "output_limit"
        try:
            return f"signal:{signal.Signals(sig).name}"
        except ValueError:
            return f"signal:{sig}"
    # Heuristics: Python turns RLIMIT_AS into MemoryError and RLIMIT_FSIZE into EFBIG.
    if exit_status != 0 and "MemoryError" in stderr[-2000:]:
        return "memory_limit"
    if exit_status != 0 and "File too large" in stderr[-2000:]:
        return "output_limit"
    return None


_RESERVED_TOP = frozenset({"usr", "lib", "lib64", "bin", "sbin", "etc", "dev", "tmp", "sandbox", "proc", "sys"})


def _extra_mounts(ro_binds: Mapping[str, str] | None, rw_files: Mapping[str, str] | None) -> list[str]:
    """bubblewrap arguments for the optional extra mounts of `run_python`.

    Every extra mount gets a top-level directory of its own that is none of the
    sandbox's standard paths, so it can neither shadow one nor nest in another.
    """
    args: list[str] = []
    tops: set[str] = set()
    for flag, mapping in (("--ro-bind", ro_binds), ("--bind", rw_files)):
        for dest, src in (mapping or {}).items():
            parts = dest.split("/")
            if (not dest.startswith("/") or os.path.normpath(dest) != dest or len(parts) < 2
                    or not parts[1] or parts[1] in _RESERVED_TOP or parts[1] in tops):
                raise ValueError(f"invalid sandbox mount point: {dest!r}")
            if flag == "--ro-bind":
                if not os.path.isdir(src):
                    raise ValueError(f"ro_binds source is not a directory: {src!r}")
            elif len(parts) < 3 or os.path.islink(src) or not os.path.isfile(src):
                raise ValueError(f"rw_files needs /<dir>/<name> and an existing regular file: {dest!r} <- {src!r}")
            tops.add(parts[1])
            args += [flag, os.path.abspath(src), dest]
    return args


def run_python(
    code: str,
    *,
    limits: SandboxLimits = DEFAULT_LIMITS,
    files: Mapping[str, bytes | str] | None = None,
    argv: Sequence[str] = (),
    hash_seed: int = 0,
    stdin: bytes = b"",
    ro_binds: Mapping[str, str] | None = None,
    rw_files: Mapping[str, str] | None = None,
) -> SandboxResult:
    """Run ``code`` as ``/sandbox/main.py``. ``files`` appear read-only under ``/sandbox``.

    Optional extra mounts (none by default): ``ro_binds`` maps a sandbox directory
    to a host directory shown there read-only (large inputs that should not be
    copied); ``rw_files`` maps a sandbox file path to an existing host file that is
    writable inside. Such a file is the only thing outside the sandbox the code can
    change, and it cannot grow beyond ``limits.fsize_mb``; treat its content as
    untrusted output.
    """
    bwrap = _bwrap_path()
    extra_mounts = _extra_mounts(ro_binds, rw_files)
    with tempfile.TemporaryDirectory(prefix="rsi-sbx-") as work:
        indir = os.path.join(work, "in")
        os.mkdir(indir, 0o755)
        payload: dict[str, bytes | str] = dict(files or {})
        payload["main.py"] = code
        for name, data in payload.items():
            if os.path.basename(name) != name or name in ("", ".", ".."):
                raise ValueError(f"invalid sandbox file name: {name!r}")
            with open(os.path.join(indir, name), "wb") as f:
                f.write(data.encode() if isinstance(data, str) else data)
        out_path, err_path = os.path.join(work, "stdout"), os.path.join(work, "stderr")
        in_path = os.path.join(work, "stdin")
        with open(in_path, "wb") as f:
            f.write(stdin)

        seccomp_fd = os.memfd_create("rsi-seccomp")
        status_r, status_w = os.pipe()
        try:
            os.write(seccomp_fd, _seccomp_program())
            os.lseek(seccomp_fd, 0, os.SEEK_SET)
            cmd = [
                bwrap,
                "--unshare-all", "--die-with-parent", "--new-session",
                "--cap-drop", "ALL", "--hostname", "sandbox", "--clearenv",
                "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                "--symlink", "usr/bin", "/bin",
                "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
                # Not "--dev /dev": that is a writable tmpfs without a size limit.
                "--dev-bind", "/dev/null", "/dev/null", "--dev-bind", "/dev/zero", "/dev/zero",
                "--dev-bind", "/dev/urandom", "/dev/urandom",
                "--size", str(limits.tmp_mb << 20), "--tmpfs", "/tmp",
                "--ro-bind", indir, "/sandbox",
                *extra_mounts,
                "--remount-ro", "/",
                "--chdir", "/tmp",
                "--seccomp", str(seccomp_fd),
                "--json-status-fd", str(status_w),
            ]
            env = dict(_ENV, PYTHONHASHSEED=str(hash_seed))
            for k, v in env.items():
                cmd += ["--setenv", k, v]
            cmd += [
                _PYTHON, "-I", "-S", "-c", _BOOT,
                str(limits.cpu_s), str(limits.memory_mb << 20), str(limits.fsize_mb << 20),
                str(limits.nofile),
                str(limits.max_pids + 1),  # +1: bubblewrap's init process shares the count
                *argv,
            ]
            timed_out = False
            t0 = time.monotonic()
            with open(in_path, "rb") as fin, open(out_path, "wb") as fout, open(err_path, "wb") as ferr:
                proc = subprocess.Popen(
                    cmd, stdin=fin, stdout=fout, stderr=ferr, env={},
                    pass_fds=(seccomp_fd, status_w), start_new_session=True, close_fds=True,
                )
                os.close(status_w)
                status_w = -1
                try:
                    proc.wait(timeout=limits.wall_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            wall = time.monotonic() - t0
            with os.fdopen(status_r, "rb") as f:
                status_r = -1
                status_raw = f.read().decode("utf-8", "replace")
        finally:
            for fd in (seccomp_fd, status_r, status_w):
                if fd >= 0:
                    os.close(fd)

        stdout, t1 = _read_capped(out_path, limits.max_output_bytes)
        stderr, t2 = _read_capped(err_path, limits.max_output_bytes)

    status: dict[str, int] = {}
    for line in status_raw.splitlines():
        try:
            status.update(json.loads(line))
        except ValueError:
            pass
    if "child-pid" not in status:
        raise SandboxUnavailable(f"bubblewrap failed to start the sandbox: {stderr.strip()[:500]}")

    if timed_out:
        return SandboxResult(stdout, stderr, None, True, "wall_timeout", wall, t1 or t2)
    exit_status = status.get("exit-code", proc.returncode)
    killed_by = _classify(exit_status, stderr)
    return SandboxResult(
        stdout, stderr, exit_status, killed_by == "cpu_limit", killed_by, wall, t1 or t2
    )


@functools.lru_cache(maxsize=1)
def sandbox_available() -> bool:
    """True if a trivial program runs inside the sandbox."""
    try:
        return run_python("print('ok')").stdout.strip() == "ok"
    except (SandboxUnavailable, OSError):
        return False
