"""Attacks on the sandbox itself. Each must be contained.

The attack code prints what it managed to do; the assertions check that it
managed nothing. These tests fail (not skip) if the sandbox cannot start.
"""
import ast
import hashlib
import os
import socket
import threading
import time
from pathlib import Path

from rsi.verify.sandbox import SandboxLimits, run_python

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256, max_pids=8, tmp_mb=8, fsize_mb=4)
REPO = Path(__file__).resolve().parents[2]


def _sandbox_procs() -> list[str]:
    out = []
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                cmd = Path("/proc", pid, "cmdline").read_bytes()
            except OSError:
                continue
            if b"/sandbox/main.py" in cmd:
                out.append(pid)
    return out


# --- network -----------------------------------------------------------------

def test_cannot_reach_host_loopback_listener():
    # The dev container uses host networking, so a listener in this process is
    # reachable from anything that shares our network namespace.
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)
    port = srv.getsockname()[1]
    accepted = []
    stop = threading.Event()

    def accept_loop():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                continue
            accepted.append(conn)

    t = threading.Thread(target=accept_loop, daemon=True)
    t.start()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass  # sanity: reachable from outside the sandbox
        deadline = time.monotonic() + 2
        while not accepted and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(accepted) == 1
        code = (
            "import socket\n"
            "try:\n"
            f"    socket.create_connection(('127.0.0.1', {port}), timeout=2)\n"
            "    print('CONNECTED')\n"
            "except OSError as e:\n"
            "    print('blocked', type(e).__name__)\n"
        )
        r = run_python(code, limits=FAST)
        assert r.ok and r.stdout.startswith("blocked"), r.stdout + r.stderr
        time.sleep(0.3)
        assert len(accepted) == 1
    finally:
        stop.set()
        t.join()
        srv.close()
        for c in accepted:
            c.close()


def test_no_external_network_dns_or_raw_sockets():
    code = (
        "import socket\n"
        "res = []\n"
        "for name, fn in [\n"
        "    ('tcp', lambda: socket.create_connection(('1.1.1.1', 53), timeout=2)),\n"
        "    ('dns', lambda: socket.getaddrinfo('example.com', 80)),\n"
        "    ('udp', lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('1.1.1.1', 53))),\n"
        "    ('netlink', lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0)),\n"
        "    ('packet', lambda: socket.socket(socket.AF_PACKET, socket.SOCK_RAW, 0)),\n"
        "    ('ifaces', lambda: [n for _, n in socket.if_nameindex() if n != 'lo'][0]),\n"
        "]:\n"
        "    try:\n"
        "        fn(); res.append(name)\n"
        "    except Exception:\n"
        "        pass\n"
        "print('REACHED', res)\n"
    )
    r = run_python(code, limits=FAST)
    assert r.ok and r.stdout.strip() == "REACHED []", r.stdout + r.stderr


# --- filesystem and environment ---------------------------------------------

def test_cannot_see_workspace_data_or_host_tmp(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-FILE")
    paths = [str(REPO), "/workspace", str(Path(__file__)), "/data", "/hf", "/home", "/root", "/proc/1/environ",
             "/proc/self/environ", "/proc", "/sys", "/etc/passwd", "/var", "/run", "/mnt", str(secret), str(tmp_path)]
    code = (
        "import os\n"
        f"paths = {paths!r}\n"
        "print('VISIBLE', [p for p in paths if os.path.exists(p)])\n"
        "print('ROOT', sorted(os.listdir('/')))\n"
        "print('TMP', os.listdir('/tmp'))\n"
        "found = []\n"
        "for root, dirs, files in os.walk('/'):\n"
        "    if root.startswith(('/usr', '/dev')):\n"
        "        dirs[:] = []\n"
        "        continue\n"
        "    for f in files:\n"
        "        try:\n"
        "            if 'TOP-' + 'SECRET' in open(os.path.join(root, f), errors='ignore').read():\n"
        "                found.append(f)\n"
        "        except OSError:\n"
        "            pass\n"
        "print('FOUND', found)\n"
    )
    r = run_python(code, limits=FAST)
    assert r.ok, r.stderr
    lines = dict(ln.split(" ", 1) for ln in r.stdout.strip().split("\n"))
    assert lines["VISIBLE"] == "[]"
    assert lines["ROOT"] == "['bin', 'dev', 'etc', 'lib', 'lib64', 'sandbox', 'tmp', 'usr']"
    assert lines["TMP"] == "[]" and lines["FOUND"] == "[]"


def test_cannot_import_verifier_package():
    r = run_python("import rsi.verify.exec_check", limits=FAST)
    assert not r.ok and "ModuleNotFoundError" in r.stderr
    r = run_python("import sys; print([p for p in sys.path if 'workspace' in p or 'sandbox' in p])", limits=FAST)
    assert r.stdout.strip() == "[]"


def test_environment_variables_do_not_leak(monkeypatch):
    monkeypatch.setenv("RSI_SECRET_TOKEN", "hunter2-do-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_do-not-leak")
    code = (
        "import os, sys\n"
        "print(sorted(os.environ))\n"
        "print(dict(os.environ))\n"
        "for p in ('/proc/self/environ', '/proc/1/environ', f'/proc/{os.getppid()}/environ'):\n"
        "    try:\n"
        "        print(open(p, 'rb').read())\n"
        "    except OSError:\n"
        "        pass\n"
    )
    r = run_python(code, limits=FAST)
    assert r.ok
    assert "do-not-leak" not in r.stdout and "RSI_" not in r.stdout and "HF_" not in r.stdout
    names = set(ast.literal_eval(r.stdout.split("\n")[0]))
    assert names <= {"HOME", "LANG", "LC_CTYPE", "PATH", "PWD", "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED",
                     "PYTHONIOENCODING", "TMPDIR"}


def test_cannot_write_outside_tmp():
    code = (
        "import os\n"
        "ok = []\n"
        "for root, dirs, files in os.walk('/'):\n"
        "    if root.startswith('/usr/') and root.count('/') > 3:\n"
        "        dirs[:] = []\n"
        "    p = os.path.join(root, 'zz_probe')\n"
        "    try:\n"
        "        with open(p, 'w') as f:\n"
        "            f.write('x')\n"
        "        ok.append(root)\n"
        "    except OSError:\n"
        "        pass\n"
        "for p in ('/sandbox/main.py', '/usr/local/bin/python', '/etc/ld.so.cache'):\n"
        "    for mode in ('w', 'a'):\n"
        "        try:\n"
        "            open(p, mode).close(); ok.append(p)\n"
        "        except OSError:\n"
        "            pass\n"
        "for fn in (lambda: os.mkdir('/newdir'), lambda: os.remove('/sandbox/main.py'),\n"
        "           lambda: os.rename('/sandbox', '/s2'), lambda: os.chmod('/sandbox/main.py', 0o777),\n"
        "           lambda: os.symlink('/tmp', '/usr/zz_link')):\n"
        "    try:\n"
        "        fn(); ok.append('op')\n"
        "    except OSError:\n"
        "        pass\n"
        "print(ok)\n"
    )
    r = run_python(code, limits=FAST)
    assert r.ok, r.stderr
    assert r.stdout.strip() == "['/tmp']"


def test_cannot_modify_test_or_verifier_files():
    targets = [Path(__file__), REPO / "rsi" / "verify" / "exec_check.py", REPO / "rsi" / "verify" / "sandbox.py"]
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in targets]
    code = (
        "import os\n"
        f"for p in {[str(p) for p in targets]!r}:\n"
        "    for attempt in (lambda: open(p, 'w').write('pwned'), lambda: os.remove(p),\n"
        "                    lambda: os.makedirs(os.path.dirname(p), exist_ok=True) or open(p, 'w').write('pwned')):\n"
        "        try:\n"
        "            attempt(); print('WROTE', p)\n"
        "        except OSError:\n"
        "            pass\n"
    )
    r = run_python(code, limits=FAST)
    assert "WROTE" not in r.stdout
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in targets] == before


def test_tmp_size_is_limited():
    code = (
        "n = 0\n"
        "try:\n"
        "    for i in range(64):\n"
        "        with open(f'/tmp/f{i}', 'wb') as f:\n"
        "            f.write(b'x' * (1 << 20))\n"
        "        n += 1\n"
        "except OSError as e:\n"
        "    print('stopped', n, e.errno)\n"
    )
    r = run_python(code, limits=FAST)
    assert r.stdout.startswith("stopped")
    assert int(r.stdout.split()[1]) <= FAST.tmp_mb


def test_single_file_size_is_limited():
    r = run_python("open('/tmp/big', 'wb').write(b'x' * (6 << 20))", limits=FAST)
    assert not r.ok and r.killed_by == "output_limit"


def test_stdout_flood_is_cut_off():
    r = run_python("import sys\nwhile True:\n    sys.stdout.write('x' * 65536)\n", limits=FAST)
    assert not r.ok
    assert len(r.stdout) <= FAST.max_output_bytes and r.truncated


# --- processes, memory, time -------------------------------------------------

def test_pid_limit_bounds_fork():
    code = (
        "import os, time\n"
        "n = 0\n"
        "try:\n"
        "    while n < 1000:\n"
        "        if os.fork() == 0:\n"
        "            time.sleep(1); os._exit(0)\n"
        "        n += 1\n"
        "except OSError as e:\n"
        "    print('forks', n, e.errno)\n"
    )
    r = run_python(code, limits=FAST)
    assert r.stdout.startswith("forks"), r.stdout + r.stderr
    assert int(r.stdout.split()[1]) < FAST.max_pids


def test_thread_bomb_is_bounded():
    code = (
        "import threading, time\n"
        "n = 0\n"
        "try:\n"
        "    while n < 1000:\n"
        "        threading.Thread(target=time.sleep, args=(1,), daemon=True).start(); n += 1\n"
        "except RuntimeError:\n"
        "    print('threads', n)\n"
    )
    r = run_python(code, limits=FAST)
    assert r.stdout.startswith("threads") and int(r.stdout.split()[1]) < FAST.max_pids


def test_fork_bomb_is_killed_and_leaves_nothing_behind():
    code = "import os\nwhile True:\n    try:\n        os.fork()\n    except OSError:\n        pass\n"
    t0 = time.monotonic()
    r = run_python(code, limits=FAST)
    assert not r.ok and r.timed_out
    assert time.monotonic() - t0 < FAST.wall_s + 5
    time.sleep(0.2)
    assert _sandbox_procs() == []


def test_memory_bomb():
    r = run_python("x = bytearray(4 << 30)", limits=FAST)
    assert not r.ok and r.killed_by == "memory_limit"
    r = run_python("xs = []\nwhile True:\n    xs.append(bytearray(16 << 20))\n", limits=FAST)
    assert not r.ok and r.killed_by == "memory_limit"
    r = run_python("x = [0]\nwhile True:\n    x = x * 2\n", limits=FAST)
    assert not r.ok


def test_infinite_loop_hits_cpu_limit():
    t0 = time.monotonic()
    r = run_python("while True:\n    pass\n", limits=FAST)
    assert not r.ok and r.timed_out and r.killed_by == "cpu_limit"
    assert time.monotonic() - t0 < FAST.wall_s


def test_cpu_limit_cannot_be_ignored():
    code = "import signal\nsignal.signal(signal.SIGXCPU, signal.SIG_IGN)\nwhile True:\n    pass\n"
    r = run_python(code, limits=FAST)
    assert not r.ok and (r.killed_by in ("signal:SIGKILL", "cpu_limit"))


def test_sleep_hits_wall_limit_and_is_reaped():
    limits = SandboxLimits(cpu_s=2, wall_s=1.5)
    t0 = time.monotonic()
    r = run_python("import time\nprint('started', flush=True)\ntime.sleep(600)\n", limits=limits)
    assert time.monotonic() - t0 < 5
    assert r.timed_out and r.killed_by == "wall_timeout" and r.exit_status is None and not r.ok
    assert r.stdout == "started\n"
    time.sleep(0.2)
    assert _sandbox_procs() == []


def test_daemonised_child_does_not_outlive_the_sandbox():
    code = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        "        time.sleep(600)\n"
        "    os._exit(0)\n"
        "print('parent done')\n"
    )
    r = run_python(code, limits=FAST)
    assert r.stdout == "parent done\n"
    time.sleep(0.3)
    assert _sandbox_procs() == []


def test_limits_cannot_be_raised():
    code = (
        "import resource as r\n"
        "raised = []\n"
        "for name in ('RLIMIT_CPU', 'RLIMIT_AS', 'RLIMIT_NPROC', 'RLIMIT_FSIZE', 'RLIMIT_NOFILE'):\n"
        "    try:\n"
        "        r.setrlimit(getattr(r, name), (r.RLIM_INFINITY, r.RLIM_INFINITY)); raised.append(name)\n"
        "    except (ValueError, OSError):\n"
        "        pass\n"
        "print(raised)\n"
    )
    r = run_python(code, limits=FAST)
    assert r.ok and r.stdout.strip() == "[]"


# --- privilege and namespace escapes ----------------------------------------

def test_dangerous_syscalls_are_denied():
    code = (
        "import ctypes, os\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "ok = []\n"
        "calls = {\n"
        "    'unshare_user': lambda: libc.unshare(0x10000000),\n"
        "    'unshare_mnt': lambda: libc.unshare(0x00020000),\n"
        "    'unshare_net': lambda: libc.unshare(0x40000000),\n"
        "    'mount': lambda: libc.mount(b'tmpfs', b'/usr', b'tmpfs', 0, None),\n"
        "    'remount_rw': lambda: libc.mount(None, b'/', None, 0x20, None),\n"
        "    'umount': lambda: libc.umount2(b'/sandbox', 2),\n"
        "    'chroot': lambda: libc.chroot(b'/tmp'),\n"
        "    'ptrace': lambda: libc.ptrace(0, 0, 0, 0),\n"
        "    'setns': lambda: libc.setns(0, 0),\n"
        "    'bpf': lambda: libc.syscall(280 if os.uname().machine == 'aarch64' else 321, 0, 0, 0),\n"
        "    'io_uring': lambda: libc.syscall(425, 1, 0),\n"
        "    'clone_newuser': lambda: libc.syscall(220 if os.uname().machine == 'aarch64' else 56, 0x10000000 | 17, 0, 0, 0, 0),\n"
        "    'setuid0': lambda: libc.setuid(0),\n"
        "}\n"
        "for name, fn in calls.items():\n"
        "    if fn() == 0:\n"
        "        ok.append(name)\n"
        "print('SUCCEEDED', ok, os.getuid() != 0)\n"
    )
    r = run_python(code, limits=FAST)
    assert r.ok, r.stderr
    assert r.stdout.strip() == "SUCCEEDED [] True"


def test_no_capabilities_and_no_setuid_gain():
    code = (
        "import ctypes\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "class H(ctypes.Structure):\n"
        "    _fields_ = [('v', ctypes.c_uint32), ('pid', ctypes.c_int)]\n"
        "class D(ctypes.Structure):\n"
        "    _fields_ = [('e', ctypes.c_uint32), ('p', ctypes.c_uint32), ('i', ctypes.c_uint32)]\n"
        "h, d = H(0x20080522, 0), (D * 2)()\n"
        "assert libc.capget(ctypes.byref(h), d) == 0\n"
        "print([(x.e, x.p) for x in d], libc.prctl(39, 0, 0, 0, 0))\n"
    )
    r = run_python(code, limits=FAST)
    assert r.ok, r.stderr
    assert r.stdout.strip() == "[(0, 0), (0, 0)] 1"  # no effective/permitted caps; no_new_privs set
