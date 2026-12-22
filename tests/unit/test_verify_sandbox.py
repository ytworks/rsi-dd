"""Normal behaviour of the sandbox. Attacks live in tests/redteam/."""
from rsi.verify.sandbox import SandboxLimits, run_python, sandbox_available

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)


def test_sandbox_is_available():
    # If this fails the dev container lacks bubblewrap or the security_opt
    # settings in docker/compose.yaml; every other sandbox test will fail too.
    assert sandbox_available()


def test_stdout_stderr_and_exit_status():
    r = run_python("import sys\nprint('out')\nprint('err', file=sys.stderr)\n", limits=FAST)
    assert r.ok and r.exit_status == 0
    assert r.stdout == "out\n" and r.stderr == "err\n"
    assert not r.timed_out and r.killed_by is None and r.wall_s > 0


def test_nonzero_exit_and_exception():
    r = run_python("raise SystemExit(3)", limits=FAST)
    assert not r.ok and r.exit_status == 3 and r.killed_by is None
    r = run_python("1/0", limits=FAST)
    assert not r.ok and r.exit_status == 1 and "ZeroDivisionError" in r.stderr


def test_files_argv_stdin_and_private_tmp():
    code = (
        "import sys\n"
        "print(open('/sandbox/data.txt').read(), sys.argv[1:], sys.stdin.read())\n"
        "open('/tmp/scratch', 'w').write('x')\n"
        "print(open('/tmp/scratch').read())\n"
    )
    r = run_python(code, limits=FAST, files={"data.txt": "payload"}, argv=["a", "b"], stdin=b"in")
    assert r.ok, r.stderr
    assert r.stdout == "payload ['a', 'b'] in\nx\n"


def test_tmp_does_not_persist_between_runs():
    assert run_python("open('/tmp/keep', 'w').write('x')", limits=FAST).ok
    r = run_python("import os; print(os.path.exists('/tmp/keep'))", limits=FAST)
    assert r.stdout.strip() == "False"


def test_hash_seed_is_applied():
    code = "import os; print(os.environ['PYTHONHASHSEED'], hash('abc'))"
    a, b, c = (run_python(code, limits=FAST, hash_seed=s).stdout for s in (1, 1, 2))
    assert a == b != c


def test_site_packages_usable():
    r = run_python("import sympy; print(sympy.factorint(360))", limits=FAST)
    assert r.ok and r.stdout.strip() == "{2: 3, 3: 2, 5: 1}"


def test_signal_death_is_reported():
    r = run_python("import os, signal; os.kill(os.getpid(), signal.SIGSEGV)", limits=FAST)
    assert not r.ok and r.killed_by == "signal:SIGSEGV"


def test_rejects_path_like_file_names():
    import pytest

    with pytest.raises(ValueError):
        run_python("pass", files={"../x": "1"})
