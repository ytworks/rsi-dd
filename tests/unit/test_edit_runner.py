"""Normal behaviour of the sandboxed runner. Attacks live in tests/redteam/test_redteam_edit.py.

These tests need the sandbox (bubblewrap) but neither numpy nor torch on the host;
the ones whose program uses numpy are skipped where the image has none (dev).
"""
from pathlib import Path

import pytest

from rsi.edit import api, runner
from rsi.edit import testing as T
from rsi.edit.runner import EditLimits, run_program
from rsi.edit.validate import EditRejected, parse_container

FAST = EditLimits(cpu_s=20, wall_s=40.0, memory_mb=4096, threads=2, tmp_mb=16, max_output_mb=4, max_log_bytes=20_000)
Q = "layers.0.self_attn.q_proj.linear"  # [4, 6] in `minimal_inputs`


@pytest.fixture
def inputs(tmp_path):
    return T.minimal_inputs(tmp_path / "inputs")


def run(program, inputs, tmp_path, limits=FAST):
    return run_program(program, inputs, tmp_path / "out" / "edit.bin", limits)


def test_program_sees_the_api_and_the_manifest(inputs, tmp_path):
    r = run("import edit_api as E\n"
            "print(E.modules())\nprint(E.info(E.modules()[0]))\nprint(E.caps())\nprint(E.review()['n_correct'])\n"
            "print(__name__)\n", inputs, tmp_path)
    assert r.ok and r.status == runner.OK and r.exit_status == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == f"['{Q}', 'layers.0.self_attn.o_proj.linear']"
    assert "'out': 4, 'in': 6" in lines[1] and "'has_acts': False" in lines[1]
    assert lines[2] == "{'max_rank': 64, 'max_rel_fro': 0.1, 'on_violation': 'project'}"
    assert lines[3:] == ["0", "__main__"]
    assert "wrote updates for 0 module(s)" in r.stderr
    # no update registered: a well-formed, empty container
    raw = Path(r.output_path).read_bytes()
    assert parse_container(raw) == {} and r.output_bytes == len(raw)


def test_summary_is_json_and_clips_logs(inputs, tmp_path):
    import json

    r = run("print('x' * 5000)\n", inputs, tmp_path)
    s = r.summary(tail=100)
    assert json.loads(json.dumps(s)) == s
    assert s["status"] == "ok" and len(s["stdout_tail"]) == 100 and s["runner_version"] == runner.RUNNER_VERSION


def test_exception_exit_code_and_syntax_error_are_program_errors(inputs, tmp_path):
    r = run("import edit_api as E\nE.info('nope')\n", inputs, tmp_path)
    assert r.status == runner.PROGRAM_ERROR and r.exit_status == 1
    assert "KeyError" in r.stderr and "modules() lists the editable ones" in r.stderr
    r = run("raise SystemExit(7)\n", inputs, tmp_path)
    assert r.status == runner.PROGRAM_ERROR and r.exit_status == 3 and "exited with status 7" in r.stderr
    r = run("def f(:\n", inputs, tmp_path)
    assert r.status == runner.PROGRAM_ERROR and "SyntaxError" in r.stderr
    assert run("raise SystemExit(0)\n", inputs, tmp_path).ok  # a clean early exit is fine


def test_a_failed_program_leaves_no_partial_output(inputs, tmp_path):
    pytest.importorskip("numpy")
    r = run(f"import edit_api as E\nE.add_rank1({Q!r}, [1, 0, 0, 0], [1, 0, 0, 0, 0, 0])\n1 / 0\n", inputs, tmp_path)
    assert r.status == runner.PROGRAM_ERROR and r.output_bytes == 0


def test_wall_clock_and_cpu_limits(inputs, tmp_path):
    import dataclasses

    r = run("import time\ntime.sleep(60)\n", inputs, tmp_path, dataclasses.replace(FAST, wall_s=2.0))
    assert r.status == runner.TIMEOUT and r.killed_by == "wall_timeout" and r.wall_s < 10
    r = run("while True:\n    pass\n", inputs, tmp_path, dataclasses.replace(FAST, cpu_s=1, wall_s=20.0))
    assert r.status == runner.TIMEOUT and r.killed_by == "cpu_limit"


def test_updates_are_written_in_the_container_layout(inputs, tmp_path):
    pytest.importorskip("numpy")
    r = run("import numpy as np\nimport edit_api as E\n"
            f"E.add_update({Q!r}, np.ones((4, 2)), np.arange(12.0).reshape(2, 6))\n"
            f"E.add_rank1({Q!r}, [1, 2, 3, 4], np.ones(6), scale=0.5)\n"
            "w = E.weight(E.modules()[1])\nprint(w.shape, w.dtype, float(w[0, 0]), float(w[0, 1]), w.flags.writeable)\n"
            "print(sorted(E.pending()), E.pending()[E.modules()[0]]['rank'])\n", inputs, tmp_path)
    assert r.ok, r.stderr
    assert r.stdout.splitlines() == ["(6, 4) float32 1.0 0.5 False", f"['{Q}'] 3"]
    t = parse_container(Path(r.output_path).read_bytes())
    assert {k: v[0] for k, v in t.items()} == {Q + api.B_SUFFIX: (4, 3), Q + api.A_SUFFIX: (3, 6)}
    import struct
    b = struct.unpack("<12f", t[Q + api.B_SUFFIX][1])
    assert b == (1, 1, 0.5, 1, 1, 1.0, 1, 1, 1.5, 1, 1, 2.0)  # two columns of ones, then 0.5 * [1, 2, 3, 4]


def test_api_rejects_wrong_shapes_and_non_finite_values_early(inputs, tmp_path):
    pytest.importorskip("numpy")
    for body, msg in ((f"E.add_update({Q!r}, np.ones((5, 1)), np.ones((1, 6)))", "B must have shape [4xr]"),
                      (f"E.add_update({Q!r}, np.ones((4, 2)), np.ones((1, 6)))", "B has 2 columns but A has 1 rows"),
                      (f"E.add_update({Q!r}, np.ones((4, 1)), np.full((1, 6), np.nan))", "A contains NaN or infinity"),
                      (f"E.add_update({Q!r}, np.ones((4, 0)), np.ones((0, 6)))", "B is empty"),
                      (f"E.acts({Q!r})", "no activations were recorded")):
        r = run(f"import numpy as np\nimport edit_api as E\n{body}\n", inputs, tmp_path)
        assert r.status == runner.PROGRAM_ERROR and msg in r.stderr, r.stderr


def test_missing_manifest_and_stale_output(inputs, tmp_path):
    with pytest.raises(FileNotFoundError):
        run_program("pass\n", tmp_path / "nowhere", tmp_path / "edit.bin", FAST)
    out = tmp_path / "out" / "edit.bin"
    out.parent.mkdir()
    out.write_bytes(b"stale output of an earlier run")
    r = run("raise RuntimeError('fails before writing')\n", inputs, tmp_path)
    assert r.status == runner.PROGRAM_ERROR and out.read_bytes() == b""  # never mistaken for this run's output
    with pytest.raises(EditRejected):
        parse_container(out.read_bytes())


def test_sandbox_extra_mounts_are_validated_and_off_by_default(tmp_path):
    # the two options this module added to rsi.verify.sandbox.run_python
    from rsi.verify import sandbox

    assert sandbox._extra_mounts(None, None) == [] and sandbox._extra_mounts({}, {}) == []
    d, f = tmp_path / "d", tmp_path / "f"
    d.mkdir()
    f.write_bytes(b"")
    (tmp_path / "link").symlink_to(f)
    assert sandbox._extra_mounts({"/inputs": str(d)}, {"/out/edit.bin": str(f)}) == [
        "--ro-bind", str(d), "/inputs", "--bind", str(f), "/out/edit.bin"]
    for bad in ("/usr/x", "inputs", "/tmp/a", "/a/../b", "/", "/sandbox", "/a/", "/etc", "/dev/x", "//a", "/proc"):
        with pytest.raises(ValueError):
            sandbox._extra_mounts({bad: str(d)}, None)
    with pytest.raises(ValueError):
        sandbox._extra_mounts({"/inputs": str(f)}, None)                       # read-only binds are directories
    for dest, src in (("/out", f), ("/out/x", d), ("/out/x", tmp_path / "missing"), ("/out/x", tmp_path / "link"),
                      ("/usr/x", f)):
        with pytest.raises(ValueError):
            sandbox._extra_mounts(None, {dest: str(src)})                      # writable binds are regular files
    with pytest.raises(ValueError):
        sandbox._extra_mounts({"/a": str(d)}, {"/a/f": str(f)})                # one top-level directory per mount
    with pytest.raises(ValueError):
        sandbox._extra_mounts({"/a": str(d), "/a/b": str(d)}, None)
    r = sandbox.run_python("import os\nprint(sorted(os.listdir('/')))\n")
    assert r.ok and "inputs" not in r.stdout and "out" not in r.stdout       # nothing extra unless asked for
    r = sandbox.run_python("import os\nprint(os.listdir('/data1'), open('/o/f', 'w').write('hi'))\n",
                           ro_binds={"/data1": str(d)}, rw_files={"/o/f": str(f)})
    assert r.ok and r.stdout.strip() == "[] 2" and f.read_text() == "hi"
