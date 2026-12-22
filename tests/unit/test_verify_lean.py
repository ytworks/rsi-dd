"""lean_check with a fake ``lean``: Lean itself is not installed where these tests run.

The fake is a script that is copied into the sandbox like any small self-contained binary. It
reads the assembled file and imitates the messages of ``lean``: an error for a proof containing
``FAIL``, a sorry warning for ``CHEAT``, and the ``#print axioms`` report.
"""
import os

import pytest

from rsi.verify import lean_check as lc
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=5, wall_s=15.0, memory_mb=512)

FAKE_LEAN = r'''#!/usr/local/bin/python
import re, sys
src = open(sys.argv[1]).read()
name = re.search(r"#print axioms (\S+)", src)
proof = src.split(":=", 1)[1] if ":=" in src else ""
if "FAIL" in proof:
    print(f"{sys.argv[1]}:1:0: error: type mismatch")
    sys.exit(1)
if "HANG" in proof:
    import time
    time.sleep(60)
if "QUIET" in proof:
    sys.exit(0)
if "CHEAT" in proof:
    print("warning: declaration uses 'sor" + "ry'")
    print(f"'{name.group(1)}' depends on axioms: [sor" + "ryAx]")
elif "CHOICE" in proof:
    print(f"'{name.group(1)}' depends on axioms: [propext, Classical.choice]")
elif "MYAXIOM" in proof:
    print(f"'{name.group(1)}' depends on axioms: [propext, evil]")
elif "IMPOSTOR" in proof:
    print("'rsi_goal_0000000000000000' does not depend on any axioms")
elif name:
    print(f"'{name.group(1)}' does not depend on any axioms")
'''


@pytest.fixture
def fake_lean(tmp_path):
    path = tmp_path / "lean"
    path.write_text(FAKE_LEAN)
    path.chmod(0o755)
    return str(path)


def check(fake, signature, proof, **kw):
    return lc.check_proof("att", signature, proof, lean_bin=fake, limits=FAST, timeout_s=3.0, **kw)


def test_missing_binary_gives_a_failed_verdict_flagged_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv(lc.ENV_VAR, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert lc.find_lean() is None and not lc.lean_available()
    assert lc.lean_mode()[0] is None
    v = lc.check_proof("a1", ": 1 + 1 = 2", "by rfl")
    assert not v.passed and v.flags == ("lean_unavailable",) and v.attempt_id == "a1"
    assert v.verifier_id == "math.lean_proof"
    assert lc.find_lean(str(tmp_path / "nope")) is None


def test_binary_is_found_through_argument_environment_and_path(fake_lean, tmp_path, monkeypatch):
    monkeypatch.delenv(lc.ENV_VAR, raising=False)
    assert lc.find_lean(fake_lean) == fake_lean and lc.lean_mode(fake_lean) == ("shipped", fake_lean)
    monkeypatch.setenv(lc.ENV_VAR, fake_lean)
    assert lc.find_lean() == fake_lean and lc.lean_available()
    monkeypatch.delenv(lc.ENV_VAR)
    monkeypatch.setenv("PATH", os.path.dirname(fake_lean))
    assert lc.find_lean() == fake_lean
    not_executable = tmp_path / "plain"
    not_executable.write_text("x")
    assert lc.find_lean(str(not_executable)) is None
    big = tmp_path / "big"
    big.write_bytes(b"\0" * (lc.MAX_SHIPPED_BYTES + 1))
    big.chmod(0o755)
    mode, reason = lc.lean_mode(str(big))
    assert mode is None and "outside /usr" in reason
    assert lc.lean_mode("/usr/local/bin/python")[0] == "direct"       # anything below /usr is visible in the sandbox


def test_a_checked_proof_passes_and_a_failing_one_does_not(fake_lean):
    ok = check(fake_lean, "(n : Nat) : n + 0 = n", "by simp")
    assert ok.passed and ok.flags == () and ok.attempt_id == "att"
    assert check(fake_lean, ": True", "by\n  CHOICE").passed                 # standard axioms are fine
    assert check(fake_lean, ": 1 = 2", "by FAIL").flags == ("lean_error",)
    assert check(fake_lean, ": 1 = 2", "by CHEAT").flags == ("sorry",)
    assert check(fake_lean, ": 1 = 2", "by MYAXIOM").flags == ("forbidden_axiom",)
    assert check(fake_lean, ": 1 = 2", "by QUIET").flags == ("axioms_not_reported",)
    assert check(fake_lean, ": 1 = 2", "by IMPOSTOR").flags == ("axioms_not_reported",)   # report for another name
    assert check(fake_lean, ": 1 = 2", "by HANG").flags == ("timeout",)
    # same inputs, same evidence (the random theorem name does not leak into the hash)
    assert check(fake_lean, ": True", "by simp").evidence_hash == check(fake_lean, ": True", "by simp").evidence_hash


def test_forbidden_text_is_rejected_before_lean_runs(fake_lean):
    cases = {
        "by sorry": "forbidden_word:sorry", "by admit": "forbidden_word:admit",
        "by simp\naxiom cheat : 1 = 2": "forbidden_word:axiom",
        "by simp\ntheorem other : True := trivial": "forbidden_word:theorem",
        "by simp\n#eval 1": "forbidden_command", "by simp /- hide": "block_comment",
        "by simp\nmacro \"x\" : tactic => `(tactic| trivial)": "forbidden_word:macro",
        "by native_decide": "forbidden_word:native_decide", "by simp\nend Foo": "forbidden_word:end",
        "by simp\nset_option maxHeartbeats 0 in rfl": "forbidden_word:set_option",
        "": "empty", "x" * (lc.MAX_PROOF_CHARS + 1): "too_long",
    }
    for proof, flag in cases.items():
        v = check(fake_lean, ": True", proof)
        assert not v.passed and flag in v.flags, proof
    v = check(fake_lean, ": True := trivial\ntheorem x : 1 = 2", "by simp")
    assert not v.passed and "signature_forbidden_word:theorem" in v.flags
    assert check(fake_lean, "", "by simp").flags == ("signature_empty",)
    # identifiers that merely contain a forbidden word are fine
    assert lc.screen("by exact List.append_nil xs |>.trans (infer_instance_of defaultValue).end_pos", 999) == ()
    assert lc.screen("by simp [h.end, Nat.succ_le_of_lt]", 999) == ()


def test_split_theorem_and_assemble():
    src = "theorem foo (xs : List (Nat × Nat)) (h : xs = [(1, 2)]) : xs.length = 1 := by\n  simp [h]\n"
    assert lc.split_theorem(src) == ("foo", "(xs : List (Nat × Nat)) (h : xs = [(1, 2)]) : xs.length = 1",
                                     "by\n  simp [h]")
    assert lc.split_theorem("lemma bar : (fun (x : Nat := 0) => x) 1 = 1 := rfl") == (
        "bar", ": (fun (x : Nat := 0) => x) 1 = 1", "rfl")
    assert lc.split_theorem("def f := 1") is None and lc.split_theorem("theorem t : True") is None
    text = lc.assemble("g", ": True", "by\n  trivial", preamble="open Nat")
    assert text == "open Nat\n\ntheorem g : True := by\n  trivial\n\n#print axioms g\n"
    assert lc.assemble("g", ": True", "trivial").startswith("theorem g : True := trivial\n")


def test_a_toolchain_directory_is_mounted_read_only(tmp_path):
    if not lc._can_bind():
        pytest.skip("this sandbox has no ro_binds")
    root = tmp_path / "toolchain"
    (root / "bin").mkdir(parents=True)
    (root / "lib").mkdir()
    (root / "lib" / "marker.txt").write_text("needs-the-lib-dir")
    binary = root / "bin" / "lean"
    # a "toolchain" binary that only works when its lib directory came along
    binary.write_text(FAKE_LEAN.replace("import re, sys\n",
                                        "import re, sys\nopen('/lean/lib/marker.txt').read()\n"))
    binary.chmod(0o755)
    assert lc.lean_mode(str(binary)) == ("bound", str(binary))
    assert check(str(binary), ": True", "by trivial").passed
    assert check(str(binary), ": 1 = 2", "by FAIL").flags == ("lean_error",)
