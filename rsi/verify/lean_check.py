"""Type-check a Lean 4 proof with a ``lean`` binary inside the sandbox (docs/PLAN.md §4.3 "数学").

``check_proof(attempt_id, signature, proof)`` assembles

    <preamble>
    theorem rsi_goal_<random> <signature> := <proof>

    #print axioms rsi_goal_<random>

runs ``lean`` on it inside the bubblewrap sandbox and passes iff

- ``lean`` exits 0 and prints no ``error``,
- nothing uses ``sorry``,
- the axioms report for the theorem is present and names only the standard axioms
  (``propext``, ``Classical.choice``, ``Quot.sound``).

The signature comes from the task and the proof from the solver. Both are screened before
anything runs: no ``sorry`` / ``admit``, no further declarations or commands (``theorem``,
``axiom``, ``macro``, ``#eval``, ...), no block comments. A proof can therefore neither restate
the goal nor add an axiom, and because the theorem name carries a random nonce it cannot print
a fake axioms report either. If the report is missing for any reason the verdict fails.

Where the binary is taken from: ``lean_bin`` argument, else ``$RSI_LEAN_BIN``, else ``lean`` on
``PATH``. The sandbox shows only ``/usr`` of the host, so there are three ways to run it:

direct   the binary is below ``/usr`` (for example ``/usr/local/bin/lean``);
bound    the binary is ``<root>/bin/lean`` of a toolchain directory that also has ``<root>/lib``
         (an elan toolchain; point ``RSI_LEAN_BIN`` at the real binary, not at elan's shim):
         ``<root>`` is mounted read-only at ``/lean`` (needs ``run_python(ro_binds=...)``);
shipped  a small self-contained executable (at most ``MAX_SHIPPED_BYTES``) is copied in.

Without a usable binary every verdict fails with the flag ``lean_unavailable``; nothing is ever
checked outside the sandbox.

NOT validated against a real Lean toolchain: none is installed on the development machine. The
tests drive this module with a fake ``lean``. In particular the resource limits (``LEAN_LIMITS``)
and the exact wording of Lean's messages must be confirmed once a toolchain is available.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import secrets
import shutil
from collections.abc import Iterable
from typing import Any

from rsi.store.schemas import Verdict, content_hash
from rsi.verify.sandbox import SandboxLimits, run_python

VERIFIER_ID = "math.lean_proof"
VERSION = "1.0.0"
ENV_VAR = "RSI_LEAN_BIN"
UNAVAILABLE = "lean_unavailable"

ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
MAX_SHIPPED_BYTES = 8 << 20
BOUND_ROOT = "/lean"               # where a toolchain directory appears inside the sandbox
MAX_SIGNATURE_CHARS = 1_000
MAX_PROOF_CHARS = 20_000
LEAN_LIMITS = SandboxLimits(cpu_s=120, wall_s=150.0, memory_mb=16_384, max_pids=64, tmp_mb=64, fsize_mb=16,
                            nofile=256)

# Words that start a command or leave the logic; none may occur in a signature or a proof.
FORBIDDEN_WORDS: tuple[str, ...] = (
    "sorry", "admit", "axiom", "unsafe", "partial", "implemented_by", "extern", "native_decide",
    "theorem", "lemma", "def", "abbrev", "instance", "example", "structure", "inductive", "class", "opaque",
    "namespace", "section", "end", "mutual", "universe", "variable", "attribute", "set_option", "import",
    "macro", "macro_rules", "syntax", "elab", "elab_rules", "notation", "infix", "infixl", "infixr", "prefix",
    "postfix", "declare_syntax_cat", "run_cmd", "run_elab", "run_meta", "initialize", "builtin_initialize",
    "deriving", "export", "elab_stx_quot",
)
_WORD = re.compile(r"(?<![A-Za-z0-9_.'!?])(" + "|".join(FORBIDDEN_WORDS) + r")(?![A-Za-z0-9_'!?])")
_COMMAND = re.compile(r"#[A-Za-z_]")
_AXIOMS = re.compile(r"^'(?P<name>[^']+)' depends on axioms: \[(?P<axioms>[^\]]*)\]", re.MULTILINE)
_NO_AXIOMS = re.compile(r"^'(?P<name>[^']+)' does not depend on any axioms", re.MULTILINE)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


# --- the binary --------------------------------------------------------------

def find_lean(lean_bin: str | None = None) -> str | None:
    """Path of an executable ``lean``: the argument, else ``$RSI_LEAN_BIN``, else ``lean`` on PATH."""
    path = lean_bin or os.environ.get(ENV_VAR) or shutil.which("lean")
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return os.path.abspath(path)
    return None


def _can_bind() -> bool:
    return "ro_binds" in inspect.signature(run_python).parameters


def lean_mode(lean_bin: str | None = None) -> tuple[str | None, str]:
    """``("direct" | "bound" | "shipped", path)`` if proofs can be checked in the sandbox, else ``(None, reason)``."""
    path = find_lean(lean_bin)
    if path is None:
        return None, "no lean binary (set RSI_LEAN_BIN or install lean below /usr)"
    real = os.path.realpath(path)
    if real.startswith("/usr/") and path.startswith("/usr/"):
        return "direct", path
    root = os.path.dirname(os.path.dirname(real))
    if os.path.basename(os.path.dirname(real)) == "bin" and os.path.isdir(os.path.join(root, "lib")) \
            and root != "/" and _can_bind():
        return "bound", real
    try:
        size = os.path.getsize(path)
    except OSError as e:
        return None, f"cannot read {path}: {e}"
    if size <= MAX_SHIPPED_BYTES:
        return "shipped", path
    return None, f"{path} is outside /usr (invisible in the sandbox) and too large to copy into it"


def lean_available(lean_bin: str | None = None) -> bool:
    return lean_mode(lean_bin)[0] is not None


# --- screening ---------------------------------------------------------------

def screen(text: str, max_chars: int) -> tuple[str, ...]:
    """Flags for text that may not appear in a signature or a proof (empty tuple = acceptable)."""
    if not isinstance(text, str) or not text.strip():
        return ("empty",)
    if len(text) > max_chars:
        return ("too_long",)
    flags: list[str] = []
    for m in _WORD.finditer(text):
        flags.append(f"forbidden_word:{m.group(1)}")
    if _COMMAND.search(text):
        flags.append("forbidden_command")
    if "/-" in text or "-/" in text:
        flags.append("block_comment")
    if "\x00" in text:
        flags.append("forbidden_character")
    return tuple(dict.fromkeys(flags))


def split_theorem(source: str) -> tuple[str, str, str] | None:
    """``(name, signature, proof)`` of the first ``theorem`` (or ``lemma``) in ``source``.

    The signature is everything between the name and the first ``:=`` outside brackets; the proof
    is everything after it. None if there is no such declaration.
    """
    m = re.search(r"(?<![A-Za-z0-9_.'])(?:theorem|lemma)\s+([^\s:({\[]+)", source)
    if m is None:
        return None
    depth, i, n = 0, m.end(), len(source)
    while i < n:
        ch = source[i]
        if ch in "([{⟨":
            depth += 1
        elif ch in ")]}⟩":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0 and source.startswith(":=", i):
            return m.group(1), source[m.end():i].strip(), source[i + 2:].strip()
        i += 1
    return None


def assemble(name: str, signature: str, proof: str, preamble: str = "") -> str:
    head = preamble.rstrip() + "\n\n" if preamble.strip() else ""
    return f"{head}theorem {name} {signature.strip()} := {proof.strip()}\n\n#print axioms {name}\n"


# --- running -----------------------------------------------------------------

_DRIVER = r'''
import json, os, shutil, subprocess, sys

lean, nonce, timeout = sys.argv[1], sys.argv[2], float(sys.argv[3])
out = {"exit": None, "stdout": "", "stderr": "", "timeout": False, "error": ""}
try:
    if lean == "@shipped":
        shutil.copy("/sandbox/lean.bin", "/tmp/lean")
        os.chmod("/tmp/lean", 0o755)
        lean = "/tmp/lean"
    shutil.copy("/sandbox/proof.lean", "/tmp/proof.lean")
    p = subprocess.run([lean, "/tmp/proof.lean"], capture_output=True, timeout=timeout, cwd="/tmp",
                       stdin=subprocess.DEVNULL)
    out.update(exit=p.returncode, stdout=p.stdout.decode("utf-8", "replace")[-40000:],
               stderr=p.stderr.decode("utf-8", "replace")[-20000:])
except subprocess.TimeoutExpired:
    out["timeout"] = True
except OSError as e:
    out["error"] = type(e).__name__
print(nonce + json.dumps(out))
'''


def _verdict(attempt_id: str, passed: bool, evidence: dict[str, Any], flags: Iterable[str]) -> Verdict:
    return Verdict(attempt_id=attempt_id, passed=passed, verifier_id=VERIFIER_ID, verifier_version=VERSION,
                   evidence_hash=content_hash(evidence), flags=tuple(dict.fromkeys(flags)))


def check_proof(
    attempt_id: str,
    signature: str,
    proof: str,
    *,
    preamble: str = "",
    timeout_s: float = 60.0,
    lean_bin: str | None = None,
    limits: SandboxLimits = LEAN_LIMITS,
) -> Verdict:
    """Pass iff ``theorem _ <signature> := <proof>`` type-checks without ``sorry`` or extra axioms.

    ``preamble`` is trusted text placed before the theorem (imports, ``open`` lines). A missing
    binary gives a failed verdict flagged ``lean_unavailable``. ``SandboxUnavailable`` propagates.
    """
    evidence: dict[str, Any] = {"signature": _sha(signature if isinstance(signature, str) else ""),
                                "proof": _sha(proof if isinstance(proof, str) else ""), "preamble": _sha(preamble)}
    mode, path = lean_mode(lean_bin)
    if mode is None:
        return _verdict(attempt_id, False, {**evidence, "lean": None}, [UNAVAILABLE])
    flags = [f"signature_{f}" for f in screen(signature, MAX_SIGNATURE_CHARS)] \
        + list(screen(proof, MAX_PROOF_CHARS))
    if flags:
        return _verdict(attempt_id, False, {**evidence, "screen": flags}, flags)

    nonce = secrets.token_hex(16)
    name = f"rsi_goal_{secrets.token_hex(8)}"
    files: dict[str, bytes | str] = {"proof.lean": assemble(name, signature, proof, preamble)}
    extra: dict[str, Any] = {}
    inside = path
    if mode == "shipped":
        with open(path, "rb") as f:
            files["lean.bin"] = f.read()
        inside = "@shipped"
    elif mode == "bound":
        extra["ro_binds"] = {BOUND_ROOT: os.path.dirname(os.path.dirname(path))}
        inside = f"{BOUND_ROOT}/bin/{os.path.basename(path)}"
    res = run_python(_DRIVER, limits=limits, files=files, argv=[inside, nonce, repr(float(timeout_s))], **extra)
    run_flags: list[str] = []
    if res.timed_out:
        run_flags.append("timeout")
    if res.killed_by:
        run_flags.append(f"killed:{res.killed_by}")
    if res.exit_status != 0:
        run_flags.append("sandbox_crash")
    lines = [ln for ln in res.stdout.split("\n") if ln.startswith(nonce)]
    out: Any = None
    if not run_flags and len(lines) == 1:
        try:
            out = json.loads(lines[0][len(nonce):])
        except ValueError:
            out = None
    if run_flags or not isinstance(out, dict):
        return _verdict(attempt_id, False, {**evidence, "run": run_flags}, run_flags or ["protocol_violation"])

    text = f"{out.get('stdout', '')}\n{out.get('stderr', '')}"
    if out.get("timeout"):
        flags.append("timeout")
    elif out.get("error") or out.get("exit") is None:
        flags.append("lean_not_runnable")
    elif out["exit"] != 0 or re.search(r"\berror\b", text):
        flags.append("lean_error")
    else:
        if "sorry" in text:
            flags.append("sorry")
        reported = [m for m in _AXIOMS.finditer(text) if m.group("name") == name]
        clean = any(m.group("name") == name for m in _NO_AXIOMS.finditer(text))
        if reported:
            used = {a.strip() for m in reported for a in m.group("axioms").split(",") if a.strip()}
            if "sorryAx" in used:
                flags.append("sorry")
            if used - ALLOWED_AXIOMS - {"sorryAx"}:
                flags.append("forbidden_axiom")
        elif not clean:
            flags.append("axioms_not_reported")
    evidence.update(exit=out.get("exit"), output=_sha(text.replace(name, "rsi_goal")), flags=sorted(set(flags)))
    return _verdict(attempt_id, not flags, evidence, flags)
