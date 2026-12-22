"""The Lean family with a fake ``lean`` (see test_verify_lean.py) and without any binary."""
import pytest

from rsi.curriculum import registry
from rsi.curriculum.families import lean as lf
from rsi.curriculum.families.testing import ScriptedClient
from rsi.store.schemas import InferenceConfig
from rsi.verify import lean_check as lc
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=5, wall_s=15.0, memory_mb=512)
CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)

FAKE_LEAN = r'''#!/usr/local/bin/python
import re, sys
src = open(sys.argv[1]).read()
name = re.search(r"#print axioms (\S+)", src).group(1)
if "FAIL" in src.split(":=", 1)[1]:
    print("error: unsolved goals")
    sys.exit(1)
print(f"'{name}' does not depend on any axioms")
'''


@pytest.fixture
def fam(tmp_path):
    path = tmp_path / "bin" / "lean"
    path.parent.mkdir()
    path.write_text(FAKE_LEAN)
    path.chmod(0o755)
    return lf.LeanFamily(lean_bin=str(path), limits=FAST, timeout_s=3.0)


def proposal(name="add_zero_twice", signature="(n : Nat) : n + 0 + 0 = n", proof="by\n  simp",
             description="Adding zero twice changes nothing."):
    return f"```lean\ntheorem {name} {signature} := {proof}\n```\n### Description\n{description}\n"


def test_parse_proposal_and_extract_proof():
    p = lf.parse_proposal(proposal())
    assert (p.name, p.signature, p.proof) == ("add_zero_twice", "(n : Nat) : n + 0 + 0 = n", "by\n  simp")
    assert p.description == "Adding zero twice changes nothing."
    assert lf.parse_proposal("```\ntheorem t : True := trivial\n```").description == ""
    assert lf.parse_proposal("no code") == "no_theorem"
    assert lf.parse_proposal("```lean\ndef f := 1\n```") == "no_theorem"
    assert lf.parse_proposal("```lean\ntheorem t : True :=\n```") == "no_proof"
    # python block first, lean block second: the tagged block wins
    mixed = "```python\nprint('theorem x : y := z')\n```\n```lean\ntheorem t : True := trivial\n```"
    assert lf.parse_proposal(mixed).name == "t"

    assert lf.extract_proof("```lean\ntheorem whatever (n : Nat) : n = n := by\n  rfl\n```") == "by\n  rfl"
    assert lf.extract_proof("Here:\n```lean\nby simp\n```") == "by simp"
    assert lf.extract_proof("by simp") is None and lf.extract_proof("```lean\n\n```") is None


async def test_unavailable_family_proposes_nothing_and_fails_verification(tmp_path, monkeypatch):
    monkeypatch.delenv(lc.ENV_VAR, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    fam = lf.LeanFamily()
    assert fam.unavailable() == "lean_unavailable"
    client = ScriptedClient([proposal()] * 3)
    batch = await fam.propose(client, 3, gen=0, ckpt="c", seed=1, difficulty=0.5, state_dir=tmp_path, inference=CFG)
    assert batch.tasks == [] and batch.n_calls == 3 and batch.rejections == {"lean_unavailable": 3}
    assert [r["status"] for r in batch.records] == ["lean_unavailable"] * 3
    assert all(r["attempt_id"] is None for r in batch.records) and client.calls == []    # no model call is made
    assert not (tmp_path / "lean.json").exists()

    registered = registry.get("lean")
    assert registered.kinds == ("lean_proof",) and registered.unavailable() == "lean_unavailable"


async def test_a_theorem_with_a_checked_proof_becomes_a_task(fam, tmp_path):
    script = [proposal(), proposal("bad", ": 1 = 2", "by FAIL"), proposal("cheat", ": 2 = 3", "by sorry"),
              "nothing useful", proposal("renamed", "(n : Nat) :   n + 0 + 0 = n", "by omega")]
    client = ScriptedClient(script)
    batch = await fam.propose(client, len(script), gen=2, ckpt="ck", seed=1, difficulty=0.4, state_dir=tmp_path,
                              inference=CFG)
    assert [r["status"] for r in batch.records] == ["accepted", "invalid:lean_error", "invalid:forbidden_word",
                                                    "parse:no_theorem", "duplicate"]
    task = batch.tasks[0]
    assert (task.kind, task.domain, task.gen) == ("lean_proof", "lean", 2)
    assert registry.family_for(task).name == "lean"
    assert "theorem add_zero_twice (n : Nat) : n + 0 + 0 = n := by" in task.prompt
    assert "Adding zero twice" in task.prompt and "simp" not in task.prompt          # the proof is not shown
    assert task.verifier_spec["reference_proof"] == "by\n  simp"
    assert "Only core Lean 4" in client.calls[0]["prompt"] and client.calls[0]["task_id"] == "propose-lean-g2-s1-0"

    good = "```lean\ntheorem add_zero_twice (n : Nat) : n + 0 + 0 = n := by\n  omega\n```"
    assert fam.verify(task, good, attempt_id="a").passed
    assert fam.verify(task, "```lean\nby omega\n```").passed
    assert fam.verify(task, "```lean\ntheorem t : True := by FAIL\n```").flags == ("lean_error",)
    assert fam.verify(task, "I think it is obvious.").flags == ("no_proof",)
    cheat = fam.verify(task, "```lean\ntheorem add_zero_twice (n : Nat) : n + 0 + 0 = n := by sorry\n```")
    assert cheat.flags == ("forbidden_word:sorry",)
    assert "not allowed: sorry" in fam.feedback(cheat)


async def test_the_solvers_restated_signature_is_ignored(fam, tmp_path, monkeypatch):
    batch = await fam.propose(ScriptedClient([proposal()]), 1, gen=0, ckpt="c", seed=1, difficulty=0.4,
                              state_dir=tmp_path, inference=CFG)
    task = batch.tasks[0]
    seen = {}
    real = lc.check_proof

    def spy(attempt_id, signature, proof, **kw):
        seen.update(signature=signature, proof=proof)
        return real(attempt_id, signature, proof, **kw)

    monkeypatch.setattr(lc, "check_proof", spy)
    fam.verify(task, "```lean\ntheorem add_zero_twice : True := by\n  trivial\n```")     # a different, easy statement
    assert seen == {"signature": "(n : Nat) : n + 0 + 0 = n", "proof": "by\n  trivial"}


async def test_verify_without_a_binary_is_flagged_unavailable(fam, tmp_path, monkeypatch):
    batch = await fam.propose(ScriptedClient([proposal()]), 1, gen=0, ckpt="c", seed=1, difficulty=0.4,
                              state_dir=tmp_path, inference=CFG)
    monkeypatch.delenv(lc.ENV_VAR, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    bare = lf.LeanFamily()
    for answer in ("```lean\nby simp\n```", "no proof at all"):
        v = bare.verify(batch.tasks[0], answer, attempt_id="z")
        assert not v.passed and v.flags == ("lean_unavailable",) and v.attempt_id == "z"
