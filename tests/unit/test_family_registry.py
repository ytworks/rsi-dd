import inspect
import json

import pytest

from rsi.curriculum import azr_tasks, proposer, registry
from rsi.curriculum.families import base
from rsi.curriculum.families.testing import ScriptedClient
from rsi.store.schemas import InferenceConfig, Role, Task, Verdict
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)

RUNLEN = '''def f(s):
    out = []
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append((s[i], j - i))
        i = j
    return out
'''
CALLS = ["f('aaabcc')", "f('')", "f('abab')", "f('zz')", "f('q')", "f('xxyyy')"]


def azr_proposal(program=RUNLEN, calls=CALLS, description="Run-length encodes a string."):
    return f"### Program\n```python\n{program}```\n### Inputs\n" + "\n".join(calls) + f"\n### Description\n{description}\n"


def test_registry_holds_the_eight_families_with_distinct_kinds():
    assert set(registry.FAMILIES) == {"azr", "bugfix", "logic_z3", "math_sympy", "tool_use", "lean",
                                      "doc_qa", "struct_transform"}  # the last two serve domain profiles
    kinds = [k for f in registry.FAMILIES.values() for k in f.kinds]
    assert len(kinds) == len(set(kinds)) == 11
    assert registry.get("azr").kinds == azr_tasks.KINDS and registry.get("azr").domain == "code"
    assert {f.name: f.domain for f in registry.FAMILIES.values()} == {
        "azr": "code", "bugfix": "bugfix", "logic_z3": "logic", "math_sympy": "math", "tool_use": "tool_use",
        "lean": "lean", "doc_qa": "doc_qa", "struct_transform": "struct_transform"}
    for name, fam in registry.FAMILIES.items():
        assert fam.name == name and isinstance(fam, registry.TaskFamily)
        for kind in fam.kinds:
            task = Task(task_id="t", gen=0, domain=fam.domain, kind=kind, prompt="p", verifier_spec={},
                        proposer_ckpt="c", seed=0)
            assert registry.family_for(task) is fam
    with pytest.raises(KeyError, match="unknown task family 'nope'"):
        registry.get("nope")
    with pytest.raises(KeyError, match="no task family owns kind 'essay'"):
        registry.family_for(Task(task_id="t", gen=0, domain="x", kind="essay", prompt="p", verifier_spec={},
                                 proposer_ckpt="c", seed=0))


DOMAIN_FAMILIES = ("doc_qa", "struct_transform")


def test_every_family_has_the_agreed_signatures():
    def params(fn):
        return [(p.name, p.kind.name, None if p.default is inspect.Parameter.empty else p.default)
                for p in inspect.signature(fn).parameters.values()]

    common = [
        ("client", "POSITIONAL_OR_KEYWORD", None), ("n_calls", "POSITIONAL_OR_KEYWORD", None),
        ("gen", "KEYWORD_ONLY", None), ("ckpt", "KEYWORD_ONLY", None), ("seed", "KEYWORD_ONLY", None),
        ("difficulty", "KEYWORD_ONLY", None), ("state_dir", "KEYWORD_ONLY", None),
        ("inference", "KEYWORD_ONLY", None), ("capability_hint", "KEYWORD_ONLY", "")]
    # the domain families take the profile, its data manifest, the materials and ANALYZE's skill quotas
    domain_extra = [("profile", "KEYWORD_ONLY", None), ("manifest", "KEYWORD_ONLY", None),
                    ("materials", "KEYWORD_ONLY", None), ("skill_quotas", "KEYWORD_ONLY", None),
                    ("material_role", "KEYWORD_ONLY", "train")]
    for fam in registry.FAMILIES.values():
        want = common + (domain_extra if fam.name in DOMAIN_FAMILIES else [])
        assert params(fam.propose)[:len(want)] == want and len(params(fam.propose)) == len(want), fam.name
        assert params(fam.attempt) == [
            ("client", "POSITIONAL_OR_KEYWORD", None), ("task", "POSITIONAL_OR_KEYWORD", None),
            ("config", "KEYWORD_ONLY", None), ("seed", "KEYWORD_ONLY", None), ("ckpt", "KEYWORD_ONLY", None),
            ("role", "KEYWORD_ONLY", Role.student), ("level", "KEYWORD_ONLY", 0),
            ("messages", "KEYWORD_ONLY", None)], fam.name
        assert params(fam.verify)[:3] == [
            ("task", "POSITIONAL_OR_KEYWORD", None), ("attempt_text", "POSITIONAL_OR_KEYWORD", None),
            ("attempt_id", "KEYWORD_ONLY", "")], fam.name
        assert [p[0] for p in params(fam.feedback)] == ["verdict"]
        assert inspect.iscoroutinefunction(fam.propose) and inspect.iscoroutinefunction(fam.attempt)
        assert not inspect.iscoroutinefunction(fam.verify)
    # only the families that run tools extend verify, with an optional trace
    for name in ("tool_use", "struct_transform"):
        assert [p[0] for p in params(registry.get(name).verify)[3:]] == ["tool_calls"], name
    assert all(len(params(f.verify)) == 3 for n, f in registry.FAMILIES.items()
               if n not in ("tool_use", "struct_transform"))


def test_register_refuses_name_and_kind_collisions():
    class Fake:
        name, domain, kinds = "fake", "x", ("fake_kind",)

    saved_families, saved_kinds = dict(registry.FAMILIES), dict(registry._BY_KIND)
    try:
        fake = registry.register(Fake())
        assert registry.get("fake") is fake
        with pytest.raises(ValueError, match="already registered"):
            registry.register(Fake())
        clash = Fake()
        clash.name, clash.kinds = "other", ("deduction",)
        with pytest.raises(ValueError, match="already belongs to family 'azr'"):
            registry.register(clash)
        assert "other" not in registry.FAMILIES
        renamed = Fake()
        renamed.kinds = ("fake_kind2",)
        registry.register(renamed, replace=True)
        assert "fake_kind" not in registry._BY_KIND and registry._BY_KIND["fake_kind2"] == "fake"
        empty = Fake()
        empty.name, empty.kinds = "empty", ()
        with pytest.raises(ValueError):
            registry.register(empty)
    finally:
        registry.FAMILIES.clear()
        registry.FAMILIES.update(saved_families)
        registry._BY_KIND.clear()
        registry._BY_KIND.update(saved_kinds)


# --- the AZR family is the existing proposer and verifier --------------------

async def test_azr_family_wraps_the_proposer_and_keeps_the_buffer(tmp_path):
    from rsi.curriculum.families.azr import AzrFamily
    fam = AzrFamily(proposer.ProposerConfig(limits=FAST), limits=FAST)
    client = ScriptedClient([azr_proposal(), "nothing"])
    batch = await fam.propose(client, 2, gen=0, ckpt="ck0", seed=1, difficulty=0.3, state_dir=tmp_path,
                              inference=CFG, capability_hint="weak at strings")
    assert isinstance(batch, registry.FamilyBatch) and batch.n_calls == 2
    assert [r["status"] for r in batch.records] == ["accepted", "parse:no_program"]
    assert batch.rejections == {"parse:no_program": 1}
    assert set(batch.records[0]) == {"family", "index", "status", "attempt_id", "out_tokens", "program_hash",
                                     "redundancy", "task_ids", "flags"}
    assert {t.kind for t in batch.tasks} == set(azr_tasks.KINDS)
    assert client.calls[0]["config"] == CFG and "weak at strings" in client.calls[0]["prompt"]
    assert client.calls[0]["task_id"] == "propose-g0-s1-0"          # the ids of proposer.propose

    # identical to calling the proposer directly with an empty buffer
    direct = await proposer.propose(ScriptedClient([azr_proposal(), "nothing"]), 2, gen=0, ckpt="ck0", seed=1,
                                    buffer=proposer.TripleBuffer(), difficulty=0.3,
                                    config=proposer.ProposerConfig(inference=CFG, limits=FAST,
                                                                   capability_hint="weak at strings"))
    assert [t.task_id for t in batch.tasks] == [t.task_id for t in direct.tasks]

    # the buffer persists: the next generation sees the program, a rerun of the same call does not
    assert len(fam.load_buffer(tmp_path)) == 1 and len(fam.load_buffer(tmp_path, before=(0, 1))) == 0
    later = await fam.propose(ScriptedClient([azr_proposal()]), 1, gen=1, ckpt="ck1", seed=1, difficulty=0.3,
                              state_dir=tmp_path, inference=CFG)
    assert later.records[0]["status"] == "duplicate"
    rerun = await fam.propose(ScriptedClient([azr_proposal(), "nothing"]), 2, gen=0, ckpt="ck0", seed=1,
                              difficulty=0.3, state_dir=tmp_path, inference=CFG, capability_hint="weak at strings")
    assert [t.task_id for t in rerun.tasks] == [t.task_id for t in batch.tasks]
    assert len(fam.load_buffer(tmp_path)) == 1

    fam.add_references(tmp_path, proposer.SEED_REFERENCES)
    assert len(fam.load_buffer(tmp_path)) == 1 + len(proposer.SEED_REFERENCES)
    assert len(fam.load_buffer(tmp_path, before=(0, 1))) == len(proposer.SEED_REFERENCES)   # seed data: seen by all

    # answers go through azr_tasks.verify, attempts are a single request
    deduction = next(t for t in batch.tasks if t.kind == "deduction")
    solver = ScriptedClient(["[('a', 3), ('b', 1), ('c', 2)]", "second"])
    att = await registry.get("azr").attempt(solver, deduction, config=CFG, seed=5, ckpt="ck0")
    assert solver.calls[0]["task_id"] == deduction.task_id and solver.calls[0]["prompt"] == deduction.prompt
    assert solver.calls[0]["messages"] is None and att.n_api_calls == 1
    convo = [{"role": "user", "content": deduction.prompt}, {"role": "assistant", "content": "x"},
             {"role": "user", "content": "again"}]
    await registry.get("azr").attempt(solver, deduction, config=CFG, seed=6, ckpt="ck0", role=Role.teacher, level=3,
                                      messages=convo)
    assert solver.calls[1]["messages"] == convo and solver.calls[1]["role"] is Role.teacher
    assert fam.verify(deduction, att.text, attempt_id=att.attempt_id).passed
    wrong = fam.verify(deduction, "[]", attempt_id="w")
    assert wrong.flags == ("wrong_answer",) and "wrong" in fam.feedback(wrong)
    assert fam.verify_attempt(deduction, att).passed


# --- shared machinery --------------------------------------------------------

def test_family_state_is_tagged_by_call_and_written_atomically(tmp_path):
    where = tmp_path / "deep" / "dir"
    state = base.FamilyState.load(where, "fam")
    assert state.entries == []
    state.commit(0, 1, [{"key": "a", "text": "ta"}, {"key": "b", "text": "tb"}])
    state.commit(1, 1, [{"key": "c", "text": "tc"}])
    state.commit(2, 1, [])                                       # a call that accepted nothing still has its place
    state.commit(3, 1, [{"key": "d", "text": "td"}])
    again = base.FamilyState.load(where, "fam")

    def keys(entries):
        return [e["key"] for e in entries]

    assert keys(again.entries) == ["a", "b", "c", "d"] and again.calls == [(0, 1), (1, 1), (2, 1), (3, 1)]
    # a call sees what the calls before it added: its own and later entries are invisible to a rerun or replay
    assert keys(again.visible(0, 1)) == [] and keys(again.visible(1, 1)) == ["a", "b"]
    assert keys(again.visible(2, 1)) == ["a", "b", "c"] and keys(again.visible(3, 1)) == ["a", "b", "c"]
    assert keys(again.visible(9, 9)) == ["a", "b", "c", "d"]     # a new call sees everything
    again.commit(1, 1, [{"key": "z", "text": "tz"}])            # a rerun replaces what the call added, in place
    final = base.FamilyState.load(where, "fam")
    assert keys(final.entries) == ["a", "b", "z", "d"] and final.calls == again.calls
    assert keys(final.visible(3, 1)) == ["a", "b", "z"] and keys(final.visible(1, 1)) == ["a", "b"]
    final.commit(-1, 0, [{"key": "seed", "text": "ts"}])        # seed data is visible to every call
    assert "seed" in keys(final.visible(0, 1)) and "seed" in keys(final.visible(9, 9))
    assert [p.name for p in where.iterdir()] == ["fam.json"]

    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ValueError, match="unreadable"):
        base.FamilyState.load(tmp_path, "bad")
    (tmp_path / "old.json").write_text(json.dumps({"version": 0, "entries": []}))
    with pytest.raises(ValueError, match="unreadable"):
        base.FamilyState.load(tmp_path, "old")
    (tmp_path / "plain.json").write_text(json.dumps({"version": 1, "entries": [
        {"key": "a", "gen": 0, "seed": 1}, {"key": "b", "gen": 1, "seed": 1}]}))      # no call list: order of entries
    plain = base.FamilyState.load(tmp_path, "plain")
    assert plain.calls == [(0, 1), (1, 1)] and keys(plain.visible(1, 1)) == ["a"]


def test_final_answer_and_json_objects():
    assert base.final_answer("work\nAnswer: 42\n") == "42"
    assert base.final_answer("The final answer is: `x + 1`") == "x + 1"
    assert base.final_answer("**Answer:** 7") == "7" and base.final_answer("**Answer: 7**") == "7"
    assert base.final_answer("Answer: 1\nwait\nAnswer: 2\nthanks") == "2"
    assert base.final_answer("just this line\n```\n") == "just this line"
    assert base.final_answer("") is None and base.final_answer("```\n```") is None
    assert base.json_objects('x {"a": 1} y {"b": {"c": [1, {"d": 2}]}} z {bad} [1]') == [
        {"a": 1}, {"b": {"c": [1, {"d": 2}]}}]
    assert base.json_objects("{" * 50_000) == [] and base.json_objects("x" * 300_000) == []


def test_feedback_never_shows_data_carried_in_flags():
    def verdict(*flags):
        return Verdict(attempt_id="a", passed=False, verifier_id="v", verifier_version="1", evidence_hash="h",
                       flags=flags)

    text = base.feedback_text(verdict("wrong_answer", "expected=42", "secret_value_17", "forbidden_import:os",
                                      "forbidden_import:os; rm -rf", "custom", "mutation_score=0.4"),
                              {"custom": "Custom text."})
    assert "is wrong" in text and "not allowed: os." in text and "Custom text." in text
    assert "42" not in text and "17" not in text and "rm -rf" not in text and "0.4" not in text
    assert base.feedback_text(verdict()).count("- ") == 1 and "rejected the answer" in base.feedback_text(verdict())
    for fam in registry.FAMILIES.values():
        out = fam.feedback(verdict("wrong_answer", "leak:12345", "x=999"))
        assert "12345" not in out and "999" not in out and out.startswith("Your previous answer was checked")


async def test_unexpected_validator_errors_are_rejections_not_crashes(tmp_path):
    class Boom(base.ProposalFamily):
        name, domain, kinds = "boom", "x", ("boom",)

        def build_prompt(self, **kw):
            return "go"

        def parse(self, text, *, call_seed):
            return base.Candidate(text, text)

        def build(self, cand, ctx):
            if cand.payload == "explode":
                raise RuntimeError("bug in a validator")
            return base.Reject("invalid:never")

    batch = await Boom().propose(ScriptedClient(["explode", "fine"]), 2, gen=0, ckpt="c", seed=1, difficulty=2.0,
                                 state_dir=tmp_path, inference=CFG)
    assert [r["status"] for r in batch.records] == ["invalid:validator_error", "invalid:never"]
    assert batch.records[0]["flags"] == ["RuntimeError"]
    with pytest.raises(ValueError):
        await Boom().propose(ScriptedClient([]), -1, gen=0, ckpt="c", seed=1, difficulty=0.5, state_dir=tmp_path,
                             inference=CFG)
    empty = await Boom().propose(ScriptedClient([]), 0, gen=0, ckpt="c", seed=1, difficulty=0.5, state_dir=tmp_path,
                                 inference=CFG)
    assert empty == registry.FamilyBatch([], [], {}, 0)
