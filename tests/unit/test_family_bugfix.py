import ast

from rsi.curriculum import registry
from rsi.curriculum.families import bugfix as bf
from rsi.curriculum.families.testing import ScriptedClient
from rsi.store.schemas import InferenceConfig, Role, Task
from rsi.verify import _canon
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
FAM = bf.BugfixFamily(limits=FAST, per_program_s=1.0, max_mutants=16)

TOPK = '''def solve(xs, k):
    """Sum of the k largest values."""
    best = sorted(xs, reverse=True)
    total = 0
    for i in range(k):
        if i < len(best):
            total += best[i]
    return total
'''
TOPK_TESTS = ["assert solve([3, 1, 2], 2) == 5", "assert solve([], 3) == 0", "assert solve([5, 5, 1], 1) == 5",
              "assert solve([4, -1, 7, 2], 3) == 13", "assert solve([1], 5) == 1", "assert solve([2, 9], 0) == 0"]
TOPK_DESC = "Returns the sum of the k largest values of xs (all of them if xs has fewer than k)."

RUNS = '''def solve(s):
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
RUNS_TESTS = ["assert solve('aaabcc') == [('a', 3), ('b', 1), ('c', 2)]", "assert solve('') == []",
              "assert solve('abab') == [('a', 1), ('b', 1), ('a', 1), ('b', 1)]", "assert solve('zz') == [('z', 2)]",
              "assert solve('q') == [('q', 1)]"]


def proposal(program, tests, description="Does a thing precisely."):
    return f"### Function\n```python\n{program}```\n### Tests\n" + "\n".join(tests) + f"\n### Description\n{description}\n"


async def propose(tmp_path, script, *, fam=FAM, gen=0, seed=1, difficulty=0.3):
    client = ScriptedClient(script)
    batch = await fam.propose(client, len(script), gen=gen, ckpt="ck0", seed=seed, difficulty=difficulty,
                              state_dir=tmp_path, inference=CFG)
    return batch, client


def answer(code):
    return f"The comparison was wrong.\n\n```python\n{code}```\n"


# --- parsing -----------------------------------------------------------------

def test_parse_test_accepts_only_calls_pinned_to_a_literal():
    assert bf.parse_test("assert solve([1, 2], 'a') == (3, None)") == (([1, 2], "a"), (3, None))
    assert bf.parse_test("- `solve(2) == 4`") == ((2,), 4)
    assert bf.parse_test("solve(2) -> 4") == ((2,), 4)
    assert bf.parse_test("assert 4 == solve(2)") == ((2,), 4)
    assert bf.parse_test('assert solve(2) == 4, "doubles"') == ((2,), 4)
    assert bf.parse_test("assert solve() == []") == ((), [])
    for bad in ["assert True", "assert solve(1) == solve(1)", "assert solve(1) == 1 or True", "assert solve(1)",
                "assert solve(1) >= 0", "assert solve(x) == 1", "assert solve(1) == y", "assert solve(*[1]) == 1",
                "assert solve(n=1) == 1", "assert other(1) == 1", "assert solve(1) != 2", "assert not solve(1) == 2",
                "assert solve(1) == 1 == 1", "assert isinstance(solve(1), int)", "assert solve(1) == __import__('os')",
                "assert solve(1) in [1, 2]", "solve(1); x = 1"]:
        assert bf.parse_test(bad) is None, bad


def test_parse_proposal_tolerates_dressing_and_reports_what_is_missing():
    text = ("Sure!\n### Function\n```python\n" + TOPK + "```\n### Tests\n```python\n" + "\n".join(TOPK_TESTS[:3])
            + "\nassert solve([1], 1) == solve([1], 1)\nassert solve([3, 1, 2], 2) == 5\n```\n"
            "### Description\n" + TOPK_DESC + "\n")
    parsed = bf.parse_proposal(text)
    assert parsed.program == TOPK and len(parsed.tests) == 3 and parsed.n_unusable == 1   # duplicate dropped silently
    assert parsed.description == TOPK_DESC
    inline = bf.parse_proposal(proposal(TOPK, TOPK_TESTS).replace("### Description\n", "**Description:** "))
    assert inline.description == "Does a thing precisely."
    same_block = bf.parse_proposal("```python\n" + TOPK + "\nassert solve([3, 1, 2], 2) == 5\nassert solve(\n    [],\n"
                                   "    3,\n) == 0\nassert True\n```\nDescription: " + TOPK_DESC)
    assert same_block.program == TOPK and [t[0] for t in same_block.tests] == [([3, 1, 2], 2), ([], 3)]
    assert same_block.n_unusable == 1 and same_block.description == TOPK_DESC
    assert bf.parse_proposal("no code here") == "no_program"
    assert bf.parse_proposal("```python\ndef solve(x):\n    return x\n") == "unclosed_code_block"
    assert bf.parse_proposal("```python\ndef other(x):\n    return x\n```\nassert other(1) == 1") == "no_program"
    assert bf.parse_proposal(f"```python\n{TOPK}```\n### Description\nx") == "no_tests"
    assert bf.parse_proposal(f"```python\n{TOPK}```\nassert solve([1], 1) == 1\n") == "no_description"


def test_generate_inputs_is_deterministic_new_and_renderable():
    base = [([3, 1, 2], 2), ([], 3), ([5, 5, 1], 1)]
    a = bf.generate_inputs(base, 10, seed=5)
    assert a == bf.generate_inputs(base, 10, seed=5) != bf.generate_inputs(base, 10, seed=6)
    assert len(a) == 10 and len({repr(x) for x in a}) == 10
    assert all(x not in [tuple(b) for b in base] and len(x) == 2 for x in a)
    mixed = bf.generate_inputs([("ab", {"k": 1}, (1, 2), {3}, 1.5, None, True)], 8, seed=1)
    assert len(mixed) == 8 and all(len(x) == 7 for x in mixed)
    assert bf.generate_inputs([], 5, seed=1) == [] and bf.generate_inputs([()], 5, seed=1) == []


# --- proposing ---------------------------------------------------------------

async def test_valid_proposal_becomes_a_task_with_hidden_tests(tmp_path):
    batch, client = await propose(tmp_path, [proposal(TOPK, TOPK_TESTS, TOPK_DESC)])
    assert batch.n_calls == 1 and batch.rejections == {} and len(batch.tasks) == 1
    rec = batch.records[0]
    assert rec["status"] == "accepted" and rec["family"] == "bugfix" and rec["task_ids"] == [batch.tasks[0].task_id]
    assert any(f.startswith("mutation_score=") for f in rec["flags"])
    call = client.calls[0]
    assert call["role"] is Role.teacher and call["task_id"] == "propose-bugfix-g0-s1-0" and call["ckpt"] == "ck0"
    assert "Target difficulty: 0.30" in call["prompt"] and "### Tests" in call["prompt"]

    task = batch.tasks[0]
    assert (task.kind, task.domain, task.gen, task.proposer_ckpt) == ("bugfix", "bugfix", 0, "ck0")
    assert registry.family_for(task).name == "bugfix"
    spec = task.verifier_spec
    assert spec["type"] == "bugfix.repair" and len(spec["tests"]) == 6 and len(spec["differential"]) >= 2
    assert spec["mutation"]["score"] >= 0.6 and spec["reference_program"] == TOPK

    # the prompt shows the buggy code, the specification and one failing example; nothing else of the spec
    buggy = task.prompt.split("```python\n")[1].split("```")[0]
    assert ast.unparse(ast.parse(buggy)) != ast.unparse(ast.parse(TOPK))
    assert TOPK_DESC in task.prompt and "For example, `solve(" in task.prompt
    shown = spec["visible"][0]
    for i, (args, expected) in enumerate(spec["tests"]):
        call_text = "solve(" + ", ".join(repr(a) for a in _canon.decode(args)) + ")"
        assert (call_text in task.prompt) == (i == shown)
    assert "reference" not in task.prompt and "mutation" not in task.prompt.lower()

    assert FAM.verify(task, answer(TOPK), attempt_id="a1").passed
    wrong = FAM.verify(task, answer(buggy), attempt_id="a2")
    assert not wrong.passed and wrong.attempt_id == "a2" and set(wrong.flags) <= {"wrong_answer", "runtime_error"}


async def test_difficulty_selects_subtler_mutants(tmp_path):
    easy, _ = await propose(tmp_path / "e", [proposal(TOPK, TOPK_TESTS, TOPK_DESC)], difficulty=0.0)
    hard, _ = await propose(tmp_path / "h", [proposal(TOPK, TOPK_TESTS, TOPK_DESC)], difficulty=1.0)
    n_easy = easy.tasks[0].verifier_spec["mutation"]["n_failing_tests"]
    n_hard = hard.tasks[0].verifier_spec["mutation"]["n_failing_tests"]
    assert n_easy >= n_hard >= 1 and easy.tasks[0].est_difficulty == 0.0 and hard.tasks[0].est_difficulty == 1.0


POSSUM = "def solve(xs):\n    total = 0\n    for x in xs:\n        if x > 0:\n            total += x\n    return total\n"
POSSUM_WEAK = ["assert solve([]) == 0", "assert solve([0]) == 0", "assert solve([0, 0]) == 0",
               "assert solve([0, 0, 0]) == 0"]


async def test_rejections_are_counted_by_reason(tmp_path):
    script = [
        proposal(TOPK, TOPK_TESTS, TOPK_DESC),                                   # 0 accepted
        proposal(TOPK, TOPK_TESTS, TOPK_DESC),                                   # 1 exact duplicate
        proposal(TOPK.replace("best", "top"), TOPK_TESTS[:4], TOPK_DESC),        # 2 duplicate after renaming
        proposal("def solve(a, b):\n    return a * b + 1\n",                    # 3 the function fails a test
                 ["assert solve(1, 2) == 3", "assert solve(2, 2) == 5", "assert solve(0, 9) == 1",
                  "assert solve(3, 3) == 9"]),
        proposal("def solve(n):\n    return [i * i for i in range(n)]\n",       # 4 too few tests
                 ["assert solve(2) == [0, 1]", "assert solve(0) == []"]),
        proposal("import os\n" + RUNS, RUNS_TESTS),                              # 5 forbidden import
        proposal(POSSUM, POSSUM_WEAK),                                           # 6 weak tests
        "I cannot think of one.",                                                # 7 parse
        (proposal(RUNS, RUNS_TESTS), 1000),                                      # 8 truncated
        RuntimeError("server down"),                                             # 9 request failed
        proposal(RUNS, RUNS_TESTS, "Run-length encodes a string into (character, count) pairs."),   # 10 accepted
    ]
    batch, _ = await propose(tmp_path, script)
    assert [r["status"] for r in batch.records] == [
        "accepted", "duplicate", "duplicate", "invalid:reference_fails_tests", "invalid:too_few_tests",
        "invalid:forbidden_import", "invalid:weak_tests", "parse:no_program", "truncated", "request_failed",
        "accepted"]
    assert batch.n_calls == 11 and sum(batch.rejections.values()) == 9 and len(batch.tasks) == 2
    assert batch.rejections["duplicate"] == 2
    assert batch.records[9]["attempt_id"] is None and batch.records[8]["out_tokens"] == 1000
    assert {t.task_id for t in batch.tasks} == {tid for r in batch.records for tid in r["task_ids"]}


async def test_weak_tests_are_rejected_by_mutation_score(tmp_path):
    weak = ["assert solve([], 0) == 0", "assert solve([], 1) == 0", "assert solve([], 2) == 0",
            "assert solve([], 3) == 0"]
    batch, _ = await propose(tmp_path, [proposal(TOPK, weak, TOPK_DESC)])
    assert batch.tasks == [] and batch.rejections == {"invalid:weak_tests": 1}
    assert any(f.startswith("mutation_score=0.") for f in batch.records[0]["flags"])


async def test_state_persists_across_generations_and_reruns_are_idempotent(tmp_path):
    first, _ = await propose(tmp_path, [proposal(TOPK, TOPK_TESTS, TOPK_DESC)], gen=0, seed=1)
    again, _ = await propose(tmp_path, [proposal(TOPK, TOPK_TESTS, TOPK_DESC)], gen=0, seed=1)   # same call rerun
    assert [t.task_id for t in again.tasks] == [t.task_id for t in first.tasks]
    later, client = await propose(tmp_path, [proposal(TOPK, TOPK_TESTS, TOPK_DESC),
                                             proposal(RUNS, RUNS_TESTS, "Run-length encoding.")], gen=1, seed=1)
    assert [r["status"] for r in later.records] == ["duplicate", "accepted"]
    assert TOPK_DESC in client.calls[0]["prompt"]             # earlier functions are shown as "do not repeat"
    assert (tmp_path / "bugfix.json").exists()
    # replaying generation 0 after generation 1 has added to the state still gives what it gave first
    replay, client = await propose(tmp_path, [proposal(TOPK, TOPK_TESTS, TOPK_DESC)], gen=0, seed=1)
    assert [t.task_id for t in replay.tasks] == [t.task_id for t in first.tasks]
    assert "Run-length encoding." not in client.calls[0]["prompt"]
    again_later, _ = await propose(tmp_path, [proposal(TOPK, TOPK_TESTS, TOPK_DESC),
                                              proposal(RUNS, RUNS_TESTS, "Run-length encoding.")], gen=1, seed=1)
    assert [r["status"] for r in again_later.records] == ["duplicate", "accepted"]


# --- verifying ---------------------------------------------------------------

async def test_verify_rejects_answers_that_only_handle_the_visible_example(tmp_path):
    batch, _ = await propose(tmp_path, [proposal(TOPK, TOPK_TESTS, TOPK_DESC)])
    task = batch.tasks[0]
    spec = task.verifier_spec
    args, expected = (_canon.decode(x) for x in spec["tests"][spec["visible"][0]])
    buggy = task.prompt.split("```python\n")[1].split("```")[0]
    special = buggy.replace("def solve(xs, k):", f"def solve(xs, k):\n    if (xs, k) == {tuple(args)!r}:\n"
                                                  f"        return {expected!r}", 1)
    assert not FAM.verify(task, answer(special)).passed
    assert FAM.verify(task, "no code at all").flags == ("no_code",)
    assert FAM.verify(task, answer("def other():\n    pass\n")).flags == ("no_code",)
    assert "forbidden_import:os" in FAM.verify(task, answer("import os\n" + TOPK)).flags
    looping = FAM.verify(task, answer("def solve(xs, k):\n    while True:\n        pass\n"))
    assert not looping.passed and "timeout" in looping.flags
    # an equivalent rewrite of the reference passes: verification is behavioural
    rewrite = "def solve(xs, k):\n    return sum(sorted(xs)[::-1][:max(k, 0)])\n"
    assert FAM.verify(task, answer(rewrite)).passed
    for flags in (("wrong_answer",), ("no_code",), ("forbidden_import:os",), ("weird:1234",)):
        v = FAM.verify(task, "x").model_copy(update={"flags": flags})
        text = FAM.feedback(v)
        assert "did not pass" in text and "13" not in text and "1234" not in text


def test_verify_refuses_a_spec_of_another_family():
    task = Task(task_id="t", gen=0, domain="code", kind="deduction", prompt="p", verifier_spec={"type": "azr.deduction"},
                proposer_ckpt="c", seed=0)
    try:
        FAM.verify(task, "x")
    except ValueError as e:
        assert "bugfix.repair" in str(e)
    else:
        raise AssertionError("expected ValueError")
