import pytest

from rsi.eval.harness import ItemResult, evaluate, extract_int, extract_str, pair, score, token_pairs
from rsi.store.schemas import Attempt, InferenceConfig, Role, Task

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("42", 42),
        ("reasoning 7\n\n42\n", 42),
        ("The answer is 42.", 42),
        ("**1,234,567**", 1234567),
        ("Answer: `-17`", -17),
        ("so we get\n$\\boxed{1{,}234}$", 1234),
        ("\\[\\boxed{12\\,345}\\]", 12345),
        ("\\boxed{5} is wrong, \\boxed{\\text{6}}", 6),
        ("x = 3 − 10 = −7", -7),
        ("2^10 = 1024", 1024),
        ("3.0", 3),
        ("3.5", None),
        ("thinking 12\nI am not sure", None),
        ("", None),
        ("   \n  ", None),
        ("work\n$$\n\\boxed{99}\n$$\n", 99),
        ("```\n77\n```", 77),
        ("pairs (3, 4) give 12", 12),
        ("1 000 000", 0),  # space-separated groups are not supported: scored as wrong, not as a crash
    ],
)
def test_extract_int(text, expected):
    assert extract_int(text) == expected


def test_extract_str_and_score():
    assert extract_str("blah\n**Answer:** Yes.") == "yes"
    assert score("so\nthe answer is  ABBA", {"type": "exact", "answer": "abba"}) == (True, False)
    assert score("41", {"type": "exact", "answer": 42}) == (False, False)
    assert score("no idea", {"type": "exact", "answer": 42}) == (False, True)
    with pytest.raises(ValueError):
        score("1", {"type": "sandbox"})


def make_tasks(n):
    return [
        Task(task_id=f"t{i}", gen=0, domain=f"d{i % 2}", kind=f"tpl{i % 5}", prompt=f"q{i}",
             verifier_spec={"type": "exact", "answer": 1000 + i, "template": f"tpl{i % 5}", "difficulty": i % 3},
             proposer_ckpt="gen", seed=0)
        for i in range(n)
    ]


class FakeSolver:
    """Right on every task whose index is not a multiple of 4; task 1 raises; task 2 hits the token cap."""

    def __init__(self, tokens=100):
        self.tokens = tokens
        self.calls = []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                       messages=None, tools=None) -> Attempt:
        self.calls.append((task_id, seed, ckpt))
        i = int(task_id[1:])
        if i == 1:
            raise RuntimeError("server gone")
        ans = 1000 + i if i % 4 else -1
        out = config.max_tokens if i == 2 else self.tokens + seed
        return Attempt(attempt_id=f"{task_id}-{seed}", task_id=task_id, ckpt=ckpt, role=role, config=config,
                       level=level, text=f"thinking...\n**{ans:,}**", n_api_calls=1, out_tokens=out,
                       wall_s=0.5, gpu_s=0.5, seed=seed)


async def test_evaluate_with_fake_solver():
    tasks = make_tasks(40)
    solver = FakeSolver()
    res = await evaluate(solver, tasks, CFG, [11, 12, 13], "ckptA", concurrency=8)
    assert len(res) == 120 == len(solver.calls)
    assert [(r.task_id, r.seed) for r in res[:4]] == [("t0", 11), ("t0", 12), ("t0", 13), ("t1", 11)]
    # 30 of 40 tasks are answered correctly, minus the failing and the truncated one
    assert sum(r.correct for r in res) == 28 * 3
    by = {(r.task_id, r.seed): r for r in res}
    assert by["t1", 11].failed and not by["t1", 11].correct and "server gone" in by["t1", 11].error
    assert by["t2", 11].truncated and not by["t2", 11].correct and not by["t2", 11].format_violation
    r = by["t3", 12]
    assert (r.correct, r.out_tokens, r.wall_s, r.domain, r.cluster, r.difficulty, r.ckpt) == \
        (True, 112, 0.5, "d1", "tpl3", 0, "ckptA")
    assert not any(r.format_violation for r in res)


async def test_evaluate_rejects_bad_input():
    with pytest.raises(ValueError):
        await evaluate(FakeSolver(), make_tasks(2), CFG, [], "c")
    with pytest.raises(ValueError):
        await evaluate(FakeSolver(), make_tasks(2), CFG, [1, 1], "c")
    with pytest.raises(ValueError):
        await evaluate(FakeSolver(), make_tasks(2) + make_tasks(1), CFG, [1], "c")


async def test_pair_and_token_pairs():
    tasks = make_tasks(40)
    parent = await evaluate(FakeSolver(tokens=200), tasks, CFG, [1, 2], "p")
    cand = await evaluate(FakeSolver(tokens=100), tasks, CFG, [1, 2], "c")
    items = pair(cand, parent)
    assert len(items) == 40
    assert all(it.cand == it.parent and len(it.cand) == 2 for it in items)
    assert {it.domain for it in items} == {"d0", "d1"} and {it.cluster for it in items} == {f"tpl{i}" for i in range(5)}
    tp = token_pairs(cand, parent)
    assert len(tp) == 28  # only jointly solved tasks
    assert all(t.cand_tokens == 203 and t.parent_tokens == 403 for t in tp)
    assert sum(pair(cand, parent, "failed")[1].cand) == 2
    with pytest.raises(ValueError):
        pair(cand, parent[:-1])
    with pytest.raises(ValueError):
        pair(cand[2:], parent)
    with pytest.raises(ValueError):
        pair(cand + cand[:1], parent)


def test_item_result_is_frozen():
    r = ItemResult("t", "d", "c", 0, "k", 1, True, 10, 1.0)
    with pytest.raises(AttributeError):
        r.correct = False
