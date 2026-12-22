"""LiveCodeBench adapter: file format, date windows, both test types, sandboxed scoring.

Fixtures are synthetic problems written exactly as the upstream files encode them.
"""
import base64
import json
import pickle
import zlib

import pytest

from rsi.eval.benchmarks import livecodebench as lcb


def packed(tests):
    """Upstream encoding of private tests: base64(zlib(pickle(JSON string)))."""
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()


def stdin_tests(pairs):
    return [{"input": i, "output": o, "testtype": "stdin"} for i, o in pairs]


def functional_tests(pairs):
    return [{"input": i, "output": o, "testtype": "functional"} for i, o in pairs]


SUM = {
    "question_title": "Toy Sum", "question_content": "Read two integers A and B and print A + B.",
    "platform": "atcoder", "question_id": "abc999_a", "contest_id": "abc999", "contest_date": "2023-06-10T00:00:00",
    "starter_code": "", "difficulty": "easy",
    "public_test_cases": json.dumps(stdin_tests([("1 2\n", "3\n"), ("10 20\n", "30\n")])),
    "private_test_cases": packed(stdin_tests([("-5 3\n", "-2\n"), ("1000000000000 1\n", "1000000000001\n")])),
    "metadata": "{}",
}
PAIR = {
    "question_title": "Toy Pair", "question_content": "Return the indices of the two numbers adding up to target.",
    "platform": "leetcode", "question_id": "9001", "contest_id": "weekly-contest-999",
    "contest_date": "2025-02-01T00:00:00",
    "starter_code": "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n        ",
    "difficulty": "medium",
    "public_test_cases": json.dumps(functional_tests([("[2,7,11,15]\n9", "[0,1]")])),
    "private_test_cases": json.dumps(functional_tests([("[3,2,4]\n6", "[1,2]"), ("[5,5]\n10", "[0,1]")])),  # plain JSON
    "metadata": json.dumps({"func_name": "twoSum"}),
}
HALF = {
    "question_title": "Toy Half", "question_content": "Read N and print N divided by two.",
    "platform": "atcoder", "question_id": "abc999_b", "contest_id": "abc999", "contest_date": "2023-06-10T00:00:00",
    "starter_code": "", "difficulty": "hard",
    "public_test_cases": json.dumps(stdin_tests([("4\n", "2\n")])),
    "private_test_cases": packed(stdin_tests([("5\n", "2.5\n"), ("3\n", "1.5\n")])),
    "metadata": "{}",
}

TWO_SUM = ("class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
           "        seen = {}\n        for i, x in enumerate(nums):\n            if target - x in seen:\n"
           "                return [seen[target - x], i]\n            seen[x] = i\n")


def fenced(code):
    return f"Explanation first.\n```python\n{code}\n```\n"


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "livecodebench"
    d.mkdir()
    (d / "test.jsonl").write_text(json.dumps(SUM) + "\n" + json.dumps(HALF) + "\n")
    (d / "test6.jsonl").write_text(json.dumps(PAIR) + "\n")
    return tmp_path


@pytest.fixture
def items(root):
    return {it.payload.question_id: it for it in lcb.load(root)}


# --- loading -----------------------------------------------------------------

def test_load_keeps_dates_and_metadata(items):
    s, p = items["abc999_a"], items["9001"]
    assert s.item_id == "livecodebench/abc999_a" and s.benchmark == "livecodebench"
    assert s.cluster == "atcoder:abc999" == items["abc999_b"].cluster and p.cluster == "leetcode:weekly-contest-999"
    assert s.meta["date"] == "2023-06-10" and p.meta["date"] == "2025-02-01"
    assert s.meta["version"] == "v1" and p.meta["version"] == "v6"
    assert s.meta["test_type"] == "stdin" and p.meta["test_type"] == "functional"
    assert (s.difficulty, p.difficulty, items["abc999_b"].difficulty) == (1, 2, 3)
    assert s.payload.func_name is None and p.payload.func_name == "twoSum"
    assert s.payload.public_tests == (("1 2\n", "3\n"), ("10 20\n", "30\n"))
    assert "### Question:\nRead two integers A and B" in s.prompt and "# YOUR CODE HERE" in s.prompt
    assert "def twoSum(self, nums: List[int], target: int)" in p.prompt and "starter code" in p.prompt
    assert "1000000000001" not in s.prompt and "-5 3" not in s.prompt  # hidden tests stay hidden


def test_date_window_and_versions(root):
    def ids(**kw):
        return sorted(it.payload.question_id for it in lcb.load(root, **kw))

    assert ids() == ["9001", "abc999_a", "abc999_b"]
    assert ids(start_date="2025-01-01") == ["9001"]
    assert ids(end_date="2024-12-31") == ["abc999_a", "abc999_b"]
    assert ids(start_date="2023-06-10", end_date="2023-06-10") == ["abc999_a", "abc999_b"]
    assert ids(start_date="2023-06-11", end_date="2025-01-31") == []
    assert ids(versions=["v6"]) == ["9001"] and ids(versions=["v2"]) == []


def test_private_tests_decode_both_encodings(items):
    public, private = lcb.all_tests(items["abc999_a"].payload)
    assert len(public) == 2 and private == (("-5 3\n", "-2\n"), ("1000000000000 1\n", "1000000000001\n"))
    _, private = lcb.all_tests(items["9001"].payload)
    assert private == (("[3,2,4]\n6", "[1,2]"), ("[5,5]\n10", "[0,1]"))


def test_pickle_layer_cannot_execute_code(tmp_path):
    marker = tmp_path / "pwned"
    evil = b"cos\nsystem\n(S'touch " + str(marker).encode() + b"'\ntR."
    blob = base64.b64encode(zlib.compress(evil)).decode()
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        lcb.decode_private_tests(blob)
    assert not marker.exists()
    not_a_string = base64.b64encode(zlib.compress(pickle.dumps([1, 2, 3]))).decode()
    with pytest.raises(ValueError, match="JSON string"):
        lcb.decode_private_tests(not_a_string)


def test_index_is_equivalent_to_scanning(root):
    scanned = lcb.load(root)
    info = lcb.build_index(root)
    assert info["problems"] == 3 and set(info["files"]) == {"test.jsonl", "test6.jsonl"}
    indexed = lcb.load(root)
    assert [(it.item_id, it.prompt, it.meta, it.payload) for it in indexed] == \
        [(it.item_id, it.prompt, it.meta, it.payload) for it in scanned]
    assert lcb.all_tests(indexed[0].payload) == lcb.all_tests(scanned[0].payload)
    # a stale index (data changed underneath) is ignored
    with open(root / "livecodebench" / "test6.jsonl", "a") as f:
        f.write(json.dumps({**PAIR, "question_id": "9002"}) + "\n")
    assert len(lcb.load(root)) == 4


# --- comparison ----------------------------------------------------------------

@pytest.mark.parametrize(
    "pred,exp,ok",
    [
        ("3\n", "3", True),
        ("  3  \n\n", "3\n", True),
        ("1 2 3\n4 5\n", "1 2 3\n4 5", True),
        ("2.50\n", "2.5\n", True),  # numerically equal tokens
        ("1e2", "100", True),
        ("0.30000000000000004", "0.3", False),  # no tolerance, as upstream
        ("3\n4\n", "3\n", False),
        ("3", "4", False),
        ("yes", "Yes", False),
        ("1 2", "1 2 3", False),
        ("", "3", False),
    ],
)
def test_stdout_matches(pred, exp, ok):
    assert lcb.stdout_matches(pred, exp) is ok


def test_return_matches():
    assert lcb.return_matches([0, 1], [0, 1]) and lcb.return_matches((0, 1), [0, 1])
    assert lcb.return_matches(True, 1) and not lcb.return_matches([1, 0], [0, 1])
    assert not lcb.return_matches({0, 1}, [0, 1]) and not lcb.return_matches(None, [0, 1])


# --- sandboxed scoring: stdin -----------------------------------------------------

def test_stdin_correct_solutions(items):
    sc = lcb.score(items["abc999_a"], fenced("a, b = map(int, input().split())\nprint(a + b)"))
    assert sc.correct and sc.flags == ()
    assert sc.detail == {**sc.detail, "public_pass": True, "n_public": 2, "n_private": 2, "n_passed": 4,
                         "test_type": "stdin"}
    main = ("import sys\n\ndef main():\n    data = sys.stdin.read().split()\n    print(int(data[0]) + int(data[1]))\n"
            "    sys.exit(0)\n\nif __name__ == '__main__':\n    main()")
    assert lcb.score(items["abc999_a"], fenced(main)).correct  # __main__ guard and sys.exit are fine
    assert lcb.score(items["abc999_b"], fenced("n = int(input())\nprint(f'{n / 2:.3f}')")).correct  # 2.500 == 2.5


def test_stdin_passes_public_but_fails_hidden(items):
    sc = lcb.score(items["abc999_a"], fenced("a, b = map(int, input().split())\nprint(abs(a) + abs(b))"))
    assert not sc.correct and sc.detail["public_pass"] is True and sc.flags == ("wrong_answer",)
    assert sc.detail["n_passed"] == 3
    sc = lcb.score(items["abc999_b"], fenced("print(int(input()) // 2)"))
    assert not sc.correct and sc.detail["public_pass"] is True


def test_stdin_failures(items):
    it = items["abc999_a"]
    sc = lcb.score(it, fenced("print(3)"))
    assert not sc.correct and sc.detail["public_pass"] is False and sc.flags == ("wrong_answer",)
    sc = lcb.score(it, fenced("a, b = map(int, input().split())\nprint(a + b)\nraise RuntimeError('late')"))
    assert not sc.correct and sc.flags == ("runtime_error",) and sc.detail["n_passed"] == 0
    sc = lcb.score(it, fenced("while True:\n    pass"), timeout_s=0.5)
    assert not sc.correct and sc.flags == ("timeout",) and sc.detail["sandbox_wall_s"] < 8
    sc = lcb.score(it, fenced("a, b = map(int, input().split())\nprint('x' * 10**7)"))
    assert not sc.correct and "wrong_answer" in sc.flags or "runtime_error" in sc.flags  # output flood is cut
    sc = lcb.score(it, "I would read the two numbers and add them.")
    assert not sc.correct and sc.format_violation
    sc = lcb.score(it, fenced("def solve(:\n    pass"))
    assert not sc.correct and sc.flags == ("runtime_error",)


def test_stdin_tests_are_independent_processes(items):
    # State written by one test run is not visible to the next: every test is a fresh process.
    code = ("import os\nfirst = not os.path.exists('/tmp/seen')\nopen('/tmp/seen', 'w').write('x')\n"
            "a, b = map(int, input().split())\nprint(a + b if first else 'stale')")
    sc = lcb.score(items["abc999_a"], fenced(code))
    assert not sc.correct and sc.detail["n_passed"] == 1  # only /tmp persists inside one sandbox run


# --- sandboxed scoring: functional -------------------------------------------------

def test_functional_correct_solutions(items):
    sc = lcb.score(items["9001"], fenced(TWO_SUM))  # uses List without importing it: the prelude provides it
    assert sc.correct and sc.detail["n_passed"] == 3 and sc.detail["test_type"] == "functional"
    as_tuple = TWO_SUM.replace("return [seen[target - x], i]", "return (seen[target - x], i)")
    assert lcb.score(items["9001"], fenced(as_tuple)).correct


def test_functional_passes_public_but_fails_hidden(items):
    sc = lcb.score(items["9001"], fenced("class Solution:\n    def twoSum(self, nums, target):\n        return [0, 1]"))
    assert not sc.correct and sc.detail["public_pass"] is True and sc.flags == ("wrong_answer",)
    assert sc.detail["n_passed"] == 2  # the public test and the last hidden one


def test_functional_failures(items):
    it = items["9001"]
    sc = lcb.score(it, fenced("class Solution:\n    def twoSum(self, nums, target):\n        return nums[99]"))
    assert not sc.correct and sc.flags == ("runtime_error",)
    sc = lcb.score(it, fenced("class Solution:\n    def twoSum(self, nums, target):\n        while True:\n"
                              "            pass"), timeout_s=0.5)
    assert not sc.correct and sc.flags == ("timeout",)
    sc = lcb.score(it, fenced("def twoSum(nums, target):\n    return [0, 1]"))  # no Solution class
    assert not sc.correct and "load_error" in sc.flags and sc.detail["load_error"] == "KeyError"
    sc = lcb.score(it, fenced("class Solution:\n    def twoSum(self, nums, target):\n        return iter([0, 1])"))
    assert not sc.correct and sc.flags == ("wrong_answer",)


def test_prelude_keeps_future_imports_first():
    code = '"""doc"""\nfrom __future__ import annotations\nimport sys\nprint(1)'
    out = lcb.with_prelude(code)
    assert out.startswith("from __future__ import annotations\nfrom string import *")
    compile(out, "x", "exec")
    assert lcb.with_prelude("print(1)").startswith("from string import *")
    assert "sys.setrecursionlimit(50000)" in lcb.IMPORT_PRELUDE
