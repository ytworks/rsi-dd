"""HumanEval+ / MBPP+ adapters: loader, EvalPlus oracle port and sandboxed scoring.

Fixtures are synthetic tasks in the format of the EvalPlus release files.
"""
import gzip
import json
from collections import Counter

import pytest

from rsi.eval.benchmarks import _wire, evalplus
from rsi.eval.benchmarks.evalplus import Digest, outputs_match
from rsi.eval.benchmarks.sandbox_exec import run_calls

HE_TASKS = [
    {
        "task_id": "HumanEval/0",
        "prompt": 'from typing import List\n\n\ndef running_max(xs: List[int]) -> List[int]:\n'
                  '    """ Return the running maximum of xs.\n    >>> running_max([1, 3, 2])\n    [1, 3, 3]\n    """\n',
        "entry_point": "running_max",
        "canonical_solution": "    out, best = [], None\n    for x in xs:\n"
                              "        best = x if best is None else max(best, x)\n        out.append(best)\n"
                              "    return out\n",
        "base_input": [[[1, 3, 2]], [[5]]],
        "plus_input": [[[]], [[-1, -5, -3]], [[2, 2, 2]]],
        "atol": 0, "contract": "", "test": "",
    },
    {
        "task_id": "HumanEval/1",
        "prompt": 'def double(x):\n    return 2 * x\n\n\ndef mean_doubled(xs: list) -> float:\n'
                  '    """ Mean of the doubled values.\n    >>> mean_doubled([1, 2])\n    3.0\n    """\n',
        "entry_point": "mean_doubled",
        "canonical_solution": "    return sum(double(x) for x in xs) / len(xs)\n",
        "base_input": [[[1, 2]]],
        "plus_input": [[[0.1, 0.2, 0.3]], [[7]]],
        "atol": 0, "contract": "", "test": "",
    },
    {
        "task_id": "HumanEval/2",
        "prompt": 'def power_of_ten(n: int) -> int:\n    """ Return 10 to the n.\n    """\n',
        "entry_point": "power_of_ten",
        "canonical_solution": "    return 10 ** n\n",
        "base_input": [[2]],
        "plus_input": [[6000], [400000]],  # beyond the int->str digit limit, and beyond the transfer size
        "atol": 0, "contract": "", "test": "",
    },
    {
        "task_id": "HumanEval/32",
        "prompt": 'def find_zero(xs: list):\n    """ Return a zero of the polynomial with coefficients xs.\n    """\n',
        "entry_point": "find_zero",
        "canonical_solution": "    return -xs[0] / xs[1] if len(xs) == 2 else 0.0\n",
        "base_input": [[[1, 2]]],
        "plus_input": [[[-6, 3]], [[1, 0, 1]]],  # the reference "solves" x^2 + 1 with 0.0: an unusable test
        "atol": 1e-4, "contract": "", "test": "",
    },
]
MBPP_TASKS = [
    {
        "task_id": "Mbpp/2",
        "prompt": '"""\nWrite a function to find the shared elements from the given two lists.\n'
                  'assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))\n"""\n',
        "entry_point": "similar_elements",
        "canonical_solution": "\ndef similar_elements(test_tup1, test_tup2):\n"
                              "  return tuple(set(test_tup1) & set(test_tup2))\n",
        "base_input": [[[3, 4, 5, 6], [5, 7, 4, 10]]],
        "plus_input": [[[1, 2, 3], [3, 2, 9]], [[1], [2]]],
        "atol": 0, "contract": "", "assertion": "",
    },
    {
        "task_id": "Mbpp/737",
        "prompt": '"""\nWrite a function to check whether the given string starts with a vowel using regex.\n'
                  'assert check_str("annie")\n"""\n',
        "entry_point": "check_str",
        "canonical_solution": "\nimport re\ndef check_str(string):\n"
                              "  return re.search(r'^[aeiouAEIOU]', string)\n",
        "base_input": [["annie"]],
        "plus_input": [["dawood"], ["Else"]],
        "atol": 0, "contract": "", "assertion": "",
    },
]


def fenced(code):
    return f"Here is my solution.\n```python\n{code}\n```\nDone."


@pytest.fixture
def root(tmp_path, monkeypatch):
    for name, fname, rows in (("humaneval_plus", "HumanEvalPlus.jsonl.gz", HE_TASKS),
                              ("mbpp_plus", "MbppPlus.jsonl.gz", MBPP_TASKS)):
        (tmp_path / name).mkdir()
        with gzip.open(tmp_path / name / fname, "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    monkeypatch.setattr(evalplus, "MIN_TIME_LIMIT_S", 0.5)  # keep the timeout tests short
    return tmp_path


@pytest.fixture
def he(root):
    return {it.payload.entry_point: it for it in evalplus.load_humaneval_plus(root)}


@pytest.fixture
def mbpp(root):
    return {it.payload.entry_point: it for it in evalplus.load_mbpp_plus(root)}


# --- loading -----------------------------------------------------------------

def test_load(he, mbpp):
    it = he["running_max"]
    assert it.item_id == "humaneval_plus/HumanEval/0" and it.benchmark == "humaneval_plus"
    assert it.cluster == "HumanEval/0" and it.meta == {"n_base": 2, "n_plus": 3}
    assert "def running_max(xs: List[int])" in it.prompt and "```python" in it.prompt
    assert "best = x if best" not in it.prompt  # the canonical solution is not shown
    m = mbpp["similar_elements"]
    assert m.item_id == "mbpp_plus/Mbpp/2" and "`similar_elements`" in m.prompt
    assert m.payload.base_input == ([(3, 4, 5, 6), (5, 7, 4, 10)],)  # JSON lists restored to tuples for Mbpp/2


def test_mbpp_input_fixups():
    f = evalplus.mbpp_deserialize_inputs
    assert f("Mbpp/2", [[[1, 2], [3]]]) == [[(1, 2), (3,)]]
    assert f("Mbpp/63", [[[[1, 2], [3, 4]]]]) == [[[(1, 2), (3, 4)]]]
    assert f("Mbpp/115", [[[[], [1]]]]) == [[[{}, {1}]]]
    assert f("Mbpp/124", [["1.5", "(1+2j)"]]) == [(1.5, complex(1, 2))]
    assert f("Mbpp/252", [["(3+4j)"]]) == [[complex(3, 4)]]
    assert f("Mbpp/580", [[[1, [2, [3]]]]]) == [((1, (2, (3,))),)]
    assert f("Mbpp/722", [[{"a": [1, 2]}, 5, 6]]) == [[{"a": (1, 2)}, 5, 6]]
    assert f("Mbpp/3", [[4]]) == [[4]]


# --- oracle (host side) --------------------------------------------------------

def test_outputs_match_follows_python_equality(he, mbpp):
    p = he["running_max"].payload
    assert outputs_match(p, None, [1, 2], [1, 2]) and outputs_match(p, None, 2.0, 2) and outputs_match(p, None, 1, True)
    assert not outputs_match(p, None, (1, 2), [1, 2]) and not outputs_match(p, None, "1", 1)
    assert outputs_match(p, None, _wire.decode(_wire.encode(Counter("aab"))), {"a": 2, "b": 1})
    assert not outputs_match(p, None, _wire.Opaque("Always"), 5)
    assert not outputs_match(p, None, _wire.Lazy("generator", [1, 2]), [1, 2])
    # floats: an expected float turns on a 1e-6 tolerance even when the task's atol is 0
    assert outputs_match(p, None, 0.1 + 0.2, 0.3) and not outputs_match(p, None, 0.31, 0.3)
    assert outputs_match(p, None, [1.0000000001, 2.0], [1.0, 2.0]) and not outputs_match(p, None, [1.0], [1.0, 2.0])
    assert not outputs_match(p, None, 1, 1.0000001)  # type must agree once the values differ
    assert not outputs_match(p, None, float("nan"), float("nan"))


def test_special_oracles(he, mbpp):
    sim, chk = mbpp["similar_elements"].payload, mbpp["check_str"].payload
    assert outputs_match(sim, None, [5, 4], (4, 5)) and outputs_match(sim, None, _wire.Lazy("map", [4, 5]), (5, 4))
    assert not outputs_match(sim, None, [4], (4, 5)) and not outputs_match(sim, None, [[4], [5]], (4, 5))
    assert outputs_match(chk, None, _wire.Opaque("Match"), True) and outputs_match(chk, None, None, False)
    assert not outputs_match(chk, None, None, True) and outputs_match(chk, None, True, True)
    fz = he["find_zero"].payload
    assert outputs_match(fz, ([1, 2],), -0.5, 123) and not outputs_match(fz, ([1, 2],), 0.0, -0.5)
    assert not outputs_match(fz, ([1, 2],), "x", -0.5)


def test_digests_compare_like_equality(he):
    p = he["running_max"].payload
    big = list(range(1000))
    d = Digest(_wire.digest(big))
    assert outputs_match(p, None, d, d) and outputs_match(p, None, d, big) and outputs_match(p, None, big, d)
    assert outputs_match(p, None, Digest(_wire.digest([float(x) for x in big])), d)  # 1.0 == 1
    assert not outputs_match(p, None, Digest(_wire.digest(tuple(big))), d)
    assert not outputs_match(p, None, Digest(None), Digest(None))


# --- sandboxed scoring ---------------------------------------------------------

def test_canonical_and_equivalent_solutions_pass(he, mbpp):
    for it in list(he.values()) + list(mbpp.values()):
        p = it.payload
        code = (p.prompt + p.canonical_solution) if p.dataset == "humaneval" else p.canonical_solution
        sc = evalplus.score(it, fenced(code))
        assert sc.correct and sc.flags == () and sc.detail["base_pass"], (it.item_id, sc)
    sc = evalplus.score(he["running_max"], fenced(
        "import itertools\n\ndef running_max(xs):\n    return list(itertools.accumulate(xs, max))"))
    assert sc.correct and sc.detail["n_passed"] == 5


def test_passes_public_but_fails_hidden_tests(he):
    code = ("def running_max(xs):\n    out, best = [], 0\n    for x in xs:\n        best = max(best, x)\n"
            "        out.append(best)\n    return out")
    sc = evalplus.score(he["running_max"], fenced(code))
    assert not sc.correct and not sc.format_violation
    assert sc.detail["base_pass"] is True and sc.flags == ("wrong_answer",)
    assert sc.detail["n_passed"] == 3  # both base tests and the first plus test


def test_fails_public_tests(he):
    sc = evalplus.score(he["running_max"], fenced("def running_max(xs):\n    return xs"))
    assert not sc.correct and sc.detail["base_pass"] is False and sc.flags == ("wrong_answer",)


def test_timeout_is_a_failure(he):
    sc = evalplus.score(he["running_max"], fenced("def running_max(xs):\n    while True:\n        pass"))
    assert not sc.correct and "timeout" in sc.flags and sc.detail["n_passed"] == 0
    assert sc.detail["sandbox_wall_s"] < 10


def test_hard_limit_backs_up_the_per_test_limit():
    # A solution that swallows the alarm cannot be stopped from inside; the sandbox CPU limit ends the run.
    code = ("def spin(x):\n    while True:\n        try:\n            while True:\n                pass\n"
            "        except BaseException:\n            pass")
    run = run_calls(code, "spin", [_wire.encode([1]), _wire.encode([2])], time_limits=0.2, load_limit_s=1.0,
                    pack_allowance_s=0.0)
    assert "timeout" in run.flags and run.results == (None, None) and run.wall_s < 15


def test_runtime_error_load_error_and_no_code(he):
    sc = evalplus.score(he["running_max"], fenced("def running_max(xs):\n    return xs[10]"))
    assert not sc.correct and sc.flags == ("runtime_error",)
    sc = evalplus.score(he["running_max"], fenced("def running_max(xs):\n    return [\n"))
    assert not sc.correct and "load_error" in sc.flags and sc.detail["load_error"] == "SyntaxError"
    assert sc.detail["base_pass"] is False
    sc = evalplus.score(he["running_max"], fenced("import nonexistent_module_xyz\ndef running_max(xs):\n    return xs"))
    assert not sc.correct and sc.detail["load_error"] == "ModuleNotFoundError"
    sc = evalplus.score(he["running_max"], "I would use a loop and keep the best value so far.")
    assert not sc.correct and sc.format_violation and sc.flags == ("no_code",)
    sc = evalplus.score(he["running_max"], "```python\ndef running_max(xs):\n    return xs")  # truncated answer
    assert not sc.correct and sc.format_violation


def test_body_only_completion_and_prompt_context(he):
    body = "    out = []\n    for x in xs:\n        out.append(max(out[-1], x) if out else x)\n    return out"
    assert evalplus.score(he["running_max"], f"```python\n{body}\n```").correct
    # the model repeats only the target function: the helper and the imports of the prompt stay available
    assert evalplus.score(he["mean_doubled"], fenced(
        "def mean_doubled(xs: list) -> float:\n    return sum(double(x) for x in xs) / len(xs)")).correct
    assert evalplus.score(he["running_max"], fenced(
        "def running_max(xs: List[int]) -> List[int]:\n    return [max(xs[:i + 1]) for i in range(len(xs))]")).correct
    # with several blocks the one that defines the entry point is used
    text = fenced("def running_max(xs):\n    return [max(xs[:i + 1]) for i in range(len(xs))]") + \
        "\nExample:\n```python\nprint(running_max([1, 3, 2]))\n```"
    assert evalplus.score(he["running_max"], text).correct


def test_float_tolerance_in_the_sandbox_path(he):
    close = "def mean_doubled(xs):\n    return 2 * (sum(xs) / len(xs)) + 1e-9"
    assert evalplus.score(he["mean_doubled"], fenced(close)).correct
    off = "def mean_doubled(xs):\n    return 2 * (sum(xs) / len(xs)) + 1e-3"
    assert not evalplus.score(he["mean_doubled"], fenced(off)).correct


def test_huge_integers_and_values_too_large_to_transfer(he):
    it = he["power_of_ten"]
    ref = evalplus.reference(it.payload)
    assert ref.expected[1] == 10 ** 6000 and isinstance(ref.expected[2], Digest)
    assert evalplus.score(it, fenced("def power_of_ten(n):\n    return int('1' + '0' * n)")).correct
    sc = evalplus.score(it, fenced("def power_of_ten(n):\n    return 10 ** n + (n > 100000)"))
    assert not sc.correct and sc.flags == ("wrong_answer",) and sc.detail["n_passed"] == 2


def test_objects_cannot_fake_equality(he):
    code = ("class Always(list):\n    def __eq__(self, other):\n        return True\n    def __iter__(self):\n"
            "        return iter([])\n\ndef running_max(xs):\n    return Always()")
    sc = evalplus.score(he["running_max"], fenced(code))
    assert not sc.correct  # only the data of the returned list is compared, and it is empty
    code = "class Anything:\n    def __eq__(self, other):\n        return True\n\ndef running_max(xs):\n    return Anything()"
    assert not evalplus.score(he["running_max"], fenced(code)).correct


def test_output_cannot_be_forged_from_inside_the_sandbox(he):
    # Writing report-looking lines to every open descriptor does not help: the report is keyed by a nonce,
    # and even with it only return values could be sent, which are compared outside.
    code = ("import os, sys, json\n"
            "def running_max(xs):\n"
            "    for fd in range(3, 20):\n"
            "        try:\n"
            "            os.write(fd, (json.dumps({'i': 0, 'ok': True, 'v': [], 't': 0}) + '\\n').encode())\n"
            "        except OSError:\n            pass\n"
            "    print(json.dumps({'done': True, 'load_error': None}))\n"
            "    return None")
    assert not evalplus.score(he["running_max"], fenced(code)).correct


def test_tests_the_reference_fails_are_not_scored(he):
    it = he["find_zero"]
    ref = evalplus.reference(it.payload)
    assert ref.missing == frozenset({2})
    sc = evalplus.score(it, fenced("def find_zero(xs):\n    return -xs[0] / xs[1]"))
    assert sc.correct and sc.detail["n_unscored"] == 1 and sc.detail["n_plus"] == 1


def test_mbpp_set_equality_and_not_none_oracles(mbpp):
    as_list = "def similar_elements(a, b):\n    assert isinstance(a, tuple)\n    return sorted(set(a) & set(b), reverse=True)"
    assert evalplus.score(mbpp["similar_elements"], fenced(as_list)).correct
    lazy = "def similar_elements(a, b):\n    return (x for x in a if x in b)"
    assert evalplus.score(mbpp["similar_elements"], fenced(lazy)).correct
    wrong = "def similar_elements(a, b):\n    return list(a)"
    assert not evalplus.score(mbpp["similar_elements"], fenced(wrong)).correct
    boolean = "def check_str(s):\n    return s[0].lower() in 'aeiou'"
    assert evalplus.score(mbpp["check_str"], fenced(boolean)).correct
    always = "def check_str(s):\n    return 'yes'"
    sc = evalplus.score(mbpp["check_str"], fenced(always))
    assert not sc.correct and sc.detail["base_pass"] is True  # passes the public test, fails a hidden one


def test_prepare_stores_references_and_load_uses_them(root, monkeypatch):
    info = evalplus.prepare(root, "humaneval_plus", workers=2)
    assert info["tasks"] == 4 and info["cases"] == 14 and info["cases_as_digest"] == 1
    assert info["cases_without_reference"] == {"HumanEval/32": 1}
    assert (root / "humaneval_plus" / "groundtruth.jsonl").exists()

    def boom(problem):
        raise AssertionError("reference recomputed although it is stored")

    monkeypatch.setattr(evalplus, "compute_reference_raw", boom)
    items = {it.payload.entry_point: it for it in evalplus.load_humaneval_plus(root)}
    assert evalplus.score(items["running_max"], fenced("def running_max(xs):\n    return [max(xs[:i + 1]) "
                                                       "for i in range(len(xs))]")).correct
    assert evalplus.reference(items["find_zero"].payload).missing == frozenset({2})

    # a reference file built from other data is ignored
    with gzip.open(root / "humaneval_plus" / "HumanEvalPlus.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in HE_TASKS[:1])
    items = evalplus.load_humaneval_plus(root)
    with pytest.raises(AssertionError, match="recomputed"):
        evalplus.reference(items[0].payload)
