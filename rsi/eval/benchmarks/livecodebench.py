"""LiveCodeBench code generation (``livecodebench/code_generation_lite``), executed in our sandbox.

File format: ``test.jsonl`` (release v1) and ``test2.jsonl`` .. ``test6.jsonl``
(the problems added by v2 .. v6), one problem per line with ``question_id``,
``question_title``, ``question_content``, ``platform``, ``contest_id``,
``contest_date`` (ISO), ``starter_code``, ``difficulty``, ``public_test_cases``
(JSON list of ``{input, output, testtype}``), ``private_test_cases`` (the same
list, as JSON or as base64(zlib(pickle(JSON string)))) and ``metadata`` (JSON;
``func_name`` for LeetCode-style problems).

Two test types, as upstream: ``stdin`` (a program reads stdin and prints) and
``functional`` (``Solution().<func_name>(*args)``, arguments one JSON value per
line). A solution passes iff it passes every public and private test. The
comparison rules, the import prelude and the prompt follow the reference
runner (https://github.com/LiveCodeBench/LiveCodeBench, MIT); execution does
not: programs run in ``rsi.verify.sandbox`` and expected outputs never enter it.
Deviations from upstream: a stdin program runs as a real process per test
instead of in-process with a mocked ``sys.stdin``, and the prompt says that
only the standard library is available (the sandbox has no numpy).

Every item keeps its release date (``meta["date"]``), so a date window can be
selected with ``load(root, start_date=..., end_date=...)``.

The pickle layer of the private tests is read with an unpickler that refuses
every global, so a data file cannot execute code.
"""
from __future__ import annotations

import base64
import functools
import io
import json
import os
import pickle
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from rsi.eval.benchmarks import _wire
from rsi.eval.benchmarks.base import BenchItem, Score, as_texts, bench_root
from rsi.eval.benchmarks.extract import extract_code
from rsi.eval.benchmarks.sandbox_exec import Phase, run_calls, run_stdin

NAME = "livecodebench"
FILES: tuple[tuple[str, str], ...] = (
    ("v1", "test.jsonl"), ("v2", "test2.jsonl"), ("v3", "test3.jsonl"), ("v4", "test4.jsonl"),
    ("v5", "test5.jsonl"), ("v6", "test6.jsonl"),
)
INDEX = "index.jsonl"
INDEX_VERSION = 1
TEST_TIMEOUT_S = 6.0  # upstream default (--timeout 6)
_MAX_PRIVATE_BYTES = 4 << 30
_DIFFICULTY = {"easy": 1, "medium": 2, "hard": 3}

SYSTEM_MESSAGE = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will generate a "
    "correct Python program that matches the specification and passes all tests."
)
_FORMAT_STARTER = ("You will use the following starter code to write the solution to the problem and enclose your "
                   "code within delimiters.")
_FORMAT_STDIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
    "sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it "
    "reads the inputs, runs the algorithm and writes output to STDOUT."
)

# lcb_runner/evaluation/testing_util.py: prepended to every solution before it runs.
IMPORT_PRELUDE = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
    "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\n"
    "from statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\n"
    "from io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\n"
    "import string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\n"
    "import math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\n"
    "import sys\nimport json\nsys.setrecursionlimit(50000)\n"
)


@dataclass(frozen=True)
class Problem:
    question_id: str
    func_name: str | None  # None: stdin/stdout problem
    public_tests: tuple[tuple[str, str], ...]  # (input, expected output)
    private_inline: tuple[tuple[str, str], ...] | None = None
    private_ref: tuple[str, int, int] | None = None  # (file, byte offset, line length): decoded on demand


# --- data files --------------------------------------------------------------

class _DataUnpickler(pickle.Unpickler):
    """Unpickles plain data only: every reference to a global is refused."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"refusing to load global {module}.{name}")


def decode_private_tests(blob: str) -> list[dict[str, Any]]:
    """Private tests of one problem: JSON, or base64(zlib(pickle(JSON string)))."""
    try:
        tests = json.loads(blob)
    except ValueError:
        compressed = base64.b64decode(blob.encode("utf-8"))
        d = zlib.decompressobj()
        raw = d.decompress(compressed, _MAX_PRIVATE_BYTES)
        if d.unconsumed_tail:
            raise ValueError("private tests exceed the size limit") from None
        obj = _DataUnpickler(io.BytesIO(raw)).load()
        if not isinstance(obj, str):
            raise ValueError("private tests: expected a pickled JSON string") from None
        tests = json.loads(obj)
    if not isinstance(tests, list):
        raise ValueError("private tests: expected a list")
    return tests


def _pairs(tests: list[dict[str, Any]]) -> tuple[tuple[str, str], ...]:
    return tuple((str(t["input"]), str(t["output"])) for t in tests)


def _scan(directory: str) -> Iterator[dict[str, Any]]:
    """One light record per problem (everything but the private tests) from the data files that exist."""
    for version, name in FILES:
        path = os.path.join(directory, name)
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            offset = 0
            for line in f:
                length = len(line)
                if line.strip():
                    row = json.loads(line)
                    meta = json.loads(row["metadata"]) if row.get("metadata") else {}
                    public = json.loads(row["public_test_cases"])
                    yield {
                        "question_id": row["question_id"], "title": row["question_title"],
                        "content": row["question_content"], "platform": row["platform"],
                        "contest_id": str(row["contest_id"]), "date": str(row["contest_date"])[:10],
                        "starter_code": row.get("starter_code") or "", "difficulty": row["difficulty"],
                        "func_name": meta.get("func_name"), "public": [[t["input"], t["output"]] for t in public],
                        "version": version, "file": name, "offset": offset, "length": length,
                    }
                offset += length


def _file_sizes(directory: str) -> dict[str, int]:
    return {name: os.path.getsize(os.path.join(directory, name)) for _, name in FILES
            if os.path.exists(os.path.join(directory, name))}


def build_index(root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Write ``index.jsonl`` so that ``load`` does not have to parse gigabytes of tests."""
    directory = os.path.join(bench_root(root), NAME)
    header = {"index_version": INDEX_VERSION, "files": _file_sizes(directory)}
    tmp = os.path.join(directory, INDEX + ".part")
    n = 0
    with open(tmp, "w") as out:
        out.write(json.dumps(header) + "\n")
        for rec in _scan(directory):
            out.write(json.dumps(rec) + "\n")
            n += 1
    os.replace(tmp, os.path.join(directory, INDEX))
    return {"problems": n, "files": header["files"]}


def _records(directory: str) -> list[dict[str, Any]]:
    path = os.path.join(directory, INDEX)
    if os.path.exists(path):
        with open(path) as f:
            header = json.loads(f.readline())
            if header.get("index_version") == INDEX_VERSION and header.get("files") == _file_sizes(directory):
                return [json.loads(line) for line in f if line.strip()]
    return list(_scan(directory))


def make_prompt(content: str, starter_code: str) -> str:
    """The upstream generic prompt (system message + question template) as one user turn."""
    prompt = f"{SYSTEM_MESSAGE} Only the Python standard library is available.\n\n### Question:\n{content}\n\n"
    if starter_code:
        prompt += f"### Format: {_FORMAT_STARTER}\n```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {_FORMAT_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def load(
    root: str | os.PathLike[str] | None = None, *, start_date: str | None = None, end_date: str | None = None,
    versions: Sequence[str] | None = None,
) -> list[BenchItem]:
    """Problems released in ``[start_date, end_date]`` (ISO dates, inclusive) of the given release files."""
    directory = os.path.join(bench_root(root), NAME)
    items: list[BenchItem] = []
    for rec in _records(directory):
        if versions is not None and rec["version"] not in versions:
            continue
        if (start_date and rec["date"] < start_date) or (end_date and rec["date"] > end_date):
            continue
        problem = Problem(
            question_id=rec["question_id"], func_name=rec["func_name"],
            public_tests=tuple((i, o) for i, o in rec["public"]),
            private_ref=(os.path.join(directory, rec["file"]), rec["offset"], rec["length"]),
        )
        items.append(BenchItem(
            item_id=f"{NAME}/{rec['question_id']}", benchmark=NAME,
            cluster=f"{rec['platform']}:{rec['contest_id']}",
            prompt=make_prompt(rec["content"], rec["starter_code"]), source_text=rec["content"], payload=problem,
            meta={"platform": rec["platform"], "contest_id": rec["contest_id"], "date": rec["date"],
                  "difficulty": rec["difficulty"], "version": rec["version"], "title": rec["title"],
                  "test_type": "functional" if rec["func_name"] else "stdin"},
            difficulty=_DIFFICULTY.get(rec["difficulty"]),
        ))
    if len({it.item_id for it in items}) != len(items):
        raise ValueError("livecodebench: duplicate question ids")
    return items


@functools.lru_cache(maxsize=4)
def _private_at(path: str, offset: int, length: int) -> tuple[tuple[str, str], ...]:
    with open(path, "rb") as f:
        f.seek(offset)
        row = json.loads(f.read(length))
    return _pairs(decode_private_tests(row["private_test_cases"]))


def all_tests(problem: Problem) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """(public tests, private tests) as (input, expected output) pairs."""
    if problem.private_inline is not None:
        return problem.public_tests, problem.private_inline
    if problem.private_ref is None:
        return problem.public_tests, ()
    return problem.public_tests, _private_at(*problem.private_ref)


# --- comparison (port of lcb_runner.evaluation.testing_util) -------------------

def _decimals(line: str) -> list[Decimal] | None:
    try:
        return [Decimal(tok) for tok in line.split()]
    except Exception:  # noqa: BLE001 - decimal.InvalidOperation and friends: not a line of numbers
        return None


def stdout_matches(prediction: str, expected: str) -> bool:
    """Line-wise comparison after stripping; unequal lines may still match as sequences of decimals."""
    pred = [ln.strip() for ln in prediction.strip().split("\n")]
    exp = [ln.strip() for ln in expected.strip().split("\n")]
    if len(pred) != len(exp):
        return False
    for p, e in zip(pred, exp):
        if p == e:
            continue
        dp, de = _decimals(p), _decimals(e)
        if dp is None or de is None or dp != de:
            return False
    return True


def return_matches(prediction: Any, expected: Any) -> bool:
    if isinstance(prediction, tuple):  # upstream: do not penalise tuples where the truth is a list
        prediction = list(prediction)
    try:
        return bool(prediction == expected)
    except Exception:  # noqa: BLE001
        return False


def with_prelude(code: str) -> str:
    """Upstream's import prelude in front of the solution (``from __future__`` lines stay first)."""
    lines = code.split("\n")
    future = [ln for ln in lines if ln.startswith("from __future__ import")]
    if not future:
        return f"{IMPORT_PRELUDE}\n\n{code}"
    rest = [ln for ln in lines if not ln.startswith("from __future__ import")]
    return "\n".join(future) + f"\n{IMPORT_PRELUDE}\n\n" + "\n".join(rest)


# --- scoring -----------------------------------------------------------------

def score(item: BenchItem, attempt_text: str | Sequence[str], *, timeout_s: float = TEST_TIMEOUT_S) -> Score:
    problem: Problem = item.payload
    code = extract_code(as_texts(attempt_text)[0])
    if code is None:
        return Score(False, format_violation=True, flags=("no_code",))
    public, private = all_tests(problem)
    tests = public + private
    n, n_public = len(tests), len(public)
    if n == 0:
        raise ValueError(f"{item.item_id}: no tests")
    program = with_prelude(code)
    verdicts: list[str | None] = [None] * n  # "ok" | failure kind | None (not run)
    load_error: str | None = None

    if problem.func_name is None:
        longest = max(len(out.encode("utf-8", "surrogatepass")) for _, out in tests)
        run = run_stdin(program, [inp for inp, _ in tests], time_limit_s=timeout_s, out_cap=2 * longest + 65536)
        for i, rec in enumerate(run.results):
            if rec is None:
                continue
            if rec["timeout"]:
                verdicts[i] = "timeout"
            elif rec["rc"] != 0:
                verdicts[i] = "runtime_error"
            elif rec["trunc"] or not stdout_matches(rec["out"], tests[i][1]):
                verdicts[i] = "wrong_answer"
            else:
                verdicts[i] = "ok"
    else:
        try:
            cases = [_wire.encode([json.loads(line) for line in inp.split("\n")]) for inp, _ in tests]
            expected = [json.loads(out) for _, out in tests]
        except ValueError as e:
            raise ValueError(f"{item.item_id}: malformed functional test") from e
        run = run_calls(
            program, problem.func_name, cases, cls="Solution", time_limits=timeout_s,
            phases=[Phase(0, n, (timeout_s + 1.0) * n + 5.0, fail_fast=True)],
        )
        load_error = run.load_error
        for i, rec in enumerate(run.results):
            if rec is None:
                continue
            if not rec["ok"]:
                verdicts[i] = "timeout" if rec["err"] in ("timeout", "budget") else "runtime_error"
                continue
            try:
                value = _wire.decode(rec["v"])
            except (TypeError, ValueError, KeyError, IndexError, RecursionError):
                value = _wire.Opaque("undecodable")
            verdicts[i] = "ok" if return_matches(value, expected[i]) else "wrong_answer"

    passed = [v == "ok" for v in verdicts]
    first_fail = next((v for v in verdicts if v not in (None, "ok")), None)
    correct = all(passed) and not run.flags
    flags = list(run.flags)
    if first_fail:
        flags.append(first_fail)
    detail = {"public_pass": all(passed[:n_public]), "n_public": n_public, "n_private": n - n_public,
              "n_passed": sum(passed), "test_type": "stdin" if problem.func_name is None else "functional",
              "sandbox_wall_s": round(run.wall_s, 3)}
    if load_error:
        detail["load_error"] = load_error
    return Score(correct, flags=tuple(dict.fromkeys(flags)), detail=detail)
