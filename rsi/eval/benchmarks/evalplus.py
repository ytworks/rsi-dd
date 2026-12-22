"""HumanEval+ and MBPP+ (EvalPlus data), executed in our own sandbox.

File format (``HumanEvalPlus.jsonl.gz`` / ``MbppPlus.jsonl.gz``, one task per
line): ``task_id``, ``prompt``, ``entry_point``, ``canonical_solution``,
``base_input`` (the original tests), ``plus_input`` (the EvalPlus tests),
``atol``. Expected outputs are not in the files: as in EvalPlus they are
obtained by running the canonical solution, here inside the sandbox
(``prepare`` stores them in ``groundtruth.jsonl``; without that file they are
computed on first use).

A solution passes iff it matches the reference on every base *and* plus input.
Only inputs enter the sandbox; the comparison (a port of EvalPlus' oracle,
including its per-task special cases and float tolerance) runs here on the
decoded return values. The EvalPlus executor itself is not used.

Differences from EvalPlus, all on a handful of tasks:

- a return value whose encoding exceeds ``sandbox_exec.DIGEST_OVER`` (256 KB)
  is compared by a digest that is equal exactly when Python ``==`` holds, so
  float tolerance and the special oracles do not apply to such values;
- a test on which the canonical solution itself fails the oracle (it raises,
  or e.g. HumanEval/32 where its root finder does not converge) is not scored.

The per-task input fix-ups, the special oracles and the comparison rules are
ported from EvalPlus (https://github.com/evalplus/evalplus, Apache-2.0).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rsi.eval.benchmarks import _wire
from rsi.eval.benchmarks.base import BenchItem, Score, as_texts, bench_root, sha256_file
from rsi.eval.benchmarks.extract import _parses, defines, extract_code
from rsi.eval.benchmarks.sandbox_exec import Phase, run_calls

HUMANEVAL = "humaneval_plus"
MBPP = "mbpp_plus"
FILES = {HUMANEVAL: "HumanEvalPlus.jsonl.gz", MBPP: "MbppPlus.jsonl.gz"}
GROUNDTRUTH = "groundtruth.jsonl"
GROUNDTRUTH_VERSION = 2

# EvalPlus defaults (evalplus/config.py, evalplus/eval/__init__.py).
MIN_TIME_LIMIT_S = 4.0
GT_TIME_LIMIT_FACTOR = 4.0
TASK_BUDGET_S = 60.0

MBPP_OUTPUT_NOT_NONE_TASKS = frozenset({"check_str", "text_match_three", "text_starta_endb"})
MBPP_OUTPUT_SET_EQ_TASKS = frozenset({
    "similar_elements", "find_char_long", "common_in_nested_lists", "extract_singly", "larg_nnum",
    "intersection_array", "find_dissimilar", "Diff",
})


@dataclass(frozen=True)
class Problem:
    dataset: str  # "humaneval" | "mbpp"
    task_id: str
    entry_point: str
    prompt: str
    canonical_solution: str
    base_input: tuple[Any, ...]
    plus_input: tuple[Any, ...]
    atol: float


@dataclass(frozen=True)
class Digest:
    """Stands for a return value too large to transfer: ``_wire.digest`` of it (None: equals nothing)."""

    hex: str | None


@dataclass(frozen=True)
class Reference:
    expected: tuple[Any, ...]  # decoded reference outputs, base then plus (bool for the not-None tasks)
    times: tuple[float, ...]
    missing: frozenset[int]  # cases on which the canonical solution itself failed: not scored


# --- inputs ------------------------------------------------------------------

def _tuples(x: Any) -> Any:
    return tuple(_tuples(i) for i in x) if isinstance(x, list) else x


def mbpp_deserialize_inputs(task_id: str, inputs: list) -> list:
    """Restore the Python types that JSON cannot express (port of evalplus.data.mbpp)."""
    tid = int(task_id.split("/")[-1])
    if tid in (2, 116, 132, 143, 222, 261, 273, 394, 399, 421, 424, 429, 470, 560, 579, 596, 616, 630, 726, 740,
               744, 809):
        return [[tuple(lst) for lst in inp] for inp in inputs]
    if tid in (63, 64, 70, 94, 120, 237, 272, 299, 400, 409, 417, 438, 473, 614, 780):
        return [[[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs]
    if tid in (75, 413, 444, 753):
        return [[[tuple(lst) for lst in inp[0]]] + [inp[1]] for inp in inputs]
    if tid in (106, 750):
        return [[inp[0]] + [tuple(inp[1])] for inp in inputs]
    if tid == 115:
        return [[[set(item) if isinstance(item, list) and len(item) else {} for item in inp[0]]] for inp in inputs]
    if tid == 124:
        return [(float(inp[0]), complex(inp[1])) for inp in inputs]
    if tid in (250, 405, 446, 617, 720, 763, 808):
        return [[tuple(inp[0])] + [inp[1]] for inp in inputs]
    if tid in (259, 401, 445):
        step = [[[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs]
        return [[tuple(lst) for lst in inp] for inp in step]
    if tid == 278:
        step = [[[tuple(item) if isinstance(item, list) else item for item in inp[0]]] for inp in inputs]
        return [[tuple(lst) for lst in inp] for inp in step]
    if tid == 307:
        return [[tuple(inp[0])] + [inp[1], inp[2]] for inp in inputs]
    if tid == 722:
        return [[{key: tuple(value) for key, value in inp[0].items()}] + inp[1:] for inp in inputs]
    if tid == 252:
        return [[complex(inp[0])] for inp in inputs]
    if tid in (580, 615, 791):
        return [_tuples(inp) for inp in inputs]
    return inputs


# --- loading -----------------------------------------------------------------

def _prompt_for(dataset: str, prompt: str, entry_point: str) -> str:
    if dataset == "humaneval":
        return (
            "Complete the following Python function. Reply with the complete function (its signature, body and "
            "any imports it needs) in a single ```python code block.\n\n"
            f"```python\n{prompt.rstrip()}\n```\n"
        )
    return (
        f"Write a Python function named `{entry_point}` that solves the following problem. Reply with a "
        "self-contained implementation in a single ```python code block.\n\n"
        f"{prompt.strip()}\n"
    )


def _load(root: str | os.PathLike[str] | None, name: str) -> list[BenchItem]:
    dataset = "humaneval" if name == HUMANEVAL else "mbpp"
    directory = os.path.join(bench_root(root), name)
    path = os.path.join(directory, FILES[name])
    items: list[BenchItem] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            base, plus = row["base_input"], row["plus_input"]
            if dataset == "mbpp":
                base = mbpp_deserialize_inputs(row["task_id"], base)
                plus = mbpp_deserialize_inputs(row["task_id"], plus)
            problem = Problem(
                dataset=dataset, task_id=row["task_id"], entry_point=row["entry_point"], prompt=row["prompt"],
                canonical_solution=row["canonical_solution"], base_input=tuple(base), plus_input=tuple(plus),
                atol=float(row.get("atol") or 0.0),
            )
            items.append(BenchItem(
                item_id=f"{name}/{problem.task_id}", benchmark=name, cluster=problem.task_id,
                prompt=_prompt_for(dataset, problem.prompt, problem.entry_point), source_text=problem.prompt,
                payload=problem, meta={"n_base": len(base), "n_plus": len(plus)},
            ))
    if len({it.item_id for it in items}) != len(items):
        raise ValueError(f"{path}: duplicate task ids")
    _install_groundtruth(directory, path, items)
    return items


def load_humaneval_plus(root: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    return _load(root, HUMANEVAL)


def load_mbpp_plus(root: str | os.PathLike[str] | None = None) -> list[BenchItem]:
    return _load(root, MBPP)


# --- reference outputs -------------------------------------------------------

_REF_LOCK = threading.Lock()
_REF_CACHE: dict[tuple[str, str], Reference] = {}  # small LRU of decoded references
_REF_CACHE_MAX = 48
_STORED: dict[tuple[str, str], tuple[str, int, int]] = {}  # (file, offset, length) of a stored reference


def _ref_key(problem: Problem) -> tuple[str, str]:
    return problem.dataset, problem.task_id


def _wire_cases(problem: Problem) -> list[Any]:
    return [_wire.encode(list(args)) for args in problem.base_input + problem.plus_input]


def _safe_decode(e: Any) -> Any:
    try:
        return _wire.decode(e)
    except (TypeError, ValueError, KeyError, IndexError, RecursionError):
        return _wire.Opaque("undecodable")


def value_of(rec: dict[str, Any]) -> Any:
    """The return value of one successful case: decoded, or a ``Digest`` when it was too large to send."""
    return Digest(rec["h"]) if "h" in rec else _safe_decode(rec.get("v"))


def compute_reference_raw(problem: Problem) -> dict[str, Any]:
    """Run the canonical solution in the sandbox.

    Returns ``{"out": [...], "times": [...]}`` with, per case, ``{"v": wire value}`` or ``{"h": digest}``
    and the seconds it took; both are None for a case on which the canonical solution failed.
    """
    cases = _wire_cases(problem)
    run = run_calls(
        problem.prompt + problem.canonical_solution, problem.entry_point, cases,
        time_limits=300.0, phases=[Phase(0, len(cases), 3600.0)], load_limit_s=30.0, pack_allowance_s=3600.0,
    )
    if run.load_error is not None:
        raise RuntimeError(f"{problem.task_id}: canonical solution failed to load ({run.load_error})")
    out: list[Any] = []
    times: list[Any] = []
    for rec in run.results:
        ok = rec is not None and rec["ok"]
        out.append(({"h": rec["h"]} if "h" in rec else {"v": rec["v"]}) if ok else None)
        times.append(float(rec["t"]) if ok else None)
    return {"out": out, "times": times}


def _to_reference(problem: Problem, raw: dict[str, Any]) -> Reference:
    """Decode reference outputs. A case is unusable (``missing``) when the canonical solution raised
    or timed out on it, or when its own output does not satisfy the oracle (e.g. HumanEval/32, where
    the reference root finder does not converge on some plus inputs): such a test cannot judge anyone.
    """
    not_none = problem.dataset == "mbpp" and problem.entry_point in MBPP_OUTPUT_NOT_NONE_TASKS
    inputs = problem.base_input + problem.plus_input
    if len(raw["out"]) != len(inputs):
        raise ValueError(f"{problem.task_id}: stored reference does not match the number of tests")
    expected, times, missing = [], [], set()
    for i, (rec, t) in enumerate(zip(raw["out"], raw["times"])):
        if rec is None:
            missing.add(i)
            expected.append(None)
            times.append(0.0)
            continue
        value = value_of(rec)
        exp = (value is not None) if not_none else value
        if not outputs_match(problem, inputs[i], value, exp):
            missing.add(i)
        expected.append(exp)
        times.append(float(t))
    return Reference(tuple(expected), tuple(times), frozenset(missing))


def reference(problem: Problem) -> Reference:
    """Reference outputs of one task: from ``groundtruth.jsonl`` if stored, else computed in the sandbox."""
    key = _ref_key(problem)
    with _REF_LOCK:
        hit = _REF_CACHE.get(key)
        stored = _STORED.get(key)
    if hit is not None:
        return hit
    if stored is not None:
        path, offset, length = stored
        with open(path, "rb") as f:
            f.seek(offset)
            raw = json.loads(f.read(length))
    else:
        raw = compute_reference_raw(problem)
    ref = _to_reference(problem, raw)
    with _REF_LOCK:
        _REF_CACHE.pop(key, None)
        _REF_CACHE[key] = ref
        while len(_REF_CACHE) > _REF_CACHE_MAX:
            _REF_CACHE.pop(next(iter(_REF_CACHE)))
    return ref


def _install_groundtruth(directory: str, data_path: str, items: Sequence[BenchItem]) -> None:
    """Point every task at its line of ``groundtruth.jsonl`` when that file was built from this data file."""
    path = os.path.join(directory, GROUNDTRUTH)
    with _REF_LOCK:
        for it in items:  # a reference belonging to another copy of the data must not be reused
            _REF_CACHE.pop(_ref_key(it.payload), None)
            _STORED.pop(_ref_key(it.payload), None)
    if not os.path.exists(path):
        return
    by_task = {it.payload.task_id: _ref_key(it.payload) for it in items}
    found: dict[tuple[str, str], tuple[str, int, int]] = {}
    with open(path, "rb") as f:
        header = json.loads(f.readline())
        if header.get("version") != GROUNDTRUTH_VERSION or header.get("data_sha256") != sha256_file(data_path):
            return
        offset = f.tell()
        for line in f:
            task_id = json.loads(line[: line.index(b", ")][len(b'{"task_id": '):])  # written by ``prepare``
            if task_id in by_task:
                found[by_task[task_id]] = (path, offset, len(line))
            offset += len(line)
    with _REF_LOCK:
        _STORED.update(found)


def prepare(root: str | os.PathLike[str] | None, name: str, *, workers: int = 8) -> dict[str, Any]:
    """Compute every reference output in the sandbox and store them next to the data."""
    from concurrent.futures import ThreadPoolExecutor

    directory = os.path.join(bench_root(root), name)
    data_path = os.path.join(directory, FILES[name])
    target = os.path.join(directory, GROUNDTRUTH)
    if os.path.exists(target):
        os.unlink(target)
    items = _load(root, name)
    unusable: dict[str, int] = {}
    n_cases = n_digest = 0
    tmp = target + ".part"
    with ThreadPoolExecutor(max_workers=workers) as pool, open(tmp, "w") as f:
        f.write(json.dumps({"version": GROUNDTRUTH_VERSION, "data_sha256": sha256_file(data_path)}) + "\n")
        for it, raw in zip(items, pool.map(lambda it: compute_reference_raw(it.payload), items)):
            f.write(json.dumps({"task_id": it.payload.task_id, **raw}) + "\n")
            n_cases += len(raw["out"])
            n_digest += sum(1 for rec in raw["out"] if rec is not None and "h" in rec)
            k = len(_to_reference(it.payload, raw).missing)
            if k:
                unusable[it.payload.task_id] = k
    os.replace(tmp, target)
    return {"tasks": len(items), "cases": n_cases, "cases_as_digest": n_digest, "cases_without_reference": unusable}


# --- comparison (port of evalplus.eval.unsafe_execute) -------------------------

def _surface_area(base_edge: Any, height: Any) -> int:  # oracle for Mbpp/581
    slant_height = math.sqrt((base_edge / 2) ** 2 + height**2)
    return round(base_edge**2 + 4 * (base_edge * slant_height) / 2)


def _digit_distance_nums(num1: Any, num2: Any) -> int:  # oracle for Mbpp/558
    s1, s2 = str(num1), str(num2)
    width = max(len(s1), len(s2))
    return sum(abs(int(a) - int(b)) for a, b in zip(s1.zfill(width), s2.zfill(width)))


def _poly(xs: list, x: float) -> float:  # oracle for HumanEval/32
    return sum(coeff * math.pow(x, i) for i, coeff in enumerate(xs))


def _is_floats(x: Any) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    return False


def _allclose(a: Any, b: Any, rtol: float, atol: float) -> bool:
    """``numpy.allclose(a, b)`` for numbers and equally shaped nested sequences of numbers."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_allclose(x, y, rtol, atol) for x, y in zip(a, b))
    num = (int, float, complex)
    if not isinstance(a, num) or not isinstance(b, num):
        return False
    if isinstance(a, complex) or isinstance(b, complex):
        return abs(a - b) <= atol + rtol * abs(b)
    if math.isnan(a) or math.isnan(b):
        return False
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= atol + rtol * abs(b)


def outputs_match(problem: Problem, args: Any, out: Any, exp: Any) -> bool:
    """EvalPlus' verdict for one test, on decoded values. Any error in the comparison is a mismatch."""
    atol, entry = problem.atol, problem.entry_point
    try:
        if isinstance(out, Digest) or isinstance(exp, Digest):
            if problem.dataset == "mbpp" and entry in MBPP_OUTPUT_NOT_NONE_TASKS:
                return bool(exp is True)  # a large value is certainly not None
            if problem.dataset == "mbpp" and entry == "are_equivalent":
                return True
            a = out.hex if isinstance(out, Digest) else _wire.digest(out)
            b = exp.hex if isinstance(exp, Digest) else _wire.digest(exp)
            return a is not None and a == b
        exact = bool(out == exp)
        if problem.dataset == "mbpp":
            if entry == "are_equivalent":  # Mbpp/164
                exact = True
            elif entry == "sum_div":  # Mbpp/295
                exact = exact or out == 0
            elif entry == "surface_Area":  # Mbpp/581
                exact = exact or abs(out - _surface_area(*args)) <= atol
            elif entry == "digit_distance_nums":  # Mbpp/558
                exact = exact or out == _digit_distance_nums(*args)
            elif entry in MBPP_OUTPUT_SET_EQ_TASKS:
                exact = set(out) == set(exp)
            elif entry in MBPP_OUTPUT_NOT_NONE_TASKS:
                exact = (out == exp) if isinstance(out, bool) else (exp == (out is not None))
        if problem.dataset == "humaneval" and entry == "find_zero":  # HumanEval/32
            return bool(abs(_poly(*args, out)) <= atol)
        if atol == 0 and _is_floats(exp):
            atol = 1e-6
        if not exact and atol != 0:
            if type(out) is not type(exp):
                return False
            return _allclose(out, exp, 1e-07, atol)
        return bool(exact)
    except Exception:  # noqa: BLE001 - e.g. set() of an unhashable or arithmetic on a non-number
        return False


# --- scoring -----------------------------------------------------------------

def build_program(problem: Problem, code: str) -> str:
    """The module to load: the model's code, with the prompt's imports and helpers kept available."""
    if problem.dataset != "humaneval":
        return code
    if defines(code, problem.entry_point):
        context = problem.prompt.rstrip("\n") + "\n    pass\n"
        combined = f"{context}\n\n{code}"
        return combined if _parses(combined) else code
    completion = problem.prompt + code  # the model returned only the function body
    return completion if _parses(completion) else code


def score(item: BenchItem, attempt_text: str | Sequence[str]) -> Score:
    problem: Problem = item.payload
    code = extract_code(as_texts(attempt_text)[0], must_define=problem.entry_point)
    if code is None:
        return Score(False, format_violation=True, flags=("no_code",))
    ref = reference(problem)
    inputs = problem.base_input + problem.plus_input
    nb_all = len(problem.base_input)
    active = [i for i in range(len(inputs)) if i not in ref.missing]  # tests with a usable reference
    nb = sum(1 for i in active if i < nb_all)
    n = len(active)
    if n == 0:
        raise ValueError(f"{item.item_id}: no test has a usable reference output")
    cases = [_wire.encode(list(inputs[i])) for i in active]
    limits = [max(MIN_TIME_LIMIT_S, GT_TIME_LIMIT_FACTOR * ref.times[i]) for i in active]
    phases = [Phase(0, nb, min(TASK_BUDGET_S, sum(limits[:nb])) + 1.0, fail_fast=True)] if nb else []
    if n > nb:
        phases.append(Phase(nb, n, min(TASK_BUDGET_S, sum(limits[nb:])) + 1.0, fail_fast=True))
    run = run_calls(build_program(problem, code), problem.entry_point, cases, time_limits=limits, phases=phases)

    first_fail: str | None = None
    passed = [False] * n
    for k, i in enumerate(active):
        rec = run.results[k]
        if rec is None:
            break
        if not rec["ok"]:
            first_fail = "timeout" if rec["err"] in ("timeout", "budget") else "runtime_error"
            break
        if not outputs_match(problem, inputs[i], value_of(rec), ref.expected[i]):
            first_fail = "wrong_answer"
            break
        passed[k] = True
    clean = not run.flags  # a hard timeout, a crash or a load error invalidates the run as a whole
    flags = list(run.flags) + ([first_fail] if first_fail else [])
    detail = {"base_pass": clean and all(passed[:nb]), "n_base": nb, "n_plus": n - nb, "n_passed": sum(passed),
              "n_unscored": len(ref.missing), "sandbox_wall_s": round(run.wall_s, 3)}
    if run.load_error:
        detail["load_error"] = run.load_error
    return Score(clean and all(passed), flags=tuple(dict.fromkeys(flags)), detail=detail)
