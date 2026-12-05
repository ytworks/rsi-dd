"""Public-benchmark adapters (docs/PLAN.md §7).

Each benchmark is a module with ``load(root, ...) -> list[BenchItem]`` and
``score(item, attempt_text) -> Score``; ``BENCHMARKS`` is the registry used by
``runner.evaluate_bench`` and ``scripts/run_public_bench.py``. Data lives under
``bench_root()`` (``/data/bench/<name>/``) and is put there by
``scripts/fetch_benchmarks.py``. Public results are a veto in the promotion
decision, never its main evidence (PLAN §4.9-5).

The owner's own benchmarks are first-class entries of the same registry and need
none of the bundled data: see ``plugins`` (registration, spec files, Python
plug-ins), ``formats`` (the no-code formats), ``roles`` (steer / gate / sealed)
and ``target`` (how such a benchmark steers the curriculum and gates promotion
without its items becoming training data); docs/BENCHMARKS.md is the guide.
"""
from __future__ import annotations

import os as _os

from rsi.eval.benchmarks import aime, arc_agi2, evalplus, gpqa, livecodebench
from rsi.eval.benchmarks.base import HALVES, BenchItem, Benchmark, Score, bench_root, half_of, select_half

SMALL_STRATUM = "small_public"  # AIME, ARC-AGI-2 and GPQA are pooled into one stratum (PLAN §4.9-5)

BENCHMARKS: dict[str, Benchmark] = {b.name: b for b in (
    Benchmark(evalplus.HUMANEVAL, evalplus.HUMANEVAL, evalplus.load_humaneval_plus, evalplus.score, uses_sandbox=True),
    Benchmark(evalplus.MBPP, evalplus.MBPP, evalplus.load_mbpp_plus, evalplus.score, uses_sandbox=True),
    Benchmark(livecodebench.NAME, livecodebench.NAME, livecodebench.load, livecodebench.score, uses_sandbox=True),
    Benchmark(aime.name_for(2024), aime.name_for(2024), aime.load_2024, aime.score, stratum=SMALL_STRATUM),
    Benchmark(aime.name_for(2025), aime.name_for(2025), aime.load_2025, aime.score, stratum=SMALL_STRATUM),
    Benchmark(gpqa.NAME, gpqa.NAME, gpqa.load, gpqa.score, stratum=SMALL_STRATUM),
    Benchmark(arc_agi2.NAME, arc_agi2.NAME, arc_agi2.load, arc_agi2.score, stratum=SMALL_STRATUM,
              index_by_cluster=True),
)}

BUNDLED: frozenset[str] = frozenset(BENCHMARKS)  # the adapters above; every other entry is a user benchmark

# User benchmarks (docs/BENCHMARKS.md) join BENCHMARKS through `register`: from a spec file, from the data
# root (scripts/add_benchmark.py) or from a Python module. Imported here, after BENCHMARKS and BUNDLED exist.
from rsi.eval.benchmarks import plugins as _plugins
from rsi.eval.benchmarks.base import ROLES
from rsi.eval.benchmarks.plugins import register, unregister

__all__ = ["BENCHMARKS", "BUNDLED", "HALVES", "ROLES", "SMALL_STRATUM", "BenchItem", "Benchmark", "Score",
           "bench_root", "half_of", "register", "select_half", "unregister"]

if _os.environ.get(_plugins.ENV_VAR):  # opt-in: plug-ins named in RSI_BENCHMARK_PLUGINS register themselves
    _plugins.load_env()
