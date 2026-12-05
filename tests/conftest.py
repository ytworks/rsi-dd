"""Shared test configuration.

Isolation from the machine the tests run on. In the containers `RSI_DATA_ROOT` points at the
real data root, under which the fetched benchmarks (`bench/`) and the evaluation box
(`evalbox/`) live. Code that looks either up by default (the benchmark near-duplicate filter
of SELECT, the count it leaves in the box's drop directory) must not find the real ones from
a test: every test starts with `RSI_BENCH_ROOT` and `RSI_EVAL_HOME` pointing at paths that do
not exist. A test that needs a bench root or an eval home sets its own, as before.

Parallel runs (`make test`, pytest-xdist). Tests get their directories from `tmp_path`, which
is per worker, and no test binds a fixed port, so the distribution is by file (`--dist
loadfile`, set in the Makefile): the tests of one module stay in one worker, in their written
order, which keeps module-level state (registered task families and benchmarks, caches) as it
is in a serial run. Modules that start many sandboxes at once on their own are kept in ONE
worker (`SERIAL_GROUP`): each of their tests spawns up to a few dozen bubblewrap processes
with memory and pid limits, and several of them side by side make the others' wall-clock
limits fire.
"""
from __future__ import annotations

import pytest

# Modules whose tests must not run next to each other: all of them go to the same xdist worker.
# With `--dist loadfile` every other module is a group of its own.
SERIAL_GROUP = "sandbox-heavy"
SERIAL_MODULES: frozenset[str] = frozenset()


@pytest.fixture(autouse=True)
def _no_real_stores(monkeypatch, tmp_path_factory):
    base = tmp_path_factory.getbasetemp()
    monkeypatch.setenv("RSI_BENCH_ROOT", str(base / "no-bench-root"))
    monkeypatch.setenv("RSI_EVAL_HOME", str(base / "no-eval-home"))


def pytest_collection_modifyitems(config, items):
    """Under xdist with `--dist loadfile` / `loadgroup`, send the modules of `SERIAL_MODULES` to one worker."""
    if not SERIAL_MODULES or not config.pluginmanager.hasplugin("xdist"):
        return
    for item in items:
        if item.path.name in SERIAL_MODULES:
            item.add_marker(pytest.mark.xdist_group(SERIAL_GROUP))
