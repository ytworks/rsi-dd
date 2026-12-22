"""Shared test configuration.

Isolation from the machine the tests run on. In the containers `RSI_DATA_ROOT` points at the
real data root, under which the fetched benchmarks (`bench/`) and the evaluation box
(`evalbox/`) live. Code that looks either up by default (the benchmark near-duplicate filter
of SELECT, the count it leaves in the box's drop directory) must not find the real ones from
a test: every test starts with `RSI_BENCH_ROOT` and `RSI_EVAL_HOME` pointing at paths that do
not exist. A test that needs a bench root or an eval home sets its own, as before.

Parallel runs (`make test`: pytest-xdist, `--dist loadfile`). Tests get their directories from
`tmp_path`, which is per worker, and no test binds a fixed port, so the work is distributed by
file: the tests of one module stay in one worker, in their written order, which keeps
module-level state (registered task families and benchmarks, caches) as it is in a serial run.

The modules of `SERIAL_MODULES` run alone: while one of them runs, no test of any other module
runs in any worker. Their tests look at the whole machine (every process whose command line
is that of a sandbox, to show that none outlives its run), so another worker's sandbox would
fail them. Under xdist every other module holds a shared lock while it runs, and such a module
holds the exclusive one (the wait for it is the setup time of its first test). With `--dist
loadfile` they are also one work unit together, handed out last, so they run one after
another in one worker once everything else has been handed out. Without xdist
(`make test-serial`) none of this applies.
"""
from __future__ import annotations

import fcntl
import os
from pathlib import PurePath

import pytest

# Test modules (file names) that must not run while anything else runs; see the docstring.
SERIAL_MODULES: frozenset[str] = frozenset({
    "test_redteam_sandbox.py",  # no sandbox process left behind (fork bomb, wall limit, daemonised child)
    "test_redteam_edit.py",     # the same for the weight-edit runner's sandbox
})
SERIAL_GROUP = "serial-modules"  # the xdist work unit they form together
LOCK_FILE = "serial-modules.lock"


@pytest.fixture(autouse=True)
def _no_real_stores(monkeypatch, tmp_path_factory):
    base = tmp_path_factory.getbasetemp()
    monkeypatch.setenv("RSI_BENCH_ROOT", str(base / "no-bench-root"))
    monkeypatch.setenv("RSI_EVAL_HOME", str(base / "no-eval-home"))
    # the replicas' shared GPU clocks (rsi/serve/meter.py) of a test's clients: not the real data root's
    monkeypatch.setenv("RSI_REPLICA_METER_DIR", str(tmp_path_factory.mktemp("replica-meter")))


# ------------------------------------------------------------------ parallel runs

def _serial(path: PurePath | str) -> bool:
    return PurePath(path).name in SERIAL_MODULES


def _locked(tmp_path_factory, mode: int):
    """An open file of the run's lock, locked with `mode`; None outside an xdist worker. The
    workers of one run share the parent of their base temporary directories."""
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        return None
    fd = os.open(tmp_path_factory.getbasetemp().parent / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, mode)
    return fd


def _unlock(fd: int | None) -> None:
    if fd is not None:
        os.close(fd)  # closing the last descriptor of the open file releases its lock


@pytest.fixture(autouse=True, scope="module")
def _serial_modules_run_alone(request, tmp_path_factory):
    """Exclusive lock for a module of `SERIAL_MODULES`, shared lock for every other one, from the
    module's first setup (its module-scoped fixtures included) to its last teardown."""
    fd = _locked(tmp_path_factory, fcntl.LOCK_EX if _serial(request.path) else fcntl.LOCK_SH)
    yield
    _unlock(fd)


def unit_of_work(nodeid: str) -> str:
    """The xdist work unit of a test under `--dist loadfile`: its file, or `SERIAL_GROUP`."""
    path = nodeid.split("::", 1)[0]
    return SERIAL_GROUP if _serial(path) else path


@pytest.hookimpl(tryfirst=True, optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """`--dist loadfile`, with the modules of `SERIAL_MODULES` as one work unit that is handed out last."""
    if config.getvalue("dist") != "loadfile" or not SERIAL_MODULES:
        return None
    from xdist.scheduler import LoadFileScheduling

    class Scheduling(LoadFileScheduling):
        def _split_scope(self, nodeid: str) -> str:
            return unit_of_work(nodeid)

        def _assign_work_unit(self, node) -> None:
            if len(self.workqueue) > 1 and next(iter(self.workqueue)) == SERIAL_GROUP:
                self.workqueue.move_to_end(SERIAL_GROUP)
            super()._assign_work_unit(node)

    return Scheduling(config, log)
