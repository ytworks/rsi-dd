"""Harness that runs one edit program. Inside the sandbox this file is `/sandbox/main.py`
and is started as `main.py THREADS MAX_OUTPUT_BYTES`.

It caps the BLAS / OpenMP thread pools (the sandbox limits the number of tasks), runs
`/sandbox/program.py` as `__main__`, then writes whatever the program registered with
`edit_api.add_update` to the output container. Exit status: 0 = container written,
1 = the program raised, 3 = the program exited with a non-zero status, 4 = the
updates could not be written. A convenience only, not a security boundary.
"""
import os
import sys

_threads, _max_bytes = sys.argv[1], int(sys.argv[2])
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = _threads
sys.path.insert(0, "/sandbox")
sys.argv = ["program.py"]

import runpy
import traceback

import edit_api

try:
    runpy.run_path("/sandbox/program.py", run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        print(f"edit program exited with status {e.code!r}", file=sys.stderr)
        sys.exit(3)
except BaseException:  # noqa: BLE001 - report whatever the program raised
    traceback.print_exc()
    sys.exit(1)

try:
    sys.stdout.flush()
    n = edit_api._finish(_max_bytes)
except Exception:  # noqa: BLE001
    traceback.print_exc()
    sys.exit(4)
print(f"[edit_api] wrote updates for {n} module(s)", file=sys.stderr)
