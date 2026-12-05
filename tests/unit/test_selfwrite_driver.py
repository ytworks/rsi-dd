"""The host driver of E10: scripts/run_selfwrite.sh with a fake docker (which step runs in which
container, resume, stop rules, dry run) and `scripts/run_selfwrite.py next`, the question it asks.
No torch, no server: the steps themselves are covered by tests/unit/test_edit_script.py (train image)."""
import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from rsi.edit import api

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "run_selfwrite.py"
DRIVER = REPO / "scripts" / "run_selfwrite.sh"
URLS = "http://r0/v1,http://r1/v1"

FAKE_DOCKER = r'''#!/usr/bin/env bash
# Stands in for `docker`: `next` answers from a script, every other step is logged as
# "<profile> gpu=<TRAIN_GPUS> <step and its arguments>" and ends with the next scripted status.
state="$FAKE_DOCKER_STATE"
profile=""; args=("$@"); at=-1
for i in "${!args[@]}"; do
  if [[ "${args[$i]}" == --profile ]]; then profile="${args[$((i + 1))]}"; fi
  if [[ "${args[$i]}" == scripts/run_selfwrite.py ]]; then at=$i; fi
done
[[ $at -ge 0 ]] || { echo "fake docker: unexpected call: $*" >&2; exit 99; }
step=("${args[@]:$((at + 1))}")
if [[ "${step[0]}" == next ]]; then
  [[ "$profile" == dev ]] || exit 98
  line="$(head -n 1 "$state/next")"; sed -i 1d "$state/next"
  [[ -n "$line" ]] || { echo "fake docker: the script of next steps ran out" >&2; exit 97; }
  echo "$line"; exit 0
fi
echo "$profile gpu=${TRAIN_GPUS:--} ${step[*]}" >> "$state/calls"
rc="$(head -n 1 "$state/statuses")"; sed -i 1d "$state/statuses"
exit "${rc:-0}"
'''


def run_driver(tmp_path, nexts, *argv, statuses=(), **env):
    bindir, state = tmp_path / "bin", tmp_path / "state"
    bindir.mkdir(exist_ok=True)
    state.mkdir(exist_ok=True)
    docker = bindir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    (state / "next").write_text("".join(n + "\n" for n in nexts))
    (state / "statuses").write_text("".join(f"{s}\n" for s in statuses))
    (state / "calls").write_text("")
    base = {k: v for k, v in os.environ.items() if not k.startswith(("RSI_", "TRAIN_GPUS"))}
    p = subprocess.run(["bash", str(DRIVER), *argv], cwd=REPO, capture_output=True, text=True, timeout=120, check=False,
                       env={**base, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_DOCKER_STATE": str(state), **env})
    return p.returncode, (state / "calls").read_text().split("\n")[:-1], p.stderr


GEN0 = ["review 0", "extract 0", "propose 0", "build 0", "grade 0", "decide 0"]
SERVED = f"--run e --urls {URLS}"


def test_a_new_run_is_initialised_and_driven_until_the_loop_stops(tmp_path):
    rc, calls, err = run_driver(tmp_path, ["init 0", *GEN0, "review 1", "extract 1", "propose 1", "build 1",
                                           "grade 1", "decide 1", "stopped 2"],
                                "--run", "e", "--urls", URLS, "--train-gpu", "5", "--candidates", "4", "--max-rank", "16")
    assert rc == 0, err
    one = lambda g: [f"dev gpu=- review {SERVED}", "train gpu=5 extract --run e", f"dev gpu=- propose {SERVED}",
                     "train gpu=5 build --run e", f"dev gpu=- grade {SERVED}", "dev gpu=- decide --run e"]
    assert calls == ["dev gpu=- init --run e --k-candidates 4 --max-rank 16", *one(0), *one(1)]
    assert "the loop has stopped after 2 generation(s)" in err and "generation 1: grade" in err


def test_resume_goes_on_with_the_unfinished_step_and_checks_given_settings(tmp_path):
    # interrupted during build of generation 3; no setting options: `init` is not called again
    rc, calls, err = run_driver(tmp_path, ["build 3", "build 3", "grade 3", "decide 3", "stopped 4"],
                                "--run", "e", "--urls", URLS, "--concurrency", "32")
    assert rc == 0, err
    assert calls == ["train gpu=0 build --run e", f"dev gpu=- grade {SERVED} --concurrency 32", "dev gpu=- decide --run e"]
    # with setting options the run's fixed settings are checked first (`init` refuses different ones)
    rc, calls, err = run_driver(tmp_path, ["grade 0"], "--run", "e", "--urls", URLS, "--max-barren", "2",
                                "--init-arg", "--grade-per-template", "--init-arg", "60", statuses=[1])
    assert rc == 1 and calls == ["dev gpu=- init --run e --max-barren 2 --grade-per-template 60"], err
    # a loop that has already stopped: nothing runs
    rc, calls, err = run_driver(tmp_path, ["stopped 5", "stopped 5"], "--run", "e", "--urls", URLS)
    assert rc == 0 and calls == [] and "the loop has stopped after 5 generation(s)" in err


def test_limits_failures_and_a_step_that_does_not_complete(tmp_path):
    rc, calls, err = run_driver(tmp_path, ["review 0", *GEN0, "review 1"], "--run", "e", "--urls", URLS, "--generations", "1")
    assert rc == 0 and len(calls) == 6 and calls[-1] == "dev gpu=- decide --run e", err
    assert "1 generation(s) finished in this invocation" in err
    rc, calls, err = run_driver(tmp_path, ["propose 2", "propose 2", "build 2"], "--run", "e", "--urls", URLS, "--until", "build")
    assert rc == 0 and calls == [f"dev gpu=- propose {SERVED}", "train gpu=0 build --run e"], err
    assert "stopped after build of generation 2 as requested" in err
    # a failing step ends the driver with its status; nothing after it is started
    rc, calls, err = run_driver(tmp_path, ["extract 0", "extract 0"], "--run", "e", "--urls", URLS, statuses=[3])
    assert rc == 3 and calls == ["train gpu=0 extract --run e"] and "run the same command again to retry it" in err
    # a step that "succeeds" without moving the run on is an error, not an endless loop
    rc, calls, err = run_driver(tmp_path, ["grade 0", "grade 0", "grade 0"], "--run", "e", "--urls", URLS)
    assert rc == 1 and calls == [f"dev gpu=- grade {SERVED}"] and "ran without completing" in err


def test_dry_run_status_and_bad_arguments(tmp_path):
    rc, calls, err = run_driver(tmp_path, ["init 0"], "--run", "e", "--urls", URLS, "--train-gpu", "2", "--candidates", "8",
                                "--dry-run")
    dry = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert rc == 0 and calls == [] and len(dry) == 7, err
    assert "--profile dev run --rm -T dev python scripts/run_selfwrite.py init --run e --k-candidates 8" in dry[0]
    assert [ln.split("scripts/run_selfwrite.py ")[1].split()[0] for ln in dry[1:]] == [
        "review", "extract", "propose", "build", "grade", "decide"]
    assert ["--profile train" in ln for ln in dry[1:]] == [False, True, False, True, False, False]
    assert dry[1].replace("\\", "").endswith(f"review --run e --urls {URLS}")  # printed shell-quoted
    rc, calls, err = run_driver(tmp_path, ["build 4"], "--run", "e", "--urls", URLS, "--dry-run", "--until", "grade")
    dry = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert rc == 0 and [ln.split("scripts/run_selfwrite.py ")[1].split()[0] for ln in dry] == ["build", "grade"], err
    rc, calls, err = run_driver(tmp_path, [], "--run", "e", "--status")
    assert rc == 0 and calls == ["dev gpu=- status --run e"], err
    for bad in (["--urls", URLS], ["--run", "e"], ["--run", "../x", "--urls", URLS],
                ["--run", "e", "--urls", URLS, "--until", "train"], ["--run", "e", "--urls", URLS, "--generations", "0"],
                ["--run", "e", "--urls", URLS, "--train-gpu", "0,1"], ["--run", "e", "--urls", URLS, "--frobnicate"]):
        assert run_driver(tmp_path, [], *bad)[0] == 64, bad
    assert run_driver(tmp_path, ["what 0"], "--run", "e", "--urls", URLS)[0] == 1  # an answer it cannot read


# ------------------------------------------------------------------ `run_selfwrite.py next`

@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_selfwrite", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "run_selfwrite", mod)  # dataclasses look their module up while it is defined
    monkeypatch.setenv("RSI_CODE_VERSION", "test")
    spec.loader.exec_module(mod)
    return mod


def test_next_reads_the_step_from_what_is_on_disk(script, tmp_path, capsys):
    common = ["--run", "t1", "--data-root", str(tmp_path)]
    run_dir = tmp_path / "selfwrite" / "t1"

    def nxt():
        capsys.readouterr()
        assert script.main(["next", *common]) == 0
        return capsys.readouterr().out.strip()

    def cand(status, proposed=True):
        return {"candidate_id": "c", "index": 0, "status": status, "raw_output_path": "raw.txt" if proposed else None}

    def record(gen, **fields):
        d = run_dir / f"gen_{gen:03d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "record.json").write_text(json.dumps({"gen": gen, "prepared": None, "candidates": [], "decision": None,
                                                   **fields}))

    assert nxt() == "init 0"
    assert script.main(["init", *common, "--k-candidates", "2"]) == 0
    assert nxt() == "review 0"
    g0 = run_dir / "gen_000"
    g0.mkdir()
    (g0 / "review.jsonl").write_text("{}\n")
    assert nxt() == "extract 0"
    (g0 / "inputs").mkdir()
    (g0 / "inputs" / api.MANIFEST_NAME).write_text("{}")
    assert nxt() == "propose 0"                                           # no record yet
    record(0, prepared={"inputs_dir": "x"}, candidates=[cand("pending"), cand("pending", proposed=False)])
    assert nxt() == "propose 0"                                           # a reply is still missing
    record(0, prepared={"inputs_dir": "x"}, candidates=[cand("pending"), cand("no_program")])
    assert nxt() == "build 0"
    record(0, prepared={"inputs_dir": "x"}, candidates=[cand("built"), cand("graded"), cand("no_program")])
    assert nxt() == "grade 0"
    record(0, prepared={"inputs_dir": "x"}, candidates=[cand("graded"), cand("duplicate"), cand("failed")])
    assert nxt() == "decide 0"
    # decided, but the process died before the run state moved on: `decide` finishes the job
    record(0, prepared={"inputs_dir": "x"}, candidates=[cand("graded")], decision={"accepted": None})
    assert nxt() == "decide 0"
    state = {"next_gen": 1, "parent": {"adapter_dir": None, "sha256": None, "candidate_id": None, "serve": None},
             "barren": 1, "stopped": False, "stop_reason": "", "accepted": []}
    (run_dir / "state.json").write_text(json.dumps(state))
    assert nxt() == "review 1"
    (run_dir / "state.json").write_text(json.dumps({**state, "stopped": True, "stop_reason": "1 generations in a row"}))
    capsys.readouterr()
    assert script.main(["next", *common]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "stopped 1" and "1 generations in a row" in out.err
