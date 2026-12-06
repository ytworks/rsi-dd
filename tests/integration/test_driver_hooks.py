"""scripts/run_generation.sh with a fake docker: the evaluation-isolation hook before step 3, the
train container's stages (TEACH in step 1 for Track B's LoopCD, TRAIN otherwise), and the dry run.
The hand-over loop itself is covered by tests/integration/test_pipeline_rounds.py."""
import os
import stat
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

FAKE_DOCKER = r'''#!/usr/bin/env bash
# Stands in for `docker`. Logs one line per call, "<profile> <what> <detail>", and plays back
# scripted answers: the generation's phase, the exit statuses of `rsi run`, whether the run's
# configuration has eval.isolation.enabled, and the exit status of the eval box.
state="$FAKE_DOCKER_STATE"
profile=""; args=("$@"); only="-"; container="-"; until_arg="-"; urls="-"; extra=""
for i in "${!args[@]}"; do
  case "${args[$i]}" in
    --profile) profile="${args[$((i + 1))]}" ;;
    RSI_ONLY_STATES=*) only="${args[$i]#RSI_ONLY_STATES=}" ;;
    RSI_CONTAINER=*) container="${args[$i]#RSI_CONTAINER=}" ;;
    RSI_REPLICA_URLS=*) urls="${args[$i]#RSI_REPLICA_URLS=}" ;;
    RSI_TRACKB_TEACHER_URLS=*|RSI_TRACKB_CONFIG=*) extra+=" ${args[$i]}" ;;
    --until) until_arg="${args[$((i + 1))]}" ;;
  esac
done
case " $* " in
  *" rsi.pipeline.runconfig "*) exit 0 ;;
  *" rsi.pipeline.build "*) head -n 1 "$state/phases"; sed -i 1d "$state/phases"; exit 0 ;;
  *" rsi.pipeline.evaluate "*)
    case " $* " in
      *" enabled "*) echo "$profile evaluate enabled" >> "$state/calls"; exit "$(cat "$state/isolation")" ;;
      *" request "*) echo "$profile evaluate request urls=$urls" >> "$state/calls"; exit 0 ;;
      *" box "*) echo "$profile evaluate box" >> "$state/calls"; exit "$(cat "$state/box")" ;;
      *" apply "*) echo "$profile evaluate apply only=$only" >> "$state/calls"; exit 0 ;;
    esac ;;
  *" rsi.cli "*)
    echo "$profile rsi container=$container only=$only until=$until_arg gpu=${TRAIN_GPUS:--}$extra" >> "$state/calls"
    rc="$(head -n 1 "$state/statuses")"; sed -i 1d "$state/statuses"
    exit "${rc:-0}" ;;
esac
echo "fake docker: unexpected call: $*" >&2; exit 99
'''
ALL = "ANALYZE,PROPOSE,STUDENT,TEACH,VERIFY,SELECT,TRAIN,BUILD,EVAL,PROMOTE,META"


def run_driver(tmp_path, phases, statuses, *argv, isolation=False, box=0, **env):
    """(exit status, the calls the driver made, stderr). `isolation`: what the run's configuration says."""
    bindir, state, data = tmp_path / "bin", tmp_path / "state", tmp_path / "dataroot"
    for d in (bindir, state, data / "evalbox" / "private"):
        d.mkdir(parents=True, exist_ok=True)
    docker = bindir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    (state / "phases").write_text("".join(p + "\n" for p in phases))
    (state / "statuses").write_text("".join(f"{s}\n" for s in statuses))
    (state / "isolation").write_text("0" if isolation else "1")  # `evaluate enabled` exits 0 iff it is on
    (state / "box").write_text(str(box))
    (state / "calls").write_text("")
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("RSI_", "TRAIN_GPU", "INFER_GPUS", "EVAL_GPUS"))}
    # the training GPU is pinned here (the driver's own default comes from the GPU layout in .env, which
    # the developer may have changed); a test that wants the layout's value passes RSI_TRAIN_GPU=None
    merged = {**base, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_DOCKER_STATE": str(state),
              "RSI_DATA_ROOT": str(data), "RSI_TRAIN_GPU": "0", **env}
    p = subprocess.run(
        ["bash", str(REPO / "scripts" / "run_generation.sh"), "--gen", "3", "--run", "t", *argv], cwd=REPO,
        env={k: v for k, v in merged.items() if v is not None},
        capture_output=True, text=True, timeout=120, check=False)
    return p.returncode, (state / "calls").read_text().split("\n")[:-1], p.stderr


def rsi(profile, until="-", only=None, gpu="-", extra=""):
    only = only or (ALL if profile == "dev" else "TRAIN")
    return f"{profile} rsi container={profile} only={only} until={until} gpu={gpu}{extra}"


def test_isolation_off_changes_nothing_but_one_question(tmp_path):
    rc, calls, err = run_driver(tmp_path, ["pre", "train"], [0, 0, 0])
    assert rc == 0, err
    assert calls == [rsi("dev", "SELECT"), rsi("train", "TRAIN", gpu="0"), "dev evaluate enabled", rsi("dev")]
    assert "eval.isolation.enabled is off for run 't': nothing to do" in err
    # a run that stops before EVAL does not even ask
    rc, calls, err = run_driver(tmp_path, ["eval"], [0], "--until", "BUILD")
    assert rc == 0 and calls == [rsi("dev", "BUILD")], err
    rc, calls, err = run_driver(tmp_path, ["pre", "train"], [0, 0], "--until", "TRAIN")
    assert rc == 0 and calls == [rsi("dev", "SELECT"), rsi("train", "TRAIN", gpu="0")], err


def test_isolation_on_runs_the_gate_in_the_eval_box_before_step_three(tmp_path):
    rc, calls, err = run_driver(tmp_path, ["eval"], [0, 0], "--urls", "http://h:1/v1", isolation=True)
    assert rc == 0, err
    assert calls == [
        "dev evaluate enabled",
        "dev rsi container=- only=BUILD until=BUILD gpu=-",   # scripts/eval_isolation.sh: BUILD only
        "dev evaluate request urls=http://h:1/v1",
        "evalbox evaluate box",                                # the gate is drawn and judged in the box
        "dev evaluate apply only=EVAL,PROMOTE",                # EVAL + PROMOTE from its report
        rsi("dev"),                                            # step 3 goes on with META
    ]
    assert err.index("evaluation isolation: scripts/eval_isolation.sh run --gen 3 --run t --urls http://h:1/v1") \
        < err.index("step 3: BUILD..META")
    # --until EVAL / PROMOTE: the box is still the only place that evaluates
    rc, calls, err = run_driver(tmp_path, ["eval"], [0, 0], "--until", "PROMOTE", isolation=True)
    assert rc == 0 and calls[3] == "evalbox evaluate box" and calls[-1] == rsi("dev", "PROMOTE"), err
    assert calls[2] == "dev evaluate request urls="  # without --urls: the replicas of the configuration
    # a refusal of the box stops the driver with its status: step 3 is not started
    rc, calls, err = run_driver(tmp_path, ["eval"], [0, 0], isolation=True, box=2)
    assert rc == 2 and calls[-1] == "evalbox evaluate box", err
    assert "the isolated evaluation of generation 3 ended with status 2" in err
    # a stage that is in the middle of a hand-over is finished first; the hook waits for the next invocation
    rc, calls, err = run_driver(tmp_path, ["eval:train"], [75, 0], isolation=True)
    assert rc == 0 and calls == [rsi("train", gpu="0"), rsi("dev")], err


def test_dry_run_prints_the_isolated_evaluation(tmp_path):
    rc, calls, err = run_driver(tmp_path, ["eval"], [], "--dry-run", isolation=True)
    assert rc == 0, err
    assert calls == ["dev evaluate enabled"]  # the configuration is read, nothing is run
    dry = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert [("evalbox" in ln, ln.split(" python -m ")[1].split(" --config")[0].split()[0]) for ln in dry] == [
        (False, "rsi.cli"), (False, "rsi.cli"),              # step 2 (TRAIN) of the driver's dry run, BUILD of the box script
        (False, "rsi.pipeline.evaluate"), (True, "rsi.pipeline.evaluate"), (False, "rsi.pipeline.evaluate"),
        (False, "rsi.cli")]                                   # step 3
    assert "RSI_ONLY_STATES=BUILD" in dry[1] and "--request /data/pipeline/t/evalbox/requests/gen_0003.json" in dry[3]
    assert " apply --gen 3" in dry[4] and dry[5].endswith("run --gen 3")
    # isolation off: the dry run is what it was
    rc, calls, err = run_driver(tmp_path, ["eval"], [], "--dry-run")
    dry = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert rc == 0 and len(dry) == 2 and all("rsi.cli" in ln for ln in dry), err
    assert "-e RSI_CONTAINER=train -e RSI_ONLY_STATES=TRAIN train python -m rsi.cli" in dry[0]


def test_allow_drift_reaches_every_state_machine_run(tmp_path):
    rc, calls, err = run_driver(tmp_path, ["eval"], [], "--dry-run", "--allow-drift", isolation=True)
    assert rc == 0, err
    dry = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert [" --allow-drift" in ln for ln in dry] == [True, True, False, False, True, True]  # TRAIN, BUILD, apply, step 3
    assert "evaluation isolation: scripts/eval_isolation.sh run --gen 3 --run t --dry-run --allow-drift" in err


def test_track_b_teach_may_continue_in_the_train_container_during_step_one_only(tmp_path):
    # TEACH hands over for LoopCD (75), the train container hands back (75), then SELECT is reached
    rc, calls, err = run_driver(tmp_path, ["pre", "train"], [75, 75, 0, 0, 0], "--config", "configs/track_b.yaml",
                                "--train-gpu", "6", RSI_TRACKB_TEACHER_URLS="http://t:1/v1")
    assert rc == 0, err
    x = " RSI_TRACKB_TEACHER_URLS=http://t:1/v1"
    assert calls == [
        rsi("dev", "SELECT", extra=x),
        rsi("train", "SELECT", only="TEACH", gpu="6", extra=x),   # LoopCD generation on the training GPU
        rsi("dev", "SELECT", extra=x),
        rsi("train", "TRAIN", gpu="6", extra=x),                  # step 2: the train container runs TRAIN only
        "dev evaluate enabled",
        rsi("dev", extra=x),
    ]
    # a driver that was interrupted while TEACH waited for the train container resumes there
    rc, calls, err = run_driver(tmp_path, ["pre:train", "pre"], [75, 0], "--until", "VERIFY")
    assert rc == 0 and calls == [rsi("train", "VERIFY", only="TEACH", gpu="0"), rsi("dev", "VERIFY")], err


def test_the_training_gpu_defaults_to_the_layouts_train_gpu(tmp_path):
    """Called directly, without --train-gpu or $RSI_TRAIN_GPU, the driver trains on TRAIN_GPU of the GPU
    layout (scripts/runs/layout.sh; the environment wins over .env), never on a replica's GPU 0."""
    rc, calls, err = run_driver(tmp_path, ["pre", "train"], [0, 0, 0], RSI_TRAIN_GPU=None,
                                INFER_GPUS="0,1,2", TRAIN_GPU="3")
    assert rc == 0, err
    assert rsi("train", until="TRAIN", gpu="3") in calls
