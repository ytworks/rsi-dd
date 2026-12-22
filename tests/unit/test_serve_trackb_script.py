"""scripts/serve_trackb.sh verify / ensure against a fake `docker` and `curl` on PATH: what is restarted
when the attestation (rsi/serve/passcheck.py, faked here by its exit status and "restart" lines) says a
replica serves another pass count, and that nothing may start when the switch does not verify."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
S = "1=http://127.0.0.1:8010/v1,http://127.0.0.1:8011/v1"
T5 = "5=http://127.0.0.1:8012/v1"

FAKE_DOCKER = r"""#!/usr/bin/env bash
# fake docker: logs what it is asked to do; `compose ... run ... rsi.serve.passcheck` answers from the
# next file $FAKE_DIR/attest.<n> (first line: exit status, then stdout)
echo "docker $*" >> "$FAKE_DIR/calls"
all="$*"
case " $all " in
  *" rsi.serve.passcheck "*)
    cat > /dev/null
    n=$(( $(cat "$FAKE_DIR/n" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$FAKE_DIR/n"
    f="$FAKE_DIR/attest.$n"; rc=$(head -n 1 "$f"); tail -n +2 "$f"; exit "$rc" ;;
  *" up -d "*) echo "up TRACKB_STUDENT_PASSES=$TRACKB_STUDENT_PASSES TRACKB_TEACHER_PASSES=$TRACKB_TEACHER_PASSES" \
                 "${all##* -d }" >> "$FAKE_DIR/actions" ;;
  *" rm --stop --force "*) echo "rm ${all##*--force }" >> "$FAKE_DIR/actions" ;;
  *" --profile serve ps "*) ;;
  " ps -q ") echo c1; echo c2 ;;
  *" ps -q "*) echo cid ;;
  *" inspect -f "*) echo true ;;
  *" inspect "*) echo "[]" ;;
esac
"""
FAKE_CURL = """#!/usr/bin/env bash
case "$*" in *"/v1/models"*) echo '{"data": [{"id": "thinkingmachines/TML-d24-varloop-research"}]}' ;; esac
exit 0
"""


@pytest.fixture
def fake(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)

    def run(*args, attests=()):
        for i, (rc, out) in enumerate(attests, 1):
            (tmp_path / f"attest.{i}").write_text(f"{rc}\n{out}")
        for f in ("n", "calls", "actions"):
            (tmp_path / f).unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TRACKB_", "INFER_", "TRAIN_GPU"))}
        env.update(PATH=f"{bin_dir}:{env['PATH']}", FAKE_DIR=str(tmp_path), INFER_GPUS="0,1,2", TRAIN_GPU="3")
        p = subprocess.run(["bash", str(REPO / "scripts" / "serve_trackb.sh"), *args], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=120)
        actions = (tmp_path / "actions").read_text().splitlines() if (tmp_path / "actions").exists() else []
        n = int((tmp_path / "n").read_text()) if (tmp_path / "n").exists() else 0
        return p, actions, n

    return run


def test_ensure_restarts_only_what_serves_another_count_and_verifies_again(fake):
    p, actions, n = fake("ensure", "--teacher-passes", "5", "--expect", S, "--expect", T5,
                         attests=[(1, "restart 5 http://127.0.0.1:8012/v1\n"), (0, "")])
    assert p.returncode == 0, p.stderr
    assert actions == ["rm vllm-b-t0", "up TRACKB_STUDENT_PASSES=1 TRACKB_TEACHER_PASSES=5 vllm-b-t0"] and n == 2
    assert "switched and verified" in p.stderr


def test_ensure_does_nothing_when_the_replicas_already_serve_the_counts(fake):
    p, actions, n = fake("ensure", "--teacher-passes", "3", attests=[(0, "")])
    assert p.returncode == 0 and actions == [] and n == 1 and "nothing to switch" in p.stderr


def test_nothing_may_start_when_the_switch_does_not_verify(fake):
    p, actions, n = fake("ensure", "--teacher-passes", "5", "--expect", S, "--expect", T5,
                         attests=[(1, "restart 5 http://127.0.0.1:8012/v1\n"), (1, "")])
    assert p.returncode == 1 and n == 2 and "still do not verifiably serve" in p.stderr
    # a student port asked to serve another count than this switch starts there: refused, nothing restarted
    p, actions, n = fake("ensure", "--teacher-passes", "5", "--expect", "3=http://127.0.0.1:8010/v1",
                         attests=[(1, "restart 3 http://127.0.0.1:8010/v1\n")])
    assert p.returncode == 64 and actions == [] and "this switch starts vllm-b-s0 at 1" in p.stderr
    # a mismatch no restart can fix (the probe, not the start arguments): refused
    p, actions, n = fake("ensure", "--teacher-passes", "3", attests=[(1, "")])
    assert p.returncode == 1 and actions == [] and "would not change that" in p.stderr
    # a replica of no GPU in the lists
    p, actions, n = fake("ensure", "--teacher-passes", "3", "--expect", "3=http://127.0.0.1:8013/v1",
                         attests=[(1, "restart 3 http://127.0.0.1:8013/v1\n")])
    assert p.returncode == 64 and actions == [] and "vllm-b-t1 has no GPU" in p.stderr


def test_verify_refuses_and_up_attests_what_it_started(fake):
    p, actions, n = fake("verify", "--expect", T5, attests=[(1, "restart 5 http://127.0.0.1:8012/v1\n")])
    assert p.returncode == 1 and actions == [] and "do not verifiably serve" in p.stderr
    p, actions, n = fake("up", attests=[(0, "")])
    assert p.returncode == 0 and n == 1 and actions == ["up TRACKB_STUDENT_PASSES=1 TRACKB_TEACHER_PASSES=3 "
                                                        "vllm-b-s0 vllm-b-s1 vllm-b-t0"]
    p, actions, n = fake("up", "--teacher-passes", "5", attests=[(1, "")])
    assert p.returncode == 1 and "came up but do not verifiably serve" in p.stderr
