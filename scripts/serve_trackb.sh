#!/usr/bin/env bash
# Start / stop the Track B replicas: vLLM servers of the variable-loop checkpoint at FIXED pass
# counts (vLLM takes the count at server start, --hf-overrides). The student pass count and the
# teacher pass count are served by separate replicas (docker/compose.yaml, profile "trackb"):
#
#   service     host port   pass count
#   vllm-b-s0   8010        student (default 1)
#   vllm-b-s1   8011        student
#   vllm-b-t0   8012        teacher (default 3)
#   vllm-b-t1   8013        teacher
#
# GPUs: TRACKB_STUDENT_GPUS / TRACKB_TEACHER_GPUS (environment or .env), else the inference GPUs of
# the GPU layout (INFER_GPUS in .env, scripts/runs/layout.sh) without TRAIN_GPU, split in two: the
# first half (at most 2) for the student group, the rest (at most 2) for the teacher group. With the
# default layout of RTX PRO 6000 x 4 (INFER_GPUS=0,1,2, TRAIN_GPU=3) that is student 0,1 and teacher
# 2: the Track A replicas must be stopped first (make stop) and GPU 3 stays free for training. On the
# 8-GPU machine set TRACKB_STUDENT_GPUS=4,5 and TRACKB_TEACHER_GPUS=6,7 to run Track B next to
# Track A (and a TRAIN_GPU outside 4-7, or fewer Track B replicas).
#
# All of them accept adapters at run time (POST /v1/load_lora_adapter), like vllm0..3. The ports
# are bound to 127.0.0.1 only: that management API has no authentication.
#
# Usage: scripts/serve_trackb.sh up|down|status|verify|ensure [options]
#   up        start the replicas of the listed GPUs, wait until they are healthy, then attest them
#             (verify below)
#   down      stop and remove the Track B replicas (only the services named above)
#   status    container state, health and served models of each replica
#   verify    attest that the running replicas serve their pass counts, from the servers themselves
#             (rsi/serve/passcheck.py, in the dev container): the `--hf-overrides` loop_num_passes in
#             the start arguments of the container behind each URL's port (docker inspect), and a
#             probe whose log-probabilities depend on the pass count. Writes the attestation
#             <data root>/trackb/serving.json that the stages check (and probe again) before they
#             compute on a group. Exit 1 when a replica does not serve its count, nothing is written.
#   ensure    verify; when a replica of this script's services was started with another count (or
#             is not running), restart those services at the count asked for (--student-passes /
#             --teacher-passes, on the GPUs of the lists below), wait, and verify again. Exit 1 when
#             the replicas still do not serve the counts. `rsi experiment` plans this before every
#             Track B arm (E1, E5), so a run never computes on replicas of another count.
#  options (environment variable in brackets):
#   --student-gpus LIST   GPU indices of the student-pass replicas, one replica per GPU, at most 2
#                         [TRACKB_STUDENT_GPUS, default: see GPUs above]; "none" starts no student replica
#   --teacher-gpus LIST   the same for the teacher-pass replicas [TRACKB_TEACHER_GPUS]
#   --student-passes N    [TRACKB_STUDENT_PASSES, default 1]
#   --teacher-passes N    [TRACKB_TEACHER_PASSES, default 3]
#   --model ID            [RSI_VARLOOP_MODEL, default thinkingmachines/TML-d24-varloop-research]
#   --expect P=URL[,URL]  verify / ensure: a replica group the run will use, P passes at these URLs;
#                         repeatable (default: the groups of the GPU lists, student URLs at
#                         --student-passes and teacher URLs at --teacher-passes)
#   --no-wait             up: do not wait for the health checks (and attest nothing)
#   --dry-run             print the docker commands instead of running them
#
# The pass counts and URLs must match configs/track_b.yaml (track_b.replica_groups); `up` prints
# the section that matches what it started, and the variables that point a run at these replicas
# without editing that file: RSI_REPLICA_URLS = the student group (it also replaces the Track A
# replicas a shell may have exported from the layout), RSI_TRACKB_TEACHER_URLS = the teacher group
# (needed when it is not 8012 and 8013). Start-up takes about 8 minutes per replica.
set -euo pipefail

cd "$(dirname "$0")/.."

CMD="${1:-}"; [[ $# -gt 0 ]] && shift
# shellcheck source=runs/layout.sh
source scripts/runs/layout.sh
layout_load
# default split of the layout's inference GPUs other than TRAIN_GPU: student = the first half (at most
# 2), teacher = the rest (at most 2)
free=(); for g in "${LAYOUT_INFER[@]}"; do if [[ "$g" != "$LAYOUT_TRAIN" ]]; then free+=("$g"); fi; done
n_student=$(( (${#free[@]} + 1) / 2 )); [[ $n_student -le 2 ]] || n_student=2
def_student="$(IFS=,; echo "${free[*]:0:n_student}")"
def_teacher="$(IFS=,; echo "${free[*]:n_student:2}")"
STUDENT_GPUS="$(layout_get TRACKB_STUDENT_GPUS "${def_student:-none}")"
TEACHER_GPUS="$(layout_get TRACKB_TEACHER_GPUS "${def_teacher:-none}")"
STUDENT_PASSES="${TRACKB_STUDENT_PASSES:-1}"
TEACHER_PASSES="${TRACKB_TEACHER_PASSES:-3}"
MODEL="${RSI_VARLOOP_MODEL:-thinkingmachines/TML-d24-varloop-research}"
WAIT=1
DRY=0
EXPECT=()  # verify / ensure: P=URL[,URL] groups

die() { echo "serve_trackb: $*" >&2; exit 64; }
need() { [[ $# -ge 2 ]] || die "$1 needs a value"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --student-gpus) need "$@"; STUDENT_GPUS="$2"; shift 2 ;;
    --teacher-gpus) need "$@"; TEACHER_GPUS="$2"; shift 2 ;;
    --student-passes) need "$@"; STUDENT_PASSES="$2"; shift 2 ;;
    --teacher-passes) need "$@"; TEACHER_PASSES="$2"; shift 2 ;;
    --model) need "$@"; MODEL="$2"; shift 2 ;;
    --expect) need "$@"
              [[ "$2" =~ ^[1-5]=https?://[^,]+(,https?://[^,]+)*$ ]] || die "--expect needs P=URL[,URL], got '$2'"
              EXPECT+=("$2"); shift 2 ;;
    --no-wait) WAIT=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done

case "$CMD" in
  up|down|status|verify|ensure) ;;
  -h|--help|help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
  *) die "usage: scripts/serve_trackb.sh up|down|status|verify|ensure [options] (--help)" ;;
esac
for v in STUDENT_GPUS TEACHER_GPUS; do
  [[ "${!v}" == none || "${!v}" =~ ^[0-9]+(,[0-9]+)?$ ]] || die "bad GPU list '${!v}' (one or two indices, or none)"
done
[[ "$STUDENT_PASSES" =~ ^[1-5]$ && "$TEACHER_PASSES" =~ ^[1-5]$ ]] || die "pass counts are 1..5"
[[ "$TEACHER_PASSES" -gt "$STUDENT_PASSES" ]] || die "the teacher needs more passes than the student"

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml --profile trackb)
ALL_SERVICES=(vllm-b-s0 vllm-b-s1 vllm-b-t0 vllm-b-t1)

log() { printf '[serve_trackb %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
run() { if [[ $DRY -eq 1 ]]; then { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; } >&2; else "$@"; fi; }
port_of() { case "$1" in vllm-b-s0) echo 8010 ;; vllm-b-s1) echo 8011 ;; vllm-b-t0) echo 8012 ;; vllm-b-t1) echo 8013 ;; esac; }

# The replicas to start: SERVICES, their GPUs in GPU_ENV (TRACKB_S0_GPU=4 ...), URLs per group.
SERVICES=(); GPU_ENV=(); STUDENT_URLS=(); TEACHER_URLS=(); USED_GPUS=","
plan_group() {  # plan_group s|t LIST
  local kind="$1" list="$2" i=0 gpu svc
  [[ "$list" == none ]] && return 0
  local gpus; IFS=',' read -r -a gpus <<< "$list"
  for gpu in "${gpus[@]}"; do
    [[ "$USED_GPUS" != *",$gpu,"* ]] || die "GPU $gpu is listed twice: one replica per GPU"
    USED_GPUS+="$gpu,"
    svc="vllm-b-$kind$i"
    SERVICES+=("$svc")
    GPU_ENV+=("TRACKB_${kind^^}${i}_GPU=$gpu")
    if [[ "$kind" == s ]]; then STUDENT_URLS+=("http://127.0.0.1:$(port_of "$svc")/v1")
    else TEACHER_URLS+=("http://127.0.0.1:$(port_of "$svc")/v1"); fi
    i=$((i + 1))
  done
}
plan_group s "$STUDENT_GPUS"
plan_group t "$TEACHER_GPUS"

join() { local IFS=,; echo "$*"; }

wait_healthy() {  # [SERVICE...] (default: all planned). Start-up takes about 8 minutes with LoRA
  local svc port deadline=$((SECONDS + 1800)) cid   # (docs/compat.md); wait up to 30
  local which=("$@"); [[ ${#which[@]} -gt 0 ]] || which=("${SERVICES[@]}")
  for svc in "${which[@]}"; do
    port="$(port_of "$svc")"
    until curl -sf "http://127.0.0.1:$port/health" > /dev/null; do
      cid="$("${COMPOSE[@]}" ps -q "$svc" 2>/dev/null || true)"
      if [[ -z "$cid" || "$(docker inspect -f '{{.State.Running}}' "$cid" 2>/dev/null)" != true ]]; then
        "${COMPOSE[@]}" logs --tail 40 "$svc" >&2 || true
        echo "serve_trackb: $svc exited during start-up" >&2; exit 1
      fi
      [[ $SECONDS -lt $deadline ]] || { echo "serve_trackb: $svc not healthy after 30 minutes" >&2; exit 1; }
      sleep 10
    done
    curl -sf "http://127.0.0.1:$port/v1/models" | grep -Fq "\"$MODEL\"" \
      || { echo "serve_trackb: $svc is up but does not list $MODEL" >&2; exit 1; }
    log "$svc is healthy on port $port"
  done
}

track_a_free() {  # a Track A replica of the layout on one of the planned GPUs holds ~91 GB of it
  [[ $DRY -eq 0 ]] || return 0
  for i in "${!LAYOUT_INFER[@]}"; do
    if [[ "$USED_GPUS" == *",${LAYOUT_INFER[$i]},"* ]] \
       && [[ -n "$(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml --profile serve ps -q "vllm$i" 2>/dev/null)" ]]; then
      die "the Track A replica vllm$i runs on GPU ${LAYOUT_INFER[$i]}: stop the Track A replicas first (make stop)"
    fi
  done
}

start_services() {  # SERVICE...: start them at the pass counts of this invocation and wait (unless --no-wait)
  track_a_free
  run env "${GPU_ENV[@]}" "TRACKB_STUDENT_PASSES=$STUDENT_PASSES" "TRACKB_TEACHER_PASSES=$TEACHER_PASSES" \
    "RSI_VARLOOP_MODEL=$MODEL" "${COMPOSE[@]}" up -d "$@"
  if [[ $WAIT -eq 1 && $DRY -eq 0 ]]; then wait_healthy "$@"; fi
}

# verify / ensure / up: the groups to attest - --expect, else this invocation's own groups
if [[ ${#EXPECT[@]} -eq 0 ]]; then
  if [[ ${#STUDENT_URLS[@]} -gt 0 ]]; then EXPECT+=("$STUDENT_PASSES=$(join "${STUDENT_URLS[@]}")"); fi
  if [[ ${#TEACHER_URLS[@]} -gt 0 ]]; then EXPECT+=("$TEACHER_PASSES=$(join "${TEACHER_URLS[@]}")"); fi
fi
svc_of_port() { case "$1" in 8010) echo vllm-b-s0 ;; 8011) echo vllm-b-s1 ;; 8012) echo vllm-b-t0 ;; 8013) echo vllm-b-t1 ;; esac; }
port_of_url() { sed -E 's#^https?://[^/]*:([0-9]+)(/.*)?$#\1#' <<< "$1"; }

# attest: the EXPECT groups, from the servers themselves (rsi/serve/passcheck.py in the dev container,
# which reaches the replicas on the host network and writes <data root>/trackb/serving.json). The
# start arguments come from `docker inspect` of the running containers, which only the host can read;
# passcheck picks the one that publishes each URL's host port (`docker ps --filter publish=` matches
# container ports, not host ports, so it is not used). Status 0: attested; 1: a replica does not serve
# its count - ATTEST_OUT then holds a line "restart P URL" for every replica whose start arguments are
# wrong or missing.
DEVPY=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml --profile dev run --rm -T dev
       python -m rsi.serve.passcheck)
ATTEST_OUT=""
attest() {
  local g u rc=0 inspect='[]' ports=() ids=() urls=() args=(attest --model "$MODEL" --inspect -)
  [[ ${#EXPECT[@]} -gt 0 ]] || die "nothing to verify: no --expect and both GPU lists are 'none'"
  for g in "${EXPECT[@]}"; do
    args+=(--group "$g")
    IFS=',' read -r -a urls <<< "${g#*=}"
    for u in "${urls[@]}"; do ports+=("$(port_of_url "$u")"); done
  done
  if [[ $DRY -eq 1 ]]; then
    { printf 'DRY: docker inspect <running containers; the ones on ports %s are checked> |' "${ports[*]}"
      printf ' %q' "${DEVPY[@]}" "${args[@]}"; printf '\n'; } >&2
    ATTEST_OUT=""; return 0
  fi
  mapfile -t ids < <(docker ps -q)
  if [[ ${#ids[@]} -gt 0 ]]; then inspect="$(docker inspect "${ids[@]}")"; fi
  ATTEST_OUT="$(printf '%s' "$inspect" | "${DEVPY[@]}" "${args[@]}")" || rc=$?
  return "$rc"
}

case "$CMD" in
  up)
    [[ ${#SERVICES[@]} -gt 0 ]] || die "nothing to start: both GPU lists are 'none'"
    if [[ "$USED_GPUS" == *",$LAYOUT_TRAIN,"* ]]; then
      log "WARNING: GPU $LAYOUT_TRAIN is TRAIN_GPU of the layout; a Track B TRAIN there would share it with a replica"
    fi
    log "starting ${SERVICES[*]}: $MODEL, student $STUDENT_PASSES pass(es) on GPUs $STUDENT_GPUS, teacher $TEACHER_PASSES on GPUs $TEACHER_GPUS"
    start_services "${SERVICES[@]}"
    if [[ $WAIT -eq 1 ]]; then
      attest || { echo "serve_trackb: the replicas came up but do not verifiably serve ${EXPECT[*]}" >&2; exit 1; }
    fi
    cat <<EOF
# configs/track_b.yaml for these replicas:
replicas:
  urls: [$(join "${STUDENT_URLS[@]:-}")]
track_b:
  student_passes: $STUDENT_PASSES
  teacher_passes: $TEACHER_PASSES
  replica_groups:
    - {passes: $STUDENT_PASSES, urls: [$(join "${STUDENT_URLS[@]:-}")]}
    - {passes: $TEACHER_PASSES, urls: [$(join "${TEACHER_URLS[@]:-}")]}
# or, with configs/track_b.yaml unchanged, in the shell that runs the generation:
export RSI_REPLICA_URLS=$(join "${STUDENT_URLS[@]:-}")
export RSI_TRACKB_TEACHER_URLS=$(join "${TEACHER_URLS[@]:-}")
export RSI_TRAIN_GPU=$LAYOUT_TRAIN
EOF
    ;;
  down)
    log "stopping and removing ${ALL_SERVICES[*]}"
    run "${COMPOSE[@]}" rm --stop --force "${ALL_SERVICES[@]}"
    ;;
  status)
    for svc in "${ALL_SERVICES[@]}"; do
      port="$(port_of "$svc")"
      cid="$("${COMPOSE[@]}" ps -aq "$svc" 2>/dev/null || true)"
      if [[ -z "$cid" ]]; then printf '%s  port %s  not created\n' "$svc" "$port"; continue; fi
      state="$(docker inspect -f '{{.State.Status}}{{if .State.Health}} ({{.State.Health.Status}}){{end}}' "$cid" 2>/dev/null || echo unknown)"
      models="$(curl -sf --max-time 5 "http://127.0.0.1:$port/v1/models" 2>/dev/null \
                | grep -o '"id": *"[^"]*"' | sed 's/"id": *//; s/"//g' | tr '\n' ' ' || true)"
      printf '%s  port %s  %s  models: %s\n' "$svc" "$port" "$state" "${models:-<no answer>}"
    done
    ;;
  verify)
    attest || { echo "serve_trackb: the replicas do not verifiably serve ${EXPECT[*]}" >&2; exit 1; }
    if [[ $DRY -eq 0 ]]; then log "verified: ${EXPECT[*]}"; fi
    ;;
  ensure)
    if [[ $DRY -eq 1 ]]; then  # what a switch would run; the real one restarts only what the attestation names
      attest
      log "dry run: services the attestation names (started with another count, or not running) are switched:"
      run "${COMPOSE[@]}" rm --stop --force "${SERVICES[@]}"
      start_services "${SERVICES[@]}"
      attest
      exit 0
    fi
    rc=0; attest || rc=$?
    if [[ $rc -eq 0 ]]; then log "verified, nothing to switch: ${EXPECT[*]}"; exit 0; fi
    [[ $rc -eq 1 ]] || { echo "serve_trackb: the verification failed with status $rc" >&2; exit "$rc"; }
    todo=()
    while read -r word p url; do
      [[ "$word" == restart ]] || continue
      svc="$(svc_of_port "$(port_of_url "$url")")"
      [[ -n "$svc" ]] || die "$url is not a replica of this script (ports 8010-8013): switch it by hand, then verify"
      if [[ "$svc" == vllm-b-s* ]]; then want="$STUDENT_PASSES"; else want="$TEACHER_PASSES"; fi
      [[ "$p" == "$want" ]] || die "$url must serve $p passes, but this switch starts $svc at $want (--student-passes / --teacher-passes)"
      [[ " ${SERVICES[*]} " == *" $svc "* ]] || die "$svc has no GPU in this invocation's GPU lists (--student-gpus / --teacher-gpus)"
      [[ " ${todo[*]:-} " == *" $svc "* ]] || todo+=("$svc")
    done <<< "$ATTEST_OUT"
    if [[ ${#todo[@]} -eq 0 ]]; then
      echo "serve_trackb: the replicas do not serve ${EXPECT[*]}, and restarting this script's services would not change that (see above)" >&2
      exit 1
    fi
    log "switching ${todo[*]} (student $STUDENT_PASSES pass(es), teacher $TEACHER_PASSES); about 8 minutes per replica"
    run "${COMPOSE[@]}" rm --stop --force "${todo[@]}"
    WAIT=1; start_services "${todo[@]}"
    rc=0; attest || rc=$?
    if [[ $rc -ne 0 ]]; then
      echo "serve_trackb: after the switch the replicas still do not verifiably serve ${EXPECT[*]}; nothing may start on them" >&2
      exit 1
    fi
    log "switched and verified: ${EXPECT[*]}"
    ;;
esac
