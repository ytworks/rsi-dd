#!/usr/bin/env bash
# Start / stop the Track B replicas: vLLM servers of the variable-loop checkpoint at FIXED pass
# counts (vLLM takes the count at server start, --hf-overrides). The student pass count and the
# teacher pass count are served by separate replicas (docker/compose.yaml, profile "trackb"):
#
#   service     host port   pass count            default GPU
#   vllm-b-s0   8010        student (default 1)   4
#   vllm-b-s1   8011        student               5
#   vllm-b-t0   8012        teacher (default 3)   6
#   vllm-b-t1   8013        teacher               7
#
# All of them accept adapters at run time (POST /v1/load_lora_adapter), like vllm0..3. The ports
# are bound to 127.0.0.1 only: that management API has no authentication.
#
# Usage: scripts/serve_trackb.sh up|down|status [options]
#   up        start the replicas of the listed GPUs and wait until they are healthy
#   down      stop and remove the Track B replicas (only the services named above)
#   status    container state, health and served models of each replica
#  options (environment variable in brackets):
#   --student-gpus LIST   GPU indices of the student-pass replicas, one replica per GPU, at most 2
#                         [TRACKB_STUDENT_GPUS, default 4,5]; "none" starts no student replica
#   --teacher-gpus LIST   the same for the teacher-pass replicas [TRACKB_TEACHER_GPUS, default 6,7]
#   --student-passes N    [TRACKB_STUDENT_PASSES, default 1]
#   --teacher-passes N    [TRACKB_TEACHER_PASSES, default 3]
#   --model ID            [RSI_VARLOOP_MODEL, default thinkingmachines/TML-d24-varloop-research]
#   --no-wait             up: do not wait for the health checks
#   --dry-run             print the docker commands instead of running them
#
# The pass counts and URLs must match configs/track_b.yaml (track_b.replica_groups); `up` prints
# the section that matches what it started. Start-up takes about 8 minutes per replica.
set -euo pipefail

cd "$(dirname "$0")/.."

CMD="${1:-}"; [[ $# -gt 0 ]] && shift
STUDENT_GPUS="${TRACKB_STUDENT_GPUS:-4,5}"
TEACHER_GPUS="${TRACKB_TEACHER_GPUS:-6,7}"
STUDENT_PASSES="${TRACKB_STUDENT_PASSES:-1}"
TEACHER_PASSES="${TRACKB_TEACHER_PASSES:-3}"
MODEL="${RSI_VARLOOP_MODEL:-thinkingmachines/TML-d24-varloop-research}"
WAIT=1
DRY=0

die() { echo "serve_trackb: $*" >&2; exit 64; }
need() { [[ $# -ge 2 ]] || die "$1 needs a value"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --student-gpus) need "$@"; STUDENT_GPUS="$2"; shift 2 ;;
    --teacher-gpus) need "$@"; TEACHER_GPUS="$2"; shift 2 ;;
    --student-passes) need "$@"; STUDENT_PASSES="$2"; shift 2 ;;
    --teacher-passes) need "$@"; TEACHER_PASSES="$2"; shift 2 ;;
    --model) need "$@"; MODEL="$2"; shift 2 ;;
    --no-wait) WAIT=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done

case "$CMD" in
  up|down|status) ;;
  -h|--help|help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
  *) die "usage: scripts/serve_trackb.sh up|down|status [options] (--help)" ;;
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

wait_healthy() {  # start-up takes about 8 minutes with LoRA (docs/compat.md); wait up to 30
  local svc port deadline=$((SECONDS + 1800)) cid
  for svc in "${SERVICES[@]}"; do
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

case "$CMD" in
  up)
    [[ ${#SERVICES[@]} -gt 0 ]] || die "nothing to start: both GPU lists are 'none'"
    log "starting ${SERVICES[*]}: $MODEL, student $STUDENT_PASSES pass(es) on GPUs $STUDENT_GPUS, teacher $TEACHER_PASSES on GPUs $TEACHER_GPUS"
    run env "${GPU_ENV[@]}" "TRACKB_STUDENT_PASSES=$STUDENT_PASSES" "TRACKB_TEACHER_PASSES=$TEACHER_PASSES" \
      "RSI_VARLOOP_MODEL=$MODEL" "${COMPOSE[@]}" up -d "${SERVICES[@]}"
    if [[ $WAIT -eq 1 && $DRY -eq 0 ]]; then wait_healthy; fi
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
esac
