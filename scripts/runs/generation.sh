#!/usr/bin/env bash
# One generation on the GPU layout of .env (INFER_GPUS / TRAIN_GPU, scripts/runs/layout.sh):
# scripts/run_generation.sh with the replica URLs and the training GPU of that layout.
# `make generation`, `make shake` and the other scripts in scripts/runs/ go through here.
#
#   dedicated layout  (TRAIN_GPU is not an inference GPU; the default 0,1,2 + 3)
#       scripts/run_generation.sh --urls <the replicas> --train-gpu <TRAIN_GPU> ARGS
#   timeshare layout  (TRAIN_GPU is one of INFER_GPUS, e.g. 0,1,2,3 + 3) three calls of it:
#     1. ANALYZE..SELECT on the running replicas                                   --until SELECT
#     2. the replica on TRAIN_GPU is stopped; TRAIN on that GPU (the other replicas serve the
#        rollouts and probes of on-policy rounds)                                  --until TRAIN
#     3. that replica is started again and waited for (about 7 minutes, docs/compat.md), then
#        BUILD..META on all replicas
#     The stop and step 2 are skipped when the generation is already past TRAIN, so after an
#     interruption the same command continues. The replica URLs differ between the steps, which a
#     generation allows (urls are not pinned, configs/base.yaml). The replicas other than the one on
#     TRAIN_GPU must be running (make serve); this script only stops and starts that one.
#
# Usage: scripts/runs/generation.sh --gen N [--run NAME] [arguments of scripts/run_generation.sh]
#   The layout's --urls / --train-gpu come first, so in a dedicated layout an explicit --urls or
#   --train-gpu still wins; in a timeshare layout the script chooses them and refuses both, and
#   --restart-servers. --dry-run prints the docker commands of the steps instead of running them and
#   passes --dry-run on (scripts/run_generation.sh --dry-run still runs the dev container to write the
#   derived config and to read the generation's state; this script assumes TRAIN is still to do).
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=layout.sh
source scripts/runs/layout.sh
layout_load

ARGS=("$@")
GEN=""; RUN="${RSI_RUN:-main}"; UNTIL=""; DRY=0; FORBIDDEN=""
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  a="${ARGS[$i]}"; next="${ARGS[$((i + 1))]:-}"
  case "$a" in
    --dry-run) DRY=1 ;;
    --keep-servers) ;;
    --restart-servers) FORBIDDEN+=" $a" ;;
    --urls|--train-gpu) FORBIDDEN+=" $a"; i=$((i + 1)) ;;
    --gen) GEN="$next"; i=$((i + 1)) ;;
    --run) RUN="$next"; i=$((i + 1)) ;;
    --until) UNTIL="$next"; i=$((i + 1)) ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    --*) i=$((i + 1)) ;;  # every other option of run_generation.sh takes one value
  esac
done
URLS_ALL="$(IFS=,; echo "${LAYOUT_URLS[*]}")"
export RSI_SERVE_GPUS; RSI_SERVE_GPUS="$(IFS=,; echo "${LAYOUT_INFER[*]}")"

if [[ "$LAYOUT_MODE" == dedicated ]]; then
  exec scripts/run_generation.sh --urls "$URLS_ALL" --train-gpu "$LAYOUT_TRAIN" "$@"
fi

# ------------------------------------------------------------------------------ timeshare
die() { echo "generation: $*" >&2; exit 64; }
log() { printf '[generation %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
run() { if [[ $DRY -eq 1 ]]; then { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; } >&2; else "$@"; fi; }
[[ -z "$FORBIDDEN" ]] || die "timeshare layout: the script chooses the replicas and the training GPU; drop$FORBIDDEN"
[[ "$GEN" =~ ^[0-9]+$ ]] || die "--gen N is required"
STATES=(ANALYZE PROPOSE STUDENT TEACH VERIFY SELECT TRAIN BUILD EVAL PROMOTE META)
stop_rank=11
if [[ -n "$UNTIL" ]]; then
  stop_rank=0
  for i in "${!STATES[@]}"; do if [[ "${STATES[$i]}" == "$UNTIL" ]]; then stop_rank=$((i + 1)); fi; done
  [[ $stop_rank -gt 0 ]] || die "--until must be one of: ${STATES[*]}"
fi

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml)
K="$LAYOUT_SLOT"; SVC="vllm$K"; KGPU="${LAYOUT_INFER[$K]}"; KPORT=$((LAYOUT_PORT_BASE + K))
OTHERS=""
for i in "${!LAYOUT_URLS[@]}"; do if [[ "$i" != "$K" ]]; then OTHERS+="${OTHERS:+,}${LAYOUT_URLS[$i]}"; fi; done

healthy() { [[ $DRY -eq 1 ]] || curl -sf --max-time 5 "http://127.0.0.1:$1/health" > /dev/null; }

STOPPED=0
start_shared() {  # start the replica on TRAIN_GPU and wait until it answers (up to 30 minutes)
  if [[ $STOPPED -eq 0 ]] && healthy "$KPORT"; then return 0; fi
  log "starting $SVC on GPU $KGPU (port $KPORT)"
  run env "INFER_GPU_$K=$KGPU" "${COMPOSE[@]}" --profile serve up -d "$SVC"
  [[ $DRY -eq 1 ]] && return 0
  local deadline=$((SECONDS + 1800)) cid
  until healthy "$KPORT"; do
    cid="$("${COMPOSE[@]}" --profile serve ps -q "$SVC" 2>/dev/null || true)"
    if [[ -z "$cid" || "$(docker inspect -f '{{.State.Running}}' "$cid" 2>/dev/null)" != true ]]; then
      "${COMPOSE[@]}" --profile serve logs --tail 40 "$SVC" >&2 || true
      echo "generation: $SVC exited during start-up" >&2; exit 1
    fi
    [[ $SECONDS -lt $deadline ]] || { echo "generation: $SVC not healthy after 30 minutes" >&2; exit 1; }
    sleep 10
  done
  log "$SVC is healthy"
}

for i in "${!LAYOUT_INFER[@]}"; do
  if [[ "$i" != "$K" ]] && ! healthy $((LAYOUT_PORT_BASE + i)); then
    die "replica vllm$i (GPU ${LAYOUT_INFER[$i]}, port $((LAYOUT_PORT_BASE + i))) does not answer: make serve"
  fi
done
log "generation $GEN, run '$RUN': timeshare layout, GPU $KGPU serves as $SVC except during TRAIN"

# 1. ANALYZE..SELECT on every replica that runs (the one on TRAIN_GPU may still be stopped after an
# interrupted TRAIN; then without it). A generation past SELECT makes this a no-op.
URLS1="$OTHERS"; if healthy "$KPORT"; then URLS1="$URLS_ALL"; fi
until1=SELECT; if [[ $stop_rank -lt 6 ]]; then until1="$UNTIL"; fi
log "step 1: ..$until1 on $URLS1"
scripts/run_generation.sh "${ARGS[@]}" --urls "$URLS1" --train-gpu "$LAYOUT_TRAIN" --until "$until1"
if [[ $stop_rank -le 6 ]]; then exit 0; fi

# 2. TRAIN, if the generation still needs it, with the replica on TRAIN_GPU stopped.
if [[ $DRY -eq 1 ]]; then
  phase=train; log "dry run: assuming TRAIN is still to do"
else
  phase="$("${COMPOSE[@]}" --profile dev run --rm -T -e "RSI_CONFIG=/data/pipeline/$RUN/config/base.yaml" dev \
             python -m rsi.pipeline.build --config "/data/pipeline/$RUN/config/base.yaml" \
             --data-root "/data/pipeline/$RUN" phase --gen "$GEN")"
fi
if [[ "$phase" == train* ]]; then
  log "step 2: stopping $SVC, TRAIN on GPU $LAYOUT_TRAIN with the replicas $OTHERS"
  run "${COMPOSE[@]}" --profile serve stop "$SVC"; STOPPED=1
  scripts/run_generation.sh "${ARGS[@]}" --urls "$OTHERS" --train-gpu "$LAYOUT_TRAIN" --until TRAIN
  if [[ $stop_rank -le 7 ]]; then
    log "stopped after TRAIN as requested; $SVC stays stopped (the next run of this command starts it)"
    exit 0
  fi
else
  log "generation $GEN is at '$phase': no TRAIN to do"
fi

# 3. BUILD..META on all replicas.
start_shared
log "step 3: BUILD.. on $URLS_ALL"
exec scripts/run_generation.sh "${ARGS[@]}" --urls "$URLS_ALL" --train-gpu "$LAYOUT_TRAIN"
