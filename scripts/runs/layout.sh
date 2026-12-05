#!/usr/bin/env bash
# The GPU layout of this machine, set in ONE place: INFER_GPUS, TRAIN_GPU and (for formal
# experiments) EVAL_GPUS in .env (.env.example when there is no .env). The same variables in the
# environment win over the file, so
#     INFER_GPUS=0,1,2,3 TRAIN_GPU=7 make serve
# tries another layout without editing it. Everything that places work on a GPU reads it from here:
# the Makefile (make serve, make shake, make generation, ...), scripts/runs/*.sh and
# scripts/serve_trackb.sh. docs/OPERATIONS.md §1 describes the layouts.
#
#   INFER_GPUS   GPUs of the Track A replicas that generate and train (the stages' replicas), one vLLM
#                per GPU: replica i is the compose service vllm<i> on GPU INFER_GPUS[i], port 8000+i
#   EVAL_GPUS    optional: GPUs of evaluation-only replicas (the eval box's servers,
#                eval.isolation.replica_urls), the services after those: vllm<n>, vllm<n+1>, ... A
#                formal experiment (E8, E9) needs them: its evaluation may share no server with the
#                replicas that generate and train (rsi.cli.formal_problems). Not with TRAIN_GPU.
#                At most 4 replicas in all (docker/compose.yaml defines vllm0 .. vllm3).
#   TRAIN_GPU    the GPU of the train container (the trainers use one GPU)
#   RSI_EVAL_REPLICA_URLS  (read from the env file only) evaluation servers that are not replicas of
#                this layout, e.g. on another host; instead of EVAL_GPUS
#
#   dedicated    TRAIN_GPU is not a replica GPU. Every driver works, and training never waits for a
#                replica. The default for RTX PRO 6000 x 4: INFER_GPUS=0,1,2 TRAIN_GPU=3; formal
#                experiments on 4 GPUs: INFER_GPUS=0,1 EVAL_GPUS=2 TRAIN_GPU=3. The 8-GPU machine of
#                docs/compat.md as before: INFER_GPUS=0,1,2,3 TRAIN_GPU=7.
#   timeshare    TRAIN_GPU is one of INFER_GPUS (e.g. INFER_GPUS=0,1,2,3 TRAIN_GPU=3): all GPUs serve
#                while nothing trains; the replica on TRAIN_GPU is stopped for TRAIN and started again
#                before BUILD. Only scripts/runs/generation.sh does that (make generation, make shake,
#                scripts/runs/shake.sh, g0a.sh). Drivers that train while every replica runs
#                (run_lineage.sh, run_meta_trials.sh, run_experiment.sh, scripts/experiments/l2_*.sh,
#                run_selfwrite.sh) must not be used with it: their TRAIN would share the GPU with a
#                replica that holds ~91 GB.
#
# Usage: scripts/runs/layout.sh show|env|check [--dedicated]
#   show         the layout in words (with a warning when nvidia-smi lists fewer GPUs)
#   env          `export` lines for the shell; use as   L="$(scripts/runs/layout.sh env)" && eval "$L"
#                  INFER_GPU_<i>          GPU of the compose service vllm<i> (docker/compose.yaml)
#                  RSI_INFER_SERVICES     the stages' replicas: vllm0 ... vllm<n-1>
#                  RSI_EVAL_SERVICES      the evaluation-only replicas (may be empty)
#                  RSI_REPLICA_URLS       the stages' replica URLs; scripts/run_*.sh and the stages read it
#                  RSI_EVAL_REPLICA_URLS  only when EVAL_GPUS (or the env file's RSI_EVAL_REPLICA_URLS)
#                                         is set; scripts/run_experiment.sh hands it to formal experiments
#                  RSI_TRAIN_GPU          TRAIN_GPU; scripts/run_*.sh read it (their own default is 0)
#                  RSI_SERVE_GPUS         INFER_GPUS, for run_generation.sh --restart-servers
#                  RSI_LAYOUT             dedicated | timeshare
#                  RSI_TIMESHARE_SLOT     timeshare: the index i of the replica on TRAIN_GPU (else empty)
#   check        validate and exit (status 64 with the reason)
#   --dedicated  refuse a timeshare layout (for the make targets of the drivers named above)
#
# This file can also be sourced (scripts/serve_trackb.sh, scripts/runs/generation.sh): it then only
# defines the functions layout_get, layout_file_get and layout_load.
set -euo pipefail

LAYOUT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LAYOUT_MAX_REPLICAS=4      # docker/compose.yaml defines vllm0 .. vllm3
LAYOUT_PORT_BASE=8000

# layout_file_get NAME: the last NAME=... line of the env file (.env, else .env.example; the same
# choice as the Makefile and scripts/run_generation.sh), without quotes, comments and blanks.
layout_file_get() {
  local name="$1" file val
  file="$LAYOUT_ROOT/.env"; [[ -f "$file" ]] || file="$LAYOUT_ROOT/.env.example"
  val="$(sed -n "s/^[[:space:]]*$name[[:space:]]*=[[:space:]]*//p" "$file" 2>/dev/null | tail -n 1)"
  val="${val%%#*}"; val="${val//[[:space:]]/}"; val="${val//\"/}"; val="${val//\'/}"
  printf '%s' "$val"
}

# layout_get NAME DEFAULT: $NAME from the environment, else from the env file, else DEFAULT.
layout_get() {
  local name="$1" default="$2" val
  if [[ -n "${!name:-}" ]]; then printf '%s' "${!name}"; return 0; fi
  val="$(layout_file_get "$name")"
  printf '%s' "${val:-$default}"
}

# layout_load: sets LAYOUT_INFER and LAYOUT_EVAL (arrays of GPU indices), LAYOUT_TRAIN, LAYOUT_MODE,
# LAYOUT_SLOT, LAYOUT_URLS and LAYOUT_EVAL_URLS (arrays); exits with status 64 when the layout is not valid.
layout_load() {
  local infer evalg ext i j g n
  infer="$(layout_get INFER_GPUS 0,1,2)"
  evalg="$(layout_get EVAL_GPUS "")"
  LAYOUT_TRAIN="$(layout_get TRAIN_GPU 3)"
  layout_die() { echo "layout: $* (INFER_GPUS / EVAL_GPUS / TRAIN_GPU in .env; docs/OPERATIONS.md §1)" >&2; exit 64; }
  [[ "$infer" =~ ^[0-9]+(,[0-9]+)*$ ]] || layout_die "INFER_GPUS must be GPU indices separated by commas, got '$infer'"
  [[ -z "$evalg" || "$evalg" =~ ^[0-9]+(,[0-9]+)*$ ]] || layout_die "EVAL_GPUS must be empty or GPU indices separated by commas, got '$evalg'"
  [[ "$LAYOUT_TRAIN" =~ ^[0-9]+$ ]] || layout_die "TRAIN_GPU must be one GPU index, got '$LAYOUT_TRAIN'"
  IFS=',' read -r -a LAYOUT_INFER <<< "$infer"
  LAYOUT_EVAL=(); if [[ -n "$evalg" ]]; then IFS=',' read -r -a LAYOUT_EVAL <<< "$evalg"; fi
  n=${#LAYOUT_INFER[@]}
  [[ $((n + ${#LAYOUT_EVAL[@]})) -le $LAYOUT_MAX_REPLICAS ]] \
    || layout_die "at most $LAYOUT_MAX_REPLICAS replicas in all (vllm0..vllm$((LAYOUT_MAX_REPLICAS - 1))), got INFER_GPUS=$infer EVAL_GPUS=$evalg"
  local all=("${LAYOUT_INFER[@]}" ${LAYOUT_EVAL[@]+"${LAYOUT_EVAL[@]}"})
  for i in "${!all[@]}"; do
    for ((j = 0; j < i; j++)); do
      [[ "${all[$j]}" != "${all[$i]}" ]] || layout_die "GPU ${all[$i]} is listed twice in INFER_GPUS / EVAL_GPUS: one replica per GPU"
    done
  done
  LAYOUT_MODE=dedicated; LAYOUT_SLOT=""; LAYOUT_URLS=(); LAYOUT_EVAL_URLS=()
  for i in "${!LAYOUT_INFER[@]}"; do
    if [[ "${LAYOUT_INFER[$i]}" == "$LAYOUT_TRAIN" ]]; then LAYOUT_MODE=timeshare; LAYOUT_SLOT="$i"; fi
    LAYOUT_URLS+=("http://127.0.0.1:$((LAYOUT_PORT_BASE + i))/v1")
  done
  for j in ${LAYOUT_EVAL[@]+"${!LAYOUT_EVAL[@]}"}; do
    [[ "${LAYOUT_EVAL[$j]}" != "$LAYOUT_TRAIN" ]] \
      || layout_die "TRAIN_GPU $LAYOUT_TRAIN is an evaluation GPU: the drivers keep the evaluation replicas running while they train"
    LAYOUT_EVAL_URLS+=("http://127.0.0.1:$((LAYOUT_PORT_BASE + n + j))/v1")
  done
  if [[ "$LAYOUT_MODE" == timeshare && $n -lt 2 ]]; then
    layout_die "timeshare needs a second inference GPU: nothing would serve during TRAIN"
  fi
  # evaluation servers outside this layout; read from the file only, so that what `env` exported
  # does not come back as a setting
  ext="$(layout_file_get RSI_EVAL_REPLICA_URLS)"
  if [[ -n "$ext" ]]; then
    [[ ${#LAYOUT_EVAL[@]} -eq 0 ]] || layout_die "set EVAL_GPUS or RSI_EVAL_REPLICA_URLS, not both"
    IFS=',' read -r -a LAYOUT_EVAL_URLS <<< "$ext"
    for g in "${LAYOUT_EVAL_URLS[@]}"; do
      [[ " ${LAYOUT_URLS[*]} " != *" $g "* ]] || layout_die "RSI_EVAL_REPLICA_URLS names $g, a replica that generates and trains"
    done
  fi
  # An .env made from an older .env.example sets TRAIN_GPUS, which docker/compose.yaml prefers for the
  # train service (scripts/run_*.sh set it per call). Say so when it disagrees with TRAIN_GPU.
  local legacy
  legacy="$(layout_file_get TRAIN_GPUS)"
  if [[ -n "$legacy" && "$legacy" != "$LAYOUT_TRAIN" ]]; then
    echo "layout: WARNING: the env file sets TRAIN_GPUS=$legacy (older .env.example); delete that line," \
         "TRAIN_GPU=$LAYOUT_TRAIN is the setting" >&2
  fi
}

layout_main() {
  local cmd="${1:-}" dedicated=0 i n
  shift || true
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dedicated) dedicated=1; shift ;;
      -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
      *) echo "layout: unknown argument $1" >&2; exit 64 ;;
    esac
  done
  case "$cmd" in show|env|check) ;; -h|--help|help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "usage: scripts/runs/layout.sh show|env|check [--dedicated]" >&2; exit 64 ;; esac
  layout_load
  if [[ $dedicated -eq 1 && "$LAYOUT_MODE" == timeshare ]]; then
    echo "layout: TRAIN_GPU $LAYOUT_TRAIN is also an inference GPU (timeshare). This driver trains while every" \
         "replica runs; use make generation / scripts/runs/generation.sh, or a dedicated layout" >&2
    exit 64
  fi
  n=${#LAYOUT_INFER[@]}
  local services="" evals="" j
  for ((i = 0; i < n; i++)); do services+="${services:+ }vllm$i"; done
  for ((j = 0; j < ${#LAYOUT_EVAL[@]}; j++)); do evals+="${evals:+ }vllm$((n + j))"; done
  case "$cmd" in
    check) ;;
    env)
      for i in "${!LAYOUT_INFER[@]}"; do printf 'export INFER_GPU_%d=%q\n' "$i" "${LAYOUT_INFER[$i]}"; done
      for ((j = 0; j < ${#LAYOUT_EVAL[@]}; j++)); do printf 'export INFER_GPU_%d=%q\n' "$((n + j))" "${LAYOUT_EVAL[$j]}"; done
      local IFS=,
      printf 'export RSI_INFER_SERVICES=%q\n' "$services"
      printf 'export RSI_EVAL_SERVICES=%q\n' "$evals"
      printf 'export RSI_REPLICA_URLS=%q\n' "${LAYOUT_URLS[*]}"
      if [[ ${#LAYOUT_EVAL_URLS[@]} -gt 0 ]]; then printf 'export RSI_EVAL_REPLICA_URLS=%q\n' "${LAYOUT_EVAL_URLS[*]}"; fi
      printf 'export RSI_TRAIN_GPU=%q\n' "$LAYOUT_TRAIN"
      printf 'export RSI_SERVE_GPUS=%q\n' "${LAYOUT_INFER[*]}"
      printf 'export RSI_LAYOUT=%q\n' "$LAYOUT_MODE"
      printf 'export RSI_TIMESHARE_SLOT=%q\n' "$LAYOUT_SLOT"
      ;;
    show)
      echo "layout: $LAYOUT_MODE, $n replica(s) for the stages, ${#LAYOUT_EVAL[@]} for evaluation only, training on GPU $LAYOUT_TRAIN"
      for i in "${!LAYOUT_INFER[@]}"; do
        printf '  vllm%d  GPU %s  %s%s\n' "$i" "${LAYOUT_INFER[$i]}" "${LAYOUT_URLS[$i]}" \
          "$([[ "$i" == "$LAYOUT_SLOT" ]] && echo "  (stopped during TRAIN)")"
      done
      for ((j = 0; j < ${#LAYOUT_EVAL[@]}; j++)); do
        printf '  vllm%d  GPU %s  %s  (evaluation only)\n' "$((n + j))" "${LAYOUT_EVAL[$j]}" "${LAYOUT_EVAL_URLS[$j]}"
      done
      if [[ ${#LAYOUT_EVAL[@]} -eq 0 && ${#LAYOUT_EVAL_URLS[@]} -gt 0 ]]; then
        printf '  evaluation servers outside the layout: %s\n' "${LAYOUT_EVAL_URLS[*]}"
      fi
      printf '  train  GPU %s\n' "$LAYOUT_TRAIN"
      if command -v nvidia-smi > /dev/null 2>&1; then
        local count max=$LAYOUT_TRAIN
        count="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
        for i in "${LAYOUT_INFER[@]}" ${LAYOUT_EVAL[@]+"${LAYOUT_EVAL[@]}"}; do if [[ $i -gt $max ]]; then max=$i; fi; done
        if [[ "$count" =~ ^[0-9]+$ && $count -gt 0 && $max -ge $count ]]; then
          echo "  WARNING: nvidia-smi lists $count GPU(s) (0..$((count - 1))), the layout uses GPU $max" >&2
        fi
      fi
      ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then layout_main "$@"; fi
