#!/usr/bin/env bash
# E10 (docs/PLAN.md §8): gradient-free self-editing after SELFWRITE, driven from the HOST.
#
# scripts/run_selfwrite.py does one step of a generation at a time; the steps need different
# containers. This script asks the run which step it needs (`run_selfwrite.py next`, read from what
# is on disk) and runs that step where it belongs, generation after generation:
#
#   review    dev container     the current model answers a fresh diag set          (replicas)
#   extract   train container   weights + review activations of the real model      (--train-gpu)
#   propose   dev container     the model writes K edit programs                    (replicas)
#   build     train container   sandbox, validation, caps, composed adapters        (CPU only)
#   grade     dev container     every built candidate once against the parent       (replicas)
#   decide    dev container     the best strictly positive candidate is the new parent
#
# until the loop's own stop rule fires (--max-barren generations in a row without an accepted edit,
# or --max-generations), or until --generations / --until say so.
#
# Every step is idempotent and continues from what is on disk, so after an interruption run the same
# command again: it goes on with the step that was not finished. A run's settings are fixed by its
# first invocation (`init`); give the same setting options every time, or none (they are then not
# checked). A step that fails ends the script with that step's exit status.
#
# Serving: the steps load adapters into the RUNNING replicas as `swe-<hash16>` and unload them
# again; do not use replicas a pipeline run (scripts/run_generation.sh) is using. This script
# starts and stops no server. Data: <data root>/selfwrite/<run>, adapters <data root>/ckpt/selfwrite/<run>.
#
# Usage: scripts/run_selfwrite.sh --run NAME [options]        (env variable in brackets)
#   --run NAME            run name                                              [RSI_RUN]
#   --urls URLS           comma-separated OpenAI base URLs of the replicas      [RSI_REPLICA_URLS]
#   --train-gpu N         GPU index of the train container (extract loads the model there)  [RSI_TRAIN_GPU, default 0]
#   --generations N       finish at most N generations in this invocation (default: until the loop stops)
#   --until STEP          stop after this step of the generation in progress (review, extract, propose,
#                         build, grade or decide)
#   --concurrency N       requests in flight in review / propose / grade (default: run_selfwrite.py's)
#   --status              print the run's state (run_selfwrite.py status) and exit
#   --dry-run             print the container commands of the generation in progress, from the step
#                         it is at, instead of running them (the run's state is still read)
#  settings of the run (`run_selfwrite.py init`; fixed once the run exists):
#   --candidates K        edit programs per generation           (--k-candidates, default 8)
#   --max-rank R          rank cap of one edit per module        (--max-rank, default 64)
#   --max-barren N        barren generations in a row that stop the loop (default 3)
#   --max-generations N   stop after this many generations (default: no limit)
#   --parent-adapter DIR  start from this trained adapter (PEFT directory, as the containers see it)
#   --init-arg ARG        any other argument of `init`, one word per --init-arg (e.g.
#                         --init-arg --grade-per-template --init-arg 60); repeatable
set -euo pipefail

cd "$(dirname "$0")/.."

RUN="${RSI_RUN:-}"
URLS="${RSI_REPLICA_URLS:-}"
TRAIN_GPU="${RSI_TRAIN_GPU:-0}"
GENERATIONS=""
UNTIL=""
CONCURRENCY=""
STATUS=0
DRY=0
INIT=()
STEPS="review extract propose build grade decide"

die() { echo "run_selfwrite: $*" >&2; exit 64; }
need() { [[ $# -ge 2 ]] || die "$1 needs a value"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run) need "$@"; RUN="$2"; shift 2 ;;
    --urls) need "$@"; URLS="$2"; shift 2 ;;
    --train-gpu) need "$@"; TRAIN_GPU="$2"; shift 2 ;;
    --generations) need "$@"; GENERATIONS="$2"; shift 2 ;;
    --until) need "$@"; UNTIL="$2"; shift 2 ;;
    --concurrency) need "$@"; CONCURRENCY="$2"; shift 2 ;;
    --status) STATUS=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --candidates) need "$@"; INIT+=(--k-candidates "$2"); shift 2 ;;
    --max-rank|--max-barren|--max-generations|--parent-adapter) need "$@"; INIT+=("$1" "$2"); shift 2 ;;
    --init-arg) need "$@"; INIT+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done

[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--run NAME is required (letters, digits, _ . -)"
[[ "$TRAIN_GPU" =~ ^[0-9]+$ ]] || die "--train-gpu takes one GPU index"
[[ -z "$GENERATIONS" || "$GENERATIONS" =~ ^[1-9][0-9]*$ ]] || die "--generations takes a positive number"
[[ -z "$CONCURRENCY" || "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || die "--concurrency takes a positive number"
if [[ -n "$UNTIL" && " $STEPS " != *" $UNTIL "* ]]; then die "--until must be one of: $STEPS"; fi
if [[ $STATUS -eq 0 && -z "$URLS" ]]; then die "review, propose and grade talk to the replicas: give --urls or set RSI_REPLICA_URLS"; fi

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml)
CENV=()
for v in RSI_CODE_VERSION; do  # passed through when set: a fixed code version for the records
  if [[ -n "${!v:-}" ]]; then CENV+=(-e "$v=${!v}"); fi
done
DEV=("${COMPOSE[@]}" --profile dev run --rm -T ${CENV[@]+"${CENV[@]}"} dev python scripts/run_selfwrite.py)
TRAIN=("${COMPOSE[@]}" --profile train run --rm -T ${CENV[@]+"${CENV[@]}"} train python scripts/run_selfwrite.py)
SERVED=(--urls "$URLS"); if [[ -n "$CONCURRENCY" ]]; then SERVED+=(--concurrency "$CONCURRENCY"); fi

log() { printf '[run_selfwrite %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
run() { if [[ $DRY -eq 1 ]]; then { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; } >&2; else "$@"; fi; }

if [[ $STATUS -eq 1 ]]; then exec "${DEV[@]}" status --run "$RUN"; fi

# do_step STEP: one step of the generation in progress, in its container
do_step() {
  case "$1" in
    review|propose|grade) run "${DEV[@]}" "$1" --run "$RUN" "${SERVED[@]}" ;;
    extract|build) TRAIN_GPUS="$TRAIN_GPU" run "${TRAIN[@]}" "$1" --run "$RUN" ;;
    decide) run "${DEV[@]}" decide --run "$RUN" ;;
    *) echo "run_selfwrite: unknown step '$1'" >&2; return 1 ;;
  esac
}

# read_next: STEP and GEN from `run_selfwrite.py next` (init | one of $STEPS | stopped, and the generation)
read_next() {
  local out
  out="$("${DEV[@]}" next --run "$RUN")"
  read -r STEP GEN <<< "$out"
  if [[ " init stopped $STEPS " != *" $STEP "* || ! "$GEN" =~ ^[0-9]+$ ]]; then
    echo "run_selfwrite: cannot read the next step of run '$RUN': '$out'" >&2; exit 1
  fi
}

log "run '$RUN': replicas $URLS, train GPU $TRAIN_GPU"
read_next
# The settings: fixed by the first invocation. Later, the options given are checked against them
# (`init` refuses different ones); without options nothing is checked.
if [[ "$STEP" == init || ${#INIT[@]} -gt 0 ]]; then
  if [[ "$STEP" == init ]]; then log "new run: init ${INIT[*]:-(default settings)}"; fi
  run "${DEV[@]}" init --run "$RUN" ${INIT[@]+"${INIT[@]}"}
fi

if [[ $DRY -eq 1 ]]; then  # nothing ran, so the state does not move: print the rest of this generation
  if [[ "$STEP" == stopped ]]; then log "the loop has stopped; nothing to do"; exit 0; fi
  if [[ "$STEP" == init ]]; then STEP=review; fi
  started=0
  for s in $STEPS; do
    if [[ "$s" == "$STEP" ]]; then started=1; fi
    if [[ $started -eq 1 ]]; then do_step "$s"; fi
    if [[ $started -eq 1 && "$s" == "$UNTIL" ]]; then break; fi
  done
  exit 0
fi

finished=0; last=""
while :; do
  read_next
  if [[ "$STEP" == stopped ]]; then
    log "the loop has stopped after $GEN generation(s); state: scripts/run_selfwrite.sh --run $RUN --status"
    break
  fi
  if [[ "$STEP" == init ]]; then echo "run_selfwrite: run '$RUN' has no settings after init" >&2; exit 1; fi
  if [[ "$STEP $GEN" == "$last" ]]; then
    echo "run_selfwrite: step '$STEP' of generation $GEN ran without completing; see its output above" >&2; exit 1
  fi
  last="$STEP $GEN"
  log "generation $GEN: $STEP"
  rc=0; do_step "$STEP" || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "run_selfwrite: step '$STEP' of generation $GEN ended with status $rc; run the same command again to retry it" >&2
    exit "$rc"
  fi
  if [[ "$STEP" == "$UNTIL" ]]; then log "stopped after $UNTIL of generation $GEN as requested"; break; fi
  if [[ "$STEP" == decide ]]; then
    finished=$((finished + 1))
    if [[ -n "$GENERATIONS" && $finished -ge $GENERATIONS ]]; then
      log "$finished generation(s) finished in this invocation, as requested"; break
    fi
  fi
done
