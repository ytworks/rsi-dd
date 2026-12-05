#!/usr/bin/env bash
# Run one self-improvement generation from the HOST. The stages run in different containers:
#
#   1. dev container    rsi run --until SELECT   ANALYZE PROPOSE STUDENT TEACH VERIFY SELECT
#   2. train container  rsi run --until TRAIN    TRAIN on the training GPU
#   3. dev container    rsi run                  BUILD EVAL PROMOTE META
#
# A stage may need both containers: TRAIN with on-policy rounds (strategy train.params.loss = opsd,
# sft_then_opsd or grpo) trains in the train container and samples rollouts and probes in the dev
# container, which is the one that reaches the replicas. Such a stage does its work as recorded
# sub-steps; when the next one belongs to the other container `rsi run` exits with status 75 and
# this script runs the same command there, back and forth until the stage is complete (at most
# RSI_MAX_HOPS times, default 64). With the default strategy (loss = sft) TRAIN is one pass in the
# train container, as the three steps above say.
#
# Track B (--config configs/track_b.yaml; the variable-loop checkpoint, rsi/pipeline/trackb.py): the
# same three steps. --urls are the student-pass replicas, the other replica groups are in the
# config's `track_b` section (scripts/serve_trackb.sh starts them; $RSI_TRACKB_TEACHER_URLS moves the
# teacher-pass group). TEACH with LoopCD (track_b.teach.loopcd.enabled) generates in the train
# container on the training GPU, so in step 1 the train container may run TEACH - and nothing else -
# when that stage hands over. --restart-servers is for Track A only.
#
# Evaluation isolation: when the run's configuration has eval.isolation.enabled, EVAL and PROMOTE
# are not done by step 3 but before it, through the eval box (scripts/eval_isolation.sh run: BUILD in
# the dev container, the gate in the box, EVAL + PROMOTE applied from its report); step 3 then goes
# on with META. The box takes both decisions in one pass, so --until EVAL also records PROMOTE.
# With isolation off that script does nothing.
#
# Serving: the stages talk to vLLM replicas that are ALREADY RUNNING (--urls, or `replicas.urls`
# of the config) and load the adapters they need into them at run time (POST
# /v1/load_lora_adapter; see rsi/pipeline/runtime.py). The replicas must have been started with
#     --enable-lora --max-lora-rank 64 --max-loras 2 (or more)   and   VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
# and mount <data root>/ckpt at /ckpt (the vllm0..3 services of docker/compose.yaml do). This script
# does not start or stop any server. RSI_MAX_LORAS (default 2) tells the stages how many adapters a
# replica may hold at once; RSI_CODE_VERSION, if set, replaces the git commit as the code version.
#
# Fallback, --restart-servers: for vLLM without run-time LoRA loading. The script then starts
# its own replicas on --serve-gpus (containers rsi-pipe-<run>-serve-<gpu>, about 8 minutes each
# time), first with the parent's adapter, and after TRAIN again with the modules of the serve
# manifest as --lora-modules. Only containers with that name prefix are ever removed.
#
# Every step is idempotent: completed stages and completed sub-steps of a stage are skipped by the
# state machine and finished model requests are reused from the registry, so after an interruption
# run the same command again. It continues in the container the generation was waiting for.
# Exit status: that of `rsi run` (0 done or stopped at --until, 2 needs attention, 3 META trials
# pending, 1 error).
#
# Usage: scripts/run_generation.sh --gen N [options]        (env variable in brackets)
#   --gen N               generation number                                   [RSI_GEN]
#   --run NAME            run name; data under <data root>/pipeline/NAME      [RSI_RUN, default main]
#   --urls URLS           comma-separated OpenAI base URLs of the replicas    [RSI_REPLICA_URLS]
#                         (default: replicas.urls of the config)
#   --train-gpu N         GPU index for training (train_sft uses one GPU)     [RSI_TRAIN_GPU, default: TRAIN_GPU of .env]
#   --config PATH         base config, relative to the repo                   [RSI_BASE_CONFIG, configs/base.yaml]
#   --until STATE         stop after this state
#   --allow-drift         continue a generation although the code or its configuration changed since it
#                         started (completed stages stay as recorded; passed to every `rsi run`)
#   --fork-from RUN       start the generation from run RUN's completed SELECT when both were started under
#                         the same pre-training conditions (`rsi fork`, rsi/orchestrator/fork.py); otherwise
#                         (or when RUN has not completed SELECT) compute it as usual
#   --dry-run             print the stage / server commands instead of running them (the derived
#                         config is still written and the generation's state is still read)
#  fallback only:
#   --restart-servers     start and restart vLLM from this script (see above) [RSI_RESTART_SERVERS=1]
#   --serve-gpus LIST     GPU indices for those servers                       [RSI_SERVE_GPUS, default 0,1,2,3]
#   --port-base P         their first host port                               [RSI_PORT_BASE, default 8100]
#   --keep-servers        leave them running at the end
#  sizes (written into a derived config under the run's data root; give the same values on every
#  invocation for a generation, otherwise the state machine reports drift):
#   --n-proposals N       proposal calls per PROPOSE          (strategy.curriculum.n_tasks)
#   --n-attempts N        student samples per task            (strategy.student.n_attempts)
#   --min-experiences N   below this SELECT loops to PROPOSE  (strategy.select.min_experiences)
#   --b-max-tokens N      teacher token budget per task       (strategy.teacher.b_max_tokens)
#   --max-tokens N        output cap of the standard config   (inference.standard.max_tokens)
#   --gate-items N        gate items per domain               (gate.items_per_domain)
#   --set KEY=VALUE       any other override (see rsi/pipeline/runconfig.py); repeatable
set -euo pipefail

cd "$(dirname "$0")/.."

GEN="${RSI_GEN:-}"
RUN="${RSI_RUN:-main}"
URLS="${RSI_REPLICA_URLS:-}"
# The training GPU: --train-gpu, else $RSI_TRAIN_GPU, else TRAIN_GPU of the GPU layout (.env, read by
# scripts/runs/layout.sh), so that a direct call does not train on a GPU that serves a replica.
if [[ -z "${RSI_TRAIN_GPU:-}" ]]; then
  RSI_TRAIN_GPU="$(bash scripts/runs/layout.sh env 2>/dev/null | sed -n 's/^export RSI_TRAIN_GPU=//p')" || true
fi
TRAIN_GPU="${RSI_TRAIN_GPU:-0}"
BASE_CONFIG="${RSI_BASE_CONFIG:-configs/base.yaml}"
RESTART="${RSI_RESTART_SERVERS:-0}"
SERVE_GPUS="${RSI_SERVE_GPUS:-0,1,2,3}"
PORT_BASE="${RSI_PORT_BASE:-8100}"
UNTIL=""
FORK_FROM=""
DRIFT=()
KEEP=0
DRY=0
SETS=()

die() { echo "run_generation: $*" >&2; exit 64; }
need() { [[ $# -ge 2 ]] || die "$1 needs a value"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gen) need "$@"; GEN="$2"; shift 2 ;;
    --run) need "$@"; RUN="$2"; shift 2 ;;
    --urls) need "$@"; URLS="$2"; shift 2 ;;
    --train-gpu) need "$@"; TRAIN_GPU="$2"; shift 2 ;;
    --config) need "$@"; BASE_CONFIG="$2"; shift 2 ;;
    --until) need "$@"; UNTIL="$2"; shift 2 ;;
    --fork-from) need "$@"; FORK_FROM="$2"; shift 2 ;;
    --allow-drift) DRIFT=(--allow-drift); shift ;;
    --dry-run) DRY=1; shift ;;
    --restart-servers) RESTART=1; shift ;;
    --serve-gpus) need "$@"; SERVE_GPUS="$2"; shift 2 ;;
    --port-base) need "$@"; PORT_BASE="$2"; shift 2 ;;
    --keep-servers) KEEP=1; shift ;;
    --n-proposals) need "$@"; SETS+=("strategy.curriculum.n_tasks=$2"); shift 2 ;;
    --n-attempts) need "$@"; SETS+=("strategy.student.n_attempts=$2"); shift 2 ;;
    --min-experiences) need "$@"; SETS+=("strategy.select.min_experiences=$2"); shift 2 ;;
    --b-max-tokens) need "$@"; SETS+=("strategy.teacher.b_max_tokens=$2"); shift 2 ;;
    --max-tokens) need "$@"; SETS+=("inference.standard.max_tokens=$2"); shift 2 ;;
    --gate-items) need "$@"; SETS+=("gate.items_per_domain=$2"); shift 2 ;;
    --set) need "$@"; SETS+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done

[[ "$GEN" =~ ^[0-9]+$ ]] || die "--gen N is required"
[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "bad --run name '$RUN'"
[[ "$TRAIN_GPU" =~ ^[0-9]+$ ]] || die "--train-gpu takes one GPU index"
[[ "$SERVE_GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "bad --serve-gpus '$SERVE_GPUS'"
STATES="ANALYZE PROPOSE STUDENT TEACH VERIFY SELECT TRAIN BUILD EVAL PROMOTE META"
if [[ -n "$UNTIL" && " $STATES " != *" $UNTIL "* ]]; then die "--until must be one of: $STATES"; fi
# rank of the state to stop after (META when not given); steps past it are not started
stop_rank=11; i=0
for s in $STATES; do i=$((i + 1)); if [[ "$s" == "$UNTIL" ]]; then stop_rank=$i; fi; done

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml)

# Paths inside the dev / train containers (the data root is mounted at /data) and inside vLLM
# (<data root>/ckpt is mounted at /ckpt).
ROOT="/data/pipeline/$RUN"
CKPT_DIR="/data/ckpt/pipeline/$RUN"
SERVE_PREFIX="/ckpt/pipeline/$RUN"
CONF="$ROOT/config/base.yaml"

log() { printf '[run_generation %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
run() { if [[ $DRY -eq 1 ]]; then { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; } >&2; else "$@"; fi; }

# Each container may only run the stages that belong in it (rsi/pipeline/__init__.py), and is told
# which one it is, so that a stage can ask for the other one (rsi/orchestrator/stages.py). TRAIN is
# allowed in both: its sub-steps are split between them.
CENV=(-e "RSI_CKPT_DIR=$CKPT_DIR" -e "RSI_CKPT_SERVE_PREFIX=$SERVE_PREFIX" -e "RSI_CONFIG=$CONF")
# passed through when set: a fixed code version, how many adapters a replica holds (--max-loras), and
# Track B's settings file and teacher-pass replicas (rsi/pipeline/trackb.py)
for v in RSI_CODE_VERSION RSI_MAX_LORAS RSI_MAX_CONCURRENCY RSI_VERIFY_CONCURRENCY RSI_TRACKB_CONFIG \
         RSI_TRACKB_TEACHER_URLS; do
  if [[ -n "${!v:-}" ]]; then CENV+=(-e "$v=${!v}"); fi
done
DEV=("${COMPOSE[@]}" --profile dev run --rm -T "${CENV[@]}" -e "RSI_CONTAINER=dev"
     -e "RSI_ONLY_STATES=ANALYZE,PROPOSE,STUDENT,TEACH,VERIFY,SELECT,TRAIN,BUILD,EVAL,PROMOTE,META")
TRAIN=("${COMPOSE[@]}" --profile train run --rm -T "${CENV[@]}" -e "RSI_CONTAINER=train")
# What the train container may run: TRAIN. Only during step 1 it is TEACH instead (Track B: LoopCD
# generation); no stage of Track A hands over there, so the train container is not started in step 1.
TRAIN_STATES=TRAIN
RSI=(python -m rsi.cli --config "$CONF" --data-root "$ROOT")
HANDOFF=75  # rsi.orchestrator.state_machine.EXIT_NEEDS_CONTAINER: the same command in the other container
MAX_HOPS="${RSI_MAX_HOPS:-64}"

# rsi_dev [--until STATE]: exit status 2 means the generation needs attention (and stops this script)
rsi_dev() { run "${DEV[@]}" -e "RSI_REPLICA_URLS=$URLS" dev "${RSI[@]}" run --gen "$GEN" ${DRIFT[@]+"${DRIFT[@]}"} "$@"; }
rsi_train() {
  TRAIN_GPUS="$TRAIN_GPU" run "${TRAIN[@]}" -e "RSI_ONLY_STATES=$TRAIN_STATES" train "${RSI[@]}" run --gen "$GEN" ${DRIFT[@]+"${DRIFT[@]}"} "$@"
}

# run_span CONTAINER [--until STATE]: `rsi run` starting in CONTAINER (dev | train), following a stage
# that hands over (status 75) to the other container and back until the command ends otherwise.
# Returns that status; a non-zero one stops this script with it.
run_span() {
  local where="$1" rc hops=0; shift
  while :; do
    rc=0
    if [[ "$where" == train ]]; then rsi_train "$@" || rc=$?; else rsi_dev "$@" || rc=$?; fi
    if [[ $rc -ne $HANDOFF ]]; then return "$rc"; fi
    hops=$((hops + 1))
    if [[ $hops -ge $MAX_HOPS ]]; then
      echo "run_generation: generation $GEN handed over between the containers $hops times without finishing" >&2
      return 1
    fi
    if [[ "$where" == train ]]; then where=dev; else where=train; fi
    log "the stage continues in the $where container (hand-over $hops)"
  done
}

# gen_phase: prints pre | train | eval | done | insufficient, followed by ":dev" or ":train" when a
# stage has handed over and waits for that container. read_phase puts the two parts into PHASE and WAITING.
gen_phase() { "${DEV[@]}" dev python -m rsi.pipeline.build --config "$CONF" --data-root "$ROOT" phase --gen "$GEN"; }
read_phase() {
  local out
  out="$(gen_phase)"
  PHASE="${out%%:*}"; WAITING=""
  if [[ "$out" == *:* ]]; then WAITING="${out#*:}"; fi
}

# ------------------------------------------------------------- fallback: servers of our own
NAME_PREFIX="rsi-pipe-$RUN-serve"
IFS=',' read -r -a GPUS <<< "$SERVE_GPUS"
MODEL="$(sed -n 's/^RSI_MODEL=//p' "$ENV_FILE" | tail -n 1)"; MODEL="${RSI_MODEL:-${MODEL:-thinkingmachines/Inkling-2-Mini}}"

own_urls() {
  local out="" i
  for i in "${!GPUS[@]}"; do out+="${out:+,}http://127.0.0.1:$((PORT_BASE + i))/v1"; done
  printf '%s' "$out"
}

stop_servers() {
  local ids
  ids="$(docker ps -aq --filter "name=^${NAME_PREFIX}-")"
  [[ -z "$ids" ]] && return 0
  log "removing servers: $(docker ps -a --filter "name=^${NAME_PREFIX}-" --format '{{.Names}}' | tr '\n' ' ')"
  # shellcheck disable=SC2086
  run docker rm -f $ids > /dev/null
}

# start_servers MODULE...: one vLLM per serving GPU with these --lora-modules (name=path).
# A container already running with the same arguments is reused; anything else of ours is replaced.
start_servers() {
  local args=("$MODEL" --tensor-parallel-size=1 --reasoning-parser=inkling --tool-call-parser=inkling
              --enable-auto-tool-choice --seed=0)
  [[ $# -gt 0 ]] && args+=(--enable-lora --max-lora-rank 64 --max-loras "$#" --lora-modules "$@")
  local sig i name gpu port have want m
  sig="$(printf '%s\n' "${args[@]}" | sha256sum | cut -c1-16)"
  for i in "${!GPUS[@]}"; do
    gpu="${GPUS[$i]}"; port=$((PORT_BASE + i)); name="$NAME_PREFIX-$gpu"
    have="$(docker inspect -f '{{if .State.Running}}{{index .Config.Labels "rsi.sig"}}{{end}}' "$name" 2>/dev/null || true)"
    if [[ "$have" == "$sig" ]]; then log "$name already serves this configuration"; continue; fi
    if docker inspect "$name" > /dev/null 2>&1; then run docker rm -f "$name" > /dev/null; fi
    log "starting $name on GPU $gpu, port $port: ${args[*]}"
    VLLM_GPU="$gpu" run "${COMPOSE[@]}" run -d --name "$name" --label "rsi.sig=$sig" \
      -p "127.0.0.1:$port:8000" vllm-adhoc "${args[@]}" > /dev/null
  done
  [[ $DRY -eq 1 ]] && return 0
  # start-up takes about 8 minutes with LoRA (docs/compat.md); wait up to 30
  local deadline=$((SECONDS + 1800))
  for i in "${!GPUS[@]}"; do
    name="$NAME_PREFIX-${GPUS[$i]}"; port=$((PORT_BASE + i))
    until curl -sf "http://127.0.0.1:$port/health" > /dev/null; do
      if [[ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" != true ]]; then
        docker logs --tail 40 "$name" >&2 || true
        echo "run_generation: server $name exited during start-up" >&2; exit 1
      fi
      [[ $SECONDS -lt $deadline ]] || { echo "run_generation: $name not healthy after 30 minutes" >&2; exit 1; }
      sleep 10
    done
    for m in "$@"; do
      want="${m%%=*}"
      curl -sf "http://127.0.0.1:$port/v1/models" | grep -Eq "\"id\": ?\"$want\"" \
        || { echo "run_generation: $name is up but does not list $want" >&2; exit 1; }
    done
    log "$name is healthy"
  done
}

# serve_phase pre|eval: (re)start our servers with the LoRA modules of that phase
serve_phase() {
  local out
  MODULES=()
  if [[ $DRY -eq 1 && "$1" == eval ]]; then
    MODULES=("rsi-<candidate>=$SERVE_PREFIX/adapters/<hash>/vllm")
  else
    out="$("${DEV[@]}" dev python -m rsi.pipeline.build --config "$CONF" --data-root "$ROOT" \
             manifest --gen "$GEN" --phase "$1")"
    [[ -n "$out" ]] && mapfile -t MODULES <<< "$out"
  fi
  start_servers ${MODULES[@]+"${MODULES[@]}"}
}

# ---------------------------------------------------------------------------------------------
if [[ $RESTART -eq 1 ]]; then
  URLS="$(own_urls)"
  log "generation $GEN, run '$RUN': own servers on GPUs $SERVE_GPUS ($URLS), train GPU $TRAIN_GPU"
else
  log "generation $GEN, run '$RUN': replicas ${URLS:-<replicas.urls of the config>}, train GPU $TRAIN_GPU"
fi

# The derived configuration is a pure function of the base config and the overrides.
set_args=(); for s in ${SETS[@]+"${SETS[@]}"}; do set_args+=(--set "$s"); done
"${DEV[@]}" dev python -m rsi.pipeline.runconfig --base "$BASE_CONFIG" --out "$ROOT/config" \
  ${set_args[@]+"${set_args[@]}"} > /dev/null

read_phase
log "generation $GEN is at: $PHASE${WAITING:+ (a stage waits for the $WAITING container)}"
if [[ "$PHASE" == done ]]; then log "nothing to do"; exit 0; fi

# 0. the pre-training stages of a sibling run with the same conditions (dev instruction 2/2 item 2)
if [[ -n "$FORK_FROM" && "$PHASE" == pre ]]; then
  [[ "$FORK_FROM" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--fork-from needs a run name"
  rc=0
  run "${DEV[@]}" dev "${RSI[@]}" fork --from "/data/pipeline/$FORK_FROM" --gen "$GEN" || rc=$?
  case "$rc" in
    0) log "ANALYZE..SELECT of generation $GEN taken from run '$FORK_FROM' (same conditions)"; read_phase ;;
    6) log "run '$FORK_FROM' was started under other conditions: generation $GEN computes ANALYZE..SELECT itself" ;;
    *) exit "$rc" ;;
  esac
fi

# 1. ANALYZE .. SELECT (dev image). `--until SELECT` stops after every SELECT, also one that came
# up short and loops back to PROPOSE (at most twice), so this repeats until enough experiences
# are selected; the loop must not continue in the training image.
if [[ "$PHASE" == pre || "$PHASE" == insufficient ]]; then
  if [[ $RESTART -eq 1 ]]; then serve_phase pre; fi
  until_arg=SELECT; if [[ $stop_rank -lt 6 ]]; then until_arg="$UNTIL"; fi
  TRAIN_STATES=TEACH
  for pass in 1 2 3 4; do
    log "step 1 (pass $pass): ANALYZE..$until_arg"
    run_span "${WAITING:-dev}" --until "$until_arg"
    if [[ $stop_rank -lt 6 || $DRY -eq 1 ]]; then break; fi
    read_phase
    if [[ "$PHASE" != pre ]]; then break; fi
  done
  if [[ $stop_rank -ge 6 && $DRY -eq 0 && "$PHASE" != train ]]; then
    echo "run_generation: generation $GEN is at '$PHASE' after step 1, expected 'train'" >&2; exit 2
  fi
  TRAIN_STATES=TRAIN
fi
if [[ $stop_rank -le 6 ]]; then log "stopped after $UNTIL as requested"; exit 0; fi

# 2. TRAIN. It starts in the training image, or where an interrupted TRAIN was waiting, and moves
# between the two images as its sub-steps need. In the fallback, free the training GPU if one of
# our servers is on it (the on-policy rounds need run-time adapter loading and do not work there).
if [[ "$PHASE" == train || $DRY -eq 1 ]]; then
  if [[ $RESTART -eq 1 ]]; then
    for g in "${GPUS[@]}"; do
      if [[ "$g" == "$TRAIN_GPU" ]]; then stop_servers; fi
    done
  fi
  log "step 2: TRAIN on GPU $TRAIN_GPU"
  run_span "${WAITING:-train}" --until TRAIN
  WAITING=""
fi
if [[ $stop_rank -le 7 ]]; then log "stopped after TRAIN as requested"; exit 0; fi

# 3. BUILD (the adapter is converted already; load it into the replicas, check GET /models), EVAL,
# PROMOTE, META. In the fallback the servers are restarted with the manifest's modules first.
if [[ $RESTART -eq 1 ]]; then serve_phase eval; fi
# With eval.isolation.enabled the gate is drawn and judged in the eval box, never in the dev
# container: BUILD, the box, and EVAL + PROMOTE from its report happen here, and the `rsi run` below
# finds them done. The script decides by the run's configuration and does nothing with isolation
# off. Not while a stage is in the middle of a hand-over: the loop below finishes that one first.
if [[ $stop_rank -ge 9 && -z "$WAITING" ]]; then
  iso=(scripts/eval_isolation.sh run --gen "$GEN" --run "$RUN")
  if [[ -n "$URLS" ]]; then iso+=(--urls "$URLS"); fi
  if [[ $DRY -eq 1 ]]; then iso+=(--dry-run); fi
  iso+=(${DRIFT[@]+"${DRIFT[@]}"})
  log "evaluation isolation: ${iso[*]}"
  rc=0; "${iso[@]}" || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "run_generation: the isolated evaluation of generation $GEN ended with status $rc" >&2; exit "$rc"
  fi
fi
log "step 3: BUILD..${UNTIL:-META}"
if [[ -n "$UNTIL" ]]; then run_span "${WAITING:-dev}" --until "$UNTIL"; else run_span "${WAITING:-dev}"; fi

if [[ $RESTART -eq 1 && $KEEP -eq 0 ]]; then stop_servers; fi
log "generation $GEN finished; status: ${RSI[*]} status --gen $GEN"
