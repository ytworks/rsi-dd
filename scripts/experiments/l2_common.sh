# Shared by the Level 2 drivers (scripts/experiments/l2_*.sh); sourced, not run.
#
# A Level 2 measurement (docs/PLAN.md §4.9) is made of sub-runs: sibling runs of the lineage's
# run that start from one of its checkpoints (rsi/pipeline/meta.py, "Sub-runs"). For each one:
#
#   l2_branch  SUB ARGS...     dev container: `rsi.pipeline.meta branch` on the lineage's run; writes
#                              the sub-run's configuration, /data/pipeline/SUB/branch/base.yaml
#   l2_drive   SUB SEED [UNTIL]  scripts/run_generation.sh --gen SEED --run SUB --until BUILD (no gate).
#                              A sub-run has no seed of its own: seeds derive from the generation
#                              number, so training seed s is generation s of a fresh sub-run.
#   l2_eval    SUB G DIR LABEL=CKPT...   dev container: the checkpoints on the same gate-like items;
#                              per-item results in DIR/<LABEL>.jsonl. In an ISOLATED run (eval.isolation.enabled:
#                              the formal E8 / E9) nothing is drawn or scored there: each model is only entered
#                              (DIR/<LABEL>.model.json: sub-run, checkpoint, served hash, conditions, GPU time)
#
#   l2_plan    MEASURE [CONTROLS]   dev container: record what the measure needs (--gens, --seeds; CONTROLS:
#                              same-condition branch points) in /data/pipeline/<run>/l2/<measure>/plan.json,
#                              before any sub-run starts. Merged with what was recorded: a later call for
#                              a subset of the generations never lowers the requirement.
#
#   l2_report  MEASURE         last: the measures. In an isolated run, once every sub-run is trained and every
#                              hash fixed: dev `rsi.eval.l2 request` (exit 3), evalbox `rsi.eval.l2 box` (the
#                              same private items for every model, scored on the evaluation replicas, the
#                              calibrated scale and paired bounds computed in the box; aggregates, counts and
#                              the commitments leave it), dev `rsi.eval.l2 fetch`; then `report` in either case.
#
# Results go to /data/pipeline/<run>/l2/<measure>/g<G>/s<S>/; `python -m rsi.eval.l2 report
# --run-root /data/pipeline/<run>` turns them into the measures that `rsi status` shows (in an isolated
# run from the box's report, /data/pipeline/<run>/l2/box/<measure>.json).
# A sub-run that ends without a candidate leaves its seed incomplete; the report uses complete seeds
# and lists what the plan needs and is missing (E9's L2c judgement is `incomplete` until nothing is).

RUN="${RSI_RUN:-main}"
URLS="${RSI_REPLICA_URLS:-}"
TRAIN_GPU="${RSI_TRAIN_GPU:-0}"
GENS=""                 # generations to measure at (M_g = the checkpoint generation g started from)
SEEDS=""                # training seeds per arm
DEPTH=1                 # L2c: generations of every branch line (l2_branch.sh --depth)
BUDGET=90000            # GPU-seconds per sub-run (PLAN: about 25 GPU-hours)
SPLIT=gate              # procedural split of the evaluation items ("gate 相当の問題")
EVAL_SEED=20261205      # the items of generation g are drawn with EVAL_SEED + g, never with a gate's seed
N_PER_TEMPLATE=150      # tasks per generator template
INFERENCE_SEEDS=3
DRY=0
SETS=()
BOX_ARGS=()             # eval box options (--accept-config): operator decisions the box records

l2_die() { echo "$L2_NAME: $*" >&2; exit 64; }
l2_usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; cat >&2 <<'USAGE'
common options:
  --run NAME            the lineage's run                                   [RSI_RUN, default main]
  --gens "G ..."        generations to measure at
  --seeds N             training seeds per arm
  --depth K             L2c only: generations every branch line trains from M_g      [default 1]
  --budget-gpu-s B      GPU-seconds of each sub-run                         [default 90000]
  --split S, --eval-seed N, --n-per-template K, --inference-seeds M
                        the evaluation items                                [gate, 20261205, 150, 3]
  --urls URLS, --train-gpu N   as for scripts/run_generation.sh
  --set KEY=VALUE       override of every sub-run's configuration; repeatable
  --accept-config       isolated run: let the eval box replace its pinned configuration / item conditions
  --dry-run             print the commands instead of running them; nothing is read or started
USAGE
}

l2_parse() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --run|--gens|--seeds|--depth|--budget-gpu-s|--split|--eval-seed|--n-per-template|--inference-seeds|--urls|--train-gpu|--set)
        [[ $# -ge 2 ]] || l2_die "$1 needs a value" ;;
    esac
    case "$1" in
      --run) RUN="$2"; shift 2 ;;
      --gens) GENS="$2"; shift 2 ;;
      --seeds) SEEDS="$2"; shift 2 ;;
      --depth) DEPTH="$2"; shift 2 ;;
      --budget-gpu-s) BUDGET="$2"; shift 2 ;;
      --split) SPLIT="$2"; shift 2 ;;
      --eval-seed) EVAL_SEED="$2"; shift 2 ;;
      --n-per-template) N_PER_TEMPLATE="$2"; shift 2 ;;
      --inference-seeds) INFERENCE_SEEDS="$2"; shift 2 ;;
      --urls) URLS="$2"; shift 2 ;;
      --train-gpu) TRAIN_GPU="$2"; shift 2 ;;
      --set) SETS+=("$2"); shift 2 ;;
      --accept-config) BOX_ARGS+=("$1"); shift ;;
      --dry-run) DRY=1; shift ;;
      -h|--help) l2_usage; exit 0 ;;
      *) l2_die "unknown argument $1" ;;
    esac
  done
  [[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || l2_die "bad --run name '$RUN'"
  [[ "$GENS" =~ ^[0-9]+(\ [0-9]+)*$ ]] || l2_die "--gens takes generation numbers separated by spaces"
  [[ "$SEEDS" =~ ^[1-9][0-9]*$ && "$BUDGET" =~ ^[0-9]+$ && "$EVAL_SEED" =~ ^[0-9]+$ ]] || l2_die "bad --seeds, --budget-gpu-s or --eval-seed"
  [[ "$DEPTH" =~ ^[1-9][0-9]*$ ]] || l2_die "bad --depth"
  if [[ "$DEPTH" -ne 1 && "$L2_NAME" != l2_branch ]]; then l2_die "--depth is an option of l2_branch.sh (L2c) only"; fi
  ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
  COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml)
  L2_DIR="/data/pipeline/$RUN/l2"
}

l2_log() { printf '[%s %s] %s\n' "$L2_NAME" "$(date +%H:%M:%S)" "$*" >&2; }
# l2_do CMD...: run it, or print it with --dry-run. Returns the command's status.
l2_do() { if [[ $DRY -eq 1 ]]; then { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; } >&2; else "$@"; fi; }

# l2_in dev|train NAME CMD...: CMD in that container, with the environment of run NAME
l2_in() {
  local image="$1" name="$2"; shift 2
  local env=(-e "RSI_CKPT_DIR=/data/ckpt/pipeline/$name" -e "RSI_CKPT_SERVE_PREFIX=/ckpt/pipeline/$name"
             -e "RSI_REPLICA_URLS=$URLS" -e "RSI_CONTAINER=$image") v
  for v in RSI_CODE_VERSION RSI_MAX_LORAS RSI_MAX_CONCURRENCY RSI_VERIFY_CONCURRENCY RSI_ENTRY_GPU_S RSI_ENTRY_STARTED_AT; do
    if [[ -n "${!v:-}" ]]; then env+=(-e "$v=${!v}"); fi
  done
  if [[ "$image" == train ]]; then
    TRAIN_GPUS="$TRAIN_GPU" l2_do "${COMPOSE[@]}" --profile train run --rm -T "${env[@]}" train "$@"
  else
    l2_do "${COMPOSE[@]}" --profile dev run --rm -T "${env[@]}" dev "$@"
  fi
}

l2_conf() { printf '/data/pipeline/%s/branch/base.yaml' "$1"; }                 # written by l2_branch
l2_meta() { printf '%s\n' python -m rsi.pipeline.meta --config "$2" --data-root "/data/pipeline/$1"; }

# l2_branch SUB ARGS...: make sub-run SUB from the lineage's run (ARGS: --current, --role, --strategy, ...)
l2_branch() {
  local sub="$1" sets=() s meta; shift
  for s in ${SETS[@]+"${SETS[@]}"}; do sets+=(--set "$s"); done
  mapfile -t meta < <(l2_meta "$RUN" "/data/pipeline/$RUN/config/base.yaml")
  l2_in dev "$RUN" "${meta[@]}" branch --to-run "$sub" "$@" ${sets[@]+"${sets[@]}"} > /dev/null
}

# l2_drive SUB SEED [UNTIL]: the generation driver on the sub-run. Status 2 (no candidate) is returned, not fatal.
l2_drive() {
  local args=(--gen "$2" --run "$1" --config "$(l2_conf "$1")" --until "${3:-BUILD}" --train-gpu "$TRAIN_GPU") rc=0
  if [[ $DRY -eq 0 && -n "${RSI_ENTRY_GPU_S:-}" ]]; then
    local cap
    cap="$(l2_in dev "$1" python -c 'import sys; from rsi.orchestrator.ledger import trial_cap; print(trial_cap(sys.argv[1], int(sys.argv[2])))' "$1" "$2")" || exit 4
    args+=(--set "budgets.generation.gpu_s=$cap")
  fi
  if [[ -n "$URLS" ]]; then args+=(--urls "$URLS"); fi
  l2_do scripts/run_generation.sh "${args[@]}" || rc=$?
  if [[ $rc -ne 0 && $rc -ne 2 ]]; then echo "$L2_NAME: sub-run $1 stopped with status $rc" >&2; exit "$rc"; fi
  return "$rc"
}

# l2_eval SUB G DIR LABEL=CKPT...: evaluate checkpoints of SUB on the items of generation G
l2_eval() {
  local sub="$1" g="$2" dir="$3" models=() m meta; shift 3
  for m in "$@"; do models+=(--model "$m"); done
  mapfile -t meta < <(l2_meta "$sub" "/data/pipeline/$sub/config/base.yaml")
  l2_in dev "$sub" "${meta[@]}" eval "${models[@]}" --split "$SPLIT" --seed "$((EVAL_SEED + g))" \
    --n-per-template "$N_PER_TEMPLATE" --inference-seeds "$INFERENCE_SEEDS" --out-dir "$dir" > /dev/null
}

# l2_plan MEASURE [CONTROLS]: record the plan; GENS without CONTROLS are the generations that are judged
l2_plan() {
  local measure="$1" controls="${2:-}" judged=() g
  for g in $GENS; do
    if [[ " $controls " != *" $g "* ]]; then judged+=("$g"); fi
  done
  l2_in dev "$RUN" python -m rsi.eval.l2 plan --dir "$L2_DIR" --measure "$measure" --gens "${judged[*]-}" \
    --seeds "$SEEDS" --controls "$controls" --depth "$DEPTH" > /dev/null
}

# l2_report MEASURE: the measures. An isolated run evaluates every entered model in the eval box first.
l2_report() {
  local measure="$1" rc=0 request="/data/pipeline/$RUN/l2/box/request-$1.json" env=() v
  l2_in dev "$RUN" python -m rsi.eval.l2 request --run-root "/data/pipeline/$RUN" --measure "$measure" > /dev/null \
    || rc=$?
  if [[ $DRY -eq 1 ]]; then rc=3; fi                  # show the isolated steps as well
  if [[ $rc -eq 3 ]]; then
    l2_log "$measure: isolated run - the eval box evaluates every model on items drawn with its secret"
    if [[ $DRY -eq 0 && -n "${RSI_ENTRY_GPU_S:-}" ]]; then
      local remaining
      remaining="$(l2_in dev "$RUN" python -c 'from rsi.orchestrator.ledger import entry_remaining; print(entry_remaining())')" || exit 4
      env+=(-e "RSI_ENTRY_GPU_S=$remaining")
    fi
    for v in RSI_EVAL_REPLICA_URLS RSI_MAX_LORAS RSI_MAX_CONCURRENCY; do
      if [[ -n "${!v:-}" ]]; then env+=(-e "$v=${!v}"); fi
    done
    l2_do "${COMPOSE[@]}" --profile evalbox run --rm -T ${env[@]+"${env[@]}"} evalbox \
      python -m rsi.eval.l2 box --request "$request" ${BOX_ARGS[@]+"${BOX_ARGS[@]}"}
    l2_in dev "$RUN" python -m rsi.eval.l2 fetch --request "$request" > /dev/null
  elif [[ $rc -ne 0 ]]; then
    echo "$L2_NAME: the $measure request for the eval box failed (status $rc)" >&2
  fi
  l2_log "done; measures: python -m rsi.eval.l2 report --run-root /data/pipeline/$RUN"
  l2_in dev "$RUN" python -m rsi.eval.l2 report --run-root "/data/pipeline/$RUN" > /dev/null
  if [[ $rc -ne 0 && $rc -ne 3 ]]; then exit "$rc"; fi
}
