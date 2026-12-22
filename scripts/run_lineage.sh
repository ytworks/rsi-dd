#!/usr/bin/env bash
# Run a lineage: generation after generation, from the HOST (docs/PLAN.md §5 and §9 Phase 5).
#
# The script keeps no state of its own. Before every step it asks the run what it needs next
# (`rsi next`, rsi/cli.py) and does that:
#
#   run G          scripts/run_generation.sh --gen G (starts the generation or continues it)
#   meta-trials G  META of G planned strategy trials (strategy.meta.enabled): scripts/run_meta_trials.sh,
#                  then generation G is run again and META decides
#   attention G    a stage failed, the budget ran out, or `lineage.max_no_candidate` generations
#                  in a row ended without a candidate: someone has to look         exit status 2
#
# and it ends with status 0 when --gens generations are over. Every generation trains from the
# training tip: the last candidate whose weights were built and verified, whatever the gate said of
# it - the gate's verdict (improvement confirmed or not, insufficient evidence) is recorded and
# reported, and nothing stops the lineage or forces META for generations that were not confirmed
# better (owner's policy, review of 2026-12-07). A generation that ends without a candidate (too
# few experiences, diverged training) is over: the tip stays where it was and the next generation
# starts. After an interruption, `rsi rollback` or `rsi adopt`, run the same command again; it
# continues from what is recorded (a generation a former rule stopped is finished and goes on).
#
# Sealed evaluation (PLAN §4.9, at most four uses per lineage): when the number of finished
# generations is listed in `lineage.sealed_generations` of the config (0 = the base model,
# before generation 0), the current checkpoint is evaluated once through
#     scripts/eval_isolation.sh sealed --lineage NAME --milestone G<k> --config ... (--base | --adapter DIR)
# or, where that script does not exist, `python -m rsi.eval.sealed` with the same arguments in the
# dev container. If neither exists the milestone is skipped with a message. A milestone that was
# evaluated is marked in <data root>/pipeline/NAME/sealed/, so it is not repeated; if the
# evaluation fails the loop stops (status 2) rather than train past the milestone.
#
# Usage: scripts/run_lineage.sh --run NAME --gens N [options] [arguments of run_generation.sh]
#   --run NAME        run name                                                [RSI_RUN, default main]
#   --gens N          stop when N generations are over (generations 0 .. N-1)
#   --retry           run a generation that needs attention once more (after its cause is fixed)
#   --no-sealed       do not run the sealed evaluation
#   --dry-run         print the commands of the whole loop instead of running them; nothing is
#                     read or started, and what depends on the run's state is shown as a condition
#   --urls URLS, --train-gpu N
#                     as for scripts/run_generation.sh; also used for the META trials
# Every other argument (--config, --set KEY=VALUE, --n-proposals ... ) is passed to
# scripts/run_generation.sh unchanged. Give the same ones on every invocation: they are the
# run's configuration, and a change is reported as drift by a generation that already started.
set -euo pipefail

cd "$(dirname "$0")/.."

RUN="${RSI_RUN:-main}"
GENS=""
URLS="${RSI_REPLICA_URLS:-}"
TRAIN_GPU="${RSI_TRAIN_GPU:-}"
RETRY=0
SEALED=1
DRY=0
PASS=()

die() { echo "run_lineage: $*" >&2; exit 64; }
need() { [[ $# -ge 2 ]] || die "$1 needs a value"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run) need "$@"; RUN="$2"; shift 2 ;;
    --gens) need "$@"; GENS="$2"; shift 2 ;;
    --urls) need "$@"; URLS="$2"; shift 2 ;;
    --train-gpu) need "$@"; TRAIN_GPU="$2"; shift 2 ;;
    --retry) RETRY=1; shift ;;
    --no-sealed) SEALED=0; shift ;;
    --dry-run) DRY=1; shift ;;
    --gen|--until) die "$1 belongs to scripts/run_generation.sh; the lineage loop chooses the generation" ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) PASS+=("$1"); shift ;;
  esac
done
[[ "$GENS" =~ ^[1-9][0-9]*$ ]] || die "--gens N is required"
[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "bad --run name '$RUN'"

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
ROOT="/data/pipeline/$RUN"
CONF="$ROOT/config/base.yaml"
CENV=(-e "RSI_CKPT_DIR=/data/ckpt/pipeline/$RUN" -e "RSI_CKPT_SERVE_PREFIX=/ckpt/pipeline/$RUN" -e "RSI_CONFIG=$CONF"
      -e "RSI_REPLICA_URLS=$URLS")
for v in RSI_CODE_VERSION RSI_MAX_LORAS RSI_MAX_CONCURRENCY RSI_VERIFY_CONCURRENCY; do
  if [[ -n "${!v:-}" ]]; then CENV+=(-e "$v=${!v}"); fi
done
DEV=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml --profile dev run --rm -T "${CENV[@]}" dev)
RSI=(python -m rsi.cli --config "$CONF" --data-root "$ROOT")
META=(python -m rsi.pipeline.meta --config "$CONF" --data-root "$ROOT")
COMMON=(--run "$RUN")
if [[ -n "$URLS" ]]; then COMMON+=(--urls "$URLS"); fi
if [[ -n "$TRAIN_GPU" ]]; then COMMON+=(--train-gpu "$TRAIN_GPU"); fi
GENERATION=(scripts/run_generation.sh "${COMMON[@]}" ${PASS[@]+"${PASS[@]}"})
TRIALS=(scripts/run_meta_trials.sh "${COMMON[@]}")

log() { printf '[run_lineage %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
show() { { printf 'DRY%s:' "$1"; shift; printf ' %q' "$@"; printf '\n'; } >&2; }

# sealed_command K ADAPTER: prints the words of the sealed evaluation of milestone G<K>, one per line
sealed_command() {
  local model=(--base); if [[ "$2" != base ]]; then model=(--adapter "$2"); fi
  local args=(--lineage "$RUN" --milestone "G$1" --config "$CONF" "${model[@]}")
  if [[ -x scripts/eval_isolation.sh ]]; then
    printf '%s\n' scripts/eval_isolation.sh sealed "${args[@]}"
  else
    printf '%s\n' "${DEV[@]}" python -m rsi.eval.sealed "${args[@]}"
  fi
}

if [[ $DRY -eq 1 ]]; then
  show "(if the run does not exist yet)" "${GENERATION[@]}" --gen 0 --until ANALYZE
  for ((g = 0; g <= GENS; g++)); do
    if [[ $SEALED -eq 1 ]]; then
      mapfile -t cmd < <(sealed_command "$g" "<base | adapter directory of gen:$g, what $g generations trained>")
      show "(if $g is in lineage.sealed_generations)" "${cmd[@]}"
    fi
    [[ $g -lt $GENS ]] || break
    show "" "${GENERATION[@]}" --gen "$g"
    show "(if it exits with 3: META planned trials)" "${TRIALS[@]}" --gen "$g"
    show "(then)" "${GENERATION[@]}" --gen "$g"
    show "" "${DEV[@]}" "${RSI[@]}" next
  done
  exit 0
fi

have_config() { "${DEV[@]}" test -f "$CONF"; }

# sealed_hook K: evaluate M_K - the weights generation K trains from, i.e. what the K generations before it
# trained (`gen:K`), whatever their gates decided - as milestone G<K> if the config lists K. Called with
# the number of generations that are over, so G6 is never a model of an earlier generation.
sealed_hook() {
  local k="$1" listed adapter cmd
  [[ $SEALED -eq 1 ]] || return 0
  listed="$("${DEV[@]}" python -c 'import sys; from rsi.orchestrator.config import load_config
print(int(int(sys.argv[2]) in load_config(sys.argv[1])[0].lineage.sealed_generations))' "$CONF" "$k")"
  [[ "$listed" == 1 ]] || return 0
  if "${DEV[@]}" test -f "$ROOT/sealed/G$k.done"; then return 0; fi
  if [[ ! -x scripts/eval_isolation.sh ]] && ! "${DEV[@]}" python -c \
      'import importlib.util as u, sys; sys.exit(0 if u.find_spec("rsi.eval.sealed") else 1)'; then
    log "sealed milestone G$k: neither scripts/eval_isolation.sh nor rsi.eval.sealed exists; skipped (not marked done)"
    return 0
  fi
  adapter="$("${DEV[@]}" "${META[@]}" adapter --ckpt "gen:$k")"
  mapfile -t cmd < <(sealed_command "$k" "$adapter")
  log "sealed milestone G$k: ${cmd[*]}"
  if ! "${cmd[@]}"; then
    echo "run_lineage: the sealed evaluation of milestone G$k failed; the lineage does not train past it." \
         "Fix it and run again, or pass --no-sealed." >&2
    exit 2
  fi
  "${DEV[@]}" sh -c 'mkdir -p "$1" && date -u +%FT%TZ > "$1/$2"' sh "$ROOT/sealed" "G$k.done"
}

if ! have_config; then
  # Nothing exists yet. The first stage of generation 0 writes the run's configuration and makes
  # the base model the current checkpoint, which is what a sealed milestone G0 evaluates.
  log "creating run '$RUN': generation 0 until ANALYZE"
  "${GENERATION[@]}" --gen 0 --until ANALYZE
fi

last=""; repeats=0
while :; do
  action=""; gen=""; completed=""
  read -r action gen completed < <("${DEV[@]}" "${RSI[@]}" next 2> /dev/null) || true
  [[ "$action" =~ ^(run|meta-trials|attention)$ && "$gen" =~ ^[0-9]+$ && "$completed" =~ ^[0-9]+$ ]] \
    || { echo "run_lineage: cannot read the state of run '$RUN' (${RSI[*]} next)" >&2; exit 1; }
  log "run '$RUN': $completed of $GENS generations over; next: $action $gen"
  if [[ "$action" != meta-trials ]]; then sealed_hook "$completed"; fi

  if [[ "$action/$gen" == "$last" ]]; then repeats=$((repeats + 1)); else repeats=0; last="$action/$gen"; fi
  if [[ $repeats -ge 2 ]]; then
    echo "run_lineage: no progress: '$action $gen' was asked for three times in a row" >&2; exit 1
  fi

  case "$action" in
    attention)
      if [[ $RETRY -eq 1 ]]; then
        RETRY=0; log "generation $gen needs attention; running it once more (--retry)"
      else
        "${DEV[@]}" "${RSI[@]}" next > /dev/null || true   # its reason, on stderr
        echo "run_lineage: generation $gen needs attention; see ${RSI[*]} status --gen $gen." \
             "Run again with --retry once the cause is fixed." >&2
        exit 2
      fi ;;
    meta-trials)
      "${TRIALS[@]}" --gen "$gen"
      continue ;;   # the next round runs the generation again and META decides
    run)
      if [[ $completed -ge $GENS ]]; then log "done: $GENS generations are over"; exit 0; fi ;;
  esac

  rc=0
  "${GENERATION[@]}" --gen "$gen" || rc=$?
  # 0: finished (or paused); 2: ended without a candidate or needs attention; 3: META planned trials.
  # What follows is decided by the next `rsi next`. Anything else is an error of the driver itself.
  if [[ $rc -ne 0 && $rc -ne 2 && $rc -ne 3 ]]; then
    echo "run_lineage: scripts/run_generation.sh --gen $gen stopped with status $rc" >&2; exit "$rc"
  fi
done
