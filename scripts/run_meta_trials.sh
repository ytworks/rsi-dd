#!/usr/bin/env bash
# Run the strategy trials that META of a generation planned, from the HOST (docs/PLAN.md §4.8;
# rsi/pipeline/meta.py describes the whole procedure).
#
# When `strategy.meta.enabled` is true, the META stage of generation N plans its trials and the
# generation stops there (`rsi run` and scripts/run_generation.sh exit with status 3). This
# script then runs every trial that has no result yet:
#
#   1. dev container    rsi.pipeline.meta prepare   the trial's sub-run <run>.meta-gNNNN-<trial>,
#                                                   starting from the model the next generation trains
#   2. run_generation.sh --gen 0 --run <sub-run> --config <trial config> --until BUILD
#                                                   PROPOSE .. TRAIN .. BUILD with the candidate
#                                                   strategy inside the trial's budget less a
#                                                   reserve for step 3; no gate
#   3. dev container    rsi.pipeline.meta collect   the trained adapter on the meta_dev split,
#                                                   paid from what the trial's budget has left
#                                                   (written to the sub-run's ledger, so META
#                                                   charges it to the generation); per-item
#                                                   results and a status file under
#                                                   <data root>/pipeline/<run>/meta/gen_NNNN/trials/<trial>/
#
# and afterwards the generation is run again, so that META reads the results and decides
# (scripts/run_lineage.sh does that; by hand: scripts/run_generation.sh --gen N --run NAME ...).
#
# A trial whose sub-run ends without an adapter because it ran out of budget, selected too few
# experiences or diverged, or whose evaluation finds no budget left or runs out of it, is recorded
# as failed: its candidate is dropped (PLAN §5). A sub-run
# that ends as `failed` (a server was down, a build broke) stops this script instead: fix the
# cause and run it again, or pass --accept-failed to drop that trial too. Trials run one after
# the other on the same replicas as the generation (two runs would unload each other's adapters).
# Every step is idempotent; after an interruption run the same command again.
#
# Usage: scripts/run_meta_trials.sh --run NAME --gen N [options]
#   --run NAME          run of the generation                                 [RSI_RUN, default main]
#   --gen N             generation whose META planned the trials              [RSI_GEN]
#   --urls URLS         replicas, as for scripts/run_generation.sh            [RSI_REPLICA_URLS]
#   --train-gpu N       GPU index for training                                [RSI_TRAIN_GPU, default 0]
#   --accept-failed     record a sub-run that ended as `failed` as a failed trial
#   --dry-run           print the commands instead of running them (nothing is read or started;
#                       trial ids appear as <trial>)
set -euo pipefail

cd "$(dirname "$0")/.."

GEN="${RSI_GEN:-}"
RUN="${RSI_RUN:-main}"
URLS="${RSI_REPLICA_URLS:-}"
TRAIN_GPU="${RSI_TRAIN_GPU:-0}"
ACCEPT=0
DRY=0

die() { echo "run_meta_trials: $*" >&2; exit 64; }
need() { [[ $# -ge 2 ]] || die "$1 needs a value"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gen) need "$@"; GEN="$2"; shift 2 ;;
    --run) need "$@"; RUN="$2"; shift 2 ;;
    --urls) need "$@"; URLS="$2"; shift 2 ;;
    --train-gpu) need "$@"; TRAIN_GPU="$2"; shift 2 ;;
    --accept-failed) ACCEPT=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done
[[ "$GEN" =~ ^[0-9]+$ ]] || die "--gen N is required"
[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "bad --run name '$RUN'"
[[ "$TRAIN_GPU" =~ ^[0-9]+$ ]] || die "--train-gpu takes one GPU index"

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
ROOT="/data/pipeline/$RUN"
CONF="$ROOT/config/base.yaml"
CENV=(-e "RSI_CKPT_DIR=/data/ckpt/pipeline/$RUN" -e "RSI_CKPT_SERVE_PREFIX=/ckpt/pipeline/$RUN" -e "RSI_CONFIG=$CONF"
      -e "RSI_REPLICA_URLS=$URLS")
for v in RSI_CODE_VERSION RSI_MAX_LORAS RSI_MAX_CONCURRENCY RSI_VERIFY_CONCURRENCY; do
  if [[ -n "${!v:-}" ]]; then CENV+=(-e "$v=${!v}"); fi
done
DEV=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml --profile dev run --rm -T "${CENV[@]}" dev)
META=(python -m rsi.pipeline.meta --config "$CONF" --data-root "$ROOT")
DRIVER=(scripts/run_generation.sh --gen 0 --until BUILD --train-gpu "$TRAIN_GPU")
if [[ -n "$URLS" ]]; then DRIVER+=(--urls "$URLS"); fi

log() { printf '[run_meta_trials %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
show() { { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; } >&2; }

if [[ $DRY -eq 1 ]]; then
  show "${DEV[@]}" "${META[@]}" trials --gen "$GEN"
  trials="<trial>"
else
  trials="$("${DEV[@]}" "${META[@]}" trials --gen "$GEN")"
fi
if [[ -z "$trials" ]]; then
  log "generation $GEN of run '$RUN' has no trial to run (state: ${META[*]} state --gen $GEN)"
  exit 0
fi

n=0
for t in $trials; do
  n=$((n + 1))
  log "trial $t"
  if [[ $DRY -eq 1 ]]; then
    show "${DEV[@]}" "${META[@]}" prepare --gen "$GEN" --trial "$t"
    sub="$RUN.meta-g$(printf '%04d' "$GEN")-$t"; conf="$ROOT/meta/gen_$(printf '%04d' "$GEN")/trials/$t/config/base.yaml"
    show "${DRIVER[@]}" --run "$sub" --config "$conf"
    show "${DEV[@]}" "${META[@]}" collect --gen "$GEN" --trial "$t"
    continue
  fi
  read -r sub conf < <("${DEV[@]}" "${META[@]}" prepare --gen "$GEN" --trial "$t")
  [[ -n "${sub:-}" && -n "${conf:-}" ]] || { echo "run_meta_trials: could not prepare trial $t" >&2; exit 1; }
  rc=0
  "${DRIVER[@]}" --run "$sub" --config "$conf" || rc=$?
  # 2: the sub-run ended without a candidate; `collect` decides whether that is a failed trial
  if [[ $rc -ne 0 && $rc -ne 2 ]]; then
    echo "run_meta_trials: the sub-run $sub of trial $t stopped with status $rc" >&2; exit "$rc"
  fi
  collect=(collect --gen "$GEN" --trial "$t"); if [[ $ACCEPT -eq 1 ]]; then collect+=(--accept-failed); fi
  "${DEV[@]}" "${META[@]}" "${collect[@]}" >&2
done
log "$n trial(s) finished; run the generation again so that META decides: scripts/run_generation.sh --gen $GEN --run $RUN ..."
