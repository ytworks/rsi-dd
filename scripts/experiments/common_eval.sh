#!/usr/bin/env bash
# The common evaluation of an experiment's arms, from the HOST (rsi/eval/compare.py; the last step that
# `rsi experiment ID` plans for an experiment with `common_eval`, after every arm has finished).
#
# Every arm's candidate (one per training seed) and the base model answer ONE problem set, drawn once
# every candidate is fixed, with the same inference seeds at the experiment's inference.standard:
# accuracy, API calls, generated tokens and time on the same items, every arm paired with the control
# arms and with the base model. Results: <data root>/experiments/<ID>/common_eval/latest.json.
#
#   dev      python -m rsi.eval.compare experiment ID ...   evaluates there, or - when the experiment's
#                                                            evaluation is isolated (formal experiment,
#                                                            eval.isolation.enabled) - writes the box request
#   evalbox  python -m rsi.eval.compare box --request F     the isolated variant: admitted copies, a seed under
#                                                            the box secret, results kept in the protected store
#   dev      python -m rsi.eval.compare fetch --request F   the box's aggregate report into the result directory
#
# Usage: scripts/experiments/common_eval.sh ID [--seeds N] [--allow-incomplete] [--dry-run] [--accept-config]
#        [--items-per-domain N] [--inference-seeds M] [--suites standard,revision,tool_use]
# Replicas: $RSI_REPLICA_URLS (else the config's) here; in the box $RSI_EVAL_REPLICA_URLS (else
# eval.isolation.replica_urls), which must be evaluation replicas of their own. Idempotent: an
# interrupted evaluation continues from its finished chunks.
set -euo pipefail

cd "$(dirname "$0")/../.."

die() { echo "common_eval: $*" >&2; exit 64; }
ID=""; ARGS=(); BOX_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seeds|--items-per-domain|--inference-seeds|--suites)
      [[ $# -ge 2 ]] || die "$1 needs a value"; ARGS+=("$1" "$2"); shift 2 ;;
    --allow-incomplete|--dry-run) ARGS+=("$1"); shift ;;
    --accept-config) BOX_ARGS+=("$1"); shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown argument $1" ;;
    *) [[ -z "$ID" ]] || die "one experiment at a time"; ID="$1"; shift ;;
  esac
done
[[ -n "$ID" ]] || die "which experiment?"

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml)
PASS=()
for v in RSI_REPLICA_URLS RSI_EVAL_REPLICA_URLS RSI_MAX_LORAS RSI_MAX_CONCURRENCY RSI_CODE_VERSION RSI_ENTRY_GPU_S; do
  if [[ -n "${!v:-}" ]]; then PASS+=(-e "$v=${!v}"); fi
done
DEV=("${COMPOSE[@]}" --profile dev run --rm -T ${PASS[@]+"${PASS[@]}"} dev)
BOX=("${COMPOSE[@]}" --profile evalbox run --rm -T ${PASS[@]+"${PASS[@]}"} evalbox)

rc=0
out="$("${DEV[@]}" python -m rsi.eval.compare experiment "$ID" ${ARGS[@]+"${ARGS[@]}"})" || rc=$?
printf '%s\n' "$out"
if [[ $rc -ne 3 ]]; then exit "$rc"; fi           # 3: isolated - the request is written, the box evaluates

request="$(sed -n 's/^request //p' <<< "$out" | tail -n 1)"
[[ "$request" == /data/* ]] || die "no request path in the output of the dev step"
"${BOX[@]}" python -m rsi.eval.compare box --request "$request" ${BOX_ARGS[@]+"${BOX_ARGS[@]}"}
"${DEV[@]}" python -m rsi.eval.compare fetch --request "$request"
