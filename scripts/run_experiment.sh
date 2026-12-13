#!/usr/bin/env bash
# Launch an experiment of docs/PLAN.md §8 from the HOST.
#
# configs/experiments/<ID>.yaml states the experiment as data: hypothesis, control, independent
# variables, budget, success and stop conditions, and for every arm the overrides (`--set` keys of
# scripts/run_generation.sh) that realise it with today's pipeline. `rsi experiment <ID>` turns an
# arm into commands and this script runs them one after the other:
#
#   generation arms   scripts/run_generation.sh --gen <seed> --run <ID>-<arm>-s<seed> --set ...
#                     (one fresh run per seed; seeds derive from the generation number)
#   lineage arms      scripts/run_lineage.sh --run <ID>-<arm> ... --set ...
#   host / dev arms   a script of the repository, on the host or in the dev container
#   common evaluation (experiments with `common_eval`: E2, E3, E4, E6, E7, ablation), last:
#                     scripts/experiments/common_eval.sh <ID> - every arm's candidate and the base model
#                     on one problem set drawn after all candidates are fixed, same inference seeds and
#                     inference.standard, in the eval box for a formal experiment; four measures and
#                     paired comparisons in <data root>/experiments/<ID>/common_eval/ (rsi/eval/compare.py).
#                     It stops when an arm run is unfinished; --common-eval runs this step alone
#
# An arm that today's pipeline cannot realise names what it needs in the file; it is not
# launched (asking for it by name is an error, without --arm it is left out with a message).
# A formal experiment (`formal: true` in its file: E2, E3, E4, E6, E7, E8, E9, ablation) rests on the independent evaluation:
# `rsi experiment` refuses it unless every arm that runs generations evaluates in the eval box on
# replicas of its own (export RSI_EVAL_REPLICA_URLS=URL,... for them; compared with the training
# replicas as the inference client reaches them, so a trailing slash or `localhost` for 127.0.0.1
# is the same server), and its plan starts with `preflight scripts/eval_isolation.sh probe` and
# `preflight scripts/eval_isolation.sh replicas ...` (the server instance behind every evaluation
# URL differs from every training one, by what the servers report), which must succeed (even with
# --keep-going) before anything is launched.
# Runs are resumable: after an interruption give the same command again. The commands use the
# replicas of the config; export RSI_REPLICA_URLS / RSI_TRAIN_GPU to choose others.
#
# Track B arms (E5, and `passes*` / `loopcd*` of E1) are generation arms with
# `--config configs/track_b.yaml`: the variable-loop checkpoint on its own replicas, which
# scripts/serve_trackb.sh starts. For them RSI_REPLICA_URLS must be unset or name the student-pass
# replicas - not the Inkling replicas of the other experiments.
# vLLM fixes the loop pass count when a replica starts, so before each Track B arm the plan has
# `preflight scripts/serve_trackb.sh ensure ...`: the replica groups are switched to the arm's pass
# counts where they differ (E5: 3, then 5, then 3 again) and verified on the servers (start arguments
# and a probe, rsi/serve/passcheck.py); when they do not serve the arm's counts nothing more is
# started. E5's common evaluation compares every arm's 1-pass student on one set, then, per teacher
# pass count after the same switch, each teacher condition's non-inferiority on the same items.
# The self-editing arms of E10 are host arms: scripts/run_selfwrite.sh, one run per seed, on the
# replicas of RSI_REPLICA_URLS and the training GPU RSI_TRAIN_GPU.
#
# GPU budget: `budget_gpu_hours` of the experiment file is a limit over all of its commands (every arm
# and seed, controls, Level-2 runs, the common evaluation; failed runs, retries and META included),
# kept in <data root>/experiments/<ID>/ledger.jsonl by `rsi experiment-ledger` (rsi/orchestrator/ledger.py).
# Before anything starts every entry gets its reservation (common_eval.reserve_gpu_hours or an estimate,
# arms' reserve_gpu_hours or equal shares); a plan whose fixed reservations exceed the budget is refused.
# Before each command the ledger checks the balance: nothing left for the entry stops the experiment
# (exit 4; --keep-going goes on with the next), an entry that used its reservation and ran before is
# skipped. A generation / lineage arm runs with its generation budget capped at what it may still use
# (--set budgets.generation.gpu_s=...). `rsi experiment-ledger ID report` shows spending and measures.
#
# Usage: scripts/run_experiment.sh ID [options]
#   ID              E0 .. E10, ablation, or the path of an experiment file
#   --arm NAME      one arm (default: every arm that can be run)
#   --seeds N       training seeds per arm (default: the experiment's)
#   --common-eval   only the common evaluation of the finished arms
#   --list          describe the experiment and its arms, launch nothing
#   --dry-run       print the commands instead of running them
#   --keep-going    go on with the next command when one fails (default: stop)
set -euo pipefail

cd "$(dirname "$0")/.."

ID=""; ARGS=(); LARGS=(); ESTARGS=(); DRY=0; LIST=0; KEEP=0
die() { echo "run_experiment: $*" >&2; exit 64; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm|--seeds) [[ $# -ge 2 ]] || die "$1 needs a value"; ARGS+=("$1" "$2"); LARGS+=("$1" "$2")
                   if [[ "$1" == --seeds ]]; then ESTARGS+=("$1" "$2"); fi
                   shift 2 ;;
    --common-eval) ARGS+=("$1"); shift ;;
    --list) LIST=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --keep-going) KEEP=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown argument $1" ;;
    *) [[ -z "$ID" ]] || die "one experiment at a time"; ID="$1"; shift ;;
  esac
done
[[ -n "$ID" ]] || die "which experiment? (E0 .. E10, ablation)"

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
DEV=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml --profile dev run --rm -T)
for v in RSI_REPLICA_URLS RSI_EVAL_REPLICA_URLS RSI_CODE_VERSION RSI_MAX_LORAS RSI_MAX_CONCURRENCY \
         RSI_TRACKB_TEACHER_URLS; do
  if [[ -n "${!v:-}" ]]; then DEV+=(-e "$v=${!v}"); fi
done
DEV+=(dev)
# The experiment files are read by the rsi package: here if it is installed (inside a container,
# a virtualenv), else in the dev container.
if python3 -c 'import rsi.cli' 2> /dev/null; then
  RSI=(python3 -m rsi.cli)
  # the ledger reads the data root as this process sees it (in the dev container: /data)
  [[ -n "${RSI_DATA_ROOT:-}" ]] || RSI_DATA_ROOT="$(sed -n 's/^RSI_DATA_ROOT=//p' "$ENV_FILE" | tail -1)"
  LEDGER=(python3 -m rsi.cli experiment-ledger "$ID" ${LARGS[@]+"${LARGS[@]}"} ${RSI_DATA_ROOT:+--data-root "$RSI_DATA_ROOT"})
else
  RSI=("${DEV[@]}" python -m rsi.cli)
  LEDGER=("${DEV[@]}" python -m rsi.cli experiment-ledger "$ID" ${LARGS[@]+"${LARGS[@]}"})
fi

if [[ $LIST -eq 1 ]]; then exec "${RSI[@]}" experiment "$ID" --list; fi

plan="$("${RSI[@]}" experiment "$ID" --entries ${ARGS[@]+"${ARGS[@]}"})"
[[ -n "$plan" ]] || { echo "run_experiment: nothing to run" >&2; exit 1; }
# before anything runs: the whole pipeline's estimate (every generation's stages, the common evaluation with
# its power design, the total against the budget; dev instruction 2/2 item 7) - shown, the owner decides
echo "run_experiment: estimate of experiment $ID (rsi experiment $ID --estimate):" >&2
"${RSI[@]}" experiment "$ID" --estimate ${ESTARGS[@]+"${ESTARGS[@]}"} >&2 || exit 4
# the experiment's GPU ledger: reservations of every entry before anything starts
if [[ $DRY -eq 1 ]]; then "${LEDGER[@]}" open --dry-run < /dev/null || true
else "${LEDGER[@]}" open < /dev/null || { echo "run_experiment: the experiment's GPU budget does not allow it; nothing is started" >&2; exit 4; }
fi
n=0; failed=0
while IFS= read -r line; do
  declare -a words="($line)"   # one shell-quoted command per line, written by `rsi experiment --entries`
  entry="${words[0]}"; where="${words[1]}"; cmd=("${words[@]:2}"); fatal=0
  case "$where" in
    preflight) [[ "${cmd[0]}" == scripts/* ]] || die "refusing to run '${cmd[0]}': a check must be a script of the repository"
               fatal=1 ;;
    host) [[ "${cmd[0]}" == scripts/* ]] || die "refusing to run '${cmd[0]}': a host command must be a script of the repository" ;;
    dev) cmd=("${DEV[@]}" "${cmd[@]}") ;;
    *) die "cannot read the plan line: $line" ;;
  esac
  n=$((n + 1))
  if [[ $DRY -eq 1 ]]; then { printf 'DRY:'; printf ' %q' "${cmd[@]}"; printf '\n'; } >&2; continue; fi
  if [[ "$entry" != "-" ]]; then  # the balance before the command; a generation / lineage arm gets its cap
    lrc=0; capw="$("${LEDGER[@]}" begin "$entry" < /dev/null)" || lrc=$?
    if [[ $lrc -eq 5 ]]; then echo "run_experiment: $entry used its reservation and ran before; not started again" >&2; continue; fi
    if [[ $lrc -ne 0 ]]; then
      echo "run_experiment: command $n ($entry) not started: no GPU budget left for it (status $lrc)" >&2
      failed=$((failed + 1)); [[ $KEEP -eq 1 ]] || exit 4; continue
    fi
    declare -a cap="($capw)"
    if [[ "${cap[0]:-}" == --entry-gpu-s ]]; then
      limit=(env "RSI_ENTRY_GPU_S=${cap[1]}" "RSI_ENTRY_STARTED_AT=${cap[3]}")
      if [[ "$where" == dev ]]; then
        cmd=("${DEV[@]}" "${limit[@]}" "${words[@]:2}")
      else
        cmd=("${limit[@]}" "${cmd[@]}")
      fi
    else
      cmd+=(${cap[@]+"${cap[@]}"})
    fi
  fi
  printf '[run_experiment %s] %s\n' "$(date +%H:%M:%S)" "${cmd[*]}" >&2
  rc=0; "${cmd[@]}" < /dev/null || rc=$?
  if [[ "$entry" != "-" ]]; then
    "${LEDGER[@]}" end "$entry" --status "$rc" < /dev/null || rc=$?
  fi
  if [[ $rc -ne 0 ]]; then
    echo "run_experiment: command $n ended with status $rc" >&2
    if [[ $fatal -eq 1 ]]; then echo "run_experiment: the check before the next commands failed; nothing more is started" >&2; exit "$rc"; fi
    failed=$((failed + 1)); [[ $KEEP -eq 1 ]] || exit "$rc"
  fi
done <<< "$plan"
if [[ $DRY -eq 0 ]]; then printf '[run_experiment %s] %d command(s) run, %d failed\n' "$(date +%H:%M:%S)" "$n" "$failed" >&2; fi
[[ $failed -eq 0 ]] || exit 2
