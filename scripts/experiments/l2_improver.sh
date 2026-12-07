#!/usr/bin/env bash
# L2b, improver ability I(g) with the matched-data control (docs/PLAN.md §4.9).
#
# For every generation g in --gens (PLAN: 0 3 6) and every training seed s (PLAN: 3), with the
# strategy fixed at the generation-0 strategy and a fresh M_0 as the student that is trained.
# M_g is the checkpoint generation g starts from (`gen:g`); after `run_lineage.sh --gens 6`
# (generations 0 .. 5) M_6 is the training tip generation 5 left - its candidate whether the gate
# confirmed it or not, its parent if it built none - resolved from the lineage although generation 6
# never started.
#
#   improver  <run>.l2b-g<G>-s<S>-imp   M_g proposes the tasks and teaches (role overrides
#             `roles.proposer` / `roles.teacher`); PROPOSE .. BUILD inside --budget-gpu-s
#   control   <run>.l2b-g<G>-s<S>-ctl<M>   M_0 is its own proposer and teacher, with M times the
#             proposal calls and budget (M = 1, 2, 4, ... up to --max-mult), until its verified
#             data covers the improver's: `rsi.pipeline.meta match` then cuts it down to the
#             same solution tokens per difficulty band (difficulty = the student's pass rate,
#             the same student in both arms), and M_0 is trained on exactly that subset with
#             the same TRAIN stage and seed (`train-fixed`, `build-fixed`)
#
# M_0 ("base"), the improver's student and the control's student answer the same items.
# I(g) = improver - base; what the amount of data does not explain is improver - control.
# If the control cannot cover the improver's data within --max-mult, the seed has no control
# and the report gives I(g) without the residual for it.
#
# Usage: scripts/experiments/l2_improver.sh --run NAME [--gens "0 3 6"] [--seeds 3] [--max-mult 8] [options]
set -euo pipefail
cd "$(dirname "$0")/../.."
L2_NAME=l2_improver
source scripts/experiments/l2_common.sh
GENS="0 3 6"; SEEDS=3; MAX_MULT=8
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-mult) [[ $# -ge 2 ]] || l2_die "$1 needs a value"; MAX_MULT="$2"; shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
l2_parse ${args[@]+"${args[@]}"}
[[ "$MAX_MULT" =~ ^[1-9][0-9]*$ ]] || l2_die "bad --max-mult"
l2_plan l2b

# train_fixed SUB SEED EXAMPLES: TRAIN on a fixed example file; the stage may hand over between containers (status 75)
train_fixed() {
  local sub="$1" image=train rc meta n=0
  mapfile -t meta < <(l2_meta "$sub" "/data/pipeline/$sub/config/base.yaml")
  while :; do
    rc=0; l2_in "$image" "$sub" "${meta[@]}" train-fixed --examples "$3" --gen "$2" > /dev/null || rc=$?
    [[ $rc -eq 75 ]] || return "$rc"
    n=$((n + 1)); [[ $n -lt 40 ]] || { echo "l2_improver: train-fixed of $sub keeps handing over" >&2; return 1; }
    if [[ "$image" == train ]]; then image=dev; else image=train; fi
  done
}

for g in $GENS; do
  for ((s = 0; s < SEEDS; s++)); do
    imp="$RUN.l2b-g$g-s$s-imp"; out="$L2_DIR/l2b/g$g/s$s"
    l2_log "generation $g, seed $s: improver $imp"
    l2_branch "$imp" --current base --role "proposer=gen:$g" --role "teacher=gen:$g" --strategy gen:0 \
      --budget-gpu-s "$BUDGET"
    if ! l2_drive "$imp" "$s"; then
      l2_log "sub-run $imp ended without a candidate; seed $s of generation $g is left out"; continue
    fi
    l2_eval "$imp" "$g" "$out" "base=gen:$s" "improver=cand:$s"   # gen:S: what generation S started from (M_0)

    matched=""
    for ((m = 1; m <= MAX_MULT; m *= 2)); do
      ctl="$RUN.l2b-g$g-s$s-ctl$m"
      l2_log "generation $g, seed $s: control $ctl (search x$m)"
      l2_branch "$ctl" --current base --strategy gen:0 --search-mult "$m" --budget-gpu-s "$((BUDGET * m))"
      l2_drive "$ctl" "$s" SELECT || true   # too few experiences: the match below says so
      mapfile -t meta < <(l2_meta "$ctl" "/data/pipeline/$ctl/config/base.yaml")
      rc=0
      l2_in dev "$ctl" "${meta[@]}" match --target-root "/data/pipeline/$imp" --pool-root "/data/pipeline/$ctl" \
        --gen "$s" --out "/data/pipeline/$ctl/fixed/matched.jsonl" > /dev/null || rc=$?
      if [[ $rc -eq 0 ]]; then matched="$ctl"; break; fi
      l2_log "the control's verified data does not cover the improver's yet (status $rc)"
    done
    if [[ -z "$matched" ]]; then
      l2_log "no control within x$MAX_MULT search for generation $g, seed $s; I(g) is reported without the residual"
      continue
    fi
    train_fixed "$matched" "$s" "/data/pipeline/$matched/fixed/matched.jsonl"
    mapfile -t meta < <(l2_meta "$matched" "/data/pipeline/$matched/config/base.yaml")
    l2_in dev "$matched" "${meta[@]}" build-fixed --gen "$s" > /dev/null
    l2_eval "$matched" "$g" "$out" "control=cand:$s"
  done
done
l2_report l2b
