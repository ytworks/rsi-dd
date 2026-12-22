#!/usr/bin/env bash
# L2a, self-gain at a fixed budget (docs/PLAN.md §4.9): score(train(M_g)) - score(M_g).
#
# For every generation g in --gens and every training seed s, a sub-run <run>.l2a-g<G>-s<S>
# starts from M_g (the checkpoint generation g of the lineage started from) with the strategy
# generation g ran with, trains once inside --budget-gpu-s (PROPOSE .. BUILD, no gate), and
# M_g ("before") and the trained model ("after") answer the same items. With several training
# seeds, before and after are paired within each seed and the seeds enter the gain and its bound.
# The claim "self-improvement does not slow down" is a slope of the gain over g whose lower
# bound is not below 0 (rsi.eval.l2.self_gain_trend). Without this script the report still
# has the gain each generation measured on its own gate, at the generation's own budget.
#
# Usage: scripts/experiments/l2_self_gain.sh --run NAME --gens "0 1 2 3 4 5" [options]
set -euo pipefail
cd "$(dirname "$0")/../.."
L2_NAME=l2_self_gain
source scripts/experiments/l2_common.sh
SEEDS=1
l2_parse "$@"
l2_plan l2a

for g in $GENS; do
  for ((s = 0; s < SEEDS; s++)); do
    sub="$RUN.l2a-g$g-s$s"; out="$L2_DIR/l2a/g$g/s$s"
    l2_log "generation $g, seed $s: $sub"
    l2_branch "$sub" --current "gen:$g" --strategy "gen:$g" --budget-gpu-s "$BUDGET"
    if l2_drive "$sub" "$s"; then
      # gen:S of the sub-run is what its generation S started from (M_g); its candidate is the tip now
      l2_eval "$sub" "$g" "$out" "before=gen:$s" "after=cand:$s"
    else
      l2_log "sub-run $sub ended without a candidate; seed $s of generation $g is left out"
    fi
  done
done
l2_report l2a
