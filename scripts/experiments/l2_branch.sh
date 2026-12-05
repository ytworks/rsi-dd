#!/usr/bin/env bash
# L2c, branch-point trials (docs/PLAN.md §4.9): does the evolved strategy train better than the
# generation-0 strategy, and better than a random-search strategy?
#
# For every branch point g in --gens (PLAN: the six generations 0 .. 5) and every training seed
# s (PLAN: 2), three sub-runs start from M_g and train once inside the same budget
# (PROPOSE .. BUILD, no gate):
#
#   evolved  <run>.l2c-g<G>-s<S>-evolved   the strategy generation g ran with (what META made
#            of it so far). What META of generation g-1 spent on its trials is taken off this
#            arm's budget: the cost of evolving the strategy is part of its price.
#   gen0     <run>.l2c-g<G>-s<S>-gen0      the strategy of generation 0
#   random   <run>.l2c-g<G>-s<S>-random    a random-search strategy (uniform over the whitelist,
#            seeded by g) on top of the generation-0 strategy
#
# The three trained models answer the same items. E9 succeeds when evolved - gen0 has a positive
# lower bound at every branch point and evolved beats random over the branch points together
# (rsi.eval.l2.branch_points).
#
# Usage: scripts/experiments/l2_branch.sh --run NAME [--gens "0 1 2 3 4 5"] [--seeds 2] [options]
set -euo pipefail
cd "$(dirname "$0")/../.."
L2_NAME=l2_branch
source scripts/experiments/l2_common.sh
GENS="0 1 2 3 4 5"; SEEDS=2
l2_parse "$@"

for g in $GENS; do
  for ((s = 0; s < SEEDS; s++)); do
    for arm in evolved gen0 random; do
      sub="$RUN.l2c-g$g-s$s-$arm"; out="$L2_DIR/l2c/g$g/s$s"
      case "$arm" in
        evolved) strategy=(--strategy "gen:$g"); if [[ $g -gt 0 ]]; then strategy+=(--charge-meta-of "$((g - 1))"); fi ;;
        gen0) strategy=(--strategy gen:0) ;;
        random) strategy=(--strategy "random:$g") ;;
      esac
      l2_log "branch point $g, seed $s, $arm: $sub"
      l2_branch "$sub" --current "gen:$g" "${strategy[@]}" --budget-gpu-s "$BUDGET"
      if l2_drive "$sub" "$s"; then
        l2_eval "$sub" "$g" "$out" "$arm=candidate"
      else
        l2_log "sub-run $sub ended without a candidate; seed $s of branch point $g is incomplete"
      fi
    done
  done
done
l2_report
