#!/usr/bin/env bash
# L2c, branch-point trials (docs/PLAN.md §4.9): does the evolved strategy train better than the
# generation-0 strategy, and better than a random-search strategy?
#
# Branch point g is M_g, the checkpoint generation g of the lineage starts from (`gen:g`; for the
# generation after the last one, what that one left in force). The evolved strategy of branch
# point g is S_g, the strategy generation g runs with: the one META of generation g-1 chose, from
# trials it ran from this very M_g. So each branch point compares, on the model it was chosen for,
# the strategy the immediately preceding META chose. A lineage of six generations (0 .. 5, each
# with its META) gives the six branch points g = 1 .. 6, the default here; branch point 6 is the
# model generation 5 left in force with the strategy META of generation 5 chose.
#
# Branch point 0 has no evolved strategy (S_0 is the generation-0 strategy): evolved and gen0 are
# the same run there, and their difference is 0 by construction. Asked for (--gens "0 ..."), it is
# run as a same-condition control - a check of how far two identical runs differ - which the report
# shows under `same_condition` and never counts in the judgement.
#
# For every branch point g in --gens and every training seed s (PLAN: 2), three sub-runs start
# from M_g and train inside the same budget (PROPOSE .. BUILD, no gate) - once, or with --depth K
# as a line of K generations, each training from the one before with the arm's strategy kept
# (generations s*K .. s*K+K-1 of the sub-run). A line goes on whatever its intermediate models
# score: a strategy whose effect shows only after a few generations is not dropped after the first.
# A generation that ends without a candidate leaves the line's tip where it was and the next one
# trains from it; a depth at which nothing was trained yet is missing for that seed.
#
#   evolved  <run>.l2c-g<G>-s<S>-evolved   S_g. What META of generation g-1 spent on its trials is
#            taken off this arm's budget (spread over the line's generations): the cost of evolving
#            the strategy is part of its price.
#   gen0     <run>.l2c-g<G>-s<S>-gen0      the strategy of generation 0
#   random   <run>.l2c-g<G>-s<S>-random    a random-search strategy (uniform over the whitelist,
#            seeded by g) on top of the generation-0 strategy
#
# The trained models - every depth of every line - and M_g itself (`start`, the model all of them
# started from) answer the same items. Before anything starts, the planned branch points, seeds and
# depth are recorded (<run>/l2/l2c/plan.json). The judgement is made at the planned depth K:
# evolved - gen0 has a positive lower bound at every planned branch point and evolved beats random
# over them together (rsi.eval.l2.branch_points); while any planned branch point lacks a seed of
# any arm the judgement is `incomplete`. Depth 1 is reported apart as the immediate effect
# (`immediate`), and every depth in `by_depth` (models of depth k < K are stored as <arm>_d<k>). The report
# also has, per branch point and arm, the improvement over M_g on these target-domain items
# (`improvement_over_start`) and the GPU time the arm actually consumed (`gpu`: the sub-run's budget
# ledgers; the evolved arm with META's trials of generation g-1 added), and the improvement per
# GPU-hour. In an isolated run (the formal E9) the items are drawn and scored only in the eval box,
# after every sub-run is trained (scripts/experiments/l2_common.sh, l2_report).
#
# Usage: scripts/experiments/l2_branch.sh --run NAME [--gens "1 2 3 4 5 6"] [--seeds 2] [--depth 1] [options]
set -euo pipefail
cd "$(dirname "$0")/../.."
L2_NAME=l2_branch
source scripts/experiments/l2_common.sh
GENS="1 2 3 4 5 6"; SEEDS=2
l2_parse "$@"

controls=""
for g in $GENS; do
  if [[ $g -eq 0 ]]; then controls=0; fi
done
l2_plan l2c "$controls"

for g in $GENS; do
  for ((s = 0; s < SEEDS; s++)); do
    for arm in evolved gen0 random; do
      sub="$RUN.l2c-g$g-s$s-$arm"; out="$L2_DIR/l2c/g$g/s$s"
      case "$arm" in
        evolved) strategy=(--strategy "gen:$g")
                 if [[ $g -gt 0 ]]; then strategy+=(--charge-meta-of "$((g - 1))" --charge-over "$DEPTH"); fi ;;
        gen0) strategy=(--strategy gen:0) ;;
        random) strategy=(--strategy "random:$g") ;;
      esac
      if [[ $g -eq 0 ]]; then
        l2_log "branch point 0 (same-condition control: S_0 is the generation-0 strategy), seed $s, $arm: $sub"
      else
        l2_log "branch point $g, seed $s, $arm: $sub"
      fi
      l2_branch "$sub" --current "gen:$g" "${strategy[@]}" --budget-gpu-s "$BUDGET"
      trained=0
      for ((d = 1; d <= DEPTH; d++)); do
        gen=$((s * DEPTH + d - 1)); label="$arm"
        if [[ $d -lt $DEPTH ]]; then label="${arm}_d$d"; fi
        if l2_drive "$sub" "$gen"; then
          trained=1
        else
          l2_log "generation $gen of $sub (depth $d) ended without a candidate; the line goes on from its tip"
        fi
        if [[ $trained -eq 1 ]]; then
          l2_eval "$sub" "$g" "$out" "$label=current"   # the line's training tip after d generations
        else
          l2_log "nothing of $sub is trained at depth $d; seed $s of branch point $g is incomplete there"
        fi
      done
    done
  done
  # M_g itself on the same items: what every strategy improved on (what generation 0 of seed 0 started from)
  l2_eval "$RUN.l2c-g$g-s0-gen0" "$g" "$L2_DIR/l2c/g$g" start=gen:0
done
l2_report l2c
