#!/usr/bin/env bash
# End-to-end smoke test of the product: one very small generation through every stage
# (propose -> student -> teacher -> verify -> select -> train -> build -> eval -> promote -> meta)
# against the running replicas. It checks that the plumbing works; the sizes are far too
# small to say anything about model quality.
#
# The replicas and the training GPU are those of the GPU layout in .env (INFER_GPUS / TRAIN_GPU,
# scripts/runs/layout.sh; default RTX PRO 6000 x 4: replicas on GPUs 0-2, training on GPU 3), the
# same layout `make serve` started. `make shake` runs this script.
#
#   scripts/runs/shake.sh [NAME] [extra run_generation.sh arguments, e.g. --until SELECT, --dry-run]
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=shake1
if [[ $# -gt 0 && "$1" != -* ]]; then NAME="$1"; shift; fi
export RSI_CODE_VERSION="${RSI_CODE_VERSION:-$NAME}"   # pinned so that commits during the run are not drift
export RSI_MAX_LORAS="${RSI_MAX_LORAS:-4}"
exec scripts/runs/generation.sh --gen 0 --run "$NAME" \
  --n-proposals 16 --n-attempts 4 --min-experiences 2 --max-tokens 6000 --gate-items 6 \
  --set strategy.curriculum.difficulty=0.9 \
  --set 'strategy.train.params={epochs: 1, batch_size: 1, grad_accum: 2, max_seq_len: 8192, rank: 16}' \
  "$@"
