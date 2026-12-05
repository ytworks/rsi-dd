#!/usr/bin/env bash
# End-to-end smoke test of the product: one very small generation through every stage
# (propose -> student -> teacher -> verify -> select -> train -> build -> eval -> promote -> meta)
# against the running replicas. It checks that the plumbing works; the sizes are far too
# small to say anything about model quality.
#
#   scripts/runs/shake.sh [NAME] [extra run_generation.sh arguments, e.g. --until SELECT]
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME="${1:-shake1}"; shift || true
export RSI_CODE_VERSION="${RSI_CODE_VERSION:-$NAME}"   # pinned so that commits during the run are not drift
export RSI_MAX_LORAS="${RSI_MAX_LORAS:-4}"
exec scripts/run_generation.sh --gen 0 --run "$NAME" \
  --urls http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1,http://127.0.0.1:8003/v1 \
  --train-gpu "${TRAIN_GPU:-7}" \
  --n-proposals 16 --n-attempts 4 --min-experiences 2 --max-tokens 6000 --gate-items 6 \
  --set strategy.curriculum.difficulty=0.9 \
  --set 'strategy.train.params={epochs: 1, batch_size: 1, grad_accum: 2, max_seq_len: 8192, rank: 16}' \
  "$@"
