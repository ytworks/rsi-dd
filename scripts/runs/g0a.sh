#!/usr/bin/env bash
# First real generation of the self-improvement loop (run "g0a", generation 0), at a small
# size chosen to exercise every stage end to end rather than to produce a strong candidate.
# Replicas and training GPU: the GPU layout of .env (INFER_GPUS / TRAIN_GPU, scripts/runs/layout.sh).
# The sizes must stay the same on every invocation; extra arguments are passed through, e.g.
#   scripts/runs/g0a.sh --until SELECT      # rollouts only
#   scripts/runs/g0a.sh                     # continue to the end
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSI_CODE_VERSION="${RSI_CODE_VERSION:-g0a}"   # pinned so that later commits do not count as drift
export RSI_MAX_LORAS="${RSI_MAX_LORAS:-4}"
exec scripts/runs/generation.sh --gen 0 --run g0a \
  --n-proposals 300 --n-attempts 8 --min-experiences 30 --max-tokens 16000 --gate-items 200 \
  --set strategy.curriculum.difficulty=0.9 \
  --set 'strategy.train.params={epochs: 2, batch_size: 1, grad_accum: 4, max_seq_len: 8192, rank: 16}' \
  "$@"
