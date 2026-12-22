#!/usr/bin/env bash
# Pilot of experiment E2 (PLAN §8): does SFT on the model's own shortest correct solutions
# improve accuracy and shorten outputs at the standard inference budget?
#
# This pilot takes its training tasks from the procedural generator, which the real system
# never does; see scripts/experiments/pilot_common.py. It is a check of the training and
# evaluation machinery and of the hypothesis, not a generation of the RSI loop.
#
# Phases (each skipped when its output exists, so the script can be rerun after a failure):
#   collect -> build examples -> train (one GPU) -> convert -> load into replicas -> evaluate -> compare
#
#   NAME=e2a scripts/experiments/pilot_e2.sh      (TRAIN_GPU from the GPU layout in .env unless set)
set -euo pipefail
cd "$(dirname "$0")/../.."

NAME="${NAME:-e2a}"
URLS="${URLS:-http://localhost:8000/v1,http://localhost:8001/v1,http://localhost:8002/v1,http://localhost:8003/v1}"
TRAIN_GPU="${TRAIN_GPU:-$(bash scripts/runs/layout.sh env 2>/dev/null | sed -n 's/^export RSI_TRAIN_GPU=//p')}"
TRAIN_GPU="${TRAIN_GPU:-0}"
N_PER_TEMPLATE="${N_PER_TEMPLATE:-24}"   # training tasks per template (25 templates)
SAMPLES="${SAMPLES:-4}"
LR="${LR:-1e-4}"
EPOCHS="${EPOCHS:-2}"
RANK="${RANK:-16}"
EVAL_N="${EVAL_N:-8}"                    # dev items per template (33 templates)
EVAL_SEED="${EVAL_SEED:-7}"
COLLECT_CONC="${COLLECT_CONC:-600}"
EVAL_CONC="${EVAL_CONC:-400}"
DATA_ROOT="${RSI_DATA_ROOT:-/mnt/nvme/rsi-dd}"

H="$DATA_ROOT/runs/pilot/$NAME"          # host paths
HC="$DATA_ROOT/ckpt/pilot/$NAME"
D="/data/runs/pilot/$NAME"               # the same directories inside the containers
DC="/data/ckpt/pilot/$NAME"
mkdir -p "$H" "$HC"

COMPOSE=(docker compose --env-file .env.example -f docker/compose.yaml)
dev()   { "${COMPOSE[@]}" --profile dev run --rm -T dev "$@"; }
train() { TRAIN_GPUS="$TRAIN_GPU" "${COMPOSE[@]}" --profile train run --rm -T train "$@"; }
log()   { echo "[$(date +%H:%M:%S)] $*"; }

log "collect"
dev python scripts/experiments/collect_samples.py --base "$URLS" --split diag --seed 100 \
    --n-per-template "$N_PER_TEMPLATE" --samples "$SAMPLES" --templates train \
    --concurrency "$COLLECT_CONC" --out "$D/samples.jsonl" 2>&1 | grep -v Container

log "build examples"
dev python scripts/experiments/build_sft_examples.py "$D/samples.jsonl" "$D/examples.jsonl" \
    2>/dev/null | tee "$H/build.json"

if [ ! -f "$HC/adapter/adapter_model.safetensors" ]; then
  log "train on GPU $TRAIN_GPU"
  train python scripts/train_sft.py "$D/examples.jsonl" "$DC" --lr "$LR" --epochs "$EPOCHS" --rank "$RANK" \
      --batch-size 1 --grad-accum 4 --max-seq-len 8192 --seed 0 > "$H/train.log" 2>&1
fi
log "train metrics: $(python3 -I -c "import json;m=json.load(open('$HC/metrics.json'));print({k:m.get(k) for k in ('steps','loss_first','loss_last','n_examples','n_dropped_too_long','wall_s','peak_vram_gb')})" 2>&1)"

log "convert and load"
dev python -m rsi.train.adapter_convert "$DC/adapter" "$DC/adapter_vllm" 2>/dev/null
IFS=',' read -ra U <<< "$URLS"
for u in "${U[@]}"; do
  curl -s -m 60 -X POST "$u/unload_lora_adapter" -H 'content-type: application/json' \
      -d "{\"lora_name\":\"pilot-$NAME\"}" >/dev/null || true
  curl -sf -m 120 -X POST "$u/load_lora_adapter" -H 'content-type: application/json' \
      -d "{\"lora_name\":\"pilot-$NAME\",\"lora_path\":\"/ckpt/pilot/$NAME/adapter_vllm\"}" >/dev/null
done

log "evaluate base and adapter on the same dev items"
ev() { dev python scripts/run_eval.py --base "$URLS" --split dev --seed "$EVAL_SEED" --n-per-template "$EVAL_N" \
           --concurrency "$EVAL_CONC" "$@" 2>/dev/null; }
[ -f "$H/eval_base.jsonl" ] || ev --model thinkingmachines/Inkling-2-Mini --ckpt base --out "$D/eval_base.jsonl" > "$H/eval_base.json" &
[ -f "$H/eval_cand.jsonl" ] || ev --model "pilot-$NAME" --ckpt "pilot-$NAME" --out "$D/eval_cand.jsonl" > "$H/eval_cand.json" &
wait
cat "$H/eval_base.json" "$H/eval_cand.json"

log "compare"
dev python scripts/experiments/compare_runs.py "$D/eval_cand.jsonl" "$D/eval_base.jsonl" 2>/dev/null | tee "$H/compare.json"
log "done"
