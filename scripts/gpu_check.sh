#!/usr/bin/env bash
# ホストとコンテナの両方から GPU が見えるかを確認する。
set -u

echo "== kernel module =="
head -1 /proc/driver/nvidia/version 2>/dev/null || echo "nvidia kernel module not loaded"

echo "== host nvidia-smi =="
if ! nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv; then
  echo "FAIL: host nvidia-smi. カーネルモジュールとユーザーランドの版が違う場合は再起動が必要。"
  exit 1
fi

echo "== container nvidia-smi =="
docker run --rm --gpus all --entrypoint nvidia-smi "${VLLM_IMAGE:-vllm/vllm-openai@sha256:9224f65cc0f6526e5c4f964cd0bf818cfb3d3dd23095a9183942c4458c25c9b2}" \
  --query-gpu=index,name,memory.total --format=csv || { echo "FAIL: container GPU access"; exit 1; }

echo "OK"
