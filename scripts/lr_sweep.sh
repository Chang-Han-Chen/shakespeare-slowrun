#!/usr/bin/env bash
# Phase 1: pick LR on S1 (3x log grid) with a short constant-LR run at wd=0.1.
set -e
cd "$(dirname "$0")/.."
for lr in 3e-4 1e-3 3e-3; do
  CUDA_VISIBLE_DEVICES=${GPU:-0} python train.py \
    --n_layer 4 --d_model 256 --n_head 4 \
    --schedule constant --lr "$lr" --wd 0.1 \
    --total_steps 400 --eval_interval 100 --eval_batches 50 \
    --out "runs/lr_${lr}" --save_ckpt 0
done
echo "compare runs/lr_*.json -> pick the LR with the lowest val, then fix it everywhere"
