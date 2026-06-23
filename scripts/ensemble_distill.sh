#!/usr/bin/env bash
# Phase 4+5: train K=4 ensemble members (S1) then distill into a same-size student
# with BOTH off-policy GKD and on-policy forward-KL.
# Args: BESTWD BESTLR BESTEP  (fill from the WD/epoch sweep)
set -e
cd "$(dirname "$0")/.."
BESTWD=${1:-0.8}
BESTLR=${2:-1e-3}
BESTEP=${3:-16}
SCHED=${SCHED:-cosine}

# --- 4 ensemble members, one per GPU, different seeds ---
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$s python train.py \
    --n_layer 4 --d_model 256 --n_head 4 \
    --schedule "$SCHED" --lr "$BESTLR" --wd "$BESTWD" --epochs "$BESTEP" --seed "$s" \
    --out "runs/ens_m${s}" &
done
wait

# --- distillation: off-policy GKD and on-policy forward-KL (same-size student) ---
CUDA_VISIBLE_DEVICES=0 python distill.py --teachers "runs/ens_m*.pt" --mode off_policy \
  --schedule "$SCHED" --lr "$BESTLR" --wd "$BESTWD" --epochs "$BESTEP" \
  --real_frac 0.5 --out runs/distill_off &
CUDA_VISIBLE_DEVICES=1 python distill.py --teachers "runs/ens_m*.pt" --mode on_policy \
  --schedule "$SCHED" --lr "$BESTLR" --wd "$BESTWD" --epochs "$BESTEP" \
  --rollout_refresh 1 --out runs/distill_on &
wait

echo "compare: runs/ens_m*.json (members), runs/distill_off.json, runs/distill_on.json"
