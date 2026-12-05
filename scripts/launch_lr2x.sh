#!/bin/bash
# 学习率加倍实验：各场景在本场景原 lr 基础上 ×2，其余与 fm003 一致
cd "$(dirname "$0")/.." || exit 1

RUN_DIR="ckpt/sfm_vlm_untied_fm003_lr2x_150ep"
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR/logs"

declare -A LR2X=( [eth]=4.0e-4 [hotel]=8.0e-4 [univ]=1.2e-3 [zara1]=8.0e-4 [zara2]=8.0e-4 )

for scene in eth hotel univ zara1 zara2; do
  for attempt in 1 2 3; do
    nohup env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      python -u scripts/train.py \
        --config "config/ethucy_${scene}.yaml" \
        --data-root data/trajectory_standard \
        --space sfm_function \
        --prior-mode noise \
        --sfm-knots 4 \
        --sfm-tau 0.5 \
        --function-dt 0.4 \
        --set function_fm_weight=0.03 \
        --set lr="${LR2X[$scene]}" \
        --vlm-features features/scene_clip_mixed.pt \
        --epochs 150 \
        --K 20 \
        --steps 3 \
        --untied-noise \
        --seed 42 \
        --ckpt-dir "$RUN_DIR" \
        > "$RUN_DIR/logs/${scene}.log" 2>&1 < /dev/null &
    PID=$!
    sleep 25
    if grep -q "CUDA initialization" "$RUN_DIR/logs/${scene}.log"; then
      kill -9 "$PID" 2>/dev/null
      echo "${scene} cuda-init failed (attempt ${attempt}), retrying"
      sleep 10
      continue
    fi
    echo "${scene} started pid=${PID} lr=${LR2X[$scene]}"
    break
  done
done
