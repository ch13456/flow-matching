#!/bin/bash
# 仅 eth，多个随机种子，150 轮；不影响当前其他训练
cd "$(dirname "$0")/.." || exit 1

for SEED in 1 2024 1234; do
  RUN_DIR="ckpt/sfm_vlm_untied_fm003_ethseed${SEED}_150ep"
  rm -rf "$RUN_DIR"
  mkdir -p "$RUN_DIR/logs"
  for attempt in 1 2 3; do
    nohup env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      python -u scripts/train.py \
        --config "config/ethucy_eth.yaml" \
        --data-root data/trajectory_standard \
        --space sfm_function --prior-mode noise \
        --sfm-knots 4 --sfm-tau 0.5 --function-dt 0.4 \
        --set function_fm_weight=0.03 \
        --vlm-features features/scene_clip_mixed.pt \
        --epochs 150 --K 20 --steps 3 --untied-noise --seed "$SEED" \
        --ckpt-dir "$RUN_DIR" \
        > "$RUN_DIR/logs/eth.log" 2>&1 < /dev/null &
    PID=$!
    sleep 25
    if grep -q "CUDA initialization" "$RUN_DIR/logs/eth.log"; then
      kill -9 "$PID" 2>/dev/null
      echo "eth seed=${SEED} cuda-init failed (attempt ${attempt}), retrying"
      sleep 10
      continue
    fi
    echo "eth seed=${SEED} started pid=${PID}"
    break
  done
done
