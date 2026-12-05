#!/bin/bash
# fm003 同配置，换随机种子（seed=7），用于方差评估与后续集成
cd "$(dirname "$0")/.." || exit 1

RUN_DIR="ckpt/sfm_vlm_untied_fm003_seed7_150ep"
SEED=7
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR/logs"

for scene in eth hotel univ zara1 zara2; do
  for attempt in 1 2 3; do
    nohup env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      python -u scripts/train.py \
        --config "config/ethucy_${scene}.yaml" \
        --data-root data/trajectory_standard \
        --space sfm_function --prior-mode noise \
        --sfm-knots 4 --sfm-tau 0.5 --function-dt 0.4 \
        --set function_fm_weight=0.03 \
        --vlm-features features/scene_clip_mixed.pt \
        --epochs 150 --K 20 --steps 3 --untied-noise --seed "$SEED" \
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
    echo "${scene} started pid=${PID} seed=${SEED}"
    break
  done
done
