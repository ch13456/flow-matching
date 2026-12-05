#!/bin/bash
# 逐帧递增权重 WTA（loss_frame_weight_power=1.0），5 折并行
cd "$(dirname "$0")/.." || exit 1
RUN_DIR=ckpt/sfm_vlm_untied_fm003_fw1p0_150ep
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR/logs"

for scene in eth hotel univ zara1 zara2; do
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
      --set loss_frame_weight_power=1.0 \
      --vlm-features features/scene_clip_mixed.pt \
      --epochs 150 \
      --K 20 \
      --steps 3 \
      --untied-noise \
      --seed 42 \
      --ckpt-dir "$RUN_DIR" \
      > "$RUN_DIR/logs/${scene}.log" 2>&1 < /dev/null &
  echo "$scene started"
  sleep 6
done
