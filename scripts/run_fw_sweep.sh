#!/bin/bash
# 逐帧权重指数扫参：p=0.5 与 p=2.0，各 5 折并行
cd "$(dirname "$0")/.." || exit 1

run_batch() {
  local power="$1"
  local tag="$2"
  local run_dir="ckpt/sfm_vlm_untied_fm003_${tag}_150ep"
  rm -rf "$run_dir"
  mkdir -p "$run_dir/logs"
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
        --set loss_frame_weight_power="$power" \
        --vlm-features features/scene_clip_mixed.pt \
        --epochs 150 \
        --K 20 \
        --steps 3 \
        --untied-noise \
        --seed 42 \
        --ckpt-dir "$run_dir" \
        > "$run_dir/logs/${scene}.log" 2>&1 < /dev/null &
    echo "${tag}/${scene} started"
    sleep 6
  done
}

run_batch 0.5 fw0p5
run_batch 2.0 fw2p0
