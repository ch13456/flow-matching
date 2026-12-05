#!/bin/bash
# 从已有 best 检查点续训 function_fm_weight=0.03 + 指定 endpoint 权重的 5 折
# 用法: bash scripts/resume_fm003_endpoint.sh <endpoint_weight> <tag>
set -u
EP="${1:?usage: $0 <endpoint_weight> <tag>}"
TAG="${2:?usage: $0 <endpoint_weight> <tag>}"
cd /root/autodl-tmp/2/LR-SFM-Project || exit 1
exec 9>"/tmp/resume_fm003_${TAG}.lock"
flock -n 9 || { echo "[abort] launcher already running"; exit 0; }
D="ckpt/sfm_vlm_untied_fm003_${TAG}_150ep"
mkdir -p "$D/logs"

for s in eth hotel univ zara1 zara2; do
  if [ ! -f "$D/ethucy/$s.pt" ]; then
    echo "[skip] $s no checkpoint"
    continue
  fi
  if ps -eo args --no-headers | grep '^python -u scripts/train.py' | grep -q "config/ethucy_$s.yaml.*ckpt-dir $D"; then
    echo "[skip] $s already running"
    continue
  fi
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  nohup env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    python -u scripts/train.py \
      --config "config/ethucy_$s.yaml" \
      --data-root data/trajectory_standard \
      --space sfm_function --prior-mode noise \
      --sfm-knots 4 --sfm-tau 0.5 --function-dt 0.4 \
      --vlm-features features/scene_clip_mixed.pt \
      --loss-endpoint-weight "$EP" \
      --set function_fm_weight=0.03 \
      --init-ckpt "$D/ethucy/$s.pt" \
      --epochs 150 --K 20 --steps 3 --untied-noise --seed 42 \
      --ckpt-dir "$D" >> "$D/logs/$s.log" 2>&1 &
  echo "[resume] $s pid=$! endpoint=$EP dir=$D"
  sleep 12
done
