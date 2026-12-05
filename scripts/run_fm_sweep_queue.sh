#!/bin/bash
# 夜间串行扫参队列：等当前全部训练结束后，依次跑 0.02/0.04/0.05/0.06/0.07/0.08 的 5 折
# 已有 checkpoint 的场景会跳过；每档结束后校验，缺失的场景自动补跑一次
cd /root/autodl-tmp/2/LR-SFM-Project || exit 1
LOG=logs/fm_sweep_queue.log
mkdir -p logs
SCENES="eth hotel univ zara1 zara2"
running() { ps -eo args= | grep -c '[t]rain\.py'; }
wait_idle() { while [ "$(running)" -gt 0 ]; do sleep 120; done; }

launch_scene() {  # $1=value $2=dir $3=scene
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  nohup env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    python -u scripts/train.py \
      --config "config/ethucy_$3.yaml" \
      --data-root data/trajectory_standard \
      --space sfm_function --prior-mode noise \
      --sfm-knots 4 --sfm-tau 0.5 --function-dt 0.4 \
      --vlm-features features/scene_clip_mixed.pt \
      --set function_fm_weight="$1" \
      --epochs 150 --K 20 --steps 3 --untied-noise --seed 42 \
      --ckpt-dir "$2" > "$2/logs/$3.log" 2>&1 &
  sleep 12
}

run_batch() {  # $1=value $2=dir
  local v="$1" rd="$2" s n=0
  mkdir -p "$rd/logs"
  for s in $SCENES; do
    if [ -f "$rd/ethucy/$s.pt" ]; then
      echo "[$(date '+%F %T')] fm=$v $s already done, skip" >> "$LOG"
    else
      launch_scene "$v" "$rd" "$s"; n=$((n+1))
    fi
  done
  if [ "$n" -eq 0 ]; then
    echo "[$(date '+%F %T')] fm=$v already complete" >> "$LOG"
    return
  fi
  echo "[$(date '+%F %T')] launched fm=$v ($n scenes) -> $rd" >> "$LOG"
  sleep 30
  wait_idle
  for s in $SCENES; do
    if [ ! -f "$rd/ethucy/$s.pt" ]; then
      echo "[$(date '+%F %T')] fm=$v $s missing checkpoint, retry" >> "$LOG"
      launch_scene "$v" "$rd" "$s"
      sleep 20
      wait_idle
    fi
  done
  echo "[$(date '+%F %T')] fm=$v batch finished: $(ls "$rd/ethucy" 2>/dev/null | tr '\n' ' ')" >> "$LOG"
}

echo "[$(date '+%F %T')] queue started, current train procs=$(running)" >> "$LOG"
wait_idle
run_batch 0.02 "ckpt/sfm_vlm_untied_fm0p02_150ep"

for v in 0.04 0.05 0.06 0.07 0.08; do
  tag=$(awk -v x="$v" 'BEGIN{printf "%02d", x*100}')
  run_batch "$v" "ckpt/sfm_vlm_untied_fm0p${tag}_150ep"
done

echo "[$(date '+%F %T')] queue done" >> "$LOG"
