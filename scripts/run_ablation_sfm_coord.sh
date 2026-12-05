#!/usr/bin/env bash
# 消融：SFM(无VLM) vs 坐标空间流匹配(coord)，ETH/UCY 五折，各场景用自己的 lr / 轮数
set -u
cd /root/autodl-tmp/2/LR-SFM-Project || exit 1

launch() {
  local tag=$1 scene=$2 lr=$3 ep=$4 extra=$5
  local dir="ckpt/abl_${tag}_${scene}"
  mkdir -p "$dir/logs"
  local log="$dir/logs/${scene}.log"
  for attempt in 1 2 3; do
    env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      python -u scripts/train.py \
        --config "config/ethucy_${scene}.yaml" --data-root data/trajectory_standard \
        --prior-mode noise $extra \
        --set lr="$lr" --set ema_decay=0.985 \
        --epochs "$ep" --K 20 --steps 3 --untied-noise --seed 42 \
        --ckpt-dir "$dir" > "$log" 2>&1 < /dev/null &
    local pid=$!
    sleep 12
    if grep -q "CUDA initialization" "$log" 2>/dev/null; then
      echo "retry $tag/$scene attempt $attempt (CUDA init)"
      kill -9 "$pid" 2>/dev/null
      sleep 5
    else
      echo "launched $tag/$scene lr=$lr ep=$ep pid=$pid"
      return 0
    fi
  done
  echo "FAILED $tag/$scene"
}

SFM_EXTRA="--space sfm_function --sfm-knots 4 --sfm-tau 0.5 --function-dt 0.4 --set function_fm_weight=0.03"
COORD_EXTRA="--space coord --set function_fm_weight=0"

# 各场景自己的 lr / 轮数
declare -A LR=( [eth]=2.0e-4 [hotel]=5.0e-4 [univ]=6.0e-4 [zara1]=6.0e-4 [zara2]=5.0e-4 )
declare -A EP=( [eth]=30 [hotel]=150 [univ]=150 [zara1]=150 [zara2]=150 )
SCENES="eth hotel univ zara1 zara2"

for s in $SCENES; do
  launch sfm_novlm "$s" "${LR[$s]}" "${EP[$s]}" "$SFM_EXTRA"
done

for s in $SCENES; do
  launch coord "$s" "${LR[$s]}" "${EP[$s]}" "$COORD_EXTRA"
done

echo "ALL_LAUNCHED"
