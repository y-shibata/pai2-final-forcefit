#!/bin/bash
# はめ込み式コネクタ（開始のずれ 0〜1 mm）: SmolVLA（力あり・力なし）に制御側の押し切り（--assist）を足して評価する。
# seed 301・302 はこれまでと同じ 100 条件。seed 303 は押し切りの調整に使っていない新しい 50 条件。
cd "$(dirname "$0")/.."
export ROLLOUT_ARGS="--max_offset_mm 1 --assist"
port=5630
for seed in 301 302 303; do for m in force noforce; do
  name=assist1eval_${m}_e$seed; port=$((port+1))
  scripts/eval_snap.sh $name train_runpod/smolvla_${m}_snap1/checkpoints/last/pretrained_model $port 50 $seed --n_action_steps ${NSTEPS:-10}
  for i in $(seq 1 480); do grep -q "^\[R\] DONE\|^Traceback\|ConnectionError" logs/$name.log 2>/dev/null && break; sleep 5; done
  sleep 8
done; done
echo QUEUE_DONE
