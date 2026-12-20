#!/bin/bash
# はめ込み式コネクタ（開始のずれ 0〜1 mm）: 力あり・力なしの SmolVLA を、同じ 2 組の 50 条件で順に評価する
cd "$(dirname "$0")/.."
export ROLLOUT_ARGS="--max_offset_mm 1"
port=5590
for seed in 301 302; do for m in force noforce; do
  name=smolvla1eval_${m}_e$seed; port=$((port+1))
  scripts/eval_snap.sh $name train_runpod/smolvla_${m}_snap1/checkpoints/last/pretrained_model $port 50 $seed --n_action_steps ${NSTEPS:-10}
  for i in $(seq 1 480); do grep -q "^\[R\] DONE\|^Traceback\|ConnectionError" logs/$name.log 2>/dev/null && break; sleep 5; done
  sleep 8
done; done
echo QUEUE_DONE
