#!/bin/bash
# E0（最終課題・再現）: SmolVLA の力あり・力なしを 11 月と同じ 2 組の 50 条件で評価する。出力名は e0_ で始め、過去の出力に重ねない。
cd "$(dirname "$0")/.."
export ROLLOUT_ARGS="--max_offset_mm 1"
port=5690
for seed in 301 302; do for m in force noforce; do
  name=e0_smolvla1_${m}_e$seed; port=$((port+1))
  scripts/eval_snap.sh $name train_runpod/smolvla_${m}_snap1/checkpoints/last/pretrained_model $port 50 $seed --n_action_steps 10
  for i in $(seq 1 480); do grep -q "^\[R\] DONE\|^Traceback\|ConnectionError" logs/$name.log 2>/dev/null && break; sleep 5; done
  sleep 8
done; done
echo QUEUE_DONE
