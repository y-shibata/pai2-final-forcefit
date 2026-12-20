#!/bin/bash
# 学習し直したモデル（種 2000）を、前回と同じ 2 組の 50 条件で順に評価する
cd "$(dirname "$0")/.."
port=5560
for seed in 301 302; do for m in force noforce; do
  name=eval_${m}_s2000_e$seed; port=$((port+1))
  scripts/eval_act.sh $name train_runpod/act_${m}_s2000/checkpoints/last/pretrained_model $port 50 $seed --ensemble 0.01
  for i in $(seq 1 200); do grep -q "^\[R\] DONE\|Traceback\|ConnectionError" logs/$name.log 2>/dev/null && break; sleep 5; done
  sleep 8
done; done
echo QUEUE_DONE
