#!/bin/bash
# はめ込み式コネクタ（開始のずれ 0〜1 mm）: ForceVLA（力あり）と π0（力なし）を、ACT・SmolVLA と同じ 2 組の 50 条件で順に評価する
cd "$(dirname "$0")/.."
export ROLLOUT_ARGS="--max_offset_mm 1"
port=5600
for seed in 301 302; do for m in force noforce; do
  name=fv1eval_${m}_e$seed; port=$((port+1))
  [ $m = force ] && up=5581 || up=5582
  scripts/eval_snap_fv.sh $name $up $port 50 $seed
  for i in $(seq 1 720); do grep -q "^\[R\] DONE\|^Traceback\|ConnectionError" logs/$name.log 2>/dev/null && break; sleep 5; done
  sleep 8
done; done
echo QUEUE_DONE
