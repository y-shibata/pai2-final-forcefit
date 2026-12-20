#!/bin/bash
# X-VLA の評価。条件は SmolVLA と同じ（はめ込み式コネクタ、開始のずれ 0〜1 mm、seed 301・302 の 100 条件、10 コマごとに推論）。
# 使い方: eval_queue_xvla.sh <force|noforce> <最初のポート> [すでに動いている評価の名前]
cd "$(dirname "$0")/.."
m=$1; port=$2; cur=$3
waitrun() { for i in $(seq 1 1080); do grep -q "^\[R\] DONE\|^Traceback\|ConnectionError" logs/$1.log 2>/dev/null && break; sleep 5; done; sleep 8; }
[ -n "$cur" ] && waitrun $cur
run_set() {  # $1 = 名前の頭, $2 = シミュレーターへの追加の引数
  export ROLLOUT_ARGS="$2"
  for seed in 301 302; do
    name=$1_${m}_e$seed; port=$((port+1))
    [ "$name" = "$cur" ] && continue
    echo "$(date +%H:%M:%S) start $name"
    scripts/eval_snap.sh $name train_runpod/xvla_${m}_snap1/checkpoints/last/pretrained_model $port 50 $seed --n_action_steps 10
    waitrun $name
  done
}
run_set xvla1eval "--max_offset_mm 1"
run_set xvlaa8eval "--max_offset_mm 1 --assist --assist_f 8"
echo QUEUE_DONE_$m
