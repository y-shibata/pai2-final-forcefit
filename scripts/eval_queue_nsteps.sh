#!/bin/bash
# 1 回の推論で実行する行動の数（n_action_steps）を 10 から減らした評価。力覚を見直す間隔を短くして、力あり・力なしを比べる。
# 条件はこれまでと同じ（はめ込み式コネクタ、開始のずれ 0〜1 mm、seed 301・302 の 100 条件）。
# 順番: 押し切りなし 2 歩 → 押し切りなし 1 歩 → 押し切り 8 N で 2 歩
cd "$(dirname "$0")/.."
port=5700
run_set() {  # $1 = 名前の頭, $2 = 歩数, $3 = シミュレーターへの追加の引数
  export ROLLOUT_ARGS="$3"
  for seed in 301 302; do for m in force noforce; do
    name=$1_${m}_e$seed; port=$((port+1))
    echo "$(date +%H:%M:%S) start $name"
    scripts/eval_snap.sh $name train_runpod/smolvla_${m}_snap1/checkpoints/last/pretrained_model $port 50 $seed --n_action_steps $2
    for i in $(seq 1 1080); do grep -q "^\[R\] DONE\|^Traceback\|ConnectionError" logs/$name.log 2>/dev/null && break; sleep 5; done
    sleep 8
  done; done
}
run_set ns2eval 2 "--max_offset_mm 1"
run_set ns1eval 1 "--max_offset_mm 1"
run_set ns2a8eval 2 "--max_offset_mm 1 --assist --assist_f 8"
echo QUEUE_DONE
