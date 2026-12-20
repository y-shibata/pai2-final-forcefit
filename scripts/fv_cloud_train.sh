#!/bin/bash
# クラウドの GPU 機で、ForceVLA（力覚あり）か π0（力覚なし）を 1 本、背景で学習する。
# 使い方: scripts/fv_cloud_train.sh <設定名> <GPU 番号> [歩数] [バッチ] [保存間隔]
#   設定名: ur3e_snap1_forcevla か ur3e_snap1_pi0。バッチは 4 の倍数にする（力覚を混ぜる部品の決まり）
# 進み具合: grep "Step" logs/fvtrain_<設定名>.log | tail -1
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
cd "$B"
cfg=$1; gpu=$2; steps=${3:-10000}; bs=${4:-32}; save=${5:-2500}
source scripts/fv_env.sh
unset XLA_PYTHON_CLIENT_PREALLOCATE          # 学習では GPU のメモリを先にまとめて確保する（openpi の推奨）
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 CUDA_VISIBLE_DEVICES=$gpu
cd third_party/ForceVLA
setsid nohup .venv/bin/python scripts/train.py $cfg --exp-name=run1 --overwrite --batch-size $bs \
  --num-train-steps $steps --save-interval $save --keep-period $((save * 2)) --log-interval 100 \
  --num-workers 8 --no-wandb-enabled > "$B/logs/fvtrain_$cfg.log" 2>&1 < /dev/null &
echo "started $cfg gpu=$gpu steps=$steps batch=$bs"
