#!/bin/bash
# 使い方: train_smolvla.sh <名前> <データセットの場所> <歩数> <バッチ> [保存の間隔]
# 公開の SmolVLA（lerobot/smolvla_base）を出発点に追加学習する。学習の種は環境変数 SEED（既定 1000）。
# train/<名前> に出力し、logs/train_<名前>.log にログを書く。背景で起動してすぐ戻る。
# DEVICE=cpu を付けると CPU で動かす（設定の確認用）。
B="$(cd "$(dirname "$0")/.." && pwd)"
name=$1; root=$2; steps=$3; bs=$4; save=${5:-5000}
cd $B
mkdir -p train logs
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
setsid nohup .venv-lerobot/bin/lerobot-train \
  --dataset.repo_id=local/ur3e_peg --dataset.root=$root \
  --policy.path=lerobot/smolvla_base --policy.device=${DEVICE:-cuda} --policy.push_to_hub=false \
  --trackio.enable=false \
  --rename_map="{\"observation.images.front\": \"observation.images.camera1\", \"observation.images.wrist\": \"observation.images.camera2\"}" \
  --seed=${SEED:-1000} --steps=$steps --batch_size=$bs --num_workers=${WORKERS:-8} --save_freq=$save --log_freq=${LOGF:-200} \
  --output_dir=$B/train/$name --job_name=$name \
  > logs/train_$name.log 2>&1 < /dev/null &
echo "started train $name"
