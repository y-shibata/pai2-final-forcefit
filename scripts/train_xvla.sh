#!/bin/bash
# 使い方: train_xvla.sh <名前> <データセットの場所> <歩数> <バッチ> [保存の間隔]
# 公開の X-VLA（lerobot/xvla-base）を出発点に追加学習する。学習の種は環境変数 SEED（既定 1000）。
# 動作は auto（データの 3 個だけで学習）。状態と動作は平均と標準偏差でそろえる（力の値の桁が大きいため）。
# train/<名前> に出力し、logs/train_<名前>.log にログを書く。背景で起動してすぐ戻る。
B="$(cd "$(dirname "$0")/.." && pwd)"
name=$1; root=$2; steps=$3; bs=$4; save=${5:-5000}
cd $B
mkdir -p train logs
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
setsid nohup .venv-lerobot/bin/lerobot-train \
  --dataset.repo_id=local/ur3e_peg --dataset.root=$root \
  --policy.path=lerobot/xvla-base --policy.device=${DEVICE:-cuda} --policy.push_to_hub=false \
  --trackio.enable=false \
  --policy.dtype=${DTYPE:-bfloat16} --policy.action_mode=auto \
  --policy.freeze_vision_encoder=false --policy.freeze_language_encoder=false \
  --policy.train_policy_transformer=true --policy.train_soft_prompts=true \
  --policy.normalization_mapping="{\"STATE\": \"MEAN_STD\", \"ACTION\": \"MEAN_STD\", \"VISUAL\": \"IDENTITY\"}" \
  --rename_map="{\"observation.images.front\": \"observation.images.image\", \"observation.images.wrist\": \"observation.images.image2\"}" \
  --seed=${SEED:-1000} --steps=$steps --batch_size=$bs --num_workers=${WORKERS:-8} --save_freq=$save --log_freq=${LOGF:-200} \
  --output_dir=$B/train/$name --job_name=$name \
  > logs/train_$name.log 2>&1 < /dev/null &
echo "started train $name"
