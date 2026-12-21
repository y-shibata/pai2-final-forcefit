#!/bin/bash
# 使い方: train_pi05.sh <名前> <データセットの場所> <歩数> <バッチ> [保存の間隔]
# 公開の π0.5（lerobot/pi05_base）を出発点に追加学習する。学習の種は環境変数 SEED（既定 1000）。
# 状態と動作のそろえ方は π0.5 の既定（分位点）。EXPERT_ONLY=true で動作を出す部分だけを学習する。
# train/<名前> に出力し、logs/train_<名前>.log にログを書く。背景で起動してすぐ戻る。
B="$(cd "$(dirname "$0")/.." && pwd)"
name=$1; root=$2; steps=$3; bs=$4; save=${5:-5000}
cd $B
mkdir -p train logs
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
setsid nohup .venv-lerobot/bin/lerobot-train \
  --dataset.repo_id=local/ur3e_peg --dataset.root=$root \
  --policy.path=lerobot/pi05_base --policy.device=${DEVICE:-cuda} --policy.push_to_hub=false \
  --trackio.enable=false \
  --policy.dtype=${DTYPE:-bfloat16} --policy.gradient_checkpointing=${GC:-true} \
  --policy.freeze_vision_encoder=false --policy.train_expert_only=${EXPERT_ONLY:-false} \
  --rename_map="{\"observation.images.front\": \"observation.images.base_0_rgb\", \"observation.images.wrist\": \"observation.images.left_wrist_0_rgb\"}" \
  --seed=${SEED:-1000} --steps=$steps --batch_size=$bs --num_workers=${WORKERS:-8} --save_freq=$save --log_freq=${LOGF:-200} \
  --output_dir=$B/train/$name --job_name=$name \
  > logs/train_$name.log 2>&1 < /dev/null &
echo "started train $name"
