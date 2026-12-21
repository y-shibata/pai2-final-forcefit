#!/bin/bash
# Diffusion Policy（言語なし）の学習。
# 使い方: train_diffusion.sh <名前> <データセットの場所> <更新の回数> <バッチ> [保存の間隔]
# 学習の種は環境変数 SEED（既定 1000）。train/<名前> に出力し、logs/train_<名前>.log にログを書く。背景で起動してすぐ戻る。
# 設定: 観測 2 コマ、予測 16 コマ、実行 10 コマ（評価の条件に合わせる）。画像は 216×288 に切り出す（学習時は位置を乱数で変える）。
B="$(cd "$(dirname "$0")/.." && pwd)"
name=$1; root=$2; steps=$3; bs=$4; save=${5:-10000}
cd $B
mkdir -p train logs
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
setsid nohup .venv-lerobot/bin/lerobot-train \
  --dataset.repo_id=local/ur3e_peg --dataset.root=$root \
  --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
  --trackio.enable=false \
  --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=10 --policy.drop_n_last_frames=5 \
  --policy.crop_shape="[216, 288]" --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10 \
  --seed=${SEED:-1000} --steps=$steps --batch_size=$bs --num_workers=${WORKERS:-8} --save_freq=$save --log_freq=200 \
  --output_dir=$B/train/$name --job_name=$name \
  > logs/train_$name.log 2>&1 < /dev/null &
echo "started train $name"
