#!/bin/bash
# クラウドの GPU 機で、ACT を 2 本（力あり・力なし）同時に学習する。
# 使い方: scripts/cloud_train.sh [歩数] [バッチ]     （transfer/ur3e_peg_act.tar を展開したフォルダで実行する）
# 学習をやり直すとき: SEED=2000 TAG=_s2000 scripts/cloud_train.sh （種を変え、出力名の末尾に TAG を付ける）
# 進み具合: tail -f logs/train_act_force.log logs/train_act_noforce.log
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
cd "$B"
steps=${1:-12000}
bs=${2:-32}
export PATH=$HOME/.local/bin:$PATH
[ -x .venv-lerobot/bin/lerobot-train ] || scripts/setup_train_env.sh
# 既存の環境も、GPU の確認や追加インストールの前に版を確かめる。
lerobot_version=$(.venv-lerobot/bin/python -c 'from importlib.metadata import version; print(version("lerobot"))' 2>/dev/null) || lerobot_version=不明
if [ "$lerobot_version" != "0.7.1" ]; then
  echo "LeRobot 0.7.1 が必要です（現在の版は ${lerobot_version}）。.venv-lerobot を削除して作り直してください。" >&2
  exit 2
fi
# GPU が見えないとき（GPU ドライバが古い機体）は、CUDA 12.8 向けの PyTorch に入れ替える
if ! .venv-lerobot/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  uv pip install --python .venv-lerobot/bin/python --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
  .venv-lerobot/bin/python -c "import torch; assert torch.cuda.is_available(), 'GPU が見えない'"
fi
export HF_HUB_OFFLINE=0     # 画像の特徴抽出器や公開モデルの重みを取得できるようにする
D=${DATA:-ur3e_peg}
if [ "${POLICY:-act}" = "smolvla" ]; then
  # SmolVLA: POLICY=smolvla。ONLY=force か ONLY=noforce で片方だけ起動できる（GPU のメモリを見てから 2 本目を足すため）
  .venv-lerobot/bin/python -c "import transformers, num2words" 2>/dev/null \
    || uv pip install --python .venv-lerobot/bin/python "lerobot[training,smolvla]==0.7.1"
  [ "${ONLY:-force}" = "force" ] && scripts/train_smolvla.sh smolvla_force${TAG} data/${D}_force $steps $bs 5000
  [ "${ONLY:-noforce}" = "noforce" ] && scripts/train_smolvla.sh smolvla_noforce${TAG} data/${D}_noforce $steps $bs 5000
  exit 0
fi
if [ "${POLICY:-act}" = "xvla" ]; then
  # X-VLA: POLICY=xvla。ONLY=force か ONLY=noforce で片方だけ起動できる
  .venv-lerobot/bin/python -c "import transformers" 2>/dev/null \
    || uv pip install --python .venv-lerobot/bin/python "lerobot[training,xvla]==0.7.1"
  [ "${ONLY:-force}" = "force" ] && scripts/train_xvla.sh xvla_force${TAG} data/${D}_force $steps $bs ${SAVE:-5000}
  [ "${ONLY:-noforce}" = "noforce" ] && scripts/train_xvla.sh xvla_noforce${TAG} data/${D}_noforce $steps $bs ${SAVE:-5000}
  exit 0
fi
if [ "${POLICY:-act}" = "diffusion" ]; then
  # Diffusion Policy: POLICY=diffusion。ONLY=force か ONLY=noforce で片方だけ起動できる
  [ "${ONLY:-force}" = "force" ] && scripts/train_diffusion.sh dp_force${TAG} data/${D}_force $steps $bs ${SAVE:-10000}
  [ "${ONLY:-noforce}" = "noforce" ] && scripts/train_diffusion.sh dp_noforce${TAG} data/${D}_noforce $steps $bs ${SAVE:-10000}
  exit 0
fi
scripts/train_act.sh act_force${TAG} data/${D}_force $steps $bs 4000
scripts/train_act.sh act_noforce${TAG} data/${D}_noforce $steps $bs 4000
