#!/bin/bash
# 学習と推論サーバー用の環境を作る。Ubuntu 機でもクラウド（RunPod・Brev）でも同じ手順。
# 使い方: scripts/setup_train_env.sh   （作業フォルダの直下に .venv-lerobot ができる）
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
cd "$B"
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv .venv-lerobot --python 3.12
uv pip install --python .venv-lerobot/bin/python "lerobot[training]==0.7.0"
.venv-lerobot/bin/python -c "import lerobot, torch; print('lerobot', lerobot.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
