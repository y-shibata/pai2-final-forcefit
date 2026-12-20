#!/bin/bash
# ForceVLA（π0 がもと・JAX）の環境を作る。Ubuntu 機でもクラウド（RunPod）でも同じ手順。
# 使い方: scripts/setup_forcevla_env.sh   （third_party/ForceVLA/.venv ができる）
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p "$B/third_party"; cd "$B/third_party"
if [ ! -d ForceVLA ]; then
  git clone -q https://github.com/ft-robotic/ForceVLA.git
  git -C ForceVLA checkout -q 79de88fdd0651d957a2b5212cae8995159c5ad65   # 2026-01-27 の版に固定
fi
cd ForceVLA
# 公開版の pyproject.toml には lerobot と openpi-client が無い。同梱の「copy」のほうが uv.lock と合っている
[ -f pyproject.toml.orig ] || { cp pyproject.toml pyproject.toml.orig; cp "pyproject copy.toml" pyproject.toml; }
# rlds の組（TensorFlow）は、力覚の混ぜ合わせ部品（flaxformer → aqtp）が読み込むので要る
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --inexact --group rlds
uv pip install --python .venv/bin/python --no-deps -e flaxformer aqtp
.venv/bin/python ../../scripts/patch_forcevla_config.py
.venv/bin/python ../../scripts/patch_forcevla_infer.py
.venv/bin/python -c "import jax, flaxformer, lerobot, openpi.models.pi0_force; print('jax', jax.__version__, jax.devices())"
echo SETUP_DONE
