# ForceVLA 用の環境変数。source scripts/fv_env.sh で読み込む
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_LEROBOT_HOME=$B/data_fv        # 変換したデータセットの置き場
export OPENPI_DATA_HOME=$B/cache_openpi  # 公開の重みの置き場
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false
