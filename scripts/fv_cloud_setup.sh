#!/bin/bash
# クラウドの GPU 機で、ForceVLA の環境を作り、学習の前に要るものをそろえる（何度実行してもよい）。
# 使い方: scripts/fv_cloud_setup.sh     （transfer/fv.tar を展開したフォルダで実行する）
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
cd "$B"; mkdir -p logs
scripts/setup_forcevla_env.sh
source scripts/fv_env.sh
cd third_party/ForceVLA
# 公開の π0 の重み（約 11 GB）と、文を区切る部品を先に取得する（2 本の学習が同時に取りに行かないようにする）
.venv/bin/python -c "
from openpi.shared import download
print(download.maybe_download('gs://openpi-assets/checkpoints/pi0_base/params'))
from openpi.models import tokenizer
tokenizer.PaligemmaTokenizer(48)"
# 正規化に使う統計（平均と標準偏差）を計算する
for c in ur3e_snap1_forcevla ur3e_snap1_pi0; do
  JAX_PLATFORMS=cpu .venv/bin/python scripts/compute_norm_stats.py --config-name $c > "$B/logs/fv_norm_$c.log" 2>&1
  ls assets/$c/*/norm_stats.json
done
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h "$B" | tail -1
echo FV_SETUP_DONE
