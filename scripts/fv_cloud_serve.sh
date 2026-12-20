#!/bin/bash
# クラウドの GPU 機で、学習した 1 本の推論サーバーを背景で起動する（手元の fv_relay.py から使う）。
# 使い方: scripts/fv_cloud_serve.sh <設定名> <GPU 番号> <歩（チェックポイントのフォルダ名）> <ポート>
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
cd "$B"
cfg=$1; gpu=$2; step=$3; port=$4
source scripts/fv_env.sh
export CUDA_VISIBLE_DEVICES=$gpu
cd third_party/ForceVLA
setsid nohup .venv/bin/python ../../scripts/policy_server_fv.py --config $cfg --ckpt checkpoints/$cfg/run1/$step \
  --port $port --keep_alive > "$B/logs/fvserve_$cfg.log" 2>&1 < /dev/null &
for i in $(seq 1 90); do grep -q "READY\|Traceback" "$B/logs/fvserve_$cfg.log" && break; sleep 2; done
grep "\[S\]" "$B/logs/fvserve_$cfg.log" | tail -2
# 最初の 1 回は計算の準備で数十秒かかるので、ここで 1 回動かしておく
.venv/bin/python ../../scripts/fv_batch_client.py $port 11 keep | tail -2
