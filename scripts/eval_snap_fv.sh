#!/bin/bash
# はめ込み式コネクタでの評価（ForceVLA・π0 用）。推論サーバーはクラウドにあり、手元では中継（fv_relay.py）だけを動かす。
# 使い方: eval_snap_fv.sh <名前> <推論サーバーへのポート（ssh の転送の手元側）> <中継のポート> <回数> <種>
# 先に scripts/runpod_fv.sh serve と tunnel を済ませておく。出力は out/20261122_snap/<名前>。
B=$HOME/isaac_ws/ur3e_force_vla
name=$1; up=$2; port=$3; eps=$4; seed=$5
cd $B
setsid nohup third_party/ForceVLA/.venv/bin/python scripts/fv_relay.py --port $port --upstream_port $up > logs/server_$name.log 2>&1 < /dev/null &
for i in $(seq 1 60); do grep -q "READY" logs/server_$name.log 2>/dev/null && break; sleep 2; done
grep -q "READY" logs/server_$name.log || { echo "relay not ready"; tail -5 logs/server_$name.log; exit 1; }
OUTDIR=20261122_snap SCRIPT=snap_rollout_batch.py scripts/run_rollout.sh $name --controller remote --port $port --episodes $eps --num_envs 25 --seed $seed --force_noise 0.5 --sock_dz_mm 6 --shots 2 --video ${ROLLOUT_ARGS:-}
