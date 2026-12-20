#!/bin/bash
# はめ込み式コネクタでの評価。
# 使い方: eval_snap.sh <名前> <チェックポイント（pretrained_model の場所）> <ポート> <回数> <種> [推論サーバーへの追加の引数…]
# 推論サーバーを起動し、準備ができたら 25 環境のシミュレーターをつないで評価する。背景で起動してすぐ戻る。
# 出力は out/20261122_snap/<名前>。シミュレーターへの追加の引数は環境変数 ROLLOUT_ARGS で渡す。
B=$HOME/isaac_ws/ur3e_force_vla
name=$1; ckpt=$2; port=$3; eps=$4; seed=$5
shift 5
cd $B
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
setsid nohup .venv-lerobot/bin/python scripts/policy_server.py --ckpt $ckpt --port $port "$@" > logs/server_$name.log 2>&1 < /dev/null &
for i in $(seq 1 60); do grep -q "READY" logs/server_$name.log 2>/dev/null && break; sleep 2; done
grep -q "READY" logs/server_$name.log || { echo "server not ready"; tail -5 logs/server_$name.log; exit 1; }
OUTDIR=20261122_snap SCRIPT=snap_rollout_batch.py scripts/run_rollout.sh $name --controller remote --port $port --episodes $eps --num_envs 25 --seed $seed --force_noise 0.5 --sock_dz_mm 6 --shots 2 --video ${ROLLOUT_ARGS:-}
