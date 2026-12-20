#!/bin/bash
# 使い方: run_rollout.sh <名前> <peg_rollout.py の残りの引数…>
# 環境変数 SCRIPT で peg_rollout_batch.py に切り替えられる。
# out/${OUTDIR:-20261122_act}/<名前> に出力し、logs/<名前>.log にログを書く。背景で起動してすぐ戻る。
B=$HOME/isaac_ws/ur3e_force_vla
name=$1
shift
cd $HOME/isaac_ws/IsaacLab
source ../env_isaaclab/bin/activate
export PYTHONUNBUFFERED=1
setsid nohup ./isaaclab.sh -p $B/scripts/${SCRIPT:-peg_rollout.py} --usd $B/assets/ur3e_2f85.usda --out $B/out/${OUTDIR:-20261122_act}/$name "$@" > $B/logs/$name.log 2>&1 < /dev/null &
echo "started $name"
