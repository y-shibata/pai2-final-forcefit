#!/bin/bash
# 朝 8 時まで待ち、GPU に他の処理が無ければ歩数を減らした評価（eval_queue_nsteps.sh）を始める。他の処理があれば始めない。
cd "$(dirname "$0")/.."
until [ "$(date +%Y%m%d%H%M)" -ge 202611290800 ]; do sleep 60; done
apps=$(nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader)
if [ -n "$apps" ]; then echo "$(date) GPU に他の処理があるので始めません: $apps"; exit 0; fi
echo "$(date) 開始"
scripts/eval_queue_nsteps.sh
echo "$(date) 終了"
