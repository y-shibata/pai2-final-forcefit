#!/bin/bash
# π0.5 の評価。推論はクラウドの PC、シミュレーターは Ubuntu 機。条件は SmolVLA・X-VLA と同じ。
# 使い方: pi05_cloud_eval.sh <名前の頭> "<シミュレーターへの追加の引数>"
# 力あり = runpod_pi05（ポート 5581）、力なし = runpod_pi05b（ポート 5582）。トンネルは先に張っておく。
cd "$(dirname "$0")/.."
head=$1; rargs=$2
for seed in 301 302; do for m in force noforce; do
  if [ $m = force ]; then rp=scripts/runpod_pi05.sh; port=5581; else rp=scripts/runpod_pi05b.sh; port=5582; fi
  name=${head}_${m}_e$seed
  echo "$(date +%H:%M:%S) start $name"
  $rp ssh "cd /root/work && (HF_HUB_OFFLINE=1 setsid nohup .venv-lerobot/bin/python scripts/policy_server.py --ckpt train/pi05_${m}_snap1/checkpoints/last/pretrained_model --port $port --n_action_steps 10 > logs/server_$name.log 2>&1 < /dev/null &) ; for i in \$(seq 1 150); do grep -q \"READY\|Traceback\" logs/server_$name.log && break; sleep 2; done; tail -2 logs/server_$name.log | cut -c1-200"
  setsid nohup .venv-lerobot/bin/python scripts/fv_relay.py --port $((port+100)) --upstream_port $port > logs/relay_$name.log 2>&1 < /dev/null &
  for i in $(seq 1 30); do grep -q READY logs/relay_$name.log 2>/dev/null && break; sleep 1; done
  OUTDIR=20261122_snap SCRIPT=snap_rollout_batch.py scripts/run_rollout.sh $name --controller remote --port $((port+100)) --episodes 50 --num_envs 25 --seed $seed --force_noise 0.5 --sock_dz_mm 6 --shots 2 --video $rargs
  for i in $(seq 1 1080); do grep -q "^\[R\] DONE\|^Traceback\|ConnectionError" logs/$name.log 2>/dev/null && break; sleep 5; done; sleep 8
  echo "$(date +%H:%M:%S) end $name $(grep "^\[R\] SUMMARY" logs/$name.log | cut -c1-150)"
  tail -1 logs/relay_$name.log
  $rp ssh "tail -1 /root/work/logs/server_$name.log | cut -c1-200"
done; done
echo QUEUE_DONE_$head
