#!/bin/bash
# 力の上限 10 N を付けて、学習済みの 4 本とお手本役を前回と同じ 2 組の 50 条件で順に評価する
cd "$(dirname "$0")/.."
export ROLLOUT_ARGS="--f_limit 10"
for seed in 301 302; do
  name=lim_expert_e$seed
  SCRIPT=peg_rollout_batch.py scripts/run_rollout.sh $name --controller expert --episodes 50 --num_envs 25 --seed $seed --force_noise 0.5 --shots 2 --f_limit 10
  for i in $(seq 1 100); do grep -q "^\[R\] DONE\|Traceback" logs/$name.log 2>/dev/null && break; sleep 5; done
  sleep 8
done
port=5570
for seed in 301 302; do for m in force noforce force_s2000 noforce_s2000; do
  name=lim_${m}_e$seed; port=$((port+1))
  scripts/eval_act.sh $name train_runpod/act_${m}/checkpoints/last/pretrained_model $port 50 $seed --ensemble 0.01
  for i in $(seq 1 200); do grep -q "^\[R\] DONE\|Traceback\|ConnectionError" logs/$name.log 2>/dev/null && break; sleep 5; done
  sleep 8
done; done
echo QUEUE_DONE
