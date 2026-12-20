#!/bin/bash
# π0.5 の学習結果（更新 10,000 回の重みとログ）を 2 台から回収する。
cd "$(dirname "$0")/.."
for pair in "runpod_pi05 force" "runpod_pi05b noforce"; do set -- $pair
  (scripts/$1.sh ssh "tar -C /root/work/train -cf - pi05_$2_snap1/checkpoints/010000/pretrained_model" | tar -C train_runpod -xf - && ln -sfn 010000 train_runpod/pi05_$2_snap1/checkpoints/last && scripts/$1.sh ssh "tar -C /root/work -cf - logs" | tar -C train_runpod -xf - && echo "$(date +%H:%M:%S) FETCH_DONE_$2") &
done; wait; du -sh train_runpod/pi05_*; echo FETCH_ALL_DONE
