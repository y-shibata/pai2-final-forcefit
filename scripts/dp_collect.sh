#!/bin/bash
# Diffusion Policy の学習が終わるのを待ち、重みとログを回収し、そろっていればクラウドの PC を削除する。
cd "$(dirname "$0")/.."
get() { scripts/runpod.sh ssh "tar -C /root/work/train -cf - dp_$1_snap1/checkpoints/030000/pretrained_model dp_$1_snap1/checkpoints/020000/pretrained_model" | tar -C train_runpod -xf - && ln -sfn 030000 train_runpod/dp_$1_snap1/checkpoints/last; }
until scripts/runpod.sh ssh "grep -q \"done force\|CHAIN_DONE\" /root/work/logs/dp_chain.log"; do sleep 120; done
echo "$(date +%H:%M:%S) force end"; get force; echo "$(date +%H:%M:%S) force fetched"
until scripts/runpod.sh ssh "grep -q CHAIN_DONE /root/work/logs/dp_chain.log"; do sleep 120; done
echo "$(date +%H:%M:%S) noforce end"; get noforce
scripts/runpod.sh ssh "tar -C /root/work -cf - logs" | tar -C train_runpod -xf -
scripts/runpod.sh ssh "cat /root/work/logs/dp_chain.log; ls -la /root/work/train/dp_*_snap1/checkpoints/030000/pretrained_model/model.safetensors"
ls -la train_runpod/dp_*_snap1/checkpoints/030000/pretrained_model/model.safetensors
a=$(scripts/runpod.sh ssh "cat /root/work/train/dp_*_snap1/checkpoints/030000/pretrained_model/model.safetensors | md5sum")
b=$(cat train_runpod/dp_*_snap1/checkpoints/030000/pretrained_model/model.safetensors | md5sum)
echo "md5 $a / $b"
if [ -n "$a" ] && [ "$a" = "$b" ]; then echo FETCH_OK; scripts/runpod.sh down; else echo FETCH_MISMATCH; fi
echo COLLECT_END
