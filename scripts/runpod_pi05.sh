#!/bin/bash
# RunPod で学習するための操作をまとめたもの（Ubuntu 機で実行する）。
#   scripts/runpod.sh up                 Pod を作る（RTX 4090・課金開始）。4 時間後に自動で削除する保険も掛ける
#   scripts/runpod.sh send               データとスクリプトを Pod に送る
#   scripts/runpod.sh train [歩数] [バッチ]   Pod で ACT を 2 本（力あり・力なし）学習する（やり直しは SEED=2000 TAG=_s2000 を前に付ける）
#   scripts/runpod.sh status             学習の進み具合と、いまの課金を見る
#   scripts/runpod.sh fetch              学習結果を train_runpod/ に回収する
#   scripts/runpod.sh down               Pod を削除し、課金が 0 になったことを確かめる
#   scripts/runpod.sh ssh [コマンド]      Pod に入る
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
R=$HOME/.local/bin/runpodctl          # 新しい版（/usr/local/bin の古い版は動かない）
F=$B/.runpod_pod_pi05                      # 作った Pod の ID を覚えておくファイル
GPU=${GPU:-NVIDIA GeForce RTX 4090}
IMAGE=${IMAGE:-runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404}
KEY=$HOME/.runpod/ssh/runpodctl-ssh-key
cd "$B"

pod_id() { [ -s "$F" ] || { echo "Pod がありません（先に up）" >&2; exit 1; }; cat "$F"; }
addr() { $R pod get "$(pod_id)" | python3 -c "import sys, json; s = json.load(sys.stdin)['ssh']; print(s['ip'], s['port'])"; }
pssh() { read ip port < <(addr); ssh -i $KEY -p $port -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30 root@$ip "$@"; }
spend() { $R user | grep -i "currentSpendPerHr\|clientBalance"; }

case "$1" in
  up)
    [ -s "$F" ] && { echo "すでに Pod があります: $(cat $F)（先に down）"; exit 1; }
    id=$($R pod create --name ${NAME:-act-train} --gpu-count ${GPUS:-1} --image "$IMAGE" --gpu-id "$GPU" --cloud-type SECURE \
         --container-disk-in-gb ${DISK:-40} --volume-in-gb 0 --ports "22/tcp" ${ENVJ:+--env "$ENVJ"} ${DC:+--data-center-ids "$DC"} --wait --wait-timeout 10m \
         | python3 -c "import sys, json; print(json.load(sys.stdin)['id'])")
    echo "$id" > "$F"
    mkdir -p logs
    setsid nohup bash -c "sleep ${SAFETY_S:-14400}; date; $R pod delete $id; grep -qx $id $F 2>/dev/null && rm -f $F" > logs/runpod_pi05_safety_delete.log 2>&1 < /dev/null &
    echo $! > "$F.safety"      # 保険の処理の番号（down で止める）
    echo "Pod を作りました: $id（${SAFETY_S:-14400} 秒後に自動で削除します）"
    spend ;;
  send)
    scripts/pack_for_cloud.sh
    pssh 'mkdir -p /root/work && cd /root/work && tar -xf - && ls' < transfer/ur3e_peg_act.tar ;;
  train)
    pssh "cd /root/work && SEED=${SEED:-1000} TAG=${TAG:-} DATA=${DATA:-ur3e_peg} POLICY=${POLICY:-act} ONLY=${ONLY:-} scripts/cloud_train.sh ${2:-20000} ${3:-32}" ;;
  status)
    pssh 'cd /root/work; echo "学習の処理数: $(pgrep -fc lerobot-train)"; for f in logs/train_*.log; do echo "== $f"; tr "\r" "\n" < $f | grep -o "Training: *[0-9]*%[^]]*\]" | tail -1; ls train/$(basename $f .log | sed s/train_//)/checkpoints 2>/dev/null | tr "\n" " "; echo; done'
    spend ;;
  fetch)
    read ip port < <(addr)
    mkdir -p train_runpod
    rsync -a --info=stats1 -e "ssh -i $KEY -p $port -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR" \
      --exclude "training_state" root@$ip:/root/work/train/ train_runpod/
    rsync -a -e "ssh -i $KEY -p $port -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR" root@$ip:/root/work/logs/ train_runpod/logs/
    du -sh train_runpod/* ;;
  down)
    id=$(pod_id)
    $R pod delete "$id"
    rm -f "$F"
    if [ -s "$F.safety" ]; then pkill -g "$(cat $F.safety)" 2>/dev/null || true; rm -f "$F.safety"; fi   # 保険を止める
    echo "--- 残っている Pod（[] なら無し）"; $R pod list
    sleep 5; spend ;;
  fwd)
    read ip port < <(addr)
    ssh -i $KEY -p $port -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -f -N -L $2:127.0.0.1:$2 root@$ip
    ss -ltn | grep ":$2 " ;;
  put)
    pssh "cat > /root/work/$3" < $2 ;;
  ssh)
    shift; pssh "$@" ;;
  *)
    sed -n '2,10p' "$0" ;;
esac
