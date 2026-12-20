#!/bin/bash
# RunPod で ForceVLA（力覚あり）と π0（力覚なし）を学習し、推論サーバーとして使うための操作（Ubuntu 機で実行する）。
#   scripts/runpod_fv.sh up                        Pod を作る（GPU 2 枚・課金開始）。SAFETY_S 秒（既定 10 時間）後に自動で削除する保険つき
#   scripts/runpod_fv.sh send                      スクリプトとデータセットを Pod に送る
#   scripts/runpod_fv.sh setup                     Pod に ForceVLA の環境を作り、公開の重みを取得する（背景で実行。status で見る）
#   scripts/runpod_fv.sh train [歩数] [バッチ] [保存間隔]   2 本を GPU 1 枚ずつで同時に学習する（ONLY=forcevla か ONLY=pi0 で片方だけ）
#   scripts/runpod_fv.sh status                    進み具合と、いまの課金を見る
#   scripts/runpod_fv.sh serve <歩>                 学習した 2 本の推論サーバーを Pod で起動する（力あり 5581・力なし 5582）
#   scripts/runpod_fv.sh tunnel                    手元の 5581・5582 を Pod の推論サーバーへつなぐ
#   scripts/runpod_fv.sh fetch <歩>                 学習結果（推論に要る分）を train_runpod/fv/ に回収し、sha256 を照合する
#   Pod の削除は scripts/runpod.sh down（課金が 0 になったことまで確かめる）
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
R=$HOME/.local/bin/runpodctl
F=$B/.runpod_pod
KEY=$HOME/.runpod/ssh/runpodctl-ssh-key
SSHO="-i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30"
CFGS="ur3e_snap1_forcevla ur3e_snap1_pi0"
cd "$B"
addr() { $R pod get "$(cat $F)" | python3 -c "import sys, json; s = json.load(sys.stdin)['ssh']; print(s['ip'], s['port'])"; }
pssh() { scripts/runpod.sh ssh "$@"; }

case "$1" in
  up)
    NAME=vla-train GPUS=${GPUS:-2} DISK=${DISK:-150} SAFETY_S=${SAFETY_S:-36000} scripts/runpod.sh up ;;
  send)
    mkdir -p transfer
    tar -cf transfer/fv.tar scripts/*.py scripts/*.sh data_fv/ur3e_snap1_fv_force data_fv/ur3e_snap1_fv_noforce
    ls -lh transfer/fv.tar
    pssh 'mkdir -p /root/work && cd /root/work && tar -xf - && ls && du -sh data_fv' < transfer/fv.tar ;;
  setup)
    pssh 'cd /root/work && mkdir -p logs && (setsid nohup scripts/fv_cloud_setup.sh > logs/fv_setup.log 2>&1 < /dev/null &) ; sleep 2; echo started' ;;
  train)
    [ "${ONLY:-forcevla}" = "forcevla" ] && pssh "cd /root/work && scripts/fv_cloud_train.sh ur3e_snap1_forcevla 0 ${2:-10000} ${3:-32} ${4:-2500}"
    [ "${ONLY:-pi0}" = "pi0" ] && pssh "cd /root/work && scripts/fv_cloud_train.sh ur3e_snap1_pi0 1 ${2:-10000} ${3:-32} ${4:-2500}"
    true ;;
  status)
    pssh 'cd /root/work; echo "== setup: $(tail -1 logs/fv_setup.log 2>/dev/null | cut -c1-150)"; for c in ur3e_snap1_forcevla ur3e_snap1_pi0; do echo "== $c: $(grep -a "Step [0-9]*:" logs/fvtrain_$c.log 2>/dev/null | tail -1 | cut -c1-120)"; grep -a "RESOURCE_EXHAUSTED\|Traceback" logs/fvtrain_$c.log 2>/dev/null | tail -1 | cut -c1-150; ls third_party/ForceVLA/checkpoints/$c/run1 2>/dev/null | tr "\n" " "; echo; done; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; df -h /root/work | tail -1'
    $R user | grep -i "currentSpendPerHr\|clientBalance" ;;
  serve)
    [ -n "$2" ] || { echo "歩を指定してください（例: 9999）"; exit 1; }
    pssh "cd /root/work && scripts/fv_cloud_serve.sh ur3e_snap1_forcevla 0 $2 5581 && scripts/fv_cloud_serve.sh ur3e_snap1_pi0 1 $2 5582" ;;
  tunnel)
    read ip port < <(addr)
    ssh $SSHO -p $port -o ExitOnForwardFailure=yes -f -N -L 5581:127.0.0.1:5581 -L 5582:127.0.0.1:5582 root@$ip
    ss -ltn | grep ":558[12] " ;;
  fetch)
    [ -n "$2" ] || { echo "歩を指定してください（例: 9999）"; exit 1; }
    read ip port < <(addr)
    mkdir -p train_runpod/fv/logs
    for c in $CFGS; do      # 2 本を同時に取り込む
      mkdir -p train_runpod/fv/$c/run1
      rsync -a -e "ssh $SSHO -p $port" --exclude "train_state" \
        root@$ip:/root/work/third_party/ForceVLA/checkpoints/$c/run1/$2 train_runpod/fv/$c/run1/ &
    done
    wait
    for c in $CFGS; do
      a=$(pssh "cd /root/work/third_party/ForceVLA/checkpoints/$c/run1 && find $2 -type f ! -path '*/train_state/*' | LC_ALL=C sort | xargs sha256sum | sha256sum")
      b=$(cd train_runpod/fv/$c/run1 && find $2 -type f | LC_ALL=C sort | xargs sha256sum | sha256sum)
      [ "$a" = "$b" ] && echo "sha256 一致: $c/$2" || { echo "sha256 不一致: $c/$2"; exit 1; }
    done
    rsync -a -e "ssh $SSHO -p $port" root@$ip:/root/work/logs/ train_runpod/fv/logs/
    du -sh train_runpod/fv/* ;;
  *)
    sed -n '2,11p' "$0" ;;
esac
