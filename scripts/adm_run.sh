#!/bin/bash
# はめ込み式コネクタ（アドミッタンス制御）の測定を 1 回起動し、終わるまで待つ（前景で動く。背景で動かすときは setsid nohup で呼ぶ）。
# 使い方: adm_run.sh <名前> <snap_adm.py の残りの引数…>
#   出力 out/20261130_adm/<名前>、ログ logs/adm_<名前>.log、PID logs/adm_<名前>.pid（isaaclab.sh と python の PID）
#   環境変数 SCRIPT で起動するスクリプトを替えられる（既定 snap_adm.py。同じ動きの確認では snap_rollout_batch.py）
#   出力に meta.json がすでにあれば飛ばす（ADM_FORCE=1 で上書き）
# 起動の前に、ほかの処理がシミュレーターや GPU を使っていないことを確かめ、使っていれば 60 秒おきに待つ（ほかの処理は止めない）。
# 1 回の起動は ADM_LIMIT_S 秒（既定 900 = 15 分）で打ち切る。止めるのは、自分が起動した PID（コマンド行を確かめたもの）だけ。
set -u
B=$HOME/isaac_ws/ur3e_force_vla
name=$1
shift
script=${SCRIPT:-snap_adm.py}
log=$B/logs/adm_$name.log
pidf=$B/logs/adm_$name.pid
out=$B/out/20261130_adm/$name
limit=${ADM_LIMIT_S:-900}
free_mb=${ADM_GPU_FREE_MB:-1500}
if [ -e "$out/meta.json" ] && [ -z "${ADM_FORCE:-}" ]; then
  echo "$(date +%H:%M:%S) skip $name (meta.json あり)"
  exit 0
fi

gpu_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
busy() {
  local p m
  p=$(ps -eo pid,etime,cmd | grep -E "[i]saaclab|[s]nap_|[p]eg_|[p]olicy_server" | grep -vE "adm_run\.sh|adm_queue\.sh" | cut -c1-160 | tr "\n" ";")
  m=$(gpu_mb)
  if [ -n "$p" ] || [ "${m:-99999}" -gt "$free_mb" ]; then
    echo "procs=[$p] gpu_mem=${m:-?}MiB"
    return 0
  fi
  return 1
}

t0=$(date +%s)
n=0
while b=$(busy); do
  [ $((n % 10)) -eq 0 ] && echo "$(date +%H:%M:%S) wait $name: $b"
  n=$((n + 1))
  sleep 60
done
echo "$(date +%H:%M:%S) start $name script=$script (waited $(( $(date +%s) - t0 ))s)"

mkdir -p "$B/out/20261130_adm"
cd "$HOME/isaac_ws/IsaacLab" || exit 1
source ../env_isaaclab/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ts=$(date +%s)
setsid nohup ./isaaclab.sh -p "$B/scripts/$script" --usd "$B/assets/ur3e_2f85.usda" --out "$out" "$@" > "$log" 2>&1 < /dev/null &
lp=$!
py=""
for i in $(seq 1 30); do
  py=$(ps -o pid= --ppid "$lp" 2>/dev/null | tr -d " " | head -1)
  [ -n "$py" ] && break
  sleep 1
done
echo "$lp $py" > "$pidf"
echo "$(date +%H:%M:%S) pid isaaclab.sh=$lp python=${py:-?}"

mine() { [ -n "$1" ] && ps -o cmd= -p "$1" 2>/dev/null | grep -q -E "$script|isaaclab\.sh"; }
stop_mine() {
  local p
  for p in $py $lp; do mine "$p" && kill "$p"; done
  sleep 15
  for p in $py $lp; do mine "$p" && kill -9 "$p"; done
}

res=""
while :; do
  if grep -q "^\[R\] DONE" "$log" 2>/dev/null; then res=done; break; fi
  if grep -q "^Traceback" "$log" 2>/dev/null; then res=error; break; fi
  if ! kill -0 "$lp" 2>/dev/null; then res=exited; break; fi
  if [ $(( $(date +%s) - ts )) -gt "$limit" ]; then res=timeout; break; fi
  sleep 10
done
# 終わったら、自分の処理が残っていないことを確かめる（残っていれば自分の PID だけを止める）
alive() { kill -0 "$lp" 2>/dev/null && return 0; [ -n "$py" ] && kill -0 "$py" 2>/dev/null && return 0; return 1; }
# 時間切れのときはすぐ止める。それ以外は、自分で終わるのを 60 秒まで待つ
if [ "$res" != "timeout" ]; then
  for i in $(seq 1 30); do
    alive || break
    sleep 2
  done
fi
if alive; then
  echo "$(date +%H:%M:%S) stop own pids ($lp $py) res=$res"
  stop_mine
fi
m=""
for i in $(seq 1 30); do
  m=$(gpu_mb)
  [ "${m:-99999}" -le "$free_mb" ] && break
  sleep 2
done
echo "$(date +%H:%M:%S) end $name res=$res elapsed=$(( $(date +%s) - ts ))s gpu_mem_after=${m:-?}MiB"
grep -E "^\[R\] (ADM_SUMMARY|SUMMARY|TIME|WALL)" "$log"
grep -m 3 -A 12 "^Traceback" "$log" | head -30
