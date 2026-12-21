#!/bin/bash
# はめ込み式コネクタ（アドミッタンス制御）の測定を 1 回起動し、終わるまで待つ（前景で動く。背景で動かすときは setsid nohup で呼ぶ）。
# 使い方: adm_run.sh <名前> <snap_adm.py の残りの引数…>
#   出力 out/20261130_adm/<名前>、ログ logs/adm_<名前>.log、PID logs/adm_<名前>.pid（Python の PID）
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

ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/isaac_ws/IsaacLab3}"
ISAAC_ENV="${ISAAC_ENV:-$ISAACLAB_DIR/.venv}"
# ディレクトリを移動した後も、同じ仮想環境を使う。
case "$ISAAC_ENV" in
  /*) ;;
  *) ISAAC_ENV="$PWD/$ISAAC_ENV" ;;
esac

# 同意の変数は利用者が設定する。GPU の空きを待つ前に、未設定の名前だけを知らせる。
missing=""
[ -n "${OMNI_KIT_ACCEPT_EULA:-}" ] || missing="$missing OMNI_KIT_ACCEPT_EULA"
[ -n "${ACCEPT_EULA:-}" ] || missing="$missing ACCEPT_EULA"
[ -n "${PRIVACY_CONSENT:-}" ] || missing="$missing PRIVACY_CONSENT"
if [ -n "$missing" ]; then
  echo "未設定の環境変数$missing" >&2
  exit 2
fi
if [ ! -f "$ISAAC_ENV/bin/python" ] || [ ! -x "$ISAAC_ENV/bin/python" ]; then
  echo "ISAAC_ENV/bin/python が見つからないか実行できません" >&2
  exit 2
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
# Isaac Lab へ移動する前に、起動と停止の照合に使う絶対パスを決める。
script_dir=$(CDPATH= cd "$(dirname "$0")" && pwd -P) || exit 1
script_path="$script_dir/$script"
cd "$ISAACLAB_DIR" || exit 1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export NVIDIA_OMNIVERSE_PRODUCT_TELEMETRY_DISABLED=1
# 子が動き出す前に、親が前回の完了行やエラーを消す。
: > "$log" || exit 1
ts=$(date +%s)
setsid nohup "$ISAAC_ENV/bin/python" "$script_path" --usd "$B/assets/ur3e_2f85.usda" --out "$out" "$@" >> "$log" 2>&1 < /dev/null &
py=$!
echo "$py" > "$pidf"
echo "$(date +%H:%M:%S) pid python=$py"

alive() { kill -0 "$py" 2>/dev/null; }
done_logged() { grep -q "^\[R\] DONE" "$log" 2>/dev/null; }
# 長いパスも省略せず、停止の直前に起動したスクリプトのパスを照合する。
mine() { ps -ww -o cmd= -p "$py" 2>/dev/null | grep -Fq -- "$script_path "; }
stopped=0
stop_mine() {
  mine && kill "$py" && stopped=1
  sleep 15
  mine && kill -9 "$py" && stopped=1
}

res=""
while :; do
  if done_logged; then res=done; break; fi
  if grep -q "^Traceback" "$log" 2>/dev/null; then res=error; break; fi
  if ! alive; then res=exited; break; fi
  if [ $(( $(date +%s) - ts )) -gt "$limit" ]; then res=timeout; break; fi
  sleep 10
done
# 時間切れのときはすぐ止める。それ以外は、自分で終わるのを 60 秒まで待つ
if [ "$res" != "timeout" ]; then
  for i in $(seq 1 30); do
    alive || break
    sleep 2
  done
fi
if alive; then
  echo "$(date +%H:%M:%S) stop own pid ($py) res=$res"
  stop_mine
fi
wait "$py"
child_status=$?
m=""
for i in $(seq 1 30); do
  m=$(gpu_mb)
  [ "${m:-99999}" -le "$free_mb" ] && break
  sleep 2
done
echo "$(date +%H:%M:%S) end $name res=$res elapsed=$(( $(date +%s) - ts ))s gpu_mem_after=${m:-?}MiB"
grep -E "^\[R\] (ADM_SUMMARY|SUMMARY|TIME|WALL)" "$log"
grep -m 3 -A 12 "^Traceback" "$log" | head -30

# 監視中のログ確認と生存確認の間に子が完了することもあるので、回収後に読み直す。
if [ "$res" = timeout ]; then exit 3; fi
if ! done_logged; then exit 1; fi
if [ "$res" = done ] && [ "$stopped" -eq 1 ]; then
  echo "完了行の後も Python が終了しなかったため、停止して成功扱いにしました"
  exit 0
fi
if [ "$child_status" -ne 0 ]; then exit 1; fi
exit 0
