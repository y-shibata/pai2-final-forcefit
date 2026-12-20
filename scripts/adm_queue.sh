#!/bin/bash
# はめ込み式コネクタのアドミッタンス制御: 測定を順に起動する（1 つずつ。各回の前に GPU の空きを adm_run.sh が確かめる）。
# 使い方（背景で）: setsid nohup scripts/adm_queue.sh <段階> > logs/adm_queue_<段階>.log 2>&1 < /dev/null &
#   check  : 動くかの確認（smoke）、既存と同じ動きの確認（orig_easy と stiff_easy、kinf_easy）、柔らかさを短く試す（sweep_*）
#   measure: 6 通りの測定（hard を先に）。柔らかさは環境変数 K_SOFT（N/m）と KR_SOFT（N m/rad）で必ず渡す。
#            ADM_ROT（既定 1）、ADM_D（既定 600）、ADM_DR（既定 0.5）も変えられる
#   どの段階も、meta.json がすでにある名前は飛ばす（やり直すときは出力のフォルダーを別の名前にする）
cd "$(dirname "$0")/.." || exit 1
R=scripts/adm_run.sh
COMMON="--controller expert --num_envs 25 --seed 301 --force_noise 0.5 --sock_dz_mm 6"
EASY="--max_offset_mm 1"
HARD="--max_offset_mm 3 --max_tilt_deg 3 --shot_auto"
SHOT="--shots 1 --video --cam_close"
KINF="1e9,1e9,1e9,1e7,1e7"
echo "$(date +%H:%M:%S) queue $1 start"
case "${1:-}" in
check)
  # 1. 動くか（柔らかい設定・厳しい条件・25 回・画像と動画あり）
  $R smoke $COMMON $HARD --episodes 25 --adm_mode soft $SHOT
  # 2. 既存と同じ動きか: 既存のスクリプトと、stiff（アドミッタンスなし）を同じ引数で
  SCRIPT=snap_rollout_batch.py $R orig_easy $COMMON $EASY --episodes 50 $SHOT
  $R stiff_easy $COMMON $EASY --episodes 50 $SHOT --adm_mode stiff
  # 3. アドミッタンスありで硬さを十分大きくしたとき（傾きの柔らかさも入れた経路）
  $R kinf_easy $COMMON $EASY --episodes 50 --adm_mode custom --k_custom $KINF --adm_rot 1
  # 4. 柔らかさを短く試す（環境ごとに硬さを変える。5 通り × 10 回）
  $R sweep_soft $COMMON $HARD --episodes 50 --adm_mode custom --adm_rot 0 \
     --k_sweep "1000:1000:1000:1e4:1e4,2000:2000:2000:1e4:1e4,4000:4000:4000:1e4:1e4,8000:8000:8000:1e4:1e4,1e6:1e6:1e6:1e4:1e4"
  $R sweep_aniso $COMMON $HARD --episodes 50 --adm_mode custom --adm_rot 0 \
     --k_sweep "500:500:1e6:1e4:1e4,1000:1000:1e6:1e4:1e4,2000:2000:1e6:1e4:1e4,4000:4000:1e6:1e4:1e4,1e6:1e6:1e6:1e4:1e4"
  $R sweep_rot $COMMON $HARD --episodes 50 --adm_mode custom --adm_rot 1 \
     --k_sweep "1e6:1e6:1e6:0.3:0.3,1e6:1e6:1e6:1:1,1e6:1e6:1e6:3:3,1e6:1e6:1e6:10:10,1e6:1e6:1e6:1e4:1e4"
  ;;
measure)
  : "${K_SOFT:?K_SOFT を渡す}" "${KR_SOFT:?KR_SOFT を渡す}"
  ADM="--k_soft $K_SOFT --kr_soft $KR_SOFT --adm_rot ${ADM_ROT:-1} --adm_d ${ADM_D:-600} --adm_dr ${ADM_DR:-0.5}"
  $R stiff_hard $COMMON $HARD --episodes 50 $SHOT --adm_mode stiff
  $R soft_hard $COMMON $HARD --episodes 50 $SHOT --adm_mode soft $ADM
  $R aniso_hard $COMMON $HARD --episodes 50 $SHOT --adm_mode aniso $ADM
  $R stiff_easy $COMMON $EASY --episodes 50 $SHOT --adm_mode stiff
  $R soft_easy $COMMON $EASY --episodes 50 $SHOT --adm_mode soft $ADM
  $R aniso_easy $COMMON $EASY --episodes 50 $SHOT --adm_mode aniso $ADM
  ;;
*)
  echo "usage: adm_queue.sh check|measure"
  exit 2
  ;;
esac
echo "$(date +%H:%M:%S) QUEUE_DONE $1"
