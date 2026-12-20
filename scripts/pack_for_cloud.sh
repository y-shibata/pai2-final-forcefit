#!/bin/bash
# クラウドへ持っていくものを 1 つにまとめる（スクリプトと、変換済みのデータセット）。
# 使い方: scripts/pack_for_cloud.sh   → transfer/ur3e_peg_act.tar ができる
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"
cd "$B"
mkdir -p transfer
tar -cf transfer/ur3e_peg_act.tar scripts/*.py scripts/*.sh data/${DATA:-ur3e_peg}_force data/${DATA:-ur3e_peg}_noforce
ls -lh transfer/ur3e_peg_act.tar
