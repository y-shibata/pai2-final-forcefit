#!/bin/bash
# 収集・評価の Python だけを止める（行頭が Python の実行ファイルのものに限る）
pkill -9 -f "^$HOME/isaac_ws/env_isaaclab/bin/python .*scripts/peg_rollout" ; sleep 2
pgrep -f "^$HOME/isaac_ws/env_isaaclab/bin/python .*scripts/peg_rollout" | wc -l
