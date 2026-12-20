#!/bin/bash
cd "$(dirname "$0")/.." || exit 2
exec python3 -B scripts/eval_queue_e2.py "$@"
