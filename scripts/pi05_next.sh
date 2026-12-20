#!/bin/bash
cd "$(dirname "$0")/.."
until grep -q QUEUE_DONE logs/queue_pi05.log; do sleep 10; done
scripts/pi05_cloud_eval_force.sh pi05a8eval "--max_offset_mm 1 --assist --assist_f 8"
