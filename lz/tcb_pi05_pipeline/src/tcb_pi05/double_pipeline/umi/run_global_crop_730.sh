#!/usr/bin/env bash
set -uo pipefail

LOG=/tmp/tcb705_global_crop_730.log
STATUS=/tmp/tcb705_global_crop_730.status
 : >"$LOG"
rm -f "$STATUS"

HF_DATASETS_CACHE=/tmp/lerobot_global_crop_cache \
  /home/ubuntu/miniconda3/envs/tl_lerobot/bin/python \
  /home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/crop_lerobot_global_camera.py \
  --source-root /home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334 \
  --output-root /home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334_global_crop_0_140_640_340 \
  --crop 0,140,640,340 \
  --workers 4 >>"$LOG" 2>&1

status=$?
printf '%s\n' "$status" >"$STATUS"
exit "$status"
