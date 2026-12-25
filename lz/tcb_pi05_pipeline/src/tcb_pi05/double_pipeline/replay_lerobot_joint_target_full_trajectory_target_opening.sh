#!/usr/bin/env bash
# Replay one full, un-sliced LeRobot episode and command continuous gripper openings.
# The dataset/model gripper values 0..1 are mapped to the calibrated 3..1000 range.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python}"
DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_global_top140}"

exec "$PYTHON_BIN" "$SCRIPT_DIR/replay_lerobot_joint_target_dual_arm.py" \
  --dataset-root "$DATASET_ROOT" \
  --gripper-command-mode target_opening \
  "$@"
