#!/usr/bin/env bash
# Replay one complete, un-sliced source LeRobot episode with synchronized videos.
# Examples:
#   ./replay_lerobot_joint_target_full_trajectory.sh --episode 0 --show-recorded-videos --speed 2 --dry-run
#   ./replay_lerobot_joint_target_full_trajectory.sh --episode 0 --show-recorded-videos --apply-gripper

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python}"
DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_global_top140}"

exec "$PYTHON_BIN" "$SCRIPT_DIR/replay_lerobot_joint_target_dual_arm.py" \
  --dataset-root "$DATASET_ROOT" \
  "$@"
