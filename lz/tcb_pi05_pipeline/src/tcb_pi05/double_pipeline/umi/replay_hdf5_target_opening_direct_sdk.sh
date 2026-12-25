#!/usr/bin/env bash
# Replay original UMI HDF5 actions while publishing continuous gripper targets.
# HDF5 openings are already in the gripper's raw 0..1000 coordinate.
# Video-only example: add --show-recorded-videos --speed 10 (omit --execute).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python}"

exec "$PYTHON_BIN" "$SCRIPT_DIR/replay_hdf5_joint_direct_sdk.py" \
  --gripper-command-mode target_opening \
  "$@"
