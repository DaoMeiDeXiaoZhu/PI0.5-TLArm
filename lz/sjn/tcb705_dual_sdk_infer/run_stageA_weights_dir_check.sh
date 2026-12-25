#!/usr/bin/env bash
# RL async mode, STAGE A: normal inference with --weights-dir wired up but the directory EMPTY (no weights
# pushed yet). Goal: confirm the robot behaves exactly like before - the hot-reload code path must be a no-op
# when there is nothing to reload. Same checkpoint/dataset as run_badcase_039000_official_rtc.sh, plus
# WEIGHTS_DIR pointed at an empty directory that gets created fresh on every run.
#
#   bash run_stageA_weights_dir_check.sh
#
# Expect in the startup log: "RL hot reload enabled: watching /home/ubuntu/rl_weights_stageA"
# and otherwise IDENTICAL behavior to a normal run. Do not proceed to stage B until this looks right.
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WEIGHTS_DIR_PATH="${WEIGHTS_DIR_PATH:-$HOME/rl_weights_stageA}"
mkdir -p "$WEIGHTS_DIR_PATH"

export PYTHONNOUSERSITE=1
export WEIGHTS_DIR="$WEIGHTS_DIR_PATH"
export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/badcase/039000/pretrained_model}"
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-true}"
export DRY_RUN="${DRY_RUN:-false}"
export STEPS="${STEPS:-10000}"
export CONTROL_HZ="${CONTROL_HZ:-100}"
export SHOW_CAMERAS="${SHOW_CAMERAS:-true}"

echo "=== STAGE A: weights-dir wired up, directory EMPTY (no reload should ever fire) ===" >&2
echo "=== watching: $WEIGHTS_DIR_PATH ===" >&2

exec "${BASE_DIR}/start_inference_eef_official_rtc.sh" "$@"
