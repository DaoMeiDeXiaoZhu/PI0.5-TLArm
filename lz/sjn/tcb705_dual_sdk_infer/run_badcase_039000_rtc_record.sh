#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

export CHECKPOINT=/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/badcase/039000/pretrained_model
export DATASET_ROOT=/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340
export DATASET_REPO_ID=local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340
export OFFLINE_GATE_PASSED=true
export DRY_RUN=false
# Override with STEPS=300 ./run_badcase_039000_rtc_record.sh for a short
# first-time sanity check before running the full 10000-step session.
export STEPS="${STEPS:-10000}"
export CONTROL_HZ=100
export SHOW_CAMERAS=true
export RECORD_EPISODE_VIDEO=true

exec ./start_inference_eef_official_rtc.sh "$@"
