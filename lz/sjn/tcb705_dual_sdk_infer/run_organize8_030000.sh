#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

export CHECKPOINT=/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/pi05_tcb705_dualarm_cloth_30hz_0901_full_error_3to1_plus_organize8_030000/pretrained_model
export DATASET_ROOT=/home/ubuntu/lz/sjn/organize8_output/lerobot_v3_eef_quaternion_v2_pi05_224_global_crop_0_140_640_340_organize8
export DATASET_REPO_ID=local/lz_v3_organize8
export OFFLINE_GATE_PASSED=true
export DRY_RUN=false
export STEPS=10000
export CONTROL_HZ=100
export SHOW_CAMERAS=true

exec ./start_inference_eef_official_rtc.sh "$@"
