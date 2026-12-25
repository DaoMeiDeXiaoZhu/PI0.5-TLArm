#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

export OFFLINE_GATE_PASSED=true
export DATASET_ROOT=/home/ubuntu/lz/sjn/organize8_output/lerobot_v3_eef_quaternion_v2_pi05_224_global_crop_0_140_640_340_organize8
export DATASET_REPO_ID=local/lz_v3_organize8
export CHECKPOINT=/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/pi05_tcb705_dualarm_cloth_30hz_0901_full_error_3to1_plus_organize8_030000/pretrained_model
export DRY_RUN=false
export IMAGE_RESIZE_MODE=pi05_pad
export CONTROL_HZ=100
export STEPS=10000
export EXECUTION_HORIZON=40
export EEF_EXECUTION_BATCH=5
export MAX_JOINT_STEP_DEG=1.0
export MANUAL_GRIPPER_CONTROL=false
export CLOSE_HOLD_ENABLED=false
export INITIALIZE_GRIPPERS_BEFORE_INFERENCE=false
export PRESERVE_GRIPPERS_ON_START=true
export LOCAL_MOTION_LOWPASS_ALPHA=0.90
export LOCAL_MOTION_SPLINE_HORIZON_SAMPLES=1.5

exec ./start_inference_eef_smooth_no_rtc.sh "$@"
