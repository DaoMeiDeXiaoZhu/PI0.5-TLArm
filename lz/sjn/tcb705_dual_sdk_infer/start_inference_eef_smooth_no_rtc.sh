#!/usr/bin/env bash
# True synchronous Pi0.5 baseline: no RTC server and no asynchronous action queue.
# The verified bottom path remains EEF limit -> CuRobo IK -> joint limit ->
# low-pass -> cubic Hermite -> exact-point CuRobo -> 100 Hz SDK servoJ.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RTC=false
export IMAGE_RESIZE_MODE="${IMAGE_RESIZE_MODE:-pi05_pad}"

# Execute only a short, contiguous prefix of each predicted 50-step chunk, then
# re-observe and replan synchronously.  This is the clean model/bottom-control
# baseline; there is no background inference and no stale-future replacement.
export EXECUTION_HORIZON="${EXECUTION_HORIZON:-10}"
export CONTROL_HZ="${CONTROL_HZ:-100}"
export EEF_EXECUTION_BATCH="${EEF_EXECUTION_BATCH:-5}"

# Keep the existing unified bottom LocalMotion settings unchanged.
export LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
export LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"

export INITIALIZE_GRIPPERS_BEFORE_INFERENCE="${INITIALIZE_GRIPPERS_BEFORE_INFERENCE:-true}"
export PRESERVE_GRIPPERS_ON_START="${PRESERVE_GRIPPERS_ON_START:-false}"
export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/8_9_3300/040000/pretrained_model}"
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"

exec "${BASE_DIR}/start_inference_eef_curobo.sh" "$@"
