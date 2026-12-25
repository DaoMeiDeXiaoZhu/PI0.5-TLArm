#!/usr/bin/env bash
# Path 1: model-space RTC continuity + fixed-rate jerk-limited SDK streaming.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RTC=true
export RTC_FPS="${RTC_FPS:-30.0}"
export RTC_EXECUTION_HORIZON="${RTC_EXECUTION_HORIZON:-16}"
export RTC_MAX_GUIDANCE_WEIGHT="${RTC_MAX_GUIDANCE_WEIGHT:-10.0}"
export RTC_QUEUE_THRESHOLD="${RTC_QUEUE_THRESHOLD:-40}"
export RTC_NUM_INFERENCE_STEPS="${RTC_NUM_INFERENCE_STEPS:-10}"
export RTC_ATTENTION_SCHEDULE="${RTC_ATTENTION_SCHEDULE:-EXP}"
export RTC_EXECUTABLE_BLEND_STEPS="${RTC_EXECUTABLE_BLEND_STEPS:-16}"
export STREAM_POLICY_MODE=rtc
export STREAM_TRAJECTORY_MODE=jerk
export STREAM_TARGET_ALPHA="${STREAM_TARGET_ALPHA:-0.70}"
# Keep the unified bottom LocalMotion/CuRobo interface unchanged.  Make only
# the upstream RTC jerk tracker more responsive so it does not compound the
# bottom-layer smoothing into visibly slow motion.
export STREAM_MAX_VELOCITY_DEG_S="${STREAM_MAX_VELOCITY_DEG_S:-50.0}"
export STREAM_MAX_ACCELERATION_DEG_S2="${STREAM_MAX_ACCELERATION_DEG_S2:-280.0}"
export STREAM_MAX_JERK_DEG_S3="${STREAM_MAX_JERK_DEG_S3:-2800.0}"
export STREAM_RESPONSE_HZ="${STREAM_RESPONSE_HZ:-2.4}"
export STREAM_MAX_CATCHUP_PERIODS="${STREAM_MAX_CATCHUP_PERIODS:-4.0}"
export STREAM_PREFILL_ACTIONS="${STREAM_PREFILL_ACTIONS:-4}"
export STREAM_ASYNC_GRIPPER="${STREAM_ASYNC_GRIPPER:-true}"
# Unified bottom LocalMotion layer. Existing RTC/jerk smoothing remains above it.
export LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
export LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"
export INITIALIZE_GRIPPERS_BEFORE_INFERENCE=true
export PRESERVE_GRIPPERS_ON_START=false
export CONTROL_HZ="${CONTROL_HZ:-100}"
export EEF_EXECUTION_BATCH="${EEF_EXECUTION_BATCH:-5}"
export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/8_9_3300/040000/pretrained_model}"
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"

exec "${BASE_DIR}/start_inference_eef_curobo.sh" "$@"
