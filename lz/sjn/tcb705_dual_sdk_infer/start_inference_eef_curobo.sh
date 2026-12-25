#!/usr/bin/env bash
# Safe absolute-EEF xyz+quaternion PI0.5 inference.
# Every point follows: measured state -> FK -> IK -> self-collision check ->
# one servoJ send -> read the measured state again.  The faster batched and
# VR-style variants intentionally live in their own launchers.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUROBO_ENABLED=true
export CUROBO_SELF_COLLISION=true
export VR_STYLE_IK=false
export POLICY_CONTRACT=eef
export BRIDGE_SCRIPT="${BASE_DIR}/src/tcb705_dual_sdk_infer/eef_direct_bridge.py"
export EEF_EXECUTION_BATCH="${EEF_EXECUTION_BATCH:-5}"
export CONTROL_HZ="${CONTROL_HZ:-100}"
export RTC="${RTC:-false}"
export RTC_FPS="${RTC_FPS:-30.0}"
export RTC_EXECUTION_HORIZON="${RTC_EXECUTION_HORIZON:-16}"
export RTC_MAX_GUIDANCE_WEIGHT="${RTC_MAX_GUIDANCE_WEIGHT:-10.0}"
export RTC_QUEUE_THRESHOLD="${RTC_QUEUE_THRESHOLD:-40}"
export RTC_NUM_INFERENCE_STEPS="${RTC_NUM_INFERENCE_STEPS:-10}"
export RTC_ATTENTION_SCHEDULE="${RTC_ATTENTION_SCHEDULE:-EXP}"
export LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
export LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/pika_data_lerobot_v3_eef_contact_gripper_v2_stream_shards_2}"

exec "${BASE_DIR}/start_inference.sh" "$@"
