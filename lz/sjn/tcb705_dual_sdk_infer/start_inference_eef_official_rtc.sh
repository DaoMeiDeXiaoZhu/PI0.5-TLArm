#!/usr/bin/env bash
# Isolated TCB705 adapter for LeRobot's official RTC execution semantics.
# Policy actions are consumed one at a time at 30 Hz and converted to a
# jerk-bounded 100 Hz SDK stream (3, 3, 4 points per three policy actions).
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RTC=true
export RTC_OFFICIAL_SEMANTICS=true
# Keep the 30 Hz ZMQ action frontend outside the CUDA inference process.  The
# 20260811 logs showed only 3-4 polls during a 166-170 ms inference (5-6 model
# periods), followed by repeated 100 Hz SDK queue underruns at every refill.
export RTC_PROCESS_FRONTEND=true
export RTC_FPS="${RTC_FPS:-30.0}"
# The old 12-step ONES prefix exposed its hard 11->12 cutoff because each
# replacement arrived after roughly 20 executed actions.  A 30-step prefix
# keeps that cutoff beyond every action that can reach the bridge.
export RTC_EXECUTION_HORIZON="${RTC_EXECUTION_HORIZON:-30}"
export RTC_MAX_GUIDANCE_WEIGHT="${RTC_MAX_GUIDANCE_WEIGHT:-10.0}"
export RTC_QUEUE_THRESHOLD="${RTC_QUEUE_THRESHOLD:-30}"
export RTC_NUM_INFERENCE_STEPS="${RTC_NUM_INFERENCE_STEPS:-10}"
# TCB705's EEF quantile range amplifies small normalized chunk disagreement.
# Keep the official RTC prefix fully constrained across the overlap window;
# this removes the rapid EXP release that showed 8-69 mm boundary jumps.
export RTC_ATTENTION_SCHEDULE="${RTC_ATTENTION_SCHEDULE:-ONES}"

# Official RTC already guides the overlap in model space. Do not add the
# previous custom executable-space overlap blend on top of it.
export RTC_EXECUTABLE_BLEND_STEPS=0
export STREAM_POLICY_MODE=rtc

# Keep the official one-action 30 Hz RTC consumer. The fractional scheduler
# generates 3, 3, 4 points per three actions for the 100 Hz SDK writer while
# preserving the original 30 Hz model timeline.
export CONTROL_HZ="${CONTROL_HZ:-100}"
export EEF_EXECUTION_BATCH=1
export STREAM_TRAJECTORY_MODE=jerk
export STREAM_TARGET_ALPHA="${STREAM_TARGET_ALPHA:-0.70}"
export STREAM_MAX_VELOCITY_DEG_S="${STREAM_MAX_VELOCITY_DEG_S:-50.0}"
export STREAM_MAX_ACCELERATION_DEG_S2="${STREAM_MAX_ACCELERATION_DEG_S2:-280.0}"
export STREAM_MAX_JERK_DEG_S3="${STREAM_MAX_JERK_DEG_S3:-2800.0}"
export STREAM_RESPONSE_HZ="${STREAM_RESPONSE_HZ:-2.4}"
export STREAM_PREFILL_ACTIONS="${STREAM_PREFILL_ACTIONS:-6}"
export STREAM_MAX_CATCHUP_PERIODS="${STREAM_MAX_CATCHUP_PERIODS:-4.0}"
export STREAM_ASYNC_GRIPPER="${STREAM_ASYNC_GRIPPER:-true}"

# Camera frames are still acquired and sent to the policy every 30 Hz RTC
# tick. Disable only the OpenCV preview by default: its measured ~3 ms/tick
# overhead was enough to make the 30 Hz producer fall behind the SDK writer.
export SHOW_CAMERAS="${SHOW_CAMERAS:-false}"

# Cameras update every policy tick. Expensive measured arm feedback is sampled
# at 10 Hz and reused between samples for the policy observation.
export RTC_STATE_FEEDBACK_HZ="${RTC_STATE_FEEDBACK_HZ:-10.0}"

# Retain the previously proven light bottom-layer LocalMotion transform and
# exact-point CuRobo gate. RTC overlap blending itself remains model-space only.
export LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
export LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"

# go_home_dual.sh now establishes the physical open state. Inference only
# reads the initial feedback and fails closed if either side is not open.
export INITIALIZE_GRIPPERS_BEFORE_INFERENCE=false
export PRESERVE_GRIPPERS_ON_START=true
export REQUIRE_GRIPPERS_OPEN_ON_START=true
export GRIPPER_OPEN_MIN_NORMALIZED="${GRIPPER_OPEN_MIN_NORMALIZED:-0.90}"
export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/8_9_3300/040000/pretrained_model}"
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/tcb705_dual_fold_shorts_eef_quaternion_v2_mix_pi05_224}"

exec "${BASE_DIR}/start_inference_eef_curobo.sh" "$@"
